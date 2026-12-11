#!/usr/bin/env python3
"""Merge an incremental Parquet bundle into the local raw data lake.

The bundle contains a ``raw/`` tree (same layout as ``data/raw``) and
``meta/manifest.jsonl``.  For time-series datasets this script performs an
immutable-history primary-key anti-join append:

    existing rows
    + bundle rows whose primary key does not exist in the target partition
    -> write a new Parquet file (.tmp)
    -> run built-in changed-file incremental QA (schema, row count, primary key
       uniqueness/non-null, historical row zero-diff, L2 partition boundaries,
       L4 numeric quality audit)
    -> backup old file & atomically replace target (chmod 0644)
    -> update manifest.jsonl & verify read-back with zero .tmp/.part leftovers

The existing historical rows are never rewritten from the bundle.  Because
changed-file incremental QA is built into every merge, routine incremental
updates do not require re-running full-lake ``qa_full_duckdb.py``.

``stock_directory`` is a snapshot dataset: the new snapshot is staged to a
hidden temporary file, set to ``0644``, and validated (schema, row count,
non-null & unique ``order_book_id`` and ``symbol``) BEFORE existing active
snapshots are moved to ``data/archive/stock_directory`` and replaced.

Usage:
    python -m data_pipeline.merge_delta_duckdb \
        --bundle data/incoming/20261206 \
        --dry-run

    python -m data_pipeline.merge_delta_duckdb \
        --bundle data/incoming/20261206
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RAW = BASE_DIR / "data" / "raw"
DEFAULT_META = BASE_DIR / "data" / "meta"

YEARLY_DATASETS = {
    "day_k",
    "stock_adj_factor",
    "valuation_daily",
    "fund_flow_daily",
    "financial_balance",
    "financial_income",
    "financial_cashflow",
    "financial_indicator",
}
SINGLE_TIME_SERIES_DATASETS = {
    "stock_suspend_calendar",
    "index_daily",
    "hsgt_daily",
    "margin_daily",
}
SINGLE_SNAPSHOT_DATASETS = {
    "trade_calendar",
    "index_map",
    "index_membership",
}
SNAPSHOT_DATE_COLS = {
    "trade_calendar": "date",
    "index_membership": "effective_date",
    "index_map": None,
}
TIME_SERIES_DATASETS = {"min_k", "etf_min5_k"} | YEARLY_DATASETS | SINGLE_TIME_SERIES_DATASETS
KEY_COLUMNS = {
    "min_k": ("market", "code", "date"),
    "etf_min5_k": ("market", "code", "date"),
    "day_k": ("market", "code", "date"),
    "stock_adj_factor": ("symbol", "date"),
    "stock_suspend_calendar": ("date", "symbol"),
    "trade_calendar": ("market", "date"),
    "valuation_daily": ("symbol", "date"),
    "fund_flow_daily": ("symbol", "date"),
    "financial_balance": ("symbol", "end_date", "date"),
    "financial_income": ("symbol", "end_date", "date"),
    "financial_cashflow": ("symbol", "end_date", "date"),
    "financial_indicator": ("symbol", "end_date", "date"),
    "index_membership": ("index_code", "effective_date", "member"),
    "index_daily": ("symbol", "date"),
    "index_map": ("code",),
    "hsgt_daily": ("channel", "date"),
    "margin_daily": ("exchange", "date"),
}
MIN_K_RE = re.compile(r"^min_k_(\d{4}-\d{2})_(SH|SZ|BJ)\.parquet$")
ETF_MIN5_K_RE = re.compile(r"^etf_min5_k_(\d{4}-\d{2})_(SH|SZ)\.parquet$")
MONTH_MARKET_RES = {"min_k": MIN_K_RE, "etf_min5_k": ETF_MIN5_K_RE}
YEAR_RE = re.compile(r"^(?:" + "|".join(sorted(YEARLY_DATASETS)) + r")_(\d{4})\.parquet$")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sql_quote(value: str | Path) -> str:
    return str(value).replace("'", "''")


def norm_rel(value: str) -> str:
    return value.replace("\\", "/").lstrip("/")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def target_rel_path(record: dict[str, Any]) -> Path:
    """Map a bundle manifest record to its active raw-data path."""
    dataset = str(record.get("dataset") or "")
    rel = Path(norm_rel(str(record.get("file") or "")))
    if dataset == "stock_directory":
        return rel

    min_date = str(record.get("min_date") or "")
    name = rel.name
    if dataset in ("min_k", "etf_min5_k"):
        # <dataset>_2026-12_SH.parquet or <dataset>_delta_2026-12-05_2026-12-15_SH.parquet
        stem = name[:-8] if name.endswith(".parquet") else name
        market = stem.rsplit("_", 1)[-1]
        month = min_date[:7] if len(min_date) >= 7 else ""
        if not month:
            m = re.search(r"(\d{4}-\d{2})", stem)
            month = m.group(1) if m else ""
        if not month:
            raise ValueError(f"无法从记录确定 {dataset} 月份: {record}")
        return Path(dataset) / f"{dataset}_{month}_{market}.parquet"

    if dataset in SINGLE_TIME_SERIES_DATASETS or dataset in SINGLE_SNAPSHOT_DATASETS:
        return Path(dataset) / f"{dataset}.parquet"

    if dataset in YEARLY_DATASETS:
        year = min_date[:4] if len(min_date) >= 4 else ""
        if not year:
            m = re.search(r"((?:19|20)\d{2})", name)
            year = m.group(1) if m else ""
        if not year:
            raise ValueError(f"无法从记录确定年份: {record}")
        return Path(dataset) / f"{dataset}_{year}.parquet"

    return rel


def schema_of(con: duckdb.DuckDBPyConnection, path: Path) -> list[tuple[str, str]]:
    return [
        (str(row[0]), str(row[1]))
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{sql_quote(path)}')"
        ).fetchall()
    ]


def columns_of(con: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    return [col for col, _ in schema_of(con, path)]


def load_expected_schema_cols(
    meta_root: Path | None,
    dataset: str,
    fallback_meta_root: Path | None = None,
) -> list[str] | None:
    for root in (meta_root, fallback_meta_root):
        if root is None:
            continue
        p = root / f"schema_{dataset}.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            fields = data.get("fields") or []
            cols = [f["field_path"] for f in fields if isinstance(f, dict) and f.get("field_path")]
            if cols:
                return cols
    return None


def validate_schema(
    con: duckdb.DuckDBPyConnection,
    src: Path,
    target: Path,
    old_exists: bool,
    dataset: str,
    meta_root: Path | None,
    fallback_meta_root: Path | None = None,
) -> list[str]:
    src_schema = schema_of(con, src)
    src_cols = [c for c, _ in src_schema]
    expected_cols = load_expected_schema_cols(meta_root, dataset, fallback_meta_root=fallback_meta_root)
    if expected_cols and src_cols != expected_cols:
        raise RuntimeError(
            f"{dataset} 列名与 schema_{dataset}.json 不一致: actual={src_cols} expected={expected_cols}"
        )
    if old_exists:
        old_schema = schema_of(con, target)
        if old_schema != src_schema:
            raise RuntimeError(
                f"{dataset} Schema 与现有目标文件不一致: target={old_schema} src={src_schema}"
            )
    return src_cols


def count_null_and_dup_keys(
    con: duckdb.DuckDBPyConnection, path: Path, key_columns: tuple[str, ...]
) -> tuple[int, int]:
    p_sql = sql_quote(path)
    null_cond = " OR ".join(f"{k} IS NULL" for k in key_columns)
    null_keys = con.execute(
        f"SELECT coalesce(sum(CASE WHEN {null_cond} THEN 1 ELSE 0 END), 0) FROM read_parquet('{p_sql}')"
    ).fetchone()[0]
    dup_keys = con.execute(
        f"""
        SELECT coalesce(sum(c - 1), 0)
        FROM (
          SELECT count(*) AS c
          FROM read_parquet('{p_sql}')
          GROUP BY {", ".join(key_columns)}
          HAVING count(*) > 1
        )
        """
    ).fetchone()[0]
    return int(null_keys), int(dup_keys)


def incremental_qa_time_series(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    dataset: str,
    target_name: str,
    keys: tuple[str, ...],
) -> dict[str, Any]:
    """Run changed-file L1-L4 incremental QA on the staged merged Parquet file."""
    p_sql = sql_quote(path)
    null_keys, dup_keys = count_null_and_dup_keys(con, path, keys)
    partition_bad = 0

    if dataset in ("min_k", "etf_min5_k", "day_k"):
        agg = con.execute(
            f"""
            SELECT
                count(*) AS rows,
                count(DISTINCT market) AS n_markets,
                min(market) AS min_mkt,
                max(market) AS max_mkt,
                min(substr(CAST(date AS VARCHAR), 1, 10)) AS min_d,
                max(substr(CAST(date AS VARCHAR), 1, 10)) AS max_d,
                coalesce(sum(CASE WHEN open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL
                                   OR volume IS NULL OR amount IS NULL THEN 1 ELSE 0 END), 0) AS null_ohlcv,
                coalesce(sum(CASE WHEN open <= 0 OR high <= 0 OR low <= 0 OR close <= 0 THEN 1 ELSE 0 END), 0) AS nonpos_price,
                coalesce(sum(CASE WHEN high < greatest(open, close, low) THEN 1 ELSE 0 END), 0) AS bad_high,
                coalesce(sum(CASE WHEN low > least(open, close, high) THEN 1 ELSE 0 END), 0) AS bad_low,
                coalesce(sum(CASE WHEN volume < 0 THEN 1 ELSE 0 END), 0) AS neg_vol,
                coalesce(sum(CASE WHEN amount < 0 THEN 1 ELSE 0 END), 0) AS neg_amt
            FROM read_parquet('{p_sql}')
            """
        ).fetchone()
        (
            rows,
            n_mkt,
            min_mkt,
            max_mkt,
            min_d,
            max_d,
            null_ohlcv,
            nonpos_price,
            bad_high,
            bad_low,
            neg_vol,
            neg_amt,
        ) = agg
        if dataset in MONTH_MARKET_RES:
            m = MONTH_MARKET_RES[dataset].match(target_name)
            if not m:
                partition_bad += 1
            else:
                exp_ym, exp_mkt = m.group(1), m.group(2)
                if n_mkt != 1 or min_mkt != exp_mkt or max_mkt != exp_mkt:
                    partition_bad += 1
                if not min_d or not max_d or min_d[:7] != exp_ym or max_d[:7] != exp_ym:
                    partition_bad += 1
        else:
            m = YEAR_RE.match(target_name)
            if not m:
                partition_bad += 1
            else:
                exp_year = m.group(1)
                if not min_d or not max_d or min_d[:4] != exp_year or max_d[:4] != exp_year:
                    partition_bad += 1
        anomaly_details = {
            "null_ohlcv": int(null_ohlcv),
            "nonpos_price": int(nonpos_price),
            "bad_high": int(bad_high),
            "bad_low": int(bad_low),
            "neg_vol": int(neg_vol),
            "neg_amt": int(neg_amt),
        }
    elif dataset == "stock_adj_factor":
        agg = con.execute(
            f"""
            SELECT
                count(*) AS rows,
                min(substr(CAST(date AS VARCHAR), 1, 10)) AS min_d,
                max(substr(CAST(date AS VARCHAR), 1, 10)) AS max_d,
                coalesce(sum(CASE WHEN factor IS NULL THEN 1 ELSE 0 END), 0) AS null_factor,
                coalesce(sum(CASE WHEN factor IS NOT NULL AND (factor <= 0 OR isnan(factor) OR isinf(factor)) THEN 1 ELSE 0 END), 0) AS bad_factor
            FROM read_parquet('{p_sql}')
            """
        ).fetchone()
        rows, min_d, max_d, null_factor, bad_factor = agg
        m = YEAR_RE.match(target_name)
        if not m:
            partition_bad += 1
        else:
            exp_year = m.group(1)
            if not min_d or not max_d or min_d[:4] != exp_year or max_d[:4] != exp_year:
                partition_bad += 1
        anomaly_details = {
            "null_factor": int(null_factor),
            "bad_factor": int(bad_factor),
        }
    elif dataset == "valuation_daily":
        agg = con.execute(
            f"""
            SELECT
                count(*) AS rows,
                min(substr(CAST(date AS VARCHAR), 1, 10)) AS min_d,
                max(substr(CAST(date AS VARCHAR), 1, 10)) AS max_d,
                coalesce(sum(CASE WHEN close IS NOT NULL AND close <= 0 THEN 1 ELSE 0 END), 0) AS nonpos_close,
                coalesce(sum(CASE WHEN turn IS NOT NULL AND turn < 0 THEN 1 ELSE 0 END), 0) AS neg_turn
            FROM read_parquet('{p_sql}')
            """
        ).fetchone()
        rows, min_d, max_d, nonpos_close, neg_turn = agg
        m = YEAR_RE.match(target_name)
        if not m:
            partition_bad += 1
        else:
            exp_year = m.group(1)
            if not min_d or not max_d or min_d[:4] != exp_year or max_d[:4] != exp_year:
                partition_bad += 1
        anomaly_details = {
            "nonpos_close": int(nonpos_close),
            "neg_turn": int(neg_turn),
        }
    elif dataset in (
        "fund_flow_daily",
        "financial_balance",
        "financial_income",
        "financial_cashflow",
        "financial_indicator",
    ):
        rows, min_d, max_d = con.execute(
            f"""
            SELECT
                count(*) AS rows,
                min(substr(CAST(date AS VARCHAR), 1, 10)) AS min_d,
                max(substr(CAST(date AS VARCHAR), 1, 10)) AS max_d
            FROM read_parquet('{p_sql}')
            """
        ).fetchone()
        m = YEAR_RE.match(target_name)
        if not m:
            partition_bad += 1
        else:
            exp_year = m.group(1)
            if not min_d or not max_d or min_d[:4] != exp_year or max_d[:4] != exp_year:
                partition_bad += 1
        anomaly_details = {}
    elif dataset == "index_daily":
        agg = con.execute(
            f"""
            SELECT
                count(*) AS rows,
                min(substr(CAST(date AS VARCHAR), 1, 10)) AS min_d,
                max(substr(CAST(date AS VARCHAR), 1, 10)) AS max_d,
                coalesce(sum(CASE WHEN open <= 0 OR high <= 0 OR low <= 0 OR close <= 0 THEN 1 ELSE 0 END), 0) AS nonpos_price
            FROM read_parquet('{p_sql}')
            """
        ).fetchone()
        rows, min_d, max_d, nonpos_price = agg
        anomaly_details = {"nonpos_price": int(nonpos_price)}
    elif dataset in ("stock_suspend_calendar", "hsgt_daily", "margin_daily"):
        rows, min_d, max_d = con.execute(
            f"""
            SELECT
                count(*) AS rows,
                min(substr(CAST(date AS VARCHAR), 1, 10)) AS min_d,
                max(substr(CAST(date AS VARCHAR), 1, 10)) AS max_d
            FROM read_parquet('{p_sql}')
            """
        ).fetchone()
        anomaly_details = {}
    else:
        raise ValueError(f"不支持的时序数据集增量校验: {dataset}")

    anomaly_rows = sum(anomaly_details.values())
    return {
        "rows": int(rows),
        "min_date": str(min_d) if min_d is not None else None,
        "max_date": str(max_d) if max_d is not None else None,
        "duplicate_keys": dup_keys,
        "null_keys": null_keys,
        "partition_bad": int(partition_bad),
        "anomaly_rows": int(anomaly_rows),
        "anomaly_details": anomaly_details,
    }


def validate_stock_directory_file(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    expected_cols: list[str] | None,
) -> dict[str, Any]:
    cols = columns_of(con, path)
    if expected_cols and cols != expected_cols:
        raise RuntimeError(
            f"stock_directory 列名与 schema_stock_directory.json 不一致: actual={cols} expected={expected_cols}"
        )
    rows = con.execute(
        f"SELECT count(*) FROM read_parquet('{sql_quote(path)}')"
    ).fetchone()[0]
    null_ob, dup_ob = count_null_and_dup_keys(con, path, ("order_book_id",))
    null_sym, dup_sym = count_null_and_dup_keys(con, path, ("symbol",))
    return {
        "columns": cols,
        "rows": int(rows),
        "null_order_book_id": null_ob,
        "duplicate_order_book_id": dup_ob,
        "null_symbol": null_sym,
        "duplicate_symbol": dup_sym,
    }


def merge_time_series(
    con: duckdb.DuckDBPyConnection,
    src: Path,
    target: Path,
    raw_root: Path,
    keys: tuple[str, ...],
    dry_run: bool,
    backup_root: Path | None,
    dataset: str,
    meta_root: Path | None = None,
    fallback_meta_root: Path | None = None,
) -> dict[str, Any]:
    old_exists = target.exists()
    cols = validate_schema(
        con, src, target, old_exists, dataset, meta_root, fallback_meta_root=fallback_meta_root
    )
    old_rows = 0
    old_max = None
    if old_exists:
        old_rows = con.execute(
            f"SELECT count(*) FROM read_parquet('{sql_quote(target)}')"
        ).fetchone()[0]
        if "date" in cols:
            old_max = con.execute(
                f"SELECT max(substr(CAST(date AS VARCHAR), 1, 10)) FROM read_parquet('{sql_quote(target)}')"
            ).fetchone()[0]

    key_match = " AND ".join(
        [f"o.{key} = n.{key}" for key in keys]
    )
    not_in_old = ""
    if old_exists:
        not_in_old = f"""
            WHERE NOT EXISTS (
              SELECT 1 FROM read_parquet('{sql_quote(target)}') o
              WHERE {key_match}
            )
        """

    new_rows = con.execute(
        f"SELECT count(*) FROM read_parquet('{sql_quote(src)}') n {not_in_old}"
    ).fetchone()[0]
    null_new, duplicate_new = count_null_and_dup_keys(con, src, keys)

    plan = {
        "dataset": dataset,
        "source": str(src),
        "target": str(target),
        "old_exists": old_exists,
        "old_rows": int(old_rows),
        "old_max_date": str(old_max) if old_max is not None else None,
        "new_rows": int(new_rows),
        "new_null_keys": int(null_new),
        "new_duplicate_keys": int(duplicate_new),
        "expected_rows": int(old_rows + new_rows),
    }
    if null_new:
        raise RuntimeError(f"增量数据主键存在 NULL: {src} null_keys={null_new}")
    if duplicate_new:
        raise RuntimeError(f"增量数据存在重复主键: {src} duplicate_keys={duplicate_new}")
    if dry_run:
        return plan
    if old_rows + new_rows == 0:
        plan["action"] = "skip-empty"
        return plan
    if new_rows == 0:
        plan["action"] = "skip-no-new-rows"
        return plan

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.merge.tmp.parquet"
    if tmp.exists():
        tmp.unlink()

    select_cols = ", ".join(cols)
    n_select_cols = ", ".join(f"n.{c}" for c in cols)
    if old_exists:
        merged_sql = f"""
            WITH old AS (SELECT {select_cols} FROM read_parquet('{sql_quote(target)}')),
                 new_part AS (
                   SELECT {n_select_cols}
                   FROM read_parquet('{sql_quote(src)}') n
                   WHERE NOT EXISTS (
                     SELECT 1 FROM old o
                     WHERE {key_match}
                   )
                 ),
                 merged AS (
                   SELECT {select_cols} FROM old
                   UNION ALL
                   SELECT {select_cols} FROM new_part
                 ),
                 dedup AS (
                   SELECT {select_cols}, row_number() OVER (
                     PARTITION BY {", ".join(keys)} ORDER BY 1
                   ) AS __rn
                   FROM merged
                 )
            SELECT {select_cols} FROM dedup WHERE __rn = 1
        """
    else:
        merged_sql = f"SELECT {select_cols} FROM read_parquet('{sql_quote(src)}')"

    con.execute(
        f"COPY ({merged_sql}) TO '{sql_quote(tmp)}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # Built-in changed-file incremental QA before replacing the active file.
    qa = incremental_qa_time_series(con, tmp, dataset, target.name, keys)
    expected_rows = int(old_rows + new_rows)
    historical_diff = 0
    if old_exists:
        non_keys = [c for c in cols if c not in keys]
        if non_keys:
            diff_cond = " OR ".join(
                f"o.{col} IS DISTINCT FROM n.{col}" for col in non_keys
            )
            historical_diff = con.execute(
                f"""
                SELECT count(*)
                FROM read_parquet('{sql_quote(target)}') o
                JOIN read_parquet('{sql_quote(tmp)}') n USING ({", ".join(keys)})
                WHERE {diff_cond}
                """
            ).fetchone()[0]

    if qa["rows"] != expected_rows:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"合并行数校验失败: {target} expected={expected_rows} actual={qa['rows']}")
    if qa["null_keys"] != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"合并主键存在 NULL: {target} null_keys={qa['null_keys']}")
    if qa["duplicate_keys"] != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"合并主键重复: {target} duplicate_keys={qa['duplicate_keys']}")
    if qa["partition_bad"] != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"合并分区边界校验失败: {target} min_date={qa['min_date']} max_date={qa['max_date']}"
        )
    if historical_diff != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"历史行被意外改动: {target} diff_rows={historical_diff}")

    if old_exists and backup_root is not None:
        backup_path = backup_root / target.relative_to(raw_root)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target, backup_path)

    os.chmod(tmp, 0o644)
    os.replace(tmp, target)

    plan.update(
        {
            "action": "merged",
            "rows": qa["rows"],
            "min_date": qa["min_date"],
            "max_date": qa["max_date"],
            "duplicate_keys": qa["duplicate_keys"],
            "historical_diff_rows": int(historical_diff),
            "checks": "passed",
            "qa": {
                "partition_bad": qa["partition_bad"],
                "null_keys": qa["null_keys"],
                "duplicate_keys": qa["duplicate_keys"],
                "historical_diff_rows": int(historical_diff),
                "anomaly_rows": qa["anomaly_rows"],
                "anomaly_details": qa["anomaly_details"],
                "checks": "passed",
            },
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
        }
    )
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge incremental bundle into local raw Parquet lake with DuckDB")
    parser.add_argument("--bundle", required=True, help="Bundle root containing raw/ and meta/")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW))
    parser.add_argument("--meta-root", default=str(DEFAULT_META))
    parser.add_argument(
        "--datasets",
        default=(
            "stock_directory,min_k,day_k,stock_adj_factor,etf_min5_k,stock_suspend_calendar,trade_calendar,"
            "valuation_daily,fund_flow_daily,financial_balance,financial_income,financial_cashflow,"
            "financial_indicator,index_membership,index_daily,index_map,hsgt_daily,margin_daily"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    bundle = Path(args.bundle).expanduser().resolve()
    raw_root = Path(args.raw_root).expanduser().resolve()
    meta_root = Path(args.meta_root).expanduser().resolve()
    bundle_meta = bundle / "meta"
    manifest_path = bundle_meta / "manifest.jsonl"
    if not manifest_path.exists():
        raise SystemExit(f"缺少 bundle manifest: {manifest_path}")

    selected = {x.strip() for x in args.datasets.split(",") if x.strip()}
    records = [
        r for r in load_manifest(manifest_path)
        if r.get("status") == "done" and r.get("dataset") in selected
    ]
    if not records:
        raise SystemExit("bundle 中没有匹配的 done 记录")

    run_id = datetime.now().strftime("import_%Y%m%d_%H%M%S")
    backup_root = raw_root.parent / "backup" / run_id
    con = duckdb.connect()
    plans: list[dict[str, Any]] = []
    print(f"bundle={bundle}")
    print(f"raw_root={raw_root}")
    print(f"dry_run={args.dry_run}")
    print("")

    for record in records:
        dataset = record["dataset"]
        src = bundle / "raw" / norm_rel(str(record.get("file") or ""))
        if not src.exists():
            raise SystemExit(f"源文件不存在: {src}")
        target = raw_root / target_rel_path(record)

        if dataset == "stock_directory":
            active = sorted((raw_root / "stock_directory").glob("*.parquet")) if (raw_root / "stock_directory").exists() else []
            expected_cols = load_expected_schema_cols(meta_root, "stock_directory", fallback_meta_root=bundle_meta)
            src_stats = validate_stock_directory_file(con, src, expected_cols)
            plan = {
                "dataset": dataset,
                "source": str(src),
                "target": str(target),
                "old_snapshots": [p.name for p in active],
                "source_rows": src_stats["rows"],
                "source_null_keys": src_stats["null_order_book_id"] + src_stats["null_symbol"],
                "source_duplicate_keys": max(
                    src_stats["duplicate_order_book_id"], src_stats["duplicate_symbol"]
                ),
                "action": "snapshot-replace",
            }
            if src_stats["null_order_book_id"] != 0 or src_stats["null_symbol"] != 0:
                raise RuntimeError(
                    f"stock_directory 源文件主键存在 NULL: {src} "
                    f"(order_book_id={src_stats['null_order_book_id']}, symbol={src_stats['null_symbol']})"
                )
            if src_stats["duplicate_order_book_id"] != 0 or src_stats["duplicate_symbol"] != 0:
                raise RuntimeError(
                    f"stock_directory 源文件主键重复: {src} "
                    f"(order_book_id={src_stats['duplicate_order_book_id']}, symbol={src_stats['duplicate_symbol']})"
                )
            if record.get("rows") is not None and int(record["rows"]) != src_stats["rows"]:
                raise RuntimeError(
                    f"stock_directory 源文件行数与 manifest 不一致: {src}"
                )
            if not args.dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.parent / f".{target.name}.stage.tmp.parquet"
                tmp.unlink(missing_ok=True)
                shutil.copyfile(src, tmp)
                os.chmod(tmp, 0o644)
                try:
                    tmp_stats = validate_stock_directory_file(con, tmp, expected_cols)
                    if tmp_stats["rows"] != src_stats["rows"]:
                        raise RuntimeError("stock_directory 快照行数校验失败")
                    if tmp_stats["null_order_book_id"] != 0 or tmp_stats["null_symbol"] != 0:
                        raise RuntimeError("stock_directory 快照主键存在 NULL")
                    if tmp_stats["duplicate_order_book_id"] != 0 or tmp_stats["duplicate_symbol"] != 0:
                        raise RuntimeError("stock_directory 快照主键重复")
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise

                # Validation passed; now backup/archive old snapshots and atomically install staged file.
                if target.exists() and backup_root is not None:
                    backup_path = backup_root / target.relative_to(raw_root)
                    backup_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup_path)
                archive_dir = raw_root.parent / "archive" / "stock_directory"
                archive_dir.mkdir(parents=True, exist_ok=True)
                for p in active:
                    if p.name != target.name:
                        shutil.move(str(p), str(archive_dir / p.name))
                os.replace(tmp, target)

                active_after = sorted((raw_root / "stock_directory").glob("*.parquet"))
                if len(active_after) != 1 or active_after[0].name != target.name:
                    raise RuntimeError("stock_directory 存在多个 active 快照")
                plan.update(
                    {
                        "rows": tmp_stats["rows"],
                        "duplicate_keys": 0,
                        "active_snapshots": [p.name for p in active_after],
                        "checks": "passed",
                        "qa": {
                            "null_keys": 0,
                            "duplicate_order_book_id": 0,
                            "duplicate_symbol": 0,
                            "active_snapshots": [p.name for p in active_after],
                            "checks": "passed",
                        },
                        "bytes": target.stat().st_size,
                        "sha256": sha256_file(target),
                    }
                )
            plans.append(plan)
            continue

        if dataset in SINGLE_SNAPSHOT_DATASETS:
            expected_cols = load_expected_schema_cols(meta_root, dataset, fallback_meta_root=bundle_meta)
            cols = columns_of(con, src)
            if expected_cols and cols != expected_cols:
                raise RuntimeError(
                    f"{dataset} 列名与 schema_{dataset}.json 不一致: actual={cols} expected={expected_cols}"
                )
            src_rows = int(
                con.execute(f"SELECT count(*) FROM read_parquet('{sql_quote(src)}')").fetchone()[0]
            )
            keys = KEY_COLUMNS[dataset]
            null_k, dup_k = count_null_and_dup_keys(con, src, keys)
            date_col = SNAPSHOT_DATE_COLS.get(dataset)
            if date_col and date_col in cols:
                min_d, max_d = con.execute(
                    f"SELECT min(substr(CAST({date_col} AS VARCHAR), 1, 10)), "
                    f"max(substr(CAST({date_col} AS VARCHAR), 1, 10)) FROM read_parquet('{sql_quote(src)}')"
                ).fetchone()
            else:
                min_d, max_d = None, None
            if null_k != 0:
                raise RuntimeError(f"{dataset} 源文件主键存在 NULL: {src} null_keys={null_k}")
            if dup_k != 0:
                raise RuntimeError(f"{dataset} 源文件主键重复: {src} duplicate_keys={dup_k}")
            if record.get("rows") is not None and int(record["rows"]) != src_rows:
                raise RuntimeError(f"{dataset} 源文件行数与 manifest 不一致: {src}")
            plan = {
                "dataset": dataset,
                "source": str(src),
                "target": str(target),
                "source_rows": src_rows,
                "min_date": str(min_d) if min_d is not None else None,
                "max_date": str(max_d) if max_d is not None else None,
                "action": "snapshot-replace",
            }
            if not args.dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.parent / f".{target.name}.stage.tmp.parquet"
                tmp.unlink(missing_ok=True)
                shutil.copyfile(src, tmp)
                os.chmod(tmp, 0o644)
                try:
                    tmp_rows = int(
                        con.execute(f"SELECT count(*) FROM read_parquet('{sql_quote(tmp)}')").fetchone()[0]
                    )
                    tmp_null, tmp_dup = count_null_and_dup_keys(con, tmp, keys)
                    if tmp_rows != src_rows or tmp_null != 0 or tmp_dup != 0:
                        raise RuntimeError(
                            f"{dataset} 校验失败: rows={tmp_rows}/{src_rows} null={tmp_null} dup={tmp_dup}"
                        )
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
                if target.exists() and backup_root is not None:
                    backup_path = backup_root / target.relative_to(raw_root)
                    backup_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup_path)
                if target.exists() and dataset in ("index_map", "index_membership"):
                    arch_dir = raw_root.parent / "archive" / dataset
                    arch_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, arch_dir / f"{dataset}_{run_id}.parquet")
                os.replace(tmp, target)
                plan.update(
                    {
                        "rows": tmp_rows,
                        "duplicate_keys": 0,
                        "checks": "passed",
                        "qa": {"null_keys": 0, "duplicate_keys": 0, "checks": "passed"},
                        "bytes": target.stat().st_size,
                        "sha256": sha256_file(target),
                    }
                )
            plans.append(plan)
            continue

        if dataset not in TIME_SERIES_DATASETS:
            raise SystemExit(f"不支持的数据集: {dataset}")
        keys = KEY_COLUMNS[dataset]
        plan = merge_time_series(
            con,
            src,
            target,
            raw_root,
            keys,
            args.dry_run,
            backup_root,
            dataset,
            meta_root=meta_root,
            fallback_meta_root=bundle_meta,
        )
        plan["dataset"] = dataset
        plans.append(plan)

    print(json.dumps(plans, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("\nDRY-RUN: no files changed.")
        return 0

    meta_root.mkdir(parents=True, exist_ok=True)
    # Sync schema_<dataset>.json for newly introduced datasets if missing in meta_root.
    for ds_name in {p.get("dataset") for p in plans if p.get("action") in ("merged", "snapshot-replace")}:
        if not ds_name:
            continue
        src_schema_file = bundle_meta / f"schema_{ds_name}.json"
        dst_schema_file = meta_root / f"schema_{ds_name}.json"
        if src_schema_file.is_file() and not dst_schema_file.exists():
            tmp_sc = dst_schema_file.with_name(dst_schema_file.name + ".tmp")
            shutil.copyfile(src_schema_file, tmp_sc)
            os.chmod(tmp_sc, 0o644)
            os.replace(tmp_sc, dst_schema_file)
    # Append normalized merged-file records to the main manifest.
    manifest_out = meta_root / "manifest.jsonl"
    with manifest_out.open("a", encoding="utf-8") as f:
        for plan in plans:
            if plan.get("action") not in ("merged", "snapshot-replace"):
                continue
            target = Path(plan["target"])
            rel = target.relative_to(raw_root).as_posix()
            rec = {
                "run_id": run_id,
                "dataset": plan["dataset"],
                "file": rel,
                "rows": plan.get("rows", 0),
                "bytes": plan.get("bytes", 0),
                "sha256": plan.get("sha256", ""),
                "min_date": plan.get("min_date"),
                "max_date": plan.get("max_date"),
                "columns": columns_of(con, target),
                "worker_count": 1,
                "status": "done",
                "mode": "merged-delta",
                "source": "bundle-merge",
                "created_at": now_iso(),
                "finished_at": now_iso(),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # A stock_directory snapshot has a date-based filename; the prior snapshot
    # is moved to data/archive, so its old manifest record must not remain in
    # the active manifest (otherwise QA sees a missing file and monitor totals
    # count two snapshots).  Keep such records in manifest_archive.jsonl.
    archive_manifest = meta_root / "manifest_archive.jsonl"
    kept: list[str] = []
    removed: list[str] = []
    for line in manifest_out.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("dataset") == "stock_directory":
            rel = norm_rel(str(rec.get("file") or ""))
            if not (raw_root / rel).exists():
                removed.append(line)
                continue
        kept.append(line)
    if removed:
        with archive_manifest.open("a", encoding="utf-8") as f:
            for line in removed:
                f.write(line + "\n")
        tmp = manifest_out.with_name(manifest_out.name + ".tmp")
        tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
        os.replace(tmp, manifest_out)

    # Post-manifest read-back & zero temp-file leftover verification for changed files.
    latest_manifest = {
        norm_rel(str(r.get("file") or "")): r
        for r in load_manifest(manifest_out)
        if r.get("file")
    }
    for plan in plans:
        if plan.get("action") not in ("merged", "snapshot-replace"):
            continue
        target = Path(plan["target"])
        rel = target.relative_to(raw_root).as_posix()
        if not target.is_file():
            raise RuntimeError(f"post-manifest 校验失败，目标文件缺失: {target}")
        mrec = latest_manifest.get(rel)
        if not mrec or mrec.get("status") != "done":
            raise RuntimeError(f"post-manifest 校验失败，清单未登记: {rel}")
        if int(mrec.get("bytes", -1)) != target.stat().st_size or int(mrec.get("rows", -1)) != int(plan["rows"]):
            raise RuntimeError(f"post-manifest 校验失败，清单属性不一致: {rel}")
        leftovers = [
            p.name
            for p in target.parent.iterdir()
            if p.name.endswith(".tmp.parquet") or p.name.endswith(".part")
        ]
        if leftovers:
            raise RuntimeError(f"post-manifest 校验失败，存在残留临时文件: {target.parent} -> {leftovers}")

    import_status = {
        "run_id": run_id,
        "state": "completed",
        "bundle": str(bundle),
        "updated_at": now_iso(),
        "post_manifest_check": "passed",
        "plans": plans,
    }
    status_path = meta_root / "import_status.json"
    status_tmp = status_path.with_name(status_path.name + ".tmp")
    status_tmp.write_text(json.dumps(import_status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(status_tmp, status_path)
    print(f"\nmanifest updated: {manifest_out}")
    print(f"import status: {status_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
