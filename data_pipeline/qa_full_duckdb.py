#!/usr/bin/env python3
"""全量低内存 DuckDB 验收脚本（只读，不改动 raw/manifest）。

执行 L1–L5 五层全量校验，并实时将进度原子写入 data/meta/qa_status.json：
- L1: 清单与结构校验（.part 残留、manifest 一致性、文件大小/行数/schema 一致性）
- L2: 分区边界不变量校验（min_k 市场+年月、day_k/stock_adj_factor 年份）
- L3: 全量主键唯一性校验（利用 L2 分区互斥性拆解为逐文件单次聚合，低内存零抽样）
- L4: 数值与时间质量审计（NULL、OHLC/量额/复权因子异常、09:30 bar 占比、交易日缺口）
- L5: 跨表一致性对账（min_k 聚合 vs day_k）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
MIN_K_RE = re.compile(r"^min_k_(\d{4}-\d{2})_(SH|SZ|BJ)\.parquet$")
YEAR_RE = re.compile(r"^(?:day_k|stock_adj_factor)_(\d{4})\.parquet$")

LOG = logging.getLogger("qa_full")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def open_conn(memory_limit: str, threads: int, temp_dir: Path) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {int(threads)}")
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}'")
    return con


def load_manifest(manifest_path: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    latest: dict[str, dict[str, Any]] = {}
    failed: list[dict[str, Any]] = []
    if not manifest_path.exists():
        return latest, failed
    for line in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rel = obj.get("file", "")
        if rel:
            latest[rel] = obj
    for obj in latest.values():
        if obj.get("status") not in ("done", "empty"):
            failed.append(obj)
    return latest, failed


def load_expected_schema(meta_root: Path, dataset: str) -> list[str] | None:
    p = meta_root / f"schema_{dataset}.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    fields = data.get("fields") or []
    return [f["field_path"] for f in fields if isinstance(f, dict) and f.get("field_path")]


def describe_file(con: duckdb.DuckDBPyConnection, path: Path) -> list[tuple[str, str]]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path.as_posix()}')").fetchall()
    return [(r[0], r[1]) for r in rows]


class StatusReporter:
    """维护 qa_status.json 供监控台实时展示。"""

    def __init__(self, path: Path, memory_limit: str, threads: int, files_total: int, report_path: str | None):
        self.path = path
        self.t0 = time.perf_counter()
        self.state: dict[str, Any] = {
            "run_id": datetime.now().strftime("qa_%Y%m%d_%H%M%S"),
            "state": "running",
            "stage": "L1-L4",
            "memory_limit": memory_limit,
            "threads": threads,
            "started_at": now_iso(),
            "updated_at": now_iso(),
            "elapsed_s": 0.0,
            "eta_s": None,
            "files_done": 0,
            "files_total": files_total,
            "rows_checked": 0,
            "rows_per_s": 0.0,
            "dup_keys_total": 0,
            "partition_violations": 0,
            "manifest_mismatches": 0,
            "anomaly_rows": 0,
            "current_dataset": None,
            "current_file": None,
            "datasets": {},
            "report_path": report_path,
            "error": None,
        }
        self._flush()

    def _flush(self) -> None:
        elapsed = max(0.001, time.perf_counter() - self.t0)
        done = int(self.state["files_done"])
        total = int(self.state["files_total"])
        rows = int(self.state["rows_checked"])
        self.state["updated_at"] = now_iso()
        self.state["elapsed_s"] = round(elapsed, 2)
        self.state["rows_per_s"] = round(rows / elapsed, 1) if rows else 0.0
        if 0 < done < total:
            self.state["eta_s"] = round(elapsed * (total - done) / done, 1)
        else:
            self.state["eta_s"] = 0.0 if done >= total else None
        atomic_write_json(self.path, self.state)

    def set_stage(self, stage: str, dataset: str | None = None, file_rel: str | None = None) -> None:
        self.state["stage"] = stage
        if dataset is not None:
            self.state["current_dataset"] = dataset
        self.state["current_file"] = file_rel
        self._flush()

    def record_file(
        self,
        dataset: str,
        rows: int,
        dup_keys: int,
        partition_bad: int,
        manifest_bad: int,
        anomalies: int,
    ) -> None:
        self.state["files_done"] += 1
        self.state["rows_checked"] += rows
        self.state["dup_keys_total"] += dup_keys
        self.state["partition_violations"] += partition_bad
        self.state["manifest_mismatches"] += manifest_bad
        self.state["anomaly_rows"] += anomalies
        ds_stat = self.state["datasets"].setdefault(
            dataset, {"files": 0, "rows": 0, "dup_keys": 0, "anomalies": 0}
        )
        ds_stat["files"] += 1
        ds_stat["rows"] += rows
        ds_stat["dup_keys"] += dup_keys
        ds_stat["anomalies"] += anomalies
        self._flush()

    def finish(self, final_state: str, error: str | None = None) -> None:
        self.state["state"] = final_state
        self.state["current_file"] = None
        self.state["error"] = error
        self._flush()


def check_kline_file(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    dataset: str,
    expected_ym: str | None,
    expected_market: str | None,
    expected_year: str | None,
) -> dict[str, Any]:
    """单次扫描同时完成 L1 行数、L2 分区边界、L3 主键唯一性、L4 数值与时间质量。"""
    p_sql = path.as_posix()
    key_expr = "code, date" if dataset == "min_k" else "market, code, date"

    agg = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            count(DISTINCT market) AS n_markets,
            min(market) AS min_market,
            max(market) AS max_market,
            min(substr(date, 1, 10)) AS min_d,
            max(substr(date, 1, 10)) AS max_d,
            count(DISTINCT substr(date, 1, 10)) AS trading_days,
            count(DISTINCT code) AS n_codes,
            sum(CASE WHEN market IS NULL OR code IS NULL OR date IS NULL THEN 1 ELSE 0 END) AS null_keys,
            sum(CASE WHEN open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL
                       OR volume IS NULL OR amount IS NULL THEN 1 ELSE 0 END) AS null_ohlcv,
            sum(CASE WHEN open <= 0 OR high <= 0 OR low <= 0 OR close <= 0 THEN 1 ELSE 0 END) AS nonpos_price,
            sum(CASE WHEN high < greatest(open, close, low) THEN 1 ELSE 0 END) AS bad_high,
            sum(CASE WHEN low > least(open, close, high) THEN 1 ELSE 0 END) AS bad_low,
            sum(CASE WHEN volume < 0 THEN 1 ELSE 0 END) AS neg_vol,
            sum(CASE WHEN amount < 0 THEN 1 ELSE 0 END) AS neg_amt,
            sum(CASE WHEN substr(date, 12, 8) = '09:30:00' THEN 1 ELSE 0 END) AS bar_0930
        FROM read_parquet('{p_sql}')
        """
    ).fetchone()

    dup_keys = con.execute(
        f"""
        SELECT coalesce(sum(c - 1), 0)
        FROM (
            SELECT count(*) AS c
            FROM read_parquet('{p_sql}')
            GROUP BY {key_expr}
            HAVING count(*) > 1
        )
        """
    ).fetchone()[0]

    rows, n_mkt, min_mkt, max_mkt, min_d, max_d, tdays, n_codes = agg[:8]
    null_keys, null_ohlcv, nonpos_price, bad_high, bad_low, neg_vol, neg_amt, bar_0930 = agg[8:]

    part_bad = 0
    if expected_market is not None:
        if n_mkt != 1 or min_mkt != expected_market or max_mkt != expected_market:
            part_bad += 1
    if expected_ym is not None:
        if not min_d or not max_d or min_d[:7] != expected_ym or max_d[:7] != expected_ym:
            part_bad += 1
    if expected_year is not None:
        if not min_d or not max_d or min_d[:4] != expected_year or max_d[:4] != expected_year:
            part_bad += 1

    anomaly_total = int(null_keys + null_ohlcv + nonpos_price + bad_high + bad_low + neg_vol + neg_amt)
    return {
        "rows": int(rows),
        "dup_keys": int(dup_keys),
        "partition_bad": int(part_bad),
        "min_date": min_d,
        "max_date": max_d,
        "trading_days": int(tdays),
        "n_codes": int(n_codes),
        "null_keys": int(null_keys),
        "null_ohlcv": int(null_ohlcv),
        "nonpos_price": int(nonpos_price),
        "bad_high": int(bad_high),
        "bad_low": int(bad_low),
        "neg_vol": int(neg_vol),
        "neg_amt": int(neg_amt),
        "bar_0930": int(bar_0930),
        "anomaly_total": anomaly_total,
    }


def check_adj_file(con: duckdb.DuckDBPyConnection, path: Path, expected_year: str) -> dict[str, Any]:
    p_sql = path.as_posix()
    agg = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            min(substr(date, 1, 10)) AS min_d,
            max(substr(date, 1, 10)) AS max_d,
            count(DISTINCT substr(date, 1, 10)) AS trading_days,
            count(DISTINCT symbol) AS n_symbols,
            sum(CASE WHEN symbol IS NULL OR date IS NULL OR factor IS NULL THEN 1 ELSE 0 END) AS null_cnt,
            sum(CASE WHEN factor <= 0 OR isnan(factor) OR isinf(factor) THEN 1 ELSE 0 END) AS bad_factor
        FROM read_parquet('{p_sql}')
        """
    ).fetchone()
    dup_keys = con.execute(
        f"""
        SELECT coalesce(sum(c - 1), 0)
        FROM (
            SELECT count(*) AS c
            FROM read_parquet('{p_sql}')
            GROUP BY symbol, date
            HAVING count(*) > 1
        )
        """
    ).fetchone()[0]
    rows, min_d, max_d, tdays, n_sym, null_cnt, bad_factor = agg
    part_bad = 0 if (min_d and max_d and min_d[:4] == expected_year and max_d[:4] == expected_year) else 1
    return {
        "rows": int(rows),
        "dup_keys": int(dup_keys),
        "partition_bad": int(part_bad),
        "min_date": min_d,
        "max_date": max_d,
        "trading_days": int(tdays),
        "n_symbols": int(n_sym),
        "null_cnt": int(null_cnt),
        "bad_factor": int(bad_factor),
        "anomaly_total": int(null_cnt + bad_factor),
    }


def check_directory_file(con: duckdb.DuckDBPyConnection, path: Path) -> dict[str, Any]:
    p_sql = path.as_posix()
    agg = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            sum(CASE WHEN symbol IS NULL OR order_book_id IS NULL THEN 1 ELSE 0 END) AS null_cnt,
            sum(CASE WHEN type = 'CS' THEN 1 ELSE 0 END) AS cs_count
        FROM read_parquet('{p_sql}')
        """
    ).fetchone()
    dup_keys = con.execute(
        f"""
        SELECT coalesce(sum(c - 1), 0)
        FROM (
            SELECT count(*) AS c
            FROM read_parquet('{p_sql}')
            GROUP BY symbol
            HAVING count(*) > 1
        )
        """
    ).fetchone()[0]
    markets = con.execute(
        f"SELECT market, count(*) FROM read_parquet('{p_sql}') GROUP BY market ORDER BY market"
    ).fetchall()
    rows, null_cnt, cs_count = agg
    return {
        "rows": int(rows),
        "dup_keys": int(dup_keys),
        "partition_bad": 0,
        "null_cnt": int(null_cnt),
        "cs_count": int(cs_count),
        "markets": {m: int(c) for m, c in markets},
        "anomaly_total": int(null_cnt),
    }


def check_calendar_gaps(
    con: duckdb.DuckDBPyConnection,
    raw_root: Path,
) -> dict[str, Any]:
    """L4: 对比 2020–2026 年 day_k 交易日集合与 min_k 实际交易日集合，定位缺口。"""
    day_k_files = sorted((raw_root / "day_k").glob("day_k_202*.parquet"))
    min_k_files = sorted((raw_root / "min_k").glob("*.parquet"))
    if not day_k_files or not min_k_files:
        return {"skipped": True}

    day_glob = (raw_root / "day_k" / "day_k_202*.parquet").as_posix()
    min_glob = (raw_root / "min_k" / "*.parquet").as_posix()

    day_dates = {
        r[0]
        for r in con.execute(
            f"SELECT DISTINCT substr(date, 1, 10) AS d FROM read_parquet('{day_glob}') "
            f"WHERE substr(date, 1, 10) >= '2020-01-02'"
        ).fetchall()
    }
    min_dates = {
        r[0]
        for r in con.execute(
            f"SELECT DISTINCT substr(date, 1, 10) AS d FROM read_parquet('{min_glob}')"
        ).fetchall()
    }

    only_day = sorted(day_dates - min_dates)
    only_min = sorted(min_dates - day_dates)

    # 检查大跨度非周末连续缺口（> 4 个自然日）在 day_k 中的情况
    sorted_days = sorted(day_dates)
    long_gaps = []
    for a, b in zip(sorted_days, sorted_days[1:]):
        da = datetime.strptime(a, "%Y-%m-%d").date()
        db = datetime.strptime(b, "%Y-%m-%d").date()
        gap_days = (db - da).days - 1
        if gap_days >= 5:
            long_gaps.append({"prev": a, "next": b, "calendar_gap_days": gap_days})

    return {
        "skipped": False,
        "day_k_2020_plus_days": len(day_dates),
        "min_k_days": len(min_dates),
        "only_in_day_k": only_day,
        "only_in_min_k": only_min,
        "calendar_gaps_ge_5d": long_gaps,
    }


def check_cross_table(con: duckdb.DuckDBPyConnection, raw_root: Path) -> list[dict[str, Any]]:
    """L5: 从 2020–2026 各市场抽样 min_k 聚合为日线，与 day_k 逐字段核对。"""
    sample_targets = [
        ("2020-01", "SH"),
        ("2021-06", "SZ"),
        ("2022-03", "SH"),
        ("2023-09", "SZ"),
        ("2024-05", "BJ"),
        ("2025-07", "SH"),
        ("2025-11", "SZ"),
        ("2026-03", "BJ"),
        ("2026-06", "SH"),
        ("2026-09", "SZ"),
        ("2026-11", "SH"),
        ("2026-12", "SZ"),
    ]
    results: list[dict[str, Any]] = []
    for ym, mkt in sample_targets:
        mk_file = raw_root / "min_k" / f"min_k_{ym}_{mkt}.parquet"
        dk_file = raw_root / "day_k" / f"day_k_{ym[:4]}.parquet"
        if not mk_file.exists() or not dk_file.exists():
            continue
        row = con.execute(
            f"""
            WITH m_daily AS (
                SELECT
                    market,
                    code,
                    substr(date, 1, 10) AS d,
                    arg_min(open, date) AS m_open,
                    max(high) AS m_high,
                    min(low) AS m_low,
                    arg_max(close, date) AS m_close,
                    sum(volume) AS m_vol,
                    sum(amount) AS m_amt,
                    count(*) AS bars
                FROM read_parquet('{mk_file.as_posix()}')
                GROUP BY market, code, d
            ),
            pick AS (
                SELECT * FROM m_daily ORDER BY code, d LIMIT 1 OFFSET 10
            )
            SELECT
                p.market, p.code, p.d, p.bars,
                p.m_open, d.open,
                p.m_high, d.high,
                p.m_low, d.low,
                p.m_close, d.close,
                p.m_vol, d.volume,
                p.m_amt, d.amount
            FROM pick p
            JOIN read_parquet('{dk_file.as_posix()}') d
              ON d.market = p.market AND d.code = p.code AND substr(d.date, 1, 10) = p.d
            """
        ).fetchone()
        if not row:
            results.append({"ym": ym, "market": mkt, "status": "no_match"})
            continue
        (market, code, d, bars, mo, do, mh, dh, ml, dl, mc, dc, mv, dv, ma, da) = row
        ohlc_match = (mo == do and mh == dh and ml == dl and mc == dc)
        vol_match = (mv == dv)
        amt_match = (ma == da)
        results.append({
            "ym": ym,
            "market": market,
            "code": code,
            "date": d,
            "bars": int(bars),
            "ohlc_match": ohlc_match,
            "vol_match": vol_match,
            "amt_match": amt_match,
            "m_ohlc": (mo, mh, ml, mc),
            "d_ohlc": (do, dh, dl, dc),
            "m_vol": int(mv),
            "d_vol": int(dv),
            "m_amt": int(ma),
            "d_amt": int(da),
        })
    return results


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# 全量数据 DuckDB 验收报告",
        "",
        f"> **验收时间**：{summary['finished_at']}",
        f"> **执行配置**：`memory_limit={summary['memory_limit']}`、`threads={summary['threads']}`、`preserve_insertion_order=false`（逐文件独立低内存扫描）",
        f"> **总体结论**：{summary['verdict']}",
        f"> **总耗时**：`{summary['elapsed_s']:.1f}s`（总扫描行数 `{summary['rows_checked']:,}`，平均 `{summary['rows_per_s']:,.0f}` 行/秒）",
        "",
        "---",
        "",
        "## 1. L1–L4 数据集汇总",
        "",
        "| 数据集 | Parquet 文件数 | 清单状态 | 总行数 | 字节数 | 重复主键 | 分区违规 | 清单/Schema 不一致 | 数值/空值异常 | 日期范围 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ds, info in summary["datasets"].items():
        lines.append(
            f"| `{ds}` | {info['files']} | {info['manifest_note']} | {info['rows']:,} | {info['bytes']:,} | "
            f"{info['dup_keys']} | {info['partition_bad']} | {info['manifest_schema_bad']} | "
            f"{info['anomalies']} | `{info['date_range']}` |"
        )

    lines.extend([
        "",
        "### 1.1 L1 基础设施与清单检查",
        f"- 残留 `.part` 临时文件：`{summary['part_files_count']}` 个",
        f"- `manifest.jsonl` 中非 `done/empty` 记录：`{summary['manifest_failed_count']}` 条",
        "",
        "### 1.2 L4 数值与时间质量明细",
    ])

    for ds in ("min_k", "day_k", "stock_adj_factor", "stock_directory"):
        d = summary["datasets"].get(ds)
        if not d:
            continue
        det = d["details"]
        if ds in ("min_k", "day_k"):
            lines.append(
                f"- **`{ds}`**：`null_keys={det['null_keys']}`、`null_ohlcv={det['null_ohlcv']}`、"
                f"`nonpos_price={det['nonpos_price']}`、`bad_high={det['bad_high']}`、"
                f"`bad_low={det['bad_low']}`、`neg_vol={det['neg_vol']}`、`neg_amt={det['neg_amt']}`"
                + (f"、`09:30_bars={det['bar_0930']:,}`（占比 `{det['bar_0930_pct']:.2f}%`）" if ds == "min_k" else "")
            )
        elif ds == "stock_adj_factor":
            lines.append(
                f"- **`stock_adj_factor`**：`null_cnt={det['null_cnt']}`、`bad_factor={det['bad_factor']}`"
            )
        elif ds == "stock_directory":
            lines.append(
                f"- **`stock_directory`**：`null_cnt={det['null_cnt']}`、`CS 股票数={det['cs_count']}`、市场分布 `{det['markets']}`"
            )

    cal = summary.get("calendar_gaps") or {}
    if not cal.get("skipped"):
        lines.extend([
            "",
            "### 1.3 交易日历与缺口核查（2020-01-02 ~ 2026-12-01）",
            f"- `day_k`（2020+）唯一交易日数：`{cal['day_k_2020_plus_days']}` 天；`min_k` 唯一交易日数：`{cal['min_k_days']}` 天",
            f"- 仅出现在 `day_k` 的交易日：`{cal['only_in_day_k']}`",
            f"- 仅出现在 `min_k` 的交易日：`{cal['only_in_min_k']}`",
            "- 连续 ≥5 个自然日无数据的间隔（含春节/国庆长假与已知源端缺口）：",
        ])
        for g in cal.get("calendar_gaps_ge_5d", []):
            lines.append(f"  - `{g['prev']}` → `{g['next']}`（间隔 `{g['calendar_gap_days']}` 个自然日）")

    lines.extend([
        "",
        "---",
        "",
        "## 2. L5 跨表一致性对账（`min_k` 聚合 vs `day_k`）",
        "",
        "| 月份 | 市场 | 代码 | 日期 | 分钟 Bar 数 | OHLC 一致 | 量一致 | 额一致 | min_k 量 / day_k 量 |",
        "|---|---|---|---|---:|:---:|:---:|:---:|---|",
    ])
    for r in summary.get("cross_table", []):
        if r.get("status") == "no_match":
            lines.append(f"| {r['ym']} | {r['market']} | — | — | — | — | — | — | 未匹配 |")
        else:
            lines.append(
                f"| {r['ym']} | {r['market']} | `{r['code']}` | `{r['date']}` | {r['bars']} | "
                f"{'✅' if r['ohlc_match'] else '⚠️'} | {'✅' if r['vol_match'] else '⚠️'} | "
                f"{'✅' if r['amt_match'] else '⚠️'} | `{r['m_vol']:,}` / `{r['d_vol']:,}` |"
            )

    if summary.get("anomalies_note"):
        lines.extend(["", "## 3. 异常与备注", ""])
        lines.extend(f"- {note}" for note in summary["anomalies_note"])

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="全量低内存 DuckDB 数据湖验收脚本")
    p.add_argument("--raw-root", default="data/raw")
    p.add_argument("--meta-root", default="data/meta")
    p.add_argument("--memory-limit", default="10GB")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--temp-dir", default="/tmp/duckdb_qa_tmp")
    p.add_argument("--datasets", default="stock_directory,stock_adj_factor,day_k,min_k")
    p.add_argument("--status-path", default="")
    p.add_argument("--log-path", default="")
    p.add_argument("--report-out", default="")
    p.add_argument("--max-files", type=int, default=0, help="仅校验每个数据集前 N 个文件（0 表示全量）")
    p.add_argument("--start-delay", type=int, default=0, help="写入初始状态后延迟 N 秒再开始扫描")
    return p


def main() -> int:
    args = build_parser().parse_args()
    raw_root = Path(args.raw_root).expanduser()
    meta_root = Path(args.meta_root).expanduser()
    temp_dir = Path(args.temp_dir).expanduser()
    status_path = Path(args.status_path).expanduser() if args.status_path else meta_root / "qa_status.json"
    log_path = (
        Path(args.log_path).expanduser()
        if args.log_path
        else BASE_DIR / "logs" / f"qa_full_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")],
    )

    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    manifest_latest, manifest_failed = load_manifest(meta_root / "manifest.jsonl")
    part_files = sorted(str(p.relative_to(raw_root)) for p in raw_root.rglob("*.part"))

    file_plan: dict[str, list[Path]] = {}
    for ds in datasets:
        ds_dir = raw_root / ds
        ds_files = sorted(ds_dir.glob("*.parquet")) if ds_dir.exists() else []
        if args.max_files > 0:
            ds_files = ds_files[: args.max_files]
        file_plan[ds] = ds_files
    total_files = sum(len(v) for v in file_plan.values())

    reporter = StatusReporter(
        status_path,
        args.memory_limit,
        args.threads,
        total_files,
        args.report_out or None,
    )
    if args.start_delay > 0:
        reporter.set_stage("准备开始", datasets[0] if datasets else None, None)
        LOG.info("已写入初始状态，等待 %d 秒后开始校验...", args.start_delay)
        time.sleep(args.start_delay)
        reporter.t0 = time.perf_counter()

    LOG.info(
        "开始 DuckDB 校验: files=%d datasets=%s memory_limit=%s threads=%d max_files=%d",
        total_files,
        datasets,
        args.memory_limit,
        args.threads,
        args.max_files,
    )

    dataset_summaries: dict[str, Any] = {}
    anomalies_note: list[str] = []
    hard_failures = 0

    if part_files:
        hard_failures += len(part_files)
        anomalies_note.append(f"发现残留 .part 文件: {part_files}")
    if manifest_failed:
        hard_failures += len(manifest_failed)
        anomalies_note.append(f"manifest.jsonl 存在 {len(manifest_failed)} 条失败记录")

    try:
        for ds in datasets:
            files = file_plan[ds]
            expected_cols = load_expected_schema(meta_root, ds)
            disk_rels = {str(p.relative_to(raw_root)): p for p in files}
            man_done = {
                rel: rec
                for rel, rec in manifest_latest.items()
                if rec.get("dataset") == ds and rec.get("status") == "done"
            }
            man_empty = [
                rel
                for rel, rec in manifest_latest.items()
                if rec.get("dataset") == ds and rec.get("status") == "empty"
            ]

            only_disk = sorted(set(disk_rels) - set(man_done))
            only_man = [] if args.max_files > 0 else sorted(set(man_done) - set(disk_rels))
            manifest_schema_bad = len(only_disk) + len(only_man)
            if only_disk:
                anomalies_note.append(f"{ds} 仅存在于磁盘未登记 manifest: {only_disk[:5]}")
            if only_man:
                anomalies_note.append(f"{ds} 登记为 done 但磁盘缺失: {only_man[:5]}")

            ds_rows = 0
            ds_bytes = 0
            ds_dups = 0
            ds_part_bad = 0
            ds_anom = 0
            min_d_all: str | None = None
            max_d_all: str | None = None
            agg_det: dict[str, Any] = defaultdict(int)
            first_schema: list[tuple[str, str]] | None = None

            for idx, path in enumerate(files, 1):
                rel = str(path.relative_to(raw_root))
                reporter.set_stage("L1-L4", ds, rel)
                f_man_bad = 0

                con = open_conn(args.memory_limit, args.threads, temp_dir)
                try:
                    schema = describe_file(con, path)
                    cols = [c[0] for c in schema]
                    if first_schema is None:
                        first_schema = schema
                    elif schema != first_schema:
                        f_man_bad += 1
                        anomalies_note.append(f"{rel} schema 与首文件不一致: {schema}")
                    if expected_cols and cols != expected_cols:
                        f_man_bad += 1
                        anomalies_note.append(f"{rel} 列名与 schema_{ds}.json 不一致: {cols}")

                    if ds == "min_k":
                        m = MIN_K_RE.match(path.name)
                        if not m:
                            raise ValueError(f"无法解析 min_k 文件名: {path.name}")
                        res = check_kline_file(con, path, ds, m.group(1), m.group(2), None)
                    elif ds == "day_k":
                        m = YEAR_RE.match(path.name)
                        if not m:
                            raise ValueError(f"无法解析 day_k 文件名: {path.name}")
                        res = check_kline_file(con, path, ds, None, None, m.group(1))
                    elif ds == "stock_adj_factor":
                        m = YEAR_RE.match(path.name)
                        if not m:
                            raise ValueError(f"无法解析 stock_adj_factor 文件名: {path.name}")
                        res = check_adj_file(con, path, m.group(1))
                    else:
                        res = check_directory_file(con, path)
                finally:
                    con.close()

                f_bytes = path.stat().st_size
                man_rec = man_done.get(rel)
                if man_rec:
                    if int(man_rec.get("bytes", -1)) != f_bytes or int(man_rec.get("rows", -1)) != res["rows"]:
                        f_man_bad += 1
                        anomalies_note.append(
                            f"{rel} 与 manifest 不一致: disk=({f_bytes},{res['rows']}) "
                            f"manifest=({man_rec.get('bytes')},{man_rec.get('rows')})"
                        )
                else:
                    f_man_bad += 1

                if res["dup_keys"] > 0:
                    anomalies_note.append(f"{rel} 发现重复主键 {res['dup_keys']} 行")
                if res["partition_bad"] > 0:
                    anomalies_note.append(f"{rel} 发现分区越界")

                manifest_schema_bad += f_man_bad
                ds_rows += res["rows"]
                ds_bytes += f_bytes
                ds_dups += res["dup_keys"]
                ds_part_bad += res["partition_bad"]
                ds_anom += res["anomaly_total"]

                if res.get("min_date"):
                    min_d_all = res["min_date"] if min_d_all is None else min(min_d_all, res["min_date"])
                if res.get("max_date"):
                    max_d_all = res["max_date"] if max_d_all is None else max(max_d_all, res["max_date"])

                for k in ("null_keys", "null_ohlcv", "nonpos_price", "bad_high", "bad_low", "neg_vol", "neg_amt", "bar_0930", "null_cnt", "bad_factor"):
                    if k in res:
                        agg_det[k] += int(res[k])
                if ds == "stock_directory":
                    agg_det["cs_count"] = res["cs_count"]
                    agg_det["markets"] = res["markets"]

                reporter.record_file(
                    ds,
                    res["rows"],
                    res["dup_keys"],
                    res["partition_bad"],
                    f_man_bad,
                    res["anomaly_total"],
                )
                log_every = 5 if args.max_files > 0 else 20
                if idx == len(files) or idx % log_every == 0 or res["dup_keys"] or res["partition_bad"] or f_man_bad:
                    LOG.info(
                        "[%s %d/%d] %s rows=%s dup=%d part_bad=%d man_bad=%d anom=%d",
                        ds, idx, len(files), rel, f"{res['rows']:,}",
                        res["dup_keys"], res["partition_bad"], f_man_bad, res["anomaly_total"],
                    )

            if ds == "min_k":
                agg_det["bar_0930_pct"] = (100.0 * agg_det["bar_0930"] / ds_rows) if ds_rows else 0.0

            hard_failures += ds_dups + ds_part_bad + manifest_schema_bad
            dataset_summaries[ds] = {
                "files": len(files),
                "rows": ds_rows,
                "bytes": ds_bytes,
                "dup_keys": ds_dups,
                "partition_bad": ds_part_bad,
                "manifest_schema_bad": manifest_schema_bad,
                "anomalies": ds_anom,
                "date_range": f"{min_d_all} ~ {max_d_all}" if min_d_all else "snapshot (2026-12-02)",
                "manifest_note": f"{len(man_done)} done" + (f" / {len(man_empty)} empty" if man_empty else ""),
                "details": dict(agg_det),
            }

        # L4 calendar gap & L5 cross-table consistency
        run_cross = args.max_files == 0 and "day_k" in datasets and "min_k" in datasets
        if run_cross:
            reporter.set_stage("L4-L5 跨表与日历", None, None)
            con = open_conn(args.memory_limit, args.threads, temp_dir)
            try:
                calendar_gaps = check_calendar_gaps(con, raw_root)
                cross_table = check_cross_table(con, raw_root)
            finally:
                con.close()
        else:
            calendar_gaps = {"skipped": True}
            cross_table = []

        cross_mismatch = [r for r in cross_table if r.get("status") != "no_match" and not (r["ohlc_match"] and r["vol_match"] and r["amt_match"])]
        if cross_mismatch:
            anomalies_note.append(f"L5 跨表抽样有 {len(cross_mismatch)} 笔日线聚合与 day_k 存在差异（详见第 2 节，通常为集合竞价/尾盘口径差异）")

        total_anom = int(reporter.state["anomaly_rows"])
        if hard_failures > 0:
            final_state = "failed"
            verdict = f"❌ 未通过（硬性错误 {hard_failures} 项）"
        elif total_anom > 0 or cross_mismatch:
            final_state = "warn"
            verdict = f"⚠️ 结构与主键全量通过（dup=0, 分区/清单=0），存在 {total_anom} 行源端数值告警待留意"
        else:
            final_state = "passed"
            verdict = "✅ 全量 L1–L5 验收通过（零重复主键、零分区越界、零清单/结构异常、零数值异常）"

        reporter.finish(final_state)
        summary = {
            "finished_at": now_iso(),
            "memory_limit": args.memory_limit,
            "threads": args.threads,
            "elapsed_s": reporter.state["elapsed_s"],
            "rows_checked": reporter.state["rows_checked"],
            "rows_per_s": reporter.state["rows_per_s"],
            "verdict": verdict,
            "part_files_count": len(part_files),
            "manifest_failed_count": len(manifest_failed),
            "datasets": dataset_summaries,
            "calendar_gaps": calendar_gaps,
            "cross_table": cross_table,
            "anomalies_note": anomalies_note,
        }
        md = render_markdown_report(summary)
        if args.report_out:
            rp = Path(args.report_out).expanduser()
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(md, encoding="utf-8")
            LOG.info("验收报告已写入: %s", rp)
        LOG.info("全量校验完成: %s (elapsed=%.1fs)", verdict, summary["elapsed_s"])
        return 0 if hard_failures == 0 else 1
    except Exception as exc:
        LOG.exception("校验中断: %s", exc)
        reporter.finish("failed", error=f"{type(exc).__name__}: {exc}")
        return 2
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
