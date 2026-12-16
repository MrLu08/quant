#!/usr/bin/env python3
"""Scan `data/raw/*` and `data/derived/*` via read-only DuckDB and write `data/meta/dataset_catalog.json`.

Strictly read-only toward data files: computes row counts from Parquet file metadata,
schema columns, `source` lineage, date spans, and automatic staleness relative to `raw/day_k`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.io_utils import atomic_write_json, now_iso

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "raw/min_k": {
        "description": "股票 1 分钟行情 K 线（原始缩放 price÷1000, vol÷10）",
        "markets": ["SH", "SZ", "BJ(历史)"],
        "default_sources": [{"channel": "market_feed", "upstream": "min_k"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "monthly_market",
        "primary_key": ["market", "code", "date"],
        "date_col": "date",
        "kind": "time_series",
        "rebuildable_locally": False,
    },
    "raw/day_k": {
        "description": "全市场日线行情（股票 + 指数 + ETF，原始缩放 price÷1000, vol÷10）",
        "markets": ["SH", "SZ", "BJ(历史)"],
        "default_sources": [{"channel": "market_feed", "upstream": "day_k"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["market", "code", "date"],
        "date_col": "date",
        "kind": "time_series",
        "rebuildable_locally": False,
    },
    "raw/etf_min5_k": {
        "description": "全市场沪深 ETF 5 分钟行情 K 线（原始缩放 price÷1000, vol÷10）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "market_feed", "upstream": "etf_min5_k"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "monthly_market",
        "primary_key": ["market", "code", "date"],
        "date_col": "date",
        "kind": "time_series",
        "rebuildable_locally": False,
    },
    "raw/stock_adj_factor": {
        "description": "股票后复权因子（以上市首日为锚）",
        "markets": ["SH", "SZ", "BJ(历史)"],
        "default_sources": [{"channel": "corporate_actions", "upstream": "stock_adj_factor"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["symbol", "date"],
        "date_col": "date",
        "kind": "time_series",
        "rebuildable_locally": False,
    },
    "raw/stock_directory": {
        "description": "股票基础静态目录快照（type='CS'）",
        "markets": ["SH", "SZ", "BJ(历史)"],
        "default_sources": [{"channel": "market_feed", "upstream": "stock_directory"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "snapshot",
        "primary_key": ["order_book_id"],
        "date_col": None,
        "kind": "snapshot",
        "rebuildable_locally": False,
    },
    "raw/stock_suspend_calendar": {
        "description": "股票历史停牌日历",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "market_feed", "upstream": "stock_suspend_calendar"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "single",
        "primary_key": ["date", "symbol"],
        "date_col": "date",
        "kind": "time_series",
        "rebuildable_locally": False,
    },
    "raw/trade_calendar": {
        "description": "中国市场交易日历（1990~2027）",
        "markets": ["CN"],
        "default_sources": [{"channel": "market_feed", "upstream": "trade_calendar"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "single",
        "primary_key": ["market", "date"],
        "date_col": "date",
        "kind": "calendar",
        "rebuildable_locally": False,
    },
    "raw/sw_l1_info": {
        "description": "2021 版申万一级 31 个行业定义与估值快照",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "sector_classification", "upstream": "sw_l1_info"}],
        "update_script": "local_ingestion",
        "partition": "snapshot",
        "primary_key": ["sw_l1_code"],
        "date_col": None,
        "kind": "snapshot",
        "rebuildable_locally": False,
    },
    "raw/sw_l1_components": {
        "description": "2021 版申万一级行业当前全量成分股映射与权重",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "sector_classification", "upstream": "sw_l1_components"}],
        "update_script": "local_ingestion",
        "partition": "snapshot",
        "primary_key": ["code"],
        "date_col": "in_date",
        "kind": "snapshot",
        "rebuildable_locally": False,
    },
    "raw/sw_clf_hist": {
        "description": "申万行业历史变更原表留档",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "sector_classification", "upstream": "sw_clf_hist"}],
        "update_script": "local_ingestion",
        "partition": "snapshot",
        "primary_key": ["code", "start_date", "industry_code"],
        "date_col": "start_date",
        "kind": "snapshot",
        "rebuildable_locally": False,
    },
    "raw/fund_split_events": {
        "description": "全市场基金拆分/合并折算事件表（2005~当年）",
        "markets": ["CN_FUND"],
        "default_sources": [{"channel": "fund_events", "upstream": "fund_split_events"}],
        "update_script": "local_ingestion",
        "partition": "yearly",
        "primary_key": ["code", "split_date", "split_type", "split_ratio"],
        "date_col": "split_date",
        "kind": "event_series",
        "rebuildable_locally": False,
    },
    "raw/fund_dividend_events": {
        "description": "全市场基金现金分红派息事件表（2005~当年）",
        "markets": ["CN_FUND"],
        "default_sources": [{"channel": "fund_events", "upstream": "fund_dividend_events"}],
        "update_script": "local_ingestion",
        "partition": "yearly",
        "primary_key": ["code", "record_date", "ex_dividend_date", "cash_div"],
        "date_col": "ex_dividend_date",
        "kind": "event_series",
        "rebuildable_locally": False,
    },
    "raw/valuation_daily": {
        "description": "沪深股票日频估值、换手率与历史 PIT ST 状态",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "fundamentals_pit", "upstream": "valuation_daily"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["symbol", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/fund_flow_daily": {
        "description": "沪深个股主动买卖资金流日序列（主动买卖额/量与净流入）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "market_flow", "upstream": "fund_flow_daily"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["symbol", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/financial_balance": {
        "description": "A股季频资产负债表 PIT 多版本留痕（含总股本/流通A股本，仅 SH/SZ）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "fundamentals_pit", "upstream": "financial_balance"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["symbol", "end_date", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/financial_income": {
        "description": "A股季频利润表 PIT 多版本留痕（仅 SH/SZ）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "fundamentals_pit", "upstream": "financial_income"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["symbol", "end_date", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/financial_cashflow": {
        "description": "A股季频现金流量表 PIT 多版本留痕（含 FCFF/FCFE，仅 SH/SZ）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "fundamentals_pit", "upstream": "financial_cashflow"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["symbol", "end_date", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/financial_indicator": {
        "description": "A股季频财务衍生指标 PIT 多版本留痕（ROE/TTM/研发指标，仅 SH/SZ）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "fundamentals_pit", "upstream": "financial_indicator"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "yearly",
        "primary_key": ["symbol", "end_date", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/index_membership": {
        "description": "核心宽基指数成分股 PIT 生效记录快照",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "fundamentals_pit", "upstream": "index_membership"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "snapshot",
        "primary_key": ["index_code", "effective_date", "member"],
        "date_col": "effective_date",
        "kind": "snapshot",
        "rebuildable_locally": False,
    },
    "raw/index_daily": {
        "description": "核心宽基指数日线 OHLCV",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "market_feed", "upstream": "index_daily"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "single",
        "primary_key": ["symbol", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/index_map": {
        "description": "沪深指数代码、名称与交易所映射快照",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "market_feed", "upstream": "index_map"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "snapshot",
        "primary_key": ["code"],
        "date_col": None,
        "kind": "snapshot",
        "rebuildable_locally": False,
    },
    "raw/hsgt_daily": {
        "description": "互联互通/北向资金日频汇总序列",
        "markets": ["CN_HSGT"],
        "default_sources": [{"channel": "market_flow", "upstream": "hsgt_daily"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "single",
        "primary_key": ["channel", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "raw/margin_daily": {
        "description": "沪深融资融券日频汇总",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "market_flow", "upstream": "margin_daily"}],
        "update_script": "data_pipeline.merge_delta_duckdb",
        "partition": "single",
        "primary_key": ["exchange", "date"],
        "date_col": "date",
        "kind": "historical_series",
        "rebuildable_locally": False,
    },
    "derived/etf_metadata": {
        "description": "全市场 ETF 中文简称与类型主表",
        "markets": ["SH", "SZ"],
        "default_sources": [
            {"channel": "local_derived", "upstream": "etf_metadata_merged"},
            {"channel": "local_meta", "upstream": "meta/etf_universe.json"},
        ],
        "update_script": "local_ingestion",
        "partition": "snapshot",
        "primary_key": ["code"],
        "date_col": None,
        "kind": "snapshot",
        "rebuildable_locally": True,
    },
    "derived/etf_adj_factor": {
        "description": "沪深 ETF 几何后复权因子（本地由 raw/day_k + 拆分 + 分红计算）",
        "markets": ["SH", "SZ"],
        "default_sources": [
            {"channel": "local_derived", "upstream": "raw/day_k + raw/fund_split_events + raw/fund_dividend_events"}
        ],
        "update_script": "data_pipeline.etf_adj_factor",
        "partition": "single",
        "primary_key": ["market", "code", "date"],
        "date_col": "date",
        "kind": "time_series",
        "rebuildable_locally": True,
    },
    "raw/stock_earnings_forecast": {
        "description": "沪深全A业绩预告与业绩快报事件表（严格 PIT notice_date）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "alpha_events_pit", "upstream": "stock_earnings_forecast"}],
        "update_script": "local_ingestion",
        "partition": "yearly",
        "primary_key": ["symbol", "report_date", "notice_date", "record_type", "metric_name"],
        "date_col": "notice_date",
        "kind": "event_series",
        "rebuildable_locally": False,
    },
    "raw/stock_holder_num": {
        "description": "沪深全A股东户数与户均持股集中度事件表（严格 PIT notice_date）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "alpha_events_pit", "upstream": "stock_holder_num"}],
        "update_script": "local_ingestion",
        "partition": "yearly",
        "primary_key": ["symbol", "end_date", "notice_date"],
        "date_col": "notice_date",
        "kind": "event_series",
        "rebuildable_locally": False,
    },
    "raw/stock_research_reports": {
        "description": "沪深全A卖方个股研报、评级及评级变动明细（严格 PIT publish_date）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "alpha_events_pit", "upstream": "stock_research_reports"}],
        "update_script": "local_ingestion",
        "partition": "yearly",
        "primary_key": ["info_code", "symbol"],
        "date_col": "publish_date",
        "kind": "event_series",
        "rebuildable_locally": False,
    },
    "raw/stock_restricted_release": {
        "description": "沪深全A限售股解禁计划与实际解禁明细（事前公开 release_date）",
        "markets": ["SH", "SZ"],
        "default_sources": [{"channel": "alpha_events_pit", "upstream": "stock_restricted_release"}],
        "update_script": "local_ingestion",
        "partition": "yearly",
        "primary_key": ["symbol", "release_date", "share_type"],
        "date_col": "release_date",
        "kind": "event_series",
        "rebuildable_locally": False,
    },
}


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _format_mtime(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _extract_min_max_date(
    con: duckdb.DuckDBPyConnection,
    files: list[Path],
    date_col: str,
    total_bytes: int,
) -> tuple[str | None, str | None]:
    if not files:
        return None, None
    col_sql = f"substr(NULLIF(NULLIF(trim(CAST({date_col} AS VARCHAR)), ''), 'NaN'), 1, 10)"
    if total_bytes > 600_000_000 and len(files) > 6:
        head_list = ", ".join(_sql_quote(str(p)) for p in files[:4])
        tail_list = ", ".join(_sql_quote(str(p)) for p in files[-4:])
        min_d = con.execute(f"SELECT min({col_sql}) FROM read_parquet([{head_list}])").fetchone()[0]
        max_d = con.execute(f"SELECT max({col_sql}) FROM read_parquet([{tail_list}])").fetchone()[0]
    else:
        file_list = ", ".join(_sql_quote(str(p)) for p in files)
        min_d, max_d = con.execute(
            f"SELECT min({col_sql}), max({col_sql}) FROM read_parquet([{file_list}])"
        ).fetchone()
    return (str(min_d) if min_d else None), (str(max_d) if max_d else None)


def _compute_status(
    *,
    kind: str,
    files_count: int,
    max_date: str | None,
    anchor_date: str | None,
) -> tuple[str, str | None]:
    if files_count == 0:
        return "empty", "无 Parquet 文件"
    if kind == "snapshot":
        return "snapshot", None
    if kind == "historical_series":
        return "historical", None
    if not max_date:
        return "unknown", "无法识别最大日期"
    if not anchor_date:
        return "ok", None

    if kind == "event_series":
        if max_date[:4] >= anchor_date[:4]:
            return "ok", None
        return "stale", f"事件年份止于 {max_date[:4]}，落后基准 {anchor_date[:4]}"

    if kind == "calendar":
        if max_date >= anchor_date:
            return "ok", None
        return "stale", f"日历仅覆盖至 {max_date}，落后基准 {anchor_date}"

    if kind == "time_series":
        try:
            d_anchor = date.fromisoformat(anchor_date[:10])
            d_max = date.fromisoformat(max_date[:10])
            lag_days = (d_anchor - d_max).days
            if lag_days > 3:
                return "stale", f"落后主行情 day_k({anchor_date}) {lag_days} 天，停更于 {max_date}"
            return "ok", None
        except ValueError:
            return "unknown", f"日期格式异常: {max_date}"

    return "ok", None


def scan_dataset_dir(
    con: duckdb.DuckDBPyConnection,
    layer: str,
    ds_dir: Path,
) -> dict[str, Any]:
    """Inspect a single `<layer>/<dataset>` directory and return catalog metadata."""
    key = f"{layer}/{ds_dir.name}"
    spec = DATASET_SPECS.get(key, {})
    files = sorted(p for p in ds_dir.glob("*.parquet") if p.is_file())
    total_bytes = int(sum(p.stat().st_size for p in files))
    last_mod = _format_mtime(max(p.stat().st_mtime for p in files)) if files else None

    rows = 0
    columns: list[str] = []
    has_source_col = False
    observed_sources: list[str] = []
    min_date: str | None = None
    max_date: str | None = None

    if files:
        file_list = ", ".join(_sql_quote(str(p)) for p in files)
        rows = int(
            con.execute(f"SELECT coalesce(sum(num_rows), 0) FROM parquet_file_metadata([{file_list}])").fetchone()[0]
        )
        desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet({_sql_quote(str(files[0]))})").fetchall()
        columns = [str(r[0]) for r in desc]
        has_source_col = "source" in columns

        date_col = spec.get("date_col")
        if not date_col and "date" in columns:
            date_col = "date"
        if date_col and date_col in columns:
            min_date, max_date = _extract_min_max_date(con, files, date_col, total_bytes)

        if has_source_col and total_bytes <= 50_000_000:
            src_rows = con.execute(
                f"SELECT DISTINCT CAST(source AS VARCHAR) FROM read_parquet([{file_list}]) "
                "WHERE source IS NOT NULL AND trim(CAST(source AS VARCHAR)) != '' ORDER BY 1"
            ).fetchall()
            observed_sources = [str(r[0]) for r in src_rows]

    sources = spec.get("default_sources", [])
    return {
        "layer": layer,
        "dataset": ds_dir.name,
        "description": spec.get("description", "(未登记数据集)"),
        "markets": spec.get("markets", []),
        "sources": sources,
        "observed_sources": observed_sources,
        "update_script": spec.get("update_script", ""),
        "partition": spec.get("partition", "unknown"),
        "primary_key": spec.get("primary_key", []),
        "has_source_col": has_source_col,
        "rebuildable_locally": bool(spec.get("rebuildable_locally", layer == "derived")),
        "kind": spec.get("kind", "unknown"),
        "files": len(files),
        "rows": rows,
        "bytes": total_bytes,
        "min_date": min_date,
        "max_date": max_date,
        "columns": columns,
        "last_modified": last_mod,
    }


def refresh_catalog(data_dir: Path | str = "data") -> dict[str, Any]:
    """Scan `<data_dir>/raw/*` & `<data_dir>/derived/*` and write `<data_dir>/meta/dataset_catalog.json`."""
    root = Path(data_dir).expanduser().resolve()
    con = duckdb.connect(":memory:")
    entries: dict[str, dict[str, Any]] = {}

    for layer in ("raw", "derived"):
        layer_dir = root / layer
        if not layer_dir.exists():
            continue
        for sub in sorted(p for p in layer_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            key = f"{layer}/{sub.name}"
            entries[key] = scan_dataset_dir(con, layer, sub)

    anchor_date = (entries.get("raw/day_k") or {}).get("max_date")
    stale_keys: list[str] = []
    for key, info in entries.items():
        status, reason = _compute_status(
            kind=str(info.pop("kind", "unknown")),
            files_count=int(info["files"]),
            max_date=info.get("max_date"),
            anchor_date=anchor_date,
        )
        info["status"] = status
        if reason:
            info["stale_reason"] = reason
        if status == "stale":
            stale_keys.append(key)

    raw_count = sum(1 for v in entries.values() if v["layer"] == "raw")
    derived_count = sum(1 for v in entries.values() if v["layer"] == "derived")
    total_files = sum(int(v["files"]) for v in entries.values())
    total_rows = sum(int(v["rows"]) for v in entries.values())
    total_bytes = sum(int(v["bytes"]) for v in entries.values())

    catalog = {
        "generated_at": now_iso(),
        "data_dir": str(root),
        "policy": {
            "active_markets": ["SH", "SZ"],
            "bj_new_downloads": False,
            "note": "历史 BJ 数据在 raw/ 保持只读不删，后续新增下载与研究默认只维护 SH/SZ",
        },
        "anchor_day_k_max_date": anchor_date,
        "summary": {
            "raw_datasets": raw_count,
            "derived_datasets": derived_count,
            "total_datasets": len(entries),
            "total_files": total_files,
            "total_rows": total_rows,
            "total_bytes": total_bytes,
            "stale_datasets": stale_keys,
        },
        "datasets": entries,
    }
    atomic_write_json(root / "meta" / "dataset_catalog.json", catalog)
    return catalog


def format_catalog_table(catalog: dict[str, Any]) -> str:
    """Render a compact ASCII summary table of catalog datasets."""
    lines = [
        f"Data Catalog ({catalog['generated_at']}) | anchor day_k={catalog.get('anchor_day_k_max_date')}",
        f"{'Dataset':<28} {'Files':>5} {'Rows':>13} {'Size(MB)':>9} {'DateRange':<23} {'SrcCol':>6} {'Status':<8}",
        "-" * 98,
    ]
    for key, d in catalog["datasets"].items():
        dr = f"{d.get('min_date') or '-'}~{d.get('max_date') or '-'}"
        mb = d["bytes"] / 1024 / 1024
        lines.append(
            f"{key:<28} {d['files']:>5d} {d['rows']:>13,d} {mb:>9.2f} {dr:<23} {str(d['has_source_col']):>6} {d['status']:<8}"
        )
    s = catalog["summary"]
    lines.append("-" * 98)
    lines.append(
        f"Total: {s['total_datasets']} datasets ({s['raw_datasets']} raw + {s['derived_datasets']} derived), "
        f"{s['total_files']} files, {s['total_rows']:,} rows, {s['total_bytes']/1024**3:.2f} GiB | stale={s['stale_datasets']}"
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh unified data/meta/dataset_catalog.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--json", action="store_true", help="Print full JSON instead of summary table")
    args = parser.parse_args()
    catalog = refresh_catalog(args.data_dir)
    if args.json:
        print(json.dumps(catalog, ensure_ascii=False, indent=2))
    else:
        print(format_catalog_table(catalog))


if __name__ == "__main__":
    main()
