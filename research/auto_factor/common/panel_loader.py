"""自动化因子挖掘专职 IS 样本加载与 PIT 数据对齐器（物理隔离 2026+ OOS）。

职责单一：
1. 硬截断只加载 `[start_date, is_end]` 样本窗（带向前预热，但绝对断言 `max_dt <= is_end`）；
2. 按需挂接 PIT 中证 1000 成分股（`raw/index_membership`）、PIT 31 申万一级（`raw/sw_clf_hist`）
   与每日估值/PIT ST/流通市值（`raw/valuation_daily`）；
3. 为全局交易日分配连续整数索引 `_td_idx`，供防停牌跳行前瞻收益使用；
4. 合成统一合格池掩码 `eligible_pool`。
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Mapping

import duckdb
import polars as pl

from research.core.data_loader import QuantDataLoader
from research.core.intraday_engine import materialize_eager_grid


def normalize_member_symbol(col: str = "member") -> pl.Expr:
    """将指数成分表代码后缀 `.XSHG` / `.XSHE` 统一转换为 `.SH` / `.SZ`。"""
    return (
        pl.col(col)
        .str.replace(r"\.XSHG$", ".SH")
        .str.replace(r"\.XSHE$", ".SZ")
        .alias("symbol")
    )


def load_index_membership(
    data_root: str | Path,
    index_code: str,
    max_date: str | date,
) -> pl.DataFrame:
    """从 `raw/index_membership` 只读加载截至 `max_date` 的指数历史 PIT 成分股。"""
    max_iso = max_date.isoformat() if isinstance(max_date, date) else str(max_date)
    glob_path = str(Path(data_root) / "index_membership" / "*.parquet")
    sql = f"""
    SELECT
        index_code,
        CAST(effective_date AS DATE) AS effective_date,
        member
    FROM read_parquet('{glob_path}')
    WHERE index_code = '{index_code}'
      AND CAST(effective_date AS DATE) <= DATE '{max_iso}'
    """
    con = duckdb.connect(":memory:")
    try:
        df = pl.from_arrow(con.sql(sql).to_arrow_table())
    finally:
        con.close()
    return df.with_columns(normalize_member_symbol("member")).select(["index_code", "effective_date", "symbol"])


def attach_pit_index_membership(
    panel: pl.DataFrame,
    membership_df: pl.DataFrame,
    *,
    index_code: str = "000852.XSHG",
    date_col: str = "dt",
    symbol_col: str = "symbol",
    out_col: str = "in_index",
) -> pl.DataFrame:
    """严格因果 Point-in-Time 成分股标记：每日 `dt` 仅匹配 `effective_date <= dt` 最新一期生效名单。

    保留全部连续历史行以供 `ts_*` 滚动计算，仅新增布尔标记列 `out_col`。
    """
    max_dt = panel.get_column(date_col).max()
    if max_dt is None:
        return panel.with_columns(pl.lit(False).alias(out_col))

    mem = membership_df
    if "index_code" in mem.columns:
        mem = mem.filter(pl.col("index_code") == index_code)
    if "symbol" not in mem.columns and "member" in mem.columns:
        mem = mem.with_columns(normalize_member_symbol("member"))
    if mem.schema.get("effective_date") != pl.Date:
        mem = mem.with_columns(pl.col("effective_date").cast(pl.Date))

    mem = mem.filter(pl.col("effective_date") <= max_dt)
    if mem.height == 0:
        return panel.with_columns(pl.lit(False).alias(out_col))

    dates_df = panel.select(pl.col(date_col).unique().sort()).rename({date_col: "_dt"})
    eff_dates_df = mem.select(pl.col("effective_date").unique().sort()).rename({"effective_date": "_eff_dt"})
    date_map = dates_df.join_asof(eff_dates_df, left_on="_dt", right_on="_eff_dt", strategy="backward")

    mem_pairs = mem.select(
        pl.col("effective_date").alias("_eff_dt"),
        pl.col("symbol").alias(symbol_col),
        pl.lit(True).alias(out_col),
    ).unique()

    out = panel.drop([out_col]) if out_col in panel.columns else panel
    out = (
        out.join(date_map, left_on=date_col, right_on="_dt", how="left")
        .join(mem_pairs, on=["_eff_dt", symbol_col], how="left")
        .with_columns(pl.col(out_col).fill_null(False))
        .drop("_eff_dt")
    )
    return out


def load_pit_sw_l1_intervals(
    data_root: str | Path,
    max_date: str | date,
) -> pl.DataFrame:
    """从 `raw/sw_clf_hist` + `raw/sw_l1_components` 加载截至 `max_date` 的申万一级 PIT 归属区间。"""
    max_iso = max_date.isoformat() if isinstance(max_date, date) else str(max_date)
    sw_hist_glob = str(Path(data_root) / "sw_clf_hist" / "*.parquet")
    sw_comp_glob = str(Path(data_root) / "sw_l1_components" / "*.parquet")
    sql = f"""
    WITH latest_hist AS (
        SELECT
            code,
            substr(industry_code, 1, 2) AS prefix2,
            ROW_NUMBER() OVER (
                PARTITION BY code
                ORDER BY CAST(start_date AS DATE) DESC, update_time DESC
            ) AS rn
        FROM read_parquet('{sw_hist_glob}')
    ),
    prefix_counts AS (
        SELECT
            lh.prefix2,
            c.sw_l1_name,
            COUNT(*) AS cnt
        FROM latest_hist lh
        INNER JOIN read_parquet('{sw_comp_glob}') c
            ON lh.code = c.code
        WHERE lh.rn = 1
          AND lh.prefix2 IS NOT NULL
          AND c.sw_l1_name IS NOT NULL
        GROUP BY lh.prefix2, c.sw_l1_name
    ),
    prefix_map AS (
        SELECT
            prefix2,
            sw_l1_name,
            ROW_NUMBER() OVER (
                PARTITION BY prefix2
                ORDER BY cnt DESC, sw_l1_name ASC
            ) AS p_rn
        FROM prefix_counts
    ),
    hist_dedup AS (
        SELECT
            code,
            CAST(start_date AS DATE) AS start_dt,
            substr(industry_code, 1, 2) AS prefix2,
            ROW_NUMBER() OVER (
                PARTITION BY code, CAST(start_date AS DATE)
                ORDER BY update_time DESC
            ) AS rn
        FROM read_parquet('{sw_hist_glob}')
        WHERE CAST(start_date AS DATE) <= DATE '{max_iso}'
    ),
    hist_with_end AS (
        SELECT
            code,
            start_dt,
            COALESCE(
                LEAD(start_dt) OVER (PARTITION BY code ORDER BY start_dt),
                DATE '2099-12-31'
            ) AS next_start_dt,
            prefix2
        FROM hist_dedup
        WHERE rn = 1
    )
    SELECT
        h.code,
        h.start_dt,
        h.next_start_dt,
        pm.sw_l1_name
    FROM hist_with_end h
    INNER JOIN prefix_map pm
        ON h.prefix2 = pm.prefix2
       AND pm.p_rn = 1
    """
    con = duckdb.connect(":memory:")
    try:
        return pl.from_arrow(con.sql(sql).to_arrow_table())
    finally:
        con.close()


def attach_pit_sw_l1(
    panel: pl.DataFrame,
    sw_intervals_df: pl.DataFrame,
    *,
    date_col: str = "dt",
    symbol_col: str = "symbol",
    out_col: str = "sw_l1_name",
) -> pl.DataFrame:
    """严格因果 PIT 申万一级行业归属：每日 `dt` 仅匹配 `start_dt <= dt < next_start_dt` 最新行业。"""
    n_in = panel.height
    if n_in == 0:
        return panel.with_columns(pl.lit("Unknown").alias(out_col))

    max_dt = panel.get_column(date_col).max()
    sw = sw_intervals_df
    if sw.schema.get("start_dt") != pl.Date:
        sw = sw.with_columns(pl.col("start_dt").cast(pl.Date))
    if sw.schema.get("next_start_dt") != pl.Date:
        sw = sw.with_columns(pl.col("next_start_dt").cast(pl.Date))

    if max_dt is not None:
        sw = sw.filter(pl.col("start_dt") <= max_dt)

    base = panel.drop([out_col]) if out_col in panel.columns else panel
    if sw.height == 0:
        return base.with_columns(pl.lit("Unknown").alias(out_col))

    # 去重确保每个 (code, start_dt) 唯一，防止 join_asof 膨胀行数
    sw_clean = (
        sw.select(["code", "start_dt", "next_start_dt", "sw_l1_name"])
        .unique(subset=["code", "start_dt"], keep="last")
        .sort(["start_dt", "code"])
    )
    left = base.with_columns(pl.col(symbol_col).str.slice(0, 6).alias("_sw_code")).sort([date_col, "_sw_code"])

    out = left.join_asof(
        sw_clean,
        left_on=date_col,
        right_on="start_dt",
        by_left="_sw_code",
        by_right="code",
        strategy="backward",
        check_sortedness=False,
    ).with_columns(
        pl.when(
            pl.col("sw_l1_name").is_not_null()
            & pl.col("next_start_dt").is_not_null()
            & (pl.col(date_col) < pl.col("next_start_dt"))
        )
        .then(pl.col("sw_l1_name"))
        .otherwise(pl.lit("Unknown"))
        .alias(out_col)
    )

    drop_cols = [c for c in ("_sw_code", "start_dt", "next_start_dt") if c in out.columns]
    if out_col != "sw_l1_name" and "sw_l1_name" in out.columns:
        drop_cols.append("sw_l1_name")
    if drop_cols:
        out = out.drop(drop_cols)
    if out.height != n_in:
        raise AssertionError(f"attach_pit_sw_l1 changed row count: {n_in} -> {out.height}")
    return out


def load_valuation_daily_is(
    data_root: str | Path,
    start_date: str | date,
    end_date: str | date,
) -> pl.DataFrame:
    """只读加载 `[start_date, end_date]` 的 `raw/valuation_daily`（PIT ST / 交易状态 / 换手率）。"""
    start_iso = start_date.isoformat() if isinstance(start_date, date) else str(start_date)
    end_iso = end_date.isoformat() if isinstance(end_date, date) else str(end_date)
    val_glob = str(Path(data_root) / "valuation_daily" / "*.parquet")
    sql = f"""
    SELECT
        symbol,
        CAST(date AS DATE) AS dt,
        CAST(is_st AS BIGINT) AS pit_is_st,
        CAST(tradestatus AS BIGINT) AS pit_tradestatus,
        CAST(turn AS DOUBLE) AS turn
    FROM read_parquet('{val_glob}')
    WHERE CAST(date AS DATE) BETWEEN DATE '{start_iso}' AND DATE '{end_iso}'
    """
    con = duckdb.connect(":memory:")
    try:
        return pl.from_arrow(con.sql(sql).to_arrow_table())
    finally:
        con.close()


def attach_valuation_daily(
    panel: pl.DataFrame,
    val_df: pl.DataFrame,
    *,
    date_col: str = "dt",
    symbol_col: str = "symbol",
) -> pl.DataFrame:
    """挂接每日 PIT `is_st`、`tradestatus`、换手率 `turn` 与真实对数流通市值 `log_circ_mv`。"""
    n_in = panel.height
    val_clean = val_df
    if val_clean.schema.get("dt") != pl.Date:
        val_clean = val_clean.with_columns(pl.col("dt").cast(pl.Date))
    val_clean = val_clean.select(
        [
            pl.col("symbol").alias(symbol_col),
            pl.col("dt").alias(date_col),
            pl.col("pit_is_st").cast(pl.Int64),
            pl.col("pit_tradestatus").cast(pl.Int64),
            pl.col("turn").cast(pl.Float64),
        ]
    ).unique(subset=[symbol_col, date_col], keep="last")

    overlap = [
        c
        for c in ("pit_is_st", "pit_tradestatus", "turn", "circ_mv", "log_circ_mv", "pit_not_st", "pit_tradestatus_ok")
        if c in panel.columns
    ]
    base = panel.drop(overlap) if overlap else panel
    out = base.join(val_clean, on=[symbol_col, date_col], how="left").with_columns(
        pl.when((pl.col("turn") > 1e-4) & (pl.col("amount") > 0))
        .then(pl.col("amount") / (pl.col("turn") / 100.0))
        .otherwise(None)
        .alias("circ_mv")
    ).with_columns(
        pl.when(pl.col("circ_mv").is_finite() & (pl.col("circ_mv") > 0))
        .then(pl.col("circ_mv").log())
        .otherwise(None)
        .alias("log_circ_mv"),
        (pl.col("pit_is_st").fill_null(0) == 0).alias("pit_not_st"),
        (pl.col("pit_tradestatus").fill_null(1) == 1).alias("pit_tradestatus_ok"),
    )
    if out.height != n_in:
        raise AssertionError(f"attach_valuation_daily changed row count: {n_in} -> {out.height}")
    return out


def load_fund_flow_daily_is(
    data_root: str | Path,
    start_date: str | date,
    end_date: str | date,
) -> pl.DataFrame:
    """只读加载 `[start_date, end_date]` 的 `raw/fund_flow_daily`（主动买卖成交额）。"""
    start_iso = start_date.isoformat() if isinstance(start_date, date) else str(start_date)
    end_iso = end_date.isoformat() if isinstance(end_date, date) else str(end_date)
    ff_glob = str(Path(data_root) / "fund_flow_daily" / "*.parquet")
    sql = f"""
    SELECT
        symbol,
        CAST(date AS DATE) AS dt,
        CAST(buy_value AS DOUBLE) AS buy_value,
        CAST(sell_value AS DOUBLE) AS sell_value
    FROM read_parquet('{ff_glob}')
    WHERE CAST(date AS DATE) BETWEEN DATE '{start_iso}' AND DATE '{end_iso}'
    """
    con = duckdb.connect(":memory:")
    try:
        return pl.from_arrow(con.sql(sql).to_arrow_table())
    finally:
        con.close()


def attach_fund_flow_daily(
    panel: pl.DataFrame,
    ff_df: pl.DataFrame,
    *,
    date_col: str = "dt",
    symbol_col: str = "symbol",
) -> pl.DataFrame:
    """挂接每日逐笔主动买入/卖出成交额（`buy_value`, `sell_value`），负值或非有限值置空。"""
    n_in = panel.height
    ff_clean = ff_df
    if ff_clean.schema.get("dt") != pl.Date:
        ff_clean = ff_clean.with_columns(pl.col("dt").cast(pl.Date))
    ff_clean = ff_clean.select(
        [
            pl.col("symbol").alias(symbol_col),
            pl.col("dt").alias(date_col),
            pl.col("buy_value").cast(pl.Float64),
            pl.col("sell_value").cast(pl.Float64),
        ]
    ).unique(subset=[symbol_col, date_col], keep="last")

    overlap = [c for c in ("buy_value", "sell_value") if c in panel.columns]
    base = panel.drop(overlap) if overlap else panel
    out = base.join(ff_clean, on=[symbol_col, date_col], how="left").with_columns(
        pl.when(pl.col("buy_value").is_finite() & (pl.col("buy_value") >= 0))
        .then(pl.col("buy_value"))
        .otherwise(None)
        .alias("buy_value"),
        pl.when(pl.col("sell_value").is_finite() & (pl.col("sell_value") >= 0))
        .then(pl.col("sell_value"))
        .otherwise(None)
        .alias("sell_value"),
    )
    if out.height != n_in:
        raise AssertionError(f"attach_fund_flow_daily changed row count: {n_in} -> {out.height}")
    return out


def attach_trade_date_index(
    panel: pl.DataFrame,
    *,
    date_col: str = "dt",
    out_col: str = "_td_idx",
) -> pl.DataFrame:
    """为全局交易日分配连续整数索引 `0, 1, 2, ...`，用于严格识别 T+1 停牌跳行。"""
    base = panel.drop([out_col]) if out_col in panel.columns else panel
    if base.height == 0:
        return base.with_columns(pl.lit(0, dtype=pl.Int32).alias(out_col))
    dates_df = base.select(pl.col(date_col).unique().sort()).with_row_index(name=out_col).with_columns(
        pl.col(out_col).cast(pl.Int32)
    )
    return base.join(dates_df, on=date_col, how="left")


def load_is_panel(
    cfg: Mapping[str, Any],
    *,
    data_root: str | Path | None = None,
) -> pl.DataFrame:
    """硬隔离加载仅属于 IS 样本窗的纯内存研究面板（绝对不触碰 OOS 日期）。"""
    win = cfg.get("window") or {}
    univ = cfg.get("universe") or {}

    start_date = str(win["start_date"])
    is_end = str(win["is_end"])
    start_dt = date.fromisoformat(start_date)
    is_end_dt = date.fromisoformat(is_end)
    warmup_days = int(win.get("warmup_days", 90))
    load_start = max(date(2021, 1, 4), start_dt - timedelta(days=warmup_days))

    if "oos_start" in win:
        oos_start_dt = date.fromisoformat(str(win["oos_start"]))
        if is_end_dt >= oos_start_dt:
            raise ValueError(f"IS/OOS overlap detected: is_end={is_end} >= oos_start={win['oos_start']}")

    resolved_data_root = data_root if data_root is not None else os.environ.get("QUANT_DATA_ROOT", "data/raw")
    loader = QuantDataLoader(data_root=resolved_data_root)
    panel = loader.load_daily_panel(
        start_date=start_date,
        end_date=is_end,
        markets=tuple(univ.get("markets") or ("SH", "SZ")),
        min_listed_days=int(univ.get("min_listed_days", 60)),
        warmup_days=warmup_days,
        exclude_st=bool(univ.get("exclude_st", True)),
        min_amt_ma20=float(univ.get("min_amt_ma20", 0.0)),
    )

    # 物理封存校验：绝对不存在 > is_end 的行情记录
    actual_max = panel.get_column("dt").max()
    if actual_max is not None and actual_max > is_end_dt:
        raise AssertionError(f"OOS data leaked into IS panel: max_dt={actual_max} > is_end={is_end_dt}")

    pit_symbols: list[str] | None = None
    index_code = univ.get("index_code")
    if index_code:
        mem_df = load_index_membership(data_root, str(index_code), is_end_dt)
        panel = attach_pit_index_membership(panel, mem_df, index_code=str(index_code))
        if mem_df.height > 0:
            pit_symbols = sorted(mem_df.get_column("symbol").unique().to_list())
            # 提前按 PIT 历史成分股并集裁剪面板：每只入选标的仍保留完整预热期与 IS 连续历史
            if bool(univ.get("prune_to_pit_symbols", True)):
                panel = panel.filter(pl.col("symbol").is_in(pit_symbols))

    load_mk = bool(univ.get("load_min_k", False))
    cache_mode = univ.get("min_k_cache_mode")
    if cache_mode is not None and str(cache_mode).strip().lower() != "eager_grid":
        raise ValueError("Only eager_grid is supported; lazy_batch has been removed")
    if load_mk:
        intra = materialize_eager_grid(
            loader,
            start_date=start_date,
            end_date=is_end,
            markets=tuple(univ.get("markets") or ("SH", "SZ")),
            exclude_0930=bool(univ.get("exclude_0930", True)),
            warmup_days=warmup_days,
            symbols=pit_symbols,
            chunk_months=int(univ.get("min_k_chunk_months", 1)),
            memory_limit=str(univ.get("min_k_memory_limit", "4GB")),
            threads=int(univ.get("min_k_threads", 4)),
            temp_directory=univ.get("min_k_temp_dir"),
            float32_cache=bool(univ.get("min_k_float32_cache", True)),
        )
        panel = panel.join(intra, on=["symbol", "dt"], how="left")

    if bool(univ.get("load_sw_l1", False)):
        sw_df = load_pit_sw_l1_intervals(data_root, is_end_dt)
        panel = attach_pit_sw_l1(panel, sw_df)

    use_pit_st = bool(univ.get("use_pit_st", False))
    if bool(univ.get("load_valuation_daily", False)) or use_pit_st:
        val_df = load_valuation_daily_is(data_root, load_start, is_end_dt)
        panel = attach_valuation_daily(panel, val_df)

    if bool(univ.get("load_fund_flow_daily", False)):
        ff_df = load_fund_flow_daily_is(data_root, load_start, is_end_dt)
        panel = attach_fund_flow_daily(panel, ff_df)

    panel = attach_trade_date_index(panel)

    elig_expr = pl.col("tradable") if "tradable" in panel.columns else pl.lit(True)
    if "in_index" in panel.columns:
        elig_expr = elig_expr & pl.col("in_index")
    if use_pit_st and "pit_not_st" in panel.columns:
        elig_expr = elig_expr & pl.col("pit_not_st") & pl.col("pit_tradestatus_ok")
    panel = panel.with_columns(elig_expr.alias("eligible_pool"))
    return panel.sort(["symbol", "dt"])
