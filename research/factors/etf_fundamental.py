"""ETF 轮动纯内存非量价行业因子（资金流 / 整体法估值水位 / PIT 财报景气）。

严格仅使用截至当期 T 可得历史与 PIT 公告日数据，零前视偏差；
全部在 `in_pool == True` 的 24 只行业代表 ETF 候选池内做截面中心化秩变换 (-0.5, +0.5)。
"""

from __future__ import annotations

import numpy as np
import polars as pl

from research.factors.base import register_factor
from research.factors.etf_pv import (
    _rolling_hist_pct,
    _rolling_sector_centered_rank,
    cs_centered_rank,
)


def _rolling_hist_pct_centered_rank(
    df: pl.DataFrame,
    src_col: str,
    out_col: str,
    window: int = 750,
    min_samples: int = 60,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """对单只标的序列计算扩张/滚动历史分位，再在候选池内做截面中心化秩变换。"""
    sorted_df = df.sort(["symbol", "dt"])
    syms = sorted_df.get_column("symbol").to_numpy()
    raw = sorted_df.get_column(src_col).to_numpy().astype(np.float64, copy=False)

    ts_pct = np.full(len(raw), np.nan, dtype=np.float64)
    if len(syms) > 0:
        boundaries = np.flatnonzero(syms[1:] != syms[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(syms)]))
        for s, e in zip(starts, ends):
            ts_pct[s:e] = _rolling_hist_pct(raw[s:e], window=int(window), min_samples=int(min_samples))

    tmp_col = f"_{out_col}_pct"
    out = sorted_df.with_columns(pl.Series(tmp_col, ts_pct))
    out = cs_centered_rank(out, col=tmp_col, out_col=out_col, eligible_col=eligible_col)
    return out.drop(tmp_col)


@register_factor("sec_fund_flow_20d")
def factor_sec_fund_flow_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业主力资金净流入占比20日均值：整体法净流入占比均值 -> 截面中心化秩。"""
    return _rolling_sector_centered_rank(
        df,
        src_col="sec_ff_net_ratio",
        out_col="sec_fund_flow_20d",
        sign=1.0,
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


@register_factor("sec_fund_flow_accel")
def factor_sec_fund_flow_accel(
    df: pl.DataFrame,
    fast_window: int = 5,
    fast_min: int = 5,
    slow_window: int = 20,
    slow_min: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业主力资金净流入加速因子：5日均值减去20日均值 -> 截面中心化秩。"""
    clean_src = pl.when(pl.col("sec_ff_net_ratio").is_finite()).then(pl.col("sec_ff_net_ratio")).otherwise(None)
    out = (
        df.sort(["symbol", "dt"])
        .with_columns(
            clean_src.rolling_mean(window_size=int(fast_window), min_samples=int(fast_min)).over("symbol").alias("_ff_fast"),
            clean_src.rolling_mean(window_size=int(slow_window), min_samples=int(slow_min)).over("symbol").alias("_ff_slow"),
        )
        .with_columns(
            pl.when(pl.col("_ff_fast").is_finite() & pl.col("_ff_slow").is_finite())
            .then(pl.col("_ff_fast") - pl.col("_ff_slow"))
            .otherwise(None)
            .alias("_ff_accel_raw")
        )
    )
    out = cs_centered_rank(out, col="_ff_accel_raw", out_col="sec_fund_flow_accel", eligible_col=eligible_col)
    return out.drop(["_ff_fast", "_ff_slow", "_ff_accel_raw"])


@register_factor("sec_val_bp_pct")
def factor_sec_val_bp_pct(
    df: pl.DataFrame,
    window: int = 750,
    min_samples: int = 60,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业整体法BP（净资产/流通市值）扩张滚动分位（750日/最小60日）-> 截面中心化秩。"""
    return _rolling_hist_pct_centered_rank(
        df,
        src_col="sec_bp_agg",
        out_col="sec_val_bp_pct",
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


@register_factor("sec_val_ep_pct")
def factor_sec_val_ep_pct(
    df: pl.DataFrame,
    window: int = 750,
    min_samples: int = 60,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业整体法EP（盈利收益率，含亏损负贡献）扩张滚动分位（750日/最小60日）-> 截面中心化秩。"""
    return _rolling_hist_pct_centered_rank(
        df,
        src_col="sec_ep_agg",
        out_col="sec_val_ep_pct",
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


@register_factor("sec_val_sp_pct")
def factor_sec_val_sp_pct(
    df: pl.DataFrame,
    window: int = 750,
    min_samples: int = 60,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业整体法SP（总营收/总市值）扩张滚动分位（750日/最小60日）-> 截面中心化秩。"""
    return _rolling_hist_pct_centered_rank(
        df,
        src_col="sec_sp_agg",
        out_col="sec_val_sp_pct",
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


@register_factor("sec_turn_pct")
def factor_sec_turn_pct(
    df: pl.DataFrame,
    ma_window: int = 20,
    ma_min_samples: int = 15,
    hist_window: int = 500,
    hist_min_samples: int = 60,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业成分股整体换手率历史冷热分位（取负：换手率越低/越不拥挤得分越高）-> 截面中心化秩。"""
    clean_turn = pl.when(pl.col("sec_turn_agg").is_finite()).then(pl.col("sec_turn_agg")).otherwise(None)
    sorted_df = df.sort(["symbol", "dt"]).with_columns(
        clean_turn.rolling_mean(window_size=int(ma_window), min_samples=int(ma_min_samples))
        .over("symbol")
        .alias("_sec_turn_ma")
    )
    syms = sorted_df.get_column("symbol").to_numpy()
    raw = sorted_df.get_column("_sec_turn_ma").to_numpy().astype(np.float64, copy=False)

    neg_pct = np.full(len(raw), np.nan, dtype=np.float64)
    if len(syms) > 0:
        boundaries = np.flatnonzero(syms[1:] != syms[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(syms)]))
        for s, e in zip(starts, ends):
            pct = _rolling_hist_pct(raw[s:e], window=int(hist_window), min_samples=int(hist_min_samples))
            neg_pct[s:e] = -pct

    out = sorted_df.with_columns(pl.Series("_sec_turn_neg_pct", neg_pct))
    out = cs_centered_rank(out, col="_sec_turn_neg_pct", out_col="sec_turn_pct", eligible_col=eligible_col)
    return out.drop(["_sec_turn_ma", "_sec_turn_neg_pct"])


@register_factor("sec_roe_ttm_level")
def factor_sec_roe_ttm_level(
    df: pl.DataFrame,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业PIT整体法TTM ROE水平 -> 截面中心化秩。"""
    out = df.sort(["symbol", "dt"]).with_columns(
        pl.when(pl.col("sec_roe_ttm_agg").is_finite())
        .then(pl.col("sec_roe_ttm_agg"))
        .otherwise(None)
        .alias("_roe_lvl_raw")
    )
    out = cs_centered_rank(out, col="_roe_lvl_raw", out_col="sec_roe_ttm_level", eligible_col=eligible_col)
    return out.drop("_roe_lvl_raw")


@register_factor("sec_roe_ttm_delta")
def factor_sec_roe_ttm_delta(
    df: pl.DataFrame,
    lag_days: int = 63,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业PIT整体法TTM ROE季度边际变化（ROE_t - ROE_{t-63}，等价单季同比增量）-> 截面中心化秩。"""
    out = (
        df.sort(["symbol", "dt"])
        .with_columns(
            pl.when(pl.col("sec_roe_ttm_agg").is_finite())
            .then(pl.col("sec_roe_ttm_agg"))
            .otherwise(None)
            .alias("_roe_clean")
        )
        .with_columns(
            (pl.col("_roe_clean") - pl.col("_roe_clean").shift(int(lag_days)).over("symbol")).alias("_roe_delta_raw")
        )
    )
    out = cs_centered_rank(out, col="_roe_delta_raw", out_col="sec_roe_ttm_delta", eligible_col=eligible_col)
    return out.drop(["_roe_clean", "_roe_delta_raw"])


def compute_etf_fundamental_factors(
    df: pl.DataFrame,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """按已有非量价行业特征列纯内存计算并追加全部可用的行业基本面/估值/资金流因子。"""
    out = df.sort(["symbol", "dt"])
    if "sec_ff_net_ratio" in out.columns:
        out = factor_sec_fund_flow_20d(out, eligible_col=eligible_col)
        out = factor_sec_fund_flow_accel(out, eligible_col=eligible_col)
    if "sec_bp_agg" in out.columns:
        out = factor_sec_val_bp_pct(out, eligible_col=eligible_col)
    if "sec_ep_agg" in out.columns:
        out = factor_sec_val_ep_pct(out, eligible_col=eligible_col)
    if "sec_sp_agg" in out.columns:
        out = factor_sec_val_sp_pct(out, eligible_col=eligible_col)
    if "sec_turn_agg" in out.columns:
        out = factor_sec_turn_pct(out, eligible_col=eligible_col)
    if "sec_roe_ttm_agg" in out.columns:
        out = factor_sec_roe_ttm_level(out, eligible_col=eligible_col)
        out = factor_sec_roe_ttm_delta(out, eligible_col=eligible_col)
    return out
