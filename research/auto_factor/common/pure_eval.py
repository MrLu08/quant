"""纯净单因子评测引擎（`pure_eval` v2.2 A1 + 纯 Polars 单趟向量化 + TEDE 剪枝）。

核心设计原则（严格把策略换仓/缓冲带/交易费率剥离出去）：
1. 在全样本连续日线上算完因子后，仅在合格样本池（中证 1000 PIT + PIT 非 ST + 非停牌/一字板）
   横截面内做 5x MAD -> PIT 31 申万一级行业 + 真实对数流通市值 `log_circ_mv` FWL OLS -> Z-Score；
2. 严格基于连续交易日索引 `_td_idx` 识别 T+1 缺行停牌与 T+1 一字涨停，杜绝停牌跳行前视偏差；
3. 主口径 `open_to_open` + 对照 `close_to_close`（计算实战留存率），不静默翻转猜反方向的因子；
4. 10 分组（Q1~Q10）+ 单调性 + 毛多头超额 `LongEx` + 净超额 `NetLEx` 画像 + 全相位 + 8 档衰减谱
   `[1, 2, 3, 4, 5, 10, 15, 20]` + 持久比/边际半衰期 + TEDE 精英精简与分级评级。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from research.auto_factor.common.panel_loader import attach_trade_date_index, load_is_panel
from research.auto_factor.common.trajectory import (
    atomic_write_text,
    compute_long_side_diagnostics,
    format_half_life,
)
from research.auto_factor.formula_miner.ast_guard import parse_dsl
from research.auto_factor.formula_miner.compiler import compile_and_eval_batch, diagnose_factor_quality
from research.auto_factor.formula_miner.pruner import (
    check_semantic_duplicate,
    classify_factor_family,
    generate_tede_pruned_candidates,
)
from research.factors.base import preprocess_factor
from research.factors.classic_pv import factor_amt_ratio_20d, factor_rev_20d
from research.factors.eval import PeriodSlice, evaluate_factor_cs

DEFAULT_DECAY_HORIZONS: tuple[int, ...] = (1, 2, 3, 4, 5, 10, 15, 20)


def preprocess_in_pool(
    panel: pl.DataFrame,
    factor_col: str,
    *,
    eligible_col: str = "eligible_pool",
    out_col: str | None = None,
    n_mad: float = 5.0,
    industry_col: str | None = "sw_l1_name",
    size_col: str | None = "log_circ_mv",
    min_ind_count: int = 5,
    date_col: str = "dt",
) -> pl.DataFrame:
    """仅在合格标的池横截面内完成 MAD 去极值 -> 双中性 OLS 取残差 -> Z-Score，同时保留全部行。

    仅提取 `eligible_col == True` 的紧凑子集执行预处理，再按行号左连回原面板，
    避免对大量非合格行执行无意义的截面窗口排序与回归。
    """
    target = out_col or f"{factor_col}_clean"
    if eligible_col not in panel.columns:
        return preprocess_factor(
            panel,
            col=factor_col,
            out_col=target,
            n_mad=n_mad,
            industry_col=industry_col,
            size_col=size_col,
            min_ind_count=min_ind_count,
            date_col=date_col,
        )

    keep_cols = ["_pp_rid", date_col, factor_col]
    if industry_col and industry_col in panel.columns and industry_col not in keep_cols:
        keep_cols.append(industry_col)
    if size_col and size_col in panel.columns and size_col not in keep_cols:
        keep_cols.append(size_col)

    base = panel.drop([target]) if target in panel.columns else panel
    indexed = base.with_row_index("_pp_rid")
    sub = indexed.filter(pl.col(eligible_col).fill_null(False)).select(keep_cols)
    if sub.height == 0:
        return base.with_columns(pl.lit(None, dtype=pl.Float64).alias(target))

    sub_clean = preprocess_factor(
        sub,
        col=factor_col,
        out_col=target,
        n_mad=n_mad,
        industry_col=industry_col,
        size_col=size_col,
        min_ind_count=min_ind_count,
        date_col=date_col,
    ).select(["_pp_rid", target])
    return indexed.join(sub_clean, on="_pp_rid", how="left").drop("_pp_rid")


def attach_strict_forward_returns(
    panel: pl.DataFrame,
    horizons: Sequence[int] = DEFAULT_DECAY_HORIZONS,
    *,
    ret_mode: str = "open_to_open",
    date_col: str = "dt",
    symbol_col: str = "symbol",
    price_col: str = "adj_close",
    open_col: str = "adj_open",
    max_exit_suspend_gap: int = 20,
    prefix: str | None = None,
    buyable_col: str | None = None,
) -> pl.DataFrame:
    """按连续交易日索引 `_td_idx` 计算严格防停牌跳行的前瞻收益率。

    - `open_to_open`：必须在 `_td_idx + 1` 存在非停牌、非一字涨停的开盘价才标记为可买入；
      若 T+1 日缺行停牌，`t1_buyable` 强制为 `False`，绝不会跳过停牌日用复牌后开盘价充当 T+1 成交价。
    - 卖出端按 `_td_idx + h (+ 1)` 向前定位实际首个可成交日，超长停牌（间隔 > `max_exit_suspend_gap`）置 `None`。
    """
    if ret_mode not in ("open_to_open", "close_to_close"):
        raise ValueError(f"Unsupported ret_mode={ret_mode!r}")
    clean_horizons = sorted({int(h) for h in horizons if int(h) >= 1})
    if not clean_horizons:
        raise ValueError(f"horizons must contain >=1 positive integer, got {horizons}")

    out_prefix = prefix or ("_o2o_fwd_" if ret_mode == "open_to_open" else "_c2c_fwd_")
    b_col = buyable_col or ("_o2o_t1_buyable" if ret_mode == "open_to_open" else "_c2c_buyable")

    work = panel if "_td_idx" in panel.columns else attach_trade_date_index(panel, date_col=date_col)

    status_cols = [c for c in ("is_suspended", "is_one_word", "is_limit_up") if c in work.columns]
    bar_cols = [symbol_col, "_td_idx", price_col, open_col, *status_cols]
    bar_ref = (
        work.select(bar_cols)
        .unique(subset=[symbol_col, "_td_idx"], keep="last")
        .sort(["_td_idx", symbol_col])
    )

    work = work.sort(["_td_idx", symbol_col])

    if ret_mode == "open_to_open":
        t1_select = [
            pl.col(symbol_col),
            (pl.col("_td_idx") - 1).cast(pl.Int32).alias("_td_idx"),
            pl.col(open_col).alias("_t1_open"),
        ]
        if "is_suspended" in status_cols:
            t1_select.append(pl.col("is_suspended").alias("_t1_susp"))
        if "is_one_word" in status_cols:
            t1_select.append(pl.col("is_one_word").alias("_t1_ow"))
        if "is_limit_up" in status_cols:
            t1_select.append(pl.col("is_limit_up").alias("_t1_lu"))

        t1_ref = bar_ref.select(t1_select)
        # 先清理可能残留的临时列
        stale = [c for c in ("_t1_open", "_t1_susp", "_t1_ow", "_t1_lu", b_col) if c in work.columns]
        if stale:
            work = work.drop(stale)

        work = work.join(t1_ref, on=[symbol_col, "_td_idx"], how="left")
        buy_expr = pl.col("_t1_open").is_finite() & (pl.col("_t1_open") > 0)
        if "_t1_susp" in work.columns:
            buy_expr = buy_expr & (~pl.col("_t1_susp").fill_null(True))
        if "_t1_ow" in work.columns and "_t1_lu" in work.columns:
            buy_expr = buy_expr & (~(pl.col("_t1_ow").fill_null(False) & pl.col("_t1_lu").fill_null(False)))
        work = work.with_columns(buy_expr.alias(b_col))

        exit_base = bar_ref.filter(~pl.col("is_suspended").fill_null(False)) if "is_suspended" in status_cols else bar_ref
        exit_ref = exit_base.select(
            [
                pl.col(symbol_col),
                pl.col("_td_idx").alias("_exit_td_idx"),
                pl.col("_td_idx").alias("_matched_exit_idx"),
                pl.col(open_col).alias("_exit_px"),
            ]
        )
    else:
        if b_col in work.columns:
            work = work.drop([b_col])
        buy_expr = pl.col(price_col).is_finite() & (pl.col(price_col) > 0)
        if "is_suspended" in status_cols:
            buy_expr = buy_expr & (~pl.col("is_suspended").fill_null(False))
        work = work.with_columns(buy_expr.alias(b_col))

        exit_base = bar_ref.filter(~pl.col("is_suspended").fill_null(False)) if "is_suspended" in status_cols else bar_ref
        exit_ref = exit_base.select(
            [
                pl.col(symbol_col),
                pl.col("_td_idx").alias("_exit_td_idx"),
                pl.col("_td_idx").alias("_matched_exit_idx"),
                pl.col(price_col).alias("_exit_px"),
            ]
        )

    # 统一保证右表按 [right_on, by] 排序供 join_asof 使用
    exit_ref = exit_ref.sort(["_exit_td_idx", symbol_col])

    for h in clean_horizons:
        target_col = f"{out_prefix}{h}d"
        if target_col in work.columns:
            work = work.drop([target_col])
        offset = h + 1 if ret_mode == "open_to_open" else h
        entry_px_expr = pl.col("_t1_open") if ret_mode == "open_to_open" else pl.col(price_col)

        work = work.with_columns((pl.col("_td_idx") + offset).cast(pl.Int32).alias("_exit_target"))
        joined = work.join_asof(
            exit_ref,
            left_on="_exit_target",
            right_on="_exit_td_idx",
            by=symbol_col,
            strategy="forward",
            check_sortedness=False,
        ).with_columns(
            pl.when(
                pl.col(b_col)
                & pl.col("_exit_px").is_finite()
                & (pl.col("_exit_px") > 0)
                & pl.col("_matched_exit_idx").is_not_null()
                & ((pl.col("_matched_exit_idx") - pl.col("_exit_target")) <= int(max_exit_suspend_gap))
            )
            .then(pl.col("_exit_px") / entry_px_expr - 1.0)
            .otherwise(None)
            .alias(target_col)
        )
        drop_loop = [c for c in ("_exit_target", "_exit_td_idx", "_matched_exit_idx", "_exit_px") if c in joined.columns]
        work = joined.drop(drop_loop)

    cleanup = [c for c in ("_t1_open", "_t1_susp", "_t1_ow", "_t1_lu") if c in work.columns]
    if cleanup:
        work = work.drop(cleanup)
    return work.sort([symbol_col, date_col])


def compute_strict_ic_decay(
    df: pl.DataFrame,
    factor_col: str,
    horizons: Sequence[int] = DEFAULT_DECAY_HORIZONS,
    *,
    ret_prefix: str = "_o2o_fwd_",
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, float]:
    """基于已挂接的严格前瞻收益列，单趟 Polars 向量化计算多周期平均横截面 RankIC 衰减曲线。"""
    clean_horizons = [int(h) for h in horizons]
    fwd_cols = [f"{ret_prefix}{h}d" for h in clean_horizons]
    missing = [c for c in fwd_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing precomputed forward return columns: {missing}")

    base = df
    if eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))
    if start_date is not None:
        base = base.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        base = base.filter(pl.col(date_col) <= end_date)

    sub = base.select([date_col, factor_col, *fwd_cols]).filter(pl.col(factor_col).is_finite())
    if sub.is_empty():
        return {f"{h}d": 0.0 for h in clean_horizons}

    rank_exprs = [pl.col(factor_col).rank("average").over(date_col).alias("_f_rk")]
    agg_exprs: list[pl.Expr] = []
    for idx, rcol in enumerate(fwd_cols):
        rk_col = f"_r_rk_{idx}"
        ric_col = f"_ric_{idx}"
        rank_exprs.append(
            pl.when(pl.col(rcol).is_finite()).then(pl.col(rcol)).otherwise(None).rank("average").over(date_col).alias(rk_col)
        )
        agg_exprs.append(
            pl.when(pl.col(rk_col).is_not_null().sum() >= int(min_cs_n))
            .then(pl.corr("_f_rk", rk_col, method="pearson"))
            .otherwise(None)
            .alias(ric_col)
        )

    hs = sub.with_columns(rank_exprs).group_by(date_col).agg(agg_exprs)
    out: dict[str, float] = {}
    for idx, h in enumerate(clean_horizons):
        arr = hs.get_column(f"_ric_{idx}").to_numpy().astype(float) if hs.height else np.array([], dtype=float)
        arr = arr[np.isfinite(arr)]
        out[f"{h}d"] = round(float(np.mean(arr)) if len(arr) else 0.0, 4)
    return out


def _compute_all_phase_rank_ic(
    df: pl.DataFrame,
    factor_col: str,
    ret_col: str,
    *,
    holding_days: int = 5,
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
) -> float:
    """轻量单趟计算全相位平均 RankIC（与 `evaluate_factor_cs` 的 `mean_rank_ic` 完全等价）。"""
    if ret_col not in df.columns:
        return 0.0
    base = df
    if eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))
    if start_date is not None:
        base = base.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        base = base.filter(pl.col(date_col) <= end_date)

    sub = (
        base.select([date_col, factor_col, ret_col])
        .filter(pl.col(factor_col).is_finite() & pl.col(ret_col).is_finite())
        .with_columns(
            pl.col(factor_col).rank("average").over(date_col).alias("_f_rk"),
            pl.col(ret_col).rank("average").over(date_col).alias("_r_rk"),
            pl.len().over(date_col).alias("_cs_n"),
        )
        .filter(pl.col("_cs_n") >= int(min_cs_n))
    )
    if sub.is_empty():
        return 0.0

    daily = (
        sub.group_by(date_col)
        .agg(pl.corr("_f_rk", "_r_rk", method="pearson").alias("ric"))
        .sort(date_col)
    )
    rics = daily.get_column("ric").to_numpy().astype(float) if daily.height else np.array([], dtype=float)
    step = max(1, int(holding_days))
    phase_means: list[float] = []
    for offset in range(step):
        ph = rics[offset::step]
        ph = ph[np.isfinite(ph)]
        if len(ph):
            phase_means.append(float(np.mean(ph)))
    return float(np.mean(phase_means)) if phase_means else 0.0


def _compute_strict_ic_decay_both(
    df: pl.DataFrame,
    factor_col: str,
    horizons: Sequence[int] = DEFAULT_DECAY_HORIZONS,
    *,
    o2o_prefix: str = "_o2o_fwd_",
    c2c_prefix: str = "_c2c_fwd_",
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """单趟 Polars 向量化同时计算 `decay_o2o` 与 `decay_c2c`（共享筛选、因子排名与 `group_by(date_col)`）。"""
    clean_horizons = [int(h) for h in horizons]
    o2o_cols = [f"{o2o_prefix}{h}d" for h in clean_horizons]
    c2c_cols = [f"{c2c_prefix}{h}d" for h in clean_horizons]
    missing = [c for c in (*o2o_cols, *c2c_cols) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing precomputed forward return columns: {missing}")

    base = df
    if eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))
    if start_date is not None:
        base = base.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        base = base.filter(pl.col(date_col) <= end_date)

    sub = base.select([date_col, factor_col, *o2o_cols, *c2c_cols]).filter(pl.col(factor_col).is_finite())
    if sub.is_empty():
        empty = {f"{h}d": 0.0 for h in clean_horizons}
        return dict(empty), dict(empty)

    rank_exprs = [pl.col(factor_col).rank("average").over(date_col).alias("_f_rk")]
    agg_exprs: list[pl.Expr] = []
    for tag, cols in (("o", o2o_cols), ("c", c2c_cols)):
        for idx, rcol in enumerate(cols):
            rk_col = f"_r_rk_{tag}_{idx}"
            ric_col = f"_ric_{tag}_{idx}"
            rank_exprs.append(
                pl.when(pl.col(rcol).is_finite())
                .then(pl.col(rcol))
                .otherwise(None)
                .rank("average")
                .over(date_col)
                .alias(rk_col)
            )
            agg_exprs.append(
                pl.when(pl.col(rk_col).is_not_null().sum() >= int(min_cs_n))
                .then(pl.corr("_f_rk", rk_col, method="pearson"))
                .otherwise(None)
                .alias(ric_col)
            )

    hs = sub.with_columns(rank_exprs).group_by(date_col).agg(agg_exprs)
    decay_o2o: dict[str, float] = {}
    decay_c2c: dict[str, float] = {}
    for idx, h in enumerate(clean_horizons):
        arr_o = hs.get_column(f"_ric_o_{idx}").to_numpy().astype(float) if hs.height else np.array([], dtype=float)
        arr_o = arr_o[np.isfinite(arr_o)]
        decay_o2o[f"{h}d"] = round(float(np.mean(arr_o)) if len(arr_o) else 0.0, 4)

        arr_c = hs.get_column(f"_ric_c_{idx}").to_numpy().astype(float) if hs.height else np.array([], dtype=float)
        arr_c = arr_c[np.isfinite(arr_c)]
        decay_c2c[f"{h}d"] = round(float(np.mean(arr_c)) if len(arr_c) else 0.0, 4)
    return decay_o2o, decay_c2c


def precompute_marginal_lag_returns(
    df: pl.DataFrame,
    *,
    ret_1d_col: str = "_o2o_fwd_1d",
    max_lag: int = 20,
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    symbol_col: str = "symbol",
    start_date: date | None = None,
    end_date: date | None = None,
) -> pl.DataFrame | None:
    """一次性预计算并缓存滞后 `k=2..max_lag` 收益表（仅保留合格 `(symbol, _td_idx)` 行），供多因子复用。"""
    if int(max_lag) < 2 or ret_1d_col not in df.columns:
        return None
    work = df if "_td_idx" in df.columns else attach_trade_date_index(df, date_col=date_col)

    elig = work
    if eligible_col in elig.columns:
        elig = elig.filter(pl.col(eligible_col))
    if start_date is not None:
        elig = elig.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        elig = elig.filter(pl.col(date_col) <= end_date)

    elig_keys = elig.select([symbol_col, "_td_idx"]).unique()
    if elig_keys.is_empty():
        return None

    syms_df = elig_keys.select(symbol_col).unique()
    min_td = int(elig_keys.get_column("_td_idx").min())
    max_base_td = int(elig_keys.get_column("_td_idx").max())
    max_work_td = int(work.get_column("_td_idx").max())
    max_td = min(max_work_td, max_base_td + int(max_lag) - 1)

    td_df = pl.DataFrame({"_td_idx": pl.Series(list(range(min_td, max_td + 1)), dtype=pl.Int32)})
    r_sub = (
        work.filter(
            pl.col(ret_1d_col).is_finite() & (pl.col("_td_idx") >= min_td) & (pl.col("_td_idx") <= max_td)
        )
        .select([symbol_col, "_td_idx", pl.col(ret_1d_col).alias("_r1d")])
        .unique(subset=[symbol_col, "_td_idx"], keep="last")
        .join(syms_df, on=symbol_col, how="semi")
    )
    dense = (
        syms_df.join(td_df, how="cross")
        .join(r_sub, on=[symbol_col, "_td_idx"], how="left")
        .sort([symbol_col, "_td_idx"])
    )
    lags = list(range(2, int(max_lag) + 1))
    lag_cols = [f"_r_lag_{k}" for k in lags]
    return (
        dense.with_columns([pl.col("_r1d").shift(-(k - 1)).over(symbol_col).alias(f"_r_lag_{k}") for k in lags])
        .select([symbol_col, "_td_idx", *lag_cols])
        .join(elig_keys, on=[symbol_col, "_td_idx"], how="semi")
    )


def compute_marginal_ic_half_life(
    df: pl.DataFrame,
    factor_col: str,
    *,
    ret_1d_col: str = "_o2o_fwd_1d",
    max_lag: int = 20,
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    symbol_col: str = "symbol",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
    precomputed_lag_df: pl.DataFrame | None = None,
) -> int | None:
    """单趟向量化计算滞后 k=1..max_lag 个交易日的边际单日 RankIC 半衰期（超上限返回 `max_lag+1`）。"""
    work = df if "_td_idx" in df.columns else attach_trade_date_index(df, date_col=date_col)
    if ret_1d_col not in work.columns or int(max_lag) < 1:
        return None

    base = work
    if eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))
    if start_date is not None:
        base = base.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        base = base.filter(pl.col(date_col) <= end_date)

    f_base = (
        base.filter(pl.col(factor_col).is_finite())
        .select([symbol_col, date_col, "_td_idx", factor_col, ret_1d_col])
        .with_columns(pl.col(factor_col).rank("average").over(date_col).alias("_f_rk"))
    )
    if f_base.is_empty():
        return None

    # Lag 1 直接在本表完成，无需任何 join；若首日边际 IC <= 0.005 则提前返回
    hs1 = (
        f_base.filter(pl.col(ret_1d_col).is_finite())
        .with_columns(
            pl.col(ret_1d_col).rank("average").over(date_col).alias("_r_rk_1"),
            pl.len().over(date_col).alias("_cs_n"),
        )
        .filter(pl.col("_cs_n") >= int(min_cs_n))
        .group_by(date_col)
        .agg(pl.corr("_f_rk", "_r_rk_1", method="pearson").alias("ric"))
    )
    arr1 = hs1.get_column("ric").to_numpy().astype(float) if hs1.height else np.array([], dtype=float)
    arr1 = arr1[np.isfinite(arr1)]
    ic_1 = float(np.mean(arr1)) if len(arr1) else None
    if ic_1 is None or ic_1 <= 0.005:
        return None
    if int(max_lag) == 1:
        return 2

    lags = list(range(2, int(max_lag) + 1))
    lag_cols = [f"_r_lag_{k}" for k in lags]
    use_cached = (
        precomputed_lag_df is not None
        and symbol_col in precomputed_lag_df.columns
        and "_td_idx" in precomputed_lag_df.columns
        and all(c in precomputed_lag_df.columns for c in lag_cols)
    )
    if use_cached:
        assert precomputed_lag_df is not None
        dense = precomputed_lag_df.select([symbol_col, "_td_idx", *lag_cols])
    else:
        # 稠密 (symbol, _td_idx) 网格一次性 shift 出 lag=2..max_lag，严格等价于停牌不跳行连接
        syms_df = f_base.select(symbol_col).unique()
        min_td = int(f_base.get_column("_td_idx").min())
        max_base_td = int(f_base.get_column("_td_idx").max())
        max_work_td = int(work.get_column("_td_idx").max())
        max_td = min(max_work_td, max_base_td + int(max_lag) - 1)

        td_df = pl.DataFrame({"_td_idx": pl.Series(list(range(min_td, max_td + 1)), dtype=pl.Int32)})
        r_sub = (
            work.filter(
                pl.col(ret_1d_col).is_finite() & (pl.col("_td_idx") >= min_td) & (pl.col("_td_idx") <= max_td)
            )
            .select([symbol_col, "_td_idx", pl.col(ret_1d_col).alias("_r1d")])
            .unique(subset=[symbol_col, "_td_idx"], keep="last")
            .join(syms_df, on=symbol_col, how="semi")
        )
        dense = (
            syms_df.join(td_df, how="cross")
            .join(r_sub, on=[symbol_col, "_td_idx"], how="left")
            .sort([symbol_col, "_td_idx"])
            .with_columns([pl.col("_r1d").shift(-(k - 1)).over(symbol_col).alias(f"_r_lag_{k}") for k in lags])
            .select([symbol_col, "_td_idx", *lag_cols])
        )

    joined = f_base.select([symbol_col, date_col, "_td_idx", "_f_rk"]).join(
        dense, on=[symbol_col, "_td_idx"], how="inner"
    )
    if joined.is_empty():
        return int(max_lag) + 1

    rk_exprs = [
        pl.when(pl.col(f"_r_lag_{k}").is_finite())
        .then(pl.col(f"_r_lag_{k}"))
        .otherwise(None)
        .rank("average")
        .over(date_col)
        .alias(f"_r_rk_{k}")
        for k in lags
    ]
    agg_exprs = [
        pl.when(pl.col(f"_r_rk_{k}").is_not_null().sum() >= int(min_cs_n))
        .then(pl.corr("_f_rk", f"_r_rk_{k}", method="pearson"))
        .otherwise(None)
        .alias(f"_ric_{k}")
        for k in lags
    ]
    hs = joined.with_columns(rk_exprs).group_by(date_col).agg(agg_exprs)

    for k in lags:
        arr_k = hs.get_column(f"_ric_{k}").to_numpy().astype(float) if hs.height else np.array([], dtype=float)
        arr_k = arr_k[np.isfinite(arr_k)]
        if len(arr_k) and float(np.mean(arr_k)) <= 0.5 * ic_1:
            return k
    return int(max_lag) + 1


def _compute_active_corrs_single_pass(
    df: pl.DataFrame,
    factor_col: str,
    reference_cols: Mapping[str, str] | Sequence[str],
    *,
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    top_k: int = 3,
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
    corr_batch_size: int = 16,
) -> list[list[Any]]:
    """分批向量化计算候选因子与全部现役对照因子的截面 Rank 相关 Top-K（控制并发临时列内存）。"""
    ref_map = (
        dict(reference_cols)
        if isinstance(reference_cols, Mapping)
        else {str(c): str(c) for c in reference_cols}
    )
    items = [(str(lbl), str(col)) for lbl, col in ref_map.items() if col != factor_col and col in df.columns]
    if not items:
        return []

    base = df
    if eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))
    if start_date is not None:
        base = base.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        base = base.filter(pl.col(date_col) <= end_date)

    unique_ref_cols = list(dict.fromkeys(col for _, col in items))
    sub = (
        base.select([date_col, factor_col, *unique_ref_cols])
        .filter(pl.col(factor_col).is_finite())
        .with_columns(pl.col(factor_col).rank("average").over(date_col).alias("_f_rk"))
    )
    if sub.is_empty():
        return []

    batch_n = max(1, int(corr_batch_size))
    col_to_rho: dict[str, float] = {}
    for start_idx in range(0, len(unique_ref_cols), batch_n):
        batch_refs = unique_ref_cols[start_idx : start_idx + batch_n]
        rank_exprs: list[pl.Expr] = []
        agg_exprs: list[pl.Expr] = []
        for idx, rcol in enumerate(batch_refs):
            rk_col = f"_ref_rk_{idx}"
            rho_col = f"_rho_{idx}"
            rank_exprs.append(
                pl.when(pl.col(rcol).is_finite())
                .then(pl.col(rcol))
                .otherwise(None)
                .rank("average")
                .over(date_col)
                .alias(rk_col)
            )
            agg_exprs.append(
                pl.when(pl.col(rk_col).is_not_null().sum() >= int(min_cs_n))
                .then(pl.corr("_f_rk", rk_col, method="pearson"))
                .otherwise(None)
                .alias(rho_col)
            )

        hs = (
            sub.select([date_col, "_f_rk", *batch_refs])
            .with_columns(rank_exprs)
            .group_by(date_col)
            .agg(agg_exprs)
        )
        for idx, rcol in enumerate(batch_refs):
            arr = hs.get_column(f"_rho_{idx}").to_numpy().astype(float) if hs.height else np.array([], dtype=float)
            arr = arr[np.isfinite(arr)]
            if len(arr):
                col_to_rho[rcol] = float(np.mean(arr))

    corrs = [(lbl, col_to_rho[col]) for lbl, col in items if col in col_to_rho]
    corrs.sort(key=lambda item: abs(item[1]), reverse=True)
    return [[lbl, round(val, 4)] for lbl, val in corrs[: int(top_k)]]


def compute_pairwise_rank_corr_matrix(
    panel: pl.DataFrame,
    clean_cols: Sequence[str],
    *,
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[tuple[str, str], float]:
    """按交易日切分 + 掩码 BLAS 矩阵乘计算成对截面 Rank 相关系数（严格等价于成对 `pl.corr`）。"""
    cols = [c for c in dict.fromkeys(clean_cols) if c in panel.columns]
    k = len(cols)
    out: dict[tuple[str, str], float] = {(c, c): 1.0 for c in cols}
    if k < 2:
        return out

    base = panel
    if eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))
    if start_date is not None:
        base = base.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        base = base.filter(pl.col(date_col) <= end_date)
    if base.is_empty():
        return out

    base = base.select([date_col, *cols]).sort(date_col)
    n_rows = base.height
    dt_vals = base.get_column(date_col).to_numpy()
    if n_rows == 0:
        return out

    # 逐列计算当日截面平均秩，避免 Polars 同时持有 K 个排名中间列
    rank_mat = np.empty((n_rows, k), dtype=np.float64)
    for idx, col in enumerate(cols):
        rk_series = (
            base.select(
                [
                    pl.col(date_col),
                    pl.when(pl.col(col).is_finite())
                    .then(pl.col(col))
                    .otherwise(None)
                    .rank("average")
                    .over(date_col)
                    .alias("_rk"),
                ]
            )
            .get_column("_rk")
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        rank_mat[:, idx] = rk_series

    change_idx = np.flatnonzero(dt_vals[1:] != dt_vals[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n_rows]))

    rho_sum = np.zeros((k, k), dtype=np.float64)
    rho_cnt = np.zeros((k, k), dtype=np.int64)
    min_n = float(min_cs_n)

    for s, e in zip(starts, ends):
        if (e - s) < min_cs_n:
            continue
        x = rank_mat[s:e, :]
        mask = np.isfinite(x).astype(np.float64)
        cnt_col = mask.sum(axis=0)
        x0 = np.where(mask > 0.5, x, 0.0)
        mu_col = np.divide(x0.sum(axis=0), cnt_col, out=np.zeros(k, dtype=np.float64), where=cnt_col > 0.0)
        xc = np.where(mask > 0.5, x - mu_col, 0.0)

        c_mat = mask.T @ mask
        sx = xc.T @ mask
        sxx = (xc * xc).T @ mask
        sxy = xc.T @ xc

        num = c_mat * sxy - sx * sx.T
        var_x = np.maximum(0.0, c_mat * sxx - sx * sx)
        den = np.sqrt(var_x * var_x.T)
        valid = (c_mat >= min_n) & (den > 1e-12)
        rho_t = np.divide(num, den, out=np.zeros_like(num), where=valid)
        rho_t = np.clip(rho_t, -1.0, 1.0)

        rho_sum += np.where(valid, rho_t, 0.0)
        rho_cnt += valid.astype(np.int64)

    del rank_mat
    mean_rho = np.divide(rho_sum, rho_cnt, out=np.zeros((k, k), dtype=np.float64), where=rho_cnt > 0)
    for i in range(k):
        ci = cols[i]
        for j in range(i + 1, k):
            cj = cols[j]
            val = round(float(mean_rho[i, j]), 4)
            out[(ci, cj)] = val
            out[(cj, ci)] = val
    return out


def extract_pure_eval_kwargs(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """从统一实验配置字典提取 `evaluate_factor_pure` 共享参数（消除多处重复解包与默认值漂移）。"""
    pe = cfg.get("pure_eval") or {}
    return {
        "holding_days": int(pe.get("holding_days", 5)),
        "n_quantiles": int(pe.get("n_quantiles", 10)),
        "decay_horizons": tuple(int(x) for x in (pe.get("decay_horizons") or DEFAULT_DECAY_HORIZONS)),
        "one_way_cost": float(pe.get("one_way_cost", 0.0015)),
        "min_coverage": float(pe.get("min_coverage", 0.85)),
        "core_min_o2o_ric": float(pe.get("core_min_o2o_ric", 0.020)),
        "core_min_mono": float(pe.get("core_min_mono", 0.50)),
        "core_min_long_ex": float(pe.get("core_min_long_ex", 0.0)),
        "core_min_q10_minus_q5": (
            float(pe["core_min_q10_minus_q5"]) if pe.get("core_min_q10_minus_q5") is not None else None
        ),
        "satellite_min_o2o_ric": float(pe.get("satellite_min_o2o_ric", 0.012)),
        "corr_warn_threshold": pe.get("corr_warn_threshold", pe.get("max_pool_corr", 0.70)),
        "min_retention": float(pe.get("min_retention", 0.60)),
        "min_pos_ric_years": int(pe.get("min_pos_ric_years", 0)),
        "half_life_max_lag": int(pe.get("half_life_max_lag", 20)),
        "core_require_net_long_pos": bool(pe.get("core_require_net_long_pos", True)),
        "core_require_worst_phase_pos": bool(pe.get("core_require_worst_phase_pos", True)),
        "min_cs_n": int(pe.get("min_cs_n", 30)),
    }


def _classify_pure_tier(
    *,
    coverage_rate: float,
    o2o_ric: float,
    retention: float,
    long_ex_ann: float,
    net_long_ex_ann: float = 0.0,
    worst_phase_o2o_ric: float = 0.0,
    monotonicity: float,
    pos_ric_years: int,
    n_years: int,
    max_abs_corr: float,
    min_coverage: float,
    core_min_o2o_ric: float,
    core_min_mono: float = 0.50,
    core_min_long_ex: float = 0.0,
    core_min_q10_minus_q5: float | None = None,
    q10_minus_q5: float | None = None,
    top_half_spread: float | None = None,
    long_share: float | None = None,
    satellite_min_o2o_ric: float = 0.012,
    min_retention: float = 0.60,
    min_pos_ric_years: int = 0,
    corr_warn_threshold: float | None = 0.70,
    core_require_net_long_pos: bool = True,
    core_require_worst_phase_pos: bool = True,
) -> tuple[str, list[str]]:
    """按纯净单因子 v2.2 标准给出分级评级（CORE / SATELLITE / WATCH / FAIL）。

    相关性、年度正 IC、Q10 头部倒挂与空头驱动占比仅作诊断标记；
    `CORE` 额外要求 `long_ex_ann >= core_min_long_ex` 与 `Q10 - Q5 >= core_min_q10_minus_q5`，
    未达标但 `long_ex_ann > 0` 的高 IC 空头排雷因子保留在 `SATELLITE`。
    """
    flags: list[str] = []
    g1_cov = coverage_rate >= float(min_coverage)
    if not g1_cov:
        flags.append(f"G1_cov<{min_coverage:.0%}")

    sign_inverted = o2o_ric < -0.005
    if sign_inverted:
        flags.append("G2_sign_inverted")

    g_ret = retention >= float(min_retention)
    if not g_ret:
        flags.append(f"G2_ret<{min_retention:.0%}")

    g_long = long_ex_ann > 0.0
    if not g_long:
        flags.append("G3_neg_long")

    g_core_long = long_ex_ann >= float(core_min_long_ex)
    if g_long and not g_core_long:
        flags.append(f"G3_long<{float(core_min_long_ex):.1%}")

    g_q10_q5 = (
        True
        if (core_min_q10_minus_q5 is None or q10_minus_q5 is None)
        else (float(q10_minus_q5) >= float(core_min_q10_minus_q5))
    )
    if not g_q10_q5:
        flags.append("G3_q10<q5")

    net_pos = net_long_ex_ann > 0.0
    if not net_pos:
        flags.append("G3_neg_net_long" if core_require_net_long_pos else "INFO_neg_net_long")
    g_net_long = net_pos if core_require_net_long_pos else True

    worst_phase_pos = worst_phase_o2o_ric > 0.0
    if not worst_phase_pos:
        flags.append("G3_neg_worst_phase" if core_require_worst_phase_pos else "INFO_neg_worst_phase")
    g_worst_phase = worst_phase_pos if core_require_worst_phase_pos else True

    req_years = int(min_pos_ric_years)
    g_yr = True if req_years <= 0 else (n_years > 0 and pos_ric_years >= req_years)
    if not g_yr:
        flags.append(f"G3_yr<{req_years}/{n_years}")

    if corr_warn_threshold is not None and max_abs_corr >= float(corr_warn_threshold):
        flags.append(f"INFO_corr>={corr_warn_threshold:.2f}")
    if top_half_spread is not None and float(top_half_spread) < 0.0:
        flags.append("INFO_q10_inversion")
    if long_share is not None and float(long_share) < 0.20:
        flags.append("INFO_short_driven")

    if (
        g1_cov
        and not sign_inverted
        and g_ret
        and g_long
        and g_core_long
        and g_q10_q5
        and g_net_long
        and g_worst_phase
        and g_yr
        and o2o_ric >= float(core_min_o2o_ric)
        and monotonicity >= float(core_min_mono)
    ):
        return "CORE", (flags or ["ALL_PASS"])

    if (
        g1_cov
        and not sign_inverted
        and g_ret
        and g_long
        and g_yr
        and o2o_ric >= float(satellite_min_o2o_ric)
    ):
        return "SATELLITE", (flags or ["SAT_ALPHA"])

    if g1_cov and abs(o2o_ric) >= 0.010 and (g_long or sign_inverted):
        return "WATCH", (flags or ["WATCH_STRENGTH"])

    return "FAIL", (flags or ["WEAK_OR_UNSTABLE"])


def evaluate_factor_pure(
    panel: pl.DataFrame,
    factor_col: str,
    *,
    eligible_col: str = "eligible_pool",
    holding_days: int = 5,
    n_quantiles: int = 10,
    decay_horizons: Sequence[int] = DEFAULT_DECAY_HORIZONS,
    ref_cols: Mapping[str, str] | Sequence[str] | None = None,
    one_way_cost: float = 0.0015,
    min_coverage: float = 0.85,
    core_min_o2o_ric: float = 0.020,
    core_min_mono: float = 0.50,
    core_min_long_ex: float = 0.0,
    core_min_q10_minus_q5: float | None = None,
    satellite_min_o2o_ric: float = 0.012,
    satellite_max_corr: float | None = None,
    max_pool_corr: float | None = None,
    corr_warn_threshold: float | None = 0.70,
    min_retention: float = 0.60,
    min_pos_ric_years: int = 0,
    half_life_max_lag: int = 20,
    core_require_net_long_pos: bool = True,
    core_require_worst_phase_pos: bool = True,
    start_date: date | None = None,
    end_date: date | None = None,
    min_cs_n: int = 30,
    date_col: str = "dt",
    symbol_col: str = "symbol",
    precomputed_lag_df: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """执行纯净单因子 v2.2 体检（含扣费净超额、最差相位与 IC 衰减持久比/半衰期，保留零相关性淘汰）。"""
    del satellite_max_corr, max_pool_corr  # 保留参数签名兼容旧调用方，相关性仅记录不淘汰
    h = int(holding_days)
    all_horizons = sorted({int(x) for x in decay_horizons} | {h, 1})
    o2o_col = f"_o2o_fwd_{h}d"
    c2c_col = f"_c2c_fwd_{h}d"

    work = panel
    if o2o_col not in work.columns or "_o2o_fwd_1d" not in work.columns or any(f"_o2o_fwd_{k}d" not in work.columns for k in decay_horizons):
        work = attach_strict_forward_returns(work, all_horizons, ret_mode="open_to_open", date_col=date_col, symbol_col=symbol_col)
    if c2c_col not in work.columns or any(f"_c2c_fwd_{k}d" not in work.columns for k in decay_horizons):
        work = attach_strict_forward_returns(work, all_horizons, ret_mode="close_to_close", date_col=date_col, symbol_col=symbol_col)

    periods = [PeriodSlice("IS", start_date, end_date)]
    pri = evaluate_factor_cs(
        work,
        factor_col=factor_col,
        ret_col=o2o_col,
        date_col=date_col,
        symbol_col=symbol_col,
        n_quantiles=n_quantiles,
        tradable_only=True,
        eligible_col=eligible_col,
        periods=periods,
        holding_days=h,
        ret_mode=None,
        min_cs_n=min_cs_n,
        one_way_cost=float(one_way_cost),
        top_n=None,
    )["IS"]

    # C2C 仅需全相位平均 RankIC 用作留存基准，跳过完整分组/换手/年度统计
    c2c_ric = _compute_all_phase_rank_ic(
        work,
        factor_col=factor_col,
        ret_col=c2c_col,
        holding_days=h,
        eligible_col=eligible_col,
        date_col=date_col,
        min_cs_n=min_cs_n,
        start_date=start_date,
        end_date=end_date,
    )

    decay_o2o, decay_c2c = _compute_strict_ic_decay_both(
        work,
        factor_col,
        decay_horizons,
        o2o_prefix="_o2o_fwd_",
        c2c_prefix="_c2c_fwd_",
        eligible_col=eligible_col,
        date_col=date_col,
        min_cs_n=min_cs_n,
        start_date=start_date,
        end_date=end_date,
    )

    corrs: list[list[Any]] = []
    if ref_cols:
        corrs = _compute_active_corrs_single_pass(
            work,
            factor_col=factor_col,
            reference_cols=ref_cols,
            eligible_col=eligible_col,
            date_col=date_col,
            top_k=3,
            min_cs_n=min_cs_n,
            start_date=start_date,
            end_date=end_date,
        )

    coverage_rate = float(pri.get("coverage_rate") or 0.0)
    o2o_pearson_ic = float(pri.get("mean_ic") or 0.0)
    o2o_ric = float(pri.get("mean_rank_ic") or 0.0)
    retention = (o2o_ric / c2c_ric) if c2c_ric > 0.005 else (1.0 if o2o_ric > 0.0 else 0.0)
    o2o_ricir_ann = float(pri.get("rank_icir") or 0.0) * math.sqrt(252.0 / max(1, h))
    long_ex = float(pri.get("long_excess_ann_ret") or 0.0)
    net_long_ex = float(pri.get("net_long_excess_ann_ret") or 0.0)
    short_ex = float(pri.get("short_excess_ann_ret") or 0.0)
    ls_ann = float(pri.get("ls_ann_ret") or 0.0)
    mono = float(pri.get("monotonicity") or 0.0)
    worst_phase_ric = float(pri["worst_phase_rank_ic"]) if pri.get("worst_phase_rank_ic") is not None else o2o_ric

    yearly_raw = pri.get("yearly") or {}
    yearly_ric = {yr: round(float(v.get("mean_rank_ic") or 0.0), 4) for yr, v in sorted(yearly_raw.items())}
    yearly_net_lex = {
        yr: round(float(v.get("net_long_excess_ann_ret") or 0.0), 4) for yr, v in sorted(yearly_raw.items())
    }
    n_years = len(yearly_ric)
    pos_ric_years = sum(1 for val in yearly_ric.values() if val > 0.0)

    max_abs_corr = max((abs(float(item[1])) for item in corrs), default=0.0)
    best_h = max(decay_o2o.items(), key=lambda kv: abs(kv[1]))[0] if decay_o2o else f"{h}d"
    ic_5d = decay_o2o.get("5d")
    ic_20d = decay_o2o.get("20d")
    ic_persist_20_5 = (
        round(float(ic_20d) / float(ic_5d), 3)
        if (ic_5d is not None and ic_20d is not None and float(ic_5d) > 0.005)
        else None
    )

    q_rets = {k: round(float(v), 4) for k, v in (pri.get("quantiles_ann_ret") or {}).items()}
    diag = compute_long_side_diagnostics(
        {
            "o2o_rank_ic": o2o_ric,
            "o2o_rank_icir": o2o_ricir_ann,
            "long_excess_ann_ret": long_ex,
            "short_excess_ann_ret": short_ex,
            "quantiles_ann_ret": q_rets,
            "decay_o2o": decay_o2o,
        },
        holding_days=h,
    )
    tier, flags = _classify_pure_tier(
        coverage_rate=coverage_rate,
        o2o_ric=o2o_ric,
        retention=retention,
        long_ex_ann=long_ex,
        net_long_ex_ann=net_long_ex,
        worst_phase_o2o_ric=worst_phase_ric,
        monotonicity=mono,
        pos_ric_years=pos_ric_years,
        n_years=n_years,
        max_abs_corr=max_abs_corr,
        min_coverage=min_coverage,
        core_min_o2o_ric=core_min_o2o_ric,
        core_min_mono=core_min_mono,
        core_min_long_ex=core_min_long_ex,
        core_min_q10_minus_q5=core_min_q10_minus_q5,
        q10_minus_q5=diag["q10_minus_q5"],
        top_half_spread=diag["top_half_spread"],
        long_share=diag["long_share"],
        satellite_min_o2o_ric=satellite_min_o2o_ric,
        min_retention=min_retention,
        min_pos_ric_years=min_pos_ric_years,
        corr_warn_threshold=corr_warn_threshold,
        core_require_net_long_pos=core_require_net_long_pos,
        core_require_worst_phase_pos=core_require_worst_phase_pos,
    )
    # 仅对非 FAIL 因子（CORE / SATELLITE / WATCH）计算边际 IC 半衰期，淘汰候选直接跳过
    ic_half_life_d: int | None = None
    if tier != "FAIL":
        ic_half_life_d = compute_marginal_ic_half_life(
            work,
            factor_col,
            ret_1d_col="_o2o_fwd_1d",
            max_lag=int(half_life_max_lag),
            eligible_col=eligible_col,
            date_col=date_col,
            symbol_col=symbol_col,
            min_cs_n=min_cs_n,
            start_date=start_date,
            end_date=end_date,
            precomputed_lag_df=precomputed_lag_df,
        )
    return {
        "factor_col": factor_col,
        "tier": tier,
        "flags": flags,
        "coverage_rate": round(coverage_rate, 4),
        "avg_cs_n": round(float(pri.get("avg_cs_n") or 0.0), 1),
        "n_phases": int(pri.get("n_phases") or 0),
        "one_way_cost": round(float(one_way_cost), 5),
        "o2o_pearson_ic": round(o2o_pearson_ic, 4),
        "o2o_rank_ic": round(o2o_ric, 4),
        "c2c_rank_ic": round(c2c_ric, 4),
        "retention": round(retention, 4),
        "o2o_rank_icir": round(o2o_ricir_ann, 3),
        "o2o_pos_rate": round(float(pri.get("rank_ic_pos_rate") or 0.0), 4),
        "worst_phase_o2o_ric": round(worst_phase_ric, 4),
        "sign_inverted": bool(o2o_ric < -0.005),
        "monotonicity": round(mono, 4),
        "long_excess_ann_ret": round(long_ex, 4),
        "net_long_excess_ann_ret": round(net_long_ex, 4),
        "short_excess_ann_ret": round(short_ex, 4),
        "ls_ann_ret": round(ls_ann, 4),
        "quantiles_ann_ret": q_rets,
        "q_top_turnover": round(float(pri.get("top_turnover") or 0.0), 4),
        "factor_autocorr": round(float(pri.get("factor_autocorr") or 0.0), 4),
        "yearly_rank_ic": yearly_ric,
        "yearly_net_long_ex": yearly_net_lex,
        "pos_ric_years": pos_ric_years,
        "n_years": n_years,
        "decay_o2o": decay_o2o,
        "decay_c2c": decay_c2c,
        "best_horizon_o2o": best_h,
        "ic_persist_20_5": ic_persist_20_5,
        "ic_half_life_d": ic_half_life_d,
        "active_corrs": corrs,
        "max_abs_active_corr": round(max_abs_corr, 4),
    }


def render_pure_audit_md(
    *,
    run_id: str,
    cfg: Mapping[str, Any],
    data_stats: Mapping[str, Any],
    baselines: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    pairwise_corrs: Mapping[str, Sequence[Sequence[Any]]],
    elapsed_s: float,
) -> str:
    """渲染纯净单因子 IS 体检报告（Markdown）。"""
    win = cfg.get("window") or {}
    prep = cfg.get("preprocess") or {}
    pe = cfg.get("pure_eval") or {}
    horizons = pe.get("decay_horizons") or list(DEFAULT_DECAY_HORIZONS)
    h_headers = " | ".join(f"{h}d" for h in horizons)
    h_sep = " | ".join("---:" for _ in horizons)

    lines = [
        f"# AutoFactor 纯净单因子 IS 体检报告（`{run_id}`）",
        "",
        f"- **实验配置**：`{cfg.get('experiment', '-')}` | 标的池：`{(cfg.get('universe') or {}).get('index_code', '-')}`",
        f"- **严格 IS 窗口**：`{win.get('start_date')} ~ {win.get('is_end')}`（实际加载最大日期 `{data_stats.get('max_dt')}`，`2026+ OOS` 物理隔离未加载）",
        f"- **清洗与预处理**：PIT 成分股 + PIT 非 ST（`is_st==0`）+ 剔停牌/一字板 + 连续交易日 `_td_idx` 拦截 T+1 停牌跳行 → 5x MAD → **`{prep.get('industry_col')}` + `{prep.get('size_col')}` FWL OLS** → Z-Score",
        f"- **数据湖覆盖核验**：中证 1000 IS 合格样本日均 `{data_stats.get('avg_elig_daily', 0):.1f}` 只 | "
        f"申万一级非 Unknown 匹配率 `{data_stats.get('sw_matched_rate', 0):.2%}`（`{data_stats.get('sw_nunique', 0)}` 个行业）| "
        f"`log_circ_mv` 有效率 `{data_stats.get('mv_valid_rate', 0):.2%}` | 总耗时 `{elapsed_s:.2f}s`",
        f"- **评测口径**：`n_quantiles={pe.get('n_quantiles', 10)}` | 主裁判 `open_to_open`（`{pe.get('holding_days', 5)}d` 全相位）| 单边成本 `{float(pe.get('one_way_cost', 0.0015))*100:.2f}%`（v2.2 A股纯多头：`CORE` 要求 `LongEx >= +{float(pe.get('core_min_long_ex', 0.0))*100:.1f}%` 且 `Q10 >= Q5`；零相关性淘汰）",
        "",
        "## 一、现役基准因子对照（同一把新尺子）",
        "",
        "| 因子 | 5d Pearson | 1d O2O RIC | 5d O2O RIC | C2C RIC | 留存率 | 年化(单期) ICIR | 单调性(10组) | 毛多头 LongEx | 净多头 NetLEx | 空头 ShortEx | Q10-Q5 | TopSpread | LongShare | 最差相位 | Q10 换手 | 峰值周期 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    h_days = int(pe.get("holding_days", 5))
    for b in baselines:
        bd = compute_long_side_diagnostics(b, holding_days=h_days)
        p_ic = f"{float(b['o2o_pearson_ic']):+.4f}" if b.get("o2o_pearson_ic") is not None else "-"
        r1d = f"{bd['o2o_rank_ic_1d']:+.4f}" if bd["o2o_rank_ic_1d"] is not None else "-"
        q10_5 = f"{bd['q10_minus_q5']*100:+.2f}%" if bd["q10_minus_q5"] is not None else "-"
        tspr = f"{bd['top_half_spread']*100:+.2f}%" if bd["top_half_spread"] is not None else "-"
        lsh = f"{bd['long_share']*100:.0f}%" if bd["long_share"] is not None else "-"
        lines.append(
            f"| `{b['name']}` | {p_ic} | {r1d} | {b['o2o_rank_ic']:+.4f} | {b['c2c_rank_ic']:+.4f} | "
            f"{b['retention']*100:.1f}% | {b['o2o_rank_icir']:.2f} ({bd['o2o_rank_icir_period']:.3f}) | {b['monotonicity']:.3f} | "
            f"{b['long_excess_ann_ret']*100:+.2f}% | {b['net_long_excess_ann_ret']*100:+.2f}% | "
            f"{b['short_excess_ann_ret']*100:+.2f}% | {q10_5} | {tspr} | {lsh} | "
            f"{b['worst_phase_o2o_ric']:+.4f} | {b['q_top_turnover']*100:.1f}% | `{b['best_horizon_o2o']}` |"
        )

    lines.extend(
        [
            "",
            "## 二、候选因子纯净 v2.2 体检总表（按原始 O2O RankIC 降序）",
            "",
            "| 评级 | 因子名 | 5d Pearson | 1d O2O RIC | 5d O2O RIC | C2C RIC | 留存 | 年化(单期) ICIR | 单调性 | 毛多头 LongEx | 净多头 NetLEx | 空头 ShortEx | Q10-Q5 | TopSpread | LongShare | 最差相位 | Q10 换手 | 年正RIC | 现役最大相关 | 诊断标记 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|---|",
        ]
    )
    for r in rows:
        corrs = r.get("active_corrs") or []
        c_top = f"`{corrs[0][0]}`:{corrs[0][1]:+.3f}" if corrs else "-"
        rd = compute_long_side_diagnostics(r, holding_days=h_days)
        p_ic = f"{float(r['o2o_pearson_ic']):+.4f}" if r.get("o2o_pearson_ic") is not None else "-"
        r1d = f"{rd['o2o_rank_ic_1d']:+.4f}" if rd["o2o_rank_ic_1d"] is not None else "-"
        q10_5 = f"{rd['q10_minus_q5']*100:+.2f}%" if rd["q10_minus_q5"] is not None else "-"
        tspr = f"{rd['top_half_spread']*100:+.2f}%" if rd["top_half_spread"] is not None else "-"
        lsh = f"{rd['long_share']*100:.0f}%" if rd["long_share"] is not None else "-"
        lines.append(
            f"| **{r['tier']}** | `{r['name']}` | {p_ic} | {r1d} | {r['o2o_rank_ic']:+.4f} | {r['c2c_rank_ic']:+.4f} | "
            f"{r['retention']*100:.1f}% | {r['o2o_rank_icir']:.2f} ({rd['o2o_rank_icir_period']:.3f}) | {r['monotonicity']:+.3f} | "
            f"{r['long_excess_ann_ret']*100:+.2f}% | {r['net_long_excess_ann_ret']*100:+.2f}% | "
            f"{r['short_excess_ann_ret']*100:+.2f}% | {q10_5} | {tspr} | {lsh} | "
            f"{r['worst_phase_o2o_ric']:+.4f} | {r['q_top_turnover']*100:.1f}% | "
            f"{r['pos_ric_years']}/{r['n_years']} | {c_top} | {', '.join(r['flags'])} |"
        )

    lines.extend(
        [
            "",
            "## 三、多周期 O2O RankIC 衰减谱（1d ~ 20d 含 15d）",
            "",
            f"| 因子名 | 峰值周期 | 持久比(20/5) | 半衰期(d) | {h_headers} |",
            f"|---|---|---:|---:|{h_sep}|",
        ]
    )
    hl_max_lag = int(pe.get("half_life_max_lag", 20))
    for item in [*baselines, *rows]:
        dmap = item.get("decay_o2o") or {}
        vals = " | ".join(f"{float(dmap.get(f'{h}d', 0.0)):+.4f}" for h in horizons)
        p20_5 = item.get("ic_persist_20_5")
        hl = item.get("ic_half_life_d")
        p_str = f"{float(p20_5):.2f}x" if p20_5 is not None else "-"
        hl_str = format_half_life(hl, max_lag=hl_max_lag)
        lines.append(f"| `{item['name']}` | `{item.get('best_horizon_o2o', '-')}` | {p_str} | {hl_str} | {vals} |")

    lines.extend(
        [
            "",
            "## 四、10 分组（Q1~Q10）年化收益剖面",
            "",
            "| 因子名 | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Q9 | Q10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for item in [*baselines, *rows]:
        qm = item.get("quantiles_ann_ret") or {}
        q_cells = " | ".join(f"{float(qm.get(f'Q{qi}', 0.0))*100:+.1f}%" for qi in range(1, 11))
        lines.append(f"| `{item['name']}` | {q_cells} |")

    if pairwise_corrs:
        lines.extend(["", "## 五、非 FAIL 因子双中性后池内 Top-3 相关性", ""])
        for name, pairs in pairwise_corrs.items():
            p_str = ", ".join(f"`{k}`:{v:+.3f}" for k, v in pairs)
            lines.append(f"- `{name}`: {p_str}")

    lines.append("")
    return "\n".join(lines)


def audit_run_pure(
    *,
    cfg: Mapping[str, Any],
    run_dir: Path | str,
    out_path: Path | str | None = None,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """加载 IS 面板，对 `trajectory.jsonl` 中 IS 初筛通过因子执行纯净 4 步体检并落盘报告。"""
    t0 = time.perf_counter()
    rdir = Path(run_dir)
    traj_path = rdir / "trajectory.jsonl"
    if not traj_path.exists():
        raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

    records = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = [r for r in records if r.get("passed")]
    if not passed:
        raise ValueError(f"No IS-passed factors found in {traj_path}")

    win = cfg.get("window") or {}
    prep = cfg.get("preprocess") or {}
    pe = cfg.get("pure_eval") or {}

    start_dt = date.fromisoformat(str(win["start_date"]))
    is_end_dt = date.fromisoformat(str(win["is_end"]))
    holding_days = int(pe.get("holding_days", 5))
    n_quantiles = int(pe.get("n_quantiles", 10))
    decay_horizons = [int(x) for x in (pe.get("decay_horizons") or DEFAULT_DECAY_HORIZONS)]
    all_horizons = sorted(set(decay_horizons) | {holding_days, 1})

    resolved_data_root = data_root if data_root is not None else os.environ.get("QUANT_DATA_ROOT", "data/raw")
    panel = load_is_panel(cfg, data_root=resolved_data_root)
    max_dt = panel.get_column("dt").max()
    if max_dt is not None and max_dt > is_end_dt:
        raise AssertionError(f"OOS leaked into IS panel: max_dt={max_dt} > is_end={is_end_dt}")

    cands = {str(r["factor_name"]): str(r["expr"]) for r in passed}
    panel = compile_and_eval_batch(panel, cands, allow_min_k=bool((cfg.get("dsl") or {}).get("allow_min_k", False)))
    panel = panel.sort(["symbol", "dt"])
    panel = factor_rev_20d(panel)
    panel = factor_amt_ratio_20d(panel)

    panel = panel.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= is_end_dt))
    elig_col = "eligible_pool" if "eligible_pool" in panel.columns else "tradable"

    # 统计数据湖覆盖核验指标
    elig_sub = panel.filter(pl.col(elig_col))
    avg_elig_daily = float(elig_sub.group_by("dt").len().get_column("len").mean() or 0.0) if elig_sub.height else 0.0
    sw_col = prep.get("industry_col")
    size_col = prep.get("size_col")
    sw_matched_rate = (
        float(elig_sub.filter(pl.col(sw_col).is_not_null() & (pl.col(sw_col) != "Unknown")).height / elig_sub.height)
        if sw_col and sw_col in elig_sub.columns and elig_sub.height
        else 0.0
    )
    sw_nunique = (
        int(elig_sub.filter(pl.col(sw_col) != "Unknown").select(sw_col).n_unique())
        if sw_col and sw_col in elig_sub.columns and elig_sub.height
        else 0
    )
    mv_valid_rate = (
        float(elig_sub.filter(pl.col(size_col).is_finite()).height / elig_sub.height)
        if size_col and size_col in elig_sub.columns and elig_sub.height
        else 0.0
    )
    data_stats = {
        "max_dt": max_dt.isoformat() if max_dt else "-",
        "avg_elig_daily": avg_elig_daily,
        "sw_matched_rate": sw_matched_rate,
        "sw_nunique": sw_nunique,
        "mv_valid_rate": mv_valid_rate,
    }

    # 统一在合格池截面内预处理基线与候选因子
    ref_names = ["rev_20d", "amt_ratio_20d"]
    for name in [*ref_names, *cands.keys()]:
        panel = preprocess_in_pool(
            panel,
            factor_col=name,
            eligible_col=elig_col,
            out_col=f"{name}_clean",
            n_mad=float(prep.get("n_mad", 5.0)),
            industry_col=sw_col,
            size_col=size_col,
            min_ind_count=int(prep.get("min_ind_count", 5)),
            date_col="dt",
        )

    # 预先挂接全周期严格前瞻收益列（一次计算，14 因子复用）
    panel = attach_strict_forward_returns(panel, all_horizons, ret_mode="open_to_open")
    panel = attach_strict_forward_returns(panel, all_horizons, ret_mode="close_to_close")

    ref_cols = {rn: f"{rn}_clean" for rn in ref_names}

    pe_kw = extract_pure_eval_kwargs(cfg)
    hl_max_lag = int(pe_kw["half_life_max_lag"])
    lag_df = precompute_marginal_lag_returns(
        panel,
        ret_1d_col="_o2o_fwd_1d",
        max_lag=hl_max_lag,
        eligible_col=elig_col,
        date_col="dt",
        symbol_col="symbol",
        start_date=start_dt,
        end_date=is_end_dt,
    )

    def _eval_one(name: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        res = evaluate_factor_pure(
            panel,
            factor_col=f"{name}_clean",
            eligible_col=elig_col,
            ref_cols=ref_cols if name not in ref_names else {k: v for k, v in ref_cols.items() if k != name},
            start_date=start_dt,
            end_date=is_end_dt,
            precomputed_lag_df=lag_df,
            **pe_kw,
        )
        res["name"] = name
        if extra:
            res.update(extra)
        return res

    try:
        baselines = [_eval_one(rn) for rn in ref_names]
        cand_rows = [_eval_one(r["factor_name"], {"expr": r.get("expr"), "round_id": r.get("round_id")}) for r in passed]
    finally:
        del lag_df
    cand_rows.sort(key=lambda x: x["o2o_rank_ic"], reverse=True)

    survivors = [r["name"] for r in cand_rows if r["tier"] != "FAIL"]
    pairwise: dict[str, list[list[Any]]] = {}
    if len(survivors) >= 2:
        surv_cols = [f"{s}_clean" for s in survivors]
        col_to_name = {f"{s}_clean": s for s in survivors}
        raw_corr = compute_pairwise_rank_corr_matrix(
            panel,
            surv_cols,
            eligible_col=elig_col,
            date_col="dt",
            min_cs_n=int(pe_kw["min_cs_n"]),
            start_date=start_dt,
            end_date=is_end_dt,
        )
        for s in survivors:
            cs = f"{s}_clean"
            pairs = [
                (col_to_name[co], float(raw_corr[(cs, co)]))
                for co in surv_cols
                if co != cs and (cs, co) in raw_corr
            ]
            pairs.sort(key=lambda item: abs(item[1]), reverse=True)
            pairwise[s] = [[lbl, round(val, 4)] for lbl, val in pairs[:3]]

    elapsed_s = time.perf_counter() - t0
    report_md = render_pure_audit_md(
        run_id=rdir.name,
        cfg=cfg,
        data_stats=data_stats,
        baselines=baselines,
        rows=cand_rows,
        pairwise_corrs=pairwise,
        elapsed_s=elapsed_s,
    )
    target_out = Path(out_path) if out_path else (rdir / "pure_eval_is_audit.md")
    atomic_write_text(target_out, report_md)

    return {
        "run_id": rdir.name,
        "out_path": str(target_out),
        "data_stats": data_stats,
        "baselines": baselines,
        "rows": cand_rows,
        "pairwise_corrs": pairwise,
        "elapsed_s": round(elapsed_s, 2),
    }


def prepare_pure_eval_panel(
    panel: pl.DataFrame,
    cfg: Mapping[str, Any],
    *,
    ref_names: Sequence[str] = ("rev_20d", "amt_ratio_20d"),
) -> tuple[pl.DataFrame, dict[str, str]]:
    """一次性预处理纯净单因子批测底座（保留预热期行供后续轮次 `ts_*` 使用，同时锁死 IS 合格掩码）。"""
    win = cfg.get("window") or {}
    prep = cfg.get("preprocess") or {}
    pe = cfg.get("pure_eval") or {}

    start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else panel.get_column("dt").min()
    is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else panel.get_column("dt").max()
    actual_max = panel.get_column("dt").max()
    if is_end_dt is not None and actual_max is not None and actual_max > is_end_dt:
        raise AssertionError(f"OOS leaked into pure_eval panel: max_dt={actual_max} > is_end={is_end_dt}")

    work = panel.sort(["symbol", "dt"])
    if "rev_20d" in ref_names and "rev_20d" not in work.columns:
        work = factor_rev_20d(work)
    if "amt_ratio_20d" in ref_names and "amt_ratio_20d" not in work.columns:
        work = factor_amt_ratio_20d(work)

    base_elig = "eligible_pool" if "eligible_pool" in work.columns else ("tradable" if "tradable" in work.columns else None)
    elig_expr = pl.col(base_elig) if base_elig else pl.lit(True)
    if start_dt is not None:
        elig_expr = elig_expr & (pl.col("dt") >= start_dt)
    if is_end_dt is not None:
        elig_expr = elig_expr & (pl.col("dt") <= is_end_dt)
    work = work.with_columns(elig_expr.alias("_eligible_is"))

    ind_raw = prep.get("industry_col")
    size_raw = prep.get("size_col")
    ind_col = str(ind_raw) if ind_raw and str(ind_raw) in work.columns else None
    size_col = str(size_raw) if size_raw and str(size_raw) in work.columns else None
    n_mad = float(prep.get("n_mad", 5.0))
    min_ind = int(prep.get("min_ind_count", 5))

    ref_cols: dict[str, str] = {}
    for rn in ref_names:
        if rn not in work.columns:
            continue
        clean_rn = f"{rn}_clean"
        if clean_rn not in work.columns:
            work = preprocess_in_pool(
                work,
                factor_col=rn,
                eligible_col="_eligible_is",
                out_col=clean_rn,
                n_mad=n_mad,
                industry_col=ind_col,
                size_col=size_col,
                min_ind_count=min_ind,
                date_col="dt",
            )
        ref_cols[rn] = clean_rn

    holding_days = int(pe.get("holding_days", 5))
    decay_horizons = [int(x) for x in (pe.get("decay_horizons") or DEFAULT_DECAY_HORIZONS)]
    all_horizons = sorted(set(decay_horizons) | {holding_days, 1})

    if any(f"_o2o_fwd_{k}d" not in work.columns for k in all_horizons):
        work = attach_strict_forward_returns(work, all_horizons, ret_mode="open_to_open")
    if any(f"_c2c_fwd_{k}d" not in work.columns for k in all_horizons):
        work = attach_strict_forward_returns(work, all_horizons, ret_mode="close_to_close")

    return work, ref_cols


def _tede_utility_ok(orig_res: Mapping[str, Any], cand_res: Mapping[str, Any]) -> bool:
    """校验 TEDE 剪枝候选是否在保住 IC 与毛收益的同时不引发换手率飙升或净超额恶化。"""
    if cand_res.get("tier") != "CORE":
        return False
    if float(cand_res.get("o2o_rank_ic") or 0.0) < 0.95 * float(orig_res.get("o2o_rank_ic") or 0.0):
        return False
    if float(cand_res.get("long_excess_ann_ret") or 0.0) < 0.90 * float(orig_res.get("long_excess_ann_ret") or 0.0):
        return False
    orig_turn = float(orig_res.get("q_top_turnover") or 0.0)
    cand_turn = float(cand_res.get("q_top_turnover") or 0.0)
    if cand_turn > max(orig_turn + 0.10, orig_turn * 1.25):
        return False
    orig_net = float(orig_res.get("net_long_excess_ann_ret") or 0.0)
    cand_net = float(cand_res.get("net_long_excess_ann_ret") or 0.0)
    if orig_net > 0.0:
        return cand_net >= 0.90 * orig_net
    return cand_net >= orig_net - 0.015


def evaluate_dsl_batch_pure(
    panel: pl.DataFrame,
    formulas: Mapping[str, str],
    *,
    pool_cols: Sequence[str] = (),
    ref_cols: Mapping[str, str] | None = None,
    existing_records: Sequence[Mapping[str, Any]] = (),
    cfg: Mapping[str, Any] | None = None,
    allow_min_k: bool | None = None,
    keep_passed_cols: bool = True,
    enable_tede_pruning: bool = True,
) -> tuple[list[dict[str, Any]], pl.DataFrame]:
    """批量编译并用纯净 4 步尺子评测 DSL 候选（支持扁平硬检与 TEDE 精英精简，淘汰列即算即弃）。"""
    if not formulas:
        return [], panel

    cdict = cfg or {}
    win = cdict.get("window") or {}
    prep = cdict.get("preprocess") or {}
    pe = cdict.get("pure_eval") or {}
    dsl_cfg = cdict.get("dsl") or {}

    use_min_k = bool(dsl_cfg.get("allow_min_k", False)) if allow_min_k is None else bool(allow_min_k)
    start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else None
    is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else None

    pe_kw = extract_pure_eval_kwargs(cdict)
    min_coverage = float(pe_kw["min_coverage"])
    half_life_max_lag = int(pe_kw["half_life_max_lag"])
    min_cs_std = float(pe.get("min_cs_std", 1e-6))

    work = panel.sort(["symbol", "dt"])

    elig_col = "_eligible_is" if "_eligible_is" in work.columns else (
        "eligible_pool" if "eligible_pool" in work.columns else "tradable"
    )
    ind_raw = prep.get("industry_col")
    size_raw = prep.get("size_col")
    ind_col = str(ind_raw) if ind_raw and str(ind_raw) in work.columns else None
    size_col = str(size_raw) if size_raw and str(size_raw) in work.columns else None
    n_mad = float(prep.get("n_mad", 5.0))
    min_ind = int(prep.get("min_ind_count", 5))

    active_pool = list(pool_cols)
    accepted_history: list[Mapping[str, Any]] = list(existing_records)
    results: list[dict[str, Any]] = []
    lag_df = precompute_marginal_lag_returns(
        work,
        ret_1d_col="_o2o_fwd_1d",
        max_lag=half_life_max_lag,
        eligible_col=elig_col,
        date_col="dt",
        symbol_col="symbol",
        start_date=start_dt,
        end_date=is_end_dt,
    )

    def _run_pure_eval(target_col: str, combined_refs: Mapping[str, str]) -> dict[str, Any]:
        return evaluate_factor_pure(
            work,
            factor_col=target_col,
            eligible_col=elig_col,
            ref_cols=combined_refs,
            start_date=start_dt,
            end_date=is_end_dt,
            precomputed_lag_df=lag_df,
            **pe_kw,
        )

    try:
        for fname, expr in formulas.items():
            clean_col = f"{fname}_clean"
            work = compile_and_eval_batch(work, {fname: expr}, allow_min_k=use_min_k, assume_sorted=True)
            q_diag = diagnose_factor_quality(
                work,
                fname,
                eligible_col=elig_col,
                min_cs_std=min_cs_std,
                min_coverage=min_coverage,
            )
            if q_diag["is_flat"]:
                if fname in work.columns:
                    work = work.drop(fname)
                ast_size = parse_dsl(expr, allow_min_k=use_min_k).size
                results.append(
                    {
                        "factor_name": fname,
                        "expr": expr,
                        "passed": False,
                        "fail_reasons": [f"G1_flat_output(mean_cs_std={q_diag['mean_cs_std']:.2e})"],
                        "family": classify_factor_family(expr, allow_min_k=use_min_k),
                        "ast_size": ast_size,
                        "tier": "FAIL",
                        "flags": ["G1_flat_output"],
                        "coverage_rate": round(float(q_diag["coverage_rate"]), 4),
                        "o2o_rank_ic": 0.0,
                        "mean_rank_ic": 0.0,
                        "mean_cs_std": float(q_diag["mean_cs_std"]),
                        "is_flat": True,
                    }
                )
                continue
            work = preprocess_in_pool(
                work,
                factor_col=fname,
                eligible_col=elig_col,
                out_col=clean_col,
                n_mad=n_mad,
                industry_col=ind_col,
                size_col=size_col,
                min_ind_count=min_ind,
                date_col="dt",
            )
            if fname in work.columns:
                work = work.drop(fname)

            combined_refs: dict[str, str] = dict(ref_cols or {})
            for pcol in active_pool:
                p_clean = f"{pcol}_clean"
                if p_clean in work.columns:
                    combined_refs[pcol] = p_clean
                elif pcol in work.columns:
                    combined_refs[pcol] = pcol

            res = _run_pure_eval(clean_col, combined_refs)
            final_expr = expr

            if enable_tede_pruning and res["tier"] == "CORE":
                for cand_expr in generate_tede_pruned_candidates(expr, allow_min_k=use_min_k):
                    if accepted_history and check_semantic_duplicate(cand_expr, accepted_history, allow_min_k=use_min_k).is_dup:
                        continue
                    try:
                        work = compile_and_eval_batch(work, {"_tede_tmp": cand_expr}, allow_min_k=use_min_k, assume_sorted=True)
                        work = preprocess_in_pool(
                            work,
                            factor_col="_tede_tmp",
                            eligible_col=elig_col,
                            out_col="_tede_tmp_clean",
                            n_mad=n_mad,
                            industry_col=ind_col,
                            size_col=size_col,
                            min_ind_count=min_ind,
                            date_col="dt",
                        )
                        p_res = _run_pure_eval("_tede_tmp_clean", combined_refs)
                        if _tede_utility_ok(res, p_res):
                            work = work.with_columns(pl.col("_tede_tmp_clean").alias(clean_col))
                            res = {**p_res, "factor_col": clean_col, "tede_pruned_from": expr}
                            final_expr = cand_expr
                            break
                    except Exception:
                        pass
                    finally:
                        tmp_drop = [c for c in ("_tede_tmp", "_tede_tmp_clean") if c in work.columns]
                        if tmp_drop:
                            work = work.drop(tmp_drop)
                tmp_drop = [c for c in ("_tede_tmp", "_tede_tmp_clean") if c in work.columns]
                if tmp_drop:
                    work = work.drop(tmp_drop)

            passed = res["tier"] in ("CORE", "SATELLITE")
            if passed:
                fail_reasons: list[str] = []
            else:
                fail_reasons = []
                for fl in res.get("flags") or []:
                    fl_str = str(fl)
                    if fl_str.startswith("INFO_"):
                        continue
                    if fl_str == "G2_sign_inverted":
                        fail_reasons.append(
                            f"G2_sign_inverted(raw_o2o={res['o2o_rank_ic']:+.4f}; flip/remove neg())"
                        )
                    else:
                        fail_reasons.append(fl_str)
                if not fail_reasons:
                    fail_reasons.append("WEAK_OR_UNSTABLE")

            if passed:
                accepted_history.append({"expr": final_expr, "passed": True, "fail_reasons": [], "metrics": res})
            if passed and keep_passed_cols:
                if clean_col in work.columns:
                    work = work.with_columns(pl.col(clean_col).cast(pl.Float32))
                active_pool.append(fname)
            elif clean_col in work.columns:
                work = work.drop(clean_col)

            ast_size = parse_dsl(final_expr, allow_min_k=use_min_k).size
            results.append(
                {
                    "factor_name": fname,
                    "expr": final_expr,
                    "passed": passed,
                    "fail_reasons": fail_reasons,
                    "family": classify_factor_family(final_expr, allow_min_k=use_min_k),
                    "ast_size": ast_size,
                    **res,
                }
            )
    finally:
        del lag_df

    return results, work


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AutoFactor 纯净单因子 IS 体检工具")
    parser.add_argument("--config", default="research/configs/auto_factor_v3_unified.json", help="v3 unified 配置文件路径")
    parser.add_argument("--run-dir", required=True, help="待审计的运行产物目录（含 trajectory.jsonl）")
    parser.add_argument("--out", default=None, help="输出 Markdown 路径（默认 <run-dir>/pure_eval_is_audit.md）")
    parser.add_argument("--data-root", default=os.environ.get("QUANT_DATA_ROOT", "data/raw"), help="原始数据湖根目录")
    args = parser.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    summary = audit_run_pure(
        cfg=cfg,
        run_dir=args.run_dir,
        out_path=args.out,
        data_root=args.data_root,
    )
    print(
        f"[pure-eval] run={summary['run_id']} | sw_rate={summary['data_stats']['sw_matched_rate']:.2%} "
        f"({summary['data_stats']['sw_nunique']} ind) | mv_rate={summary['data_stats']['mv_valid_rate']:.2%} | "
        f"elapsed={summary['elapsed_s']}s | out={summary['out_path']}"
    )
    for r in summary["rows"]:
        print(
            f"  {r['tier']:9s} | {r['name']:36s} | O2O={r['o2o_rank_ic']:+.4f} C2C={r['c2c_rank_ic']:+.4f} "
            f"Mono={r['monotonicity']:+.3f} LongEx={r['long_excess_ann_ret']*100:+.2f}% "
            f"Turn={r['q_top_turnover']*100:4.1f}% Best={r['best_horizon_o2o']} | {','.join(r['flags'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
