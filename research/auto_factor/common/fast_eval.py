"""第 1 阶段极简 IS 快评引擎（保留作 v1 基线与对照实验评测）。

注：IS 数据加载与 PIT 对齐已拆入 `panel_loader.py`，本文件保留相关导出以保持向后兼容。
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from research.auto_factor.common.panel_loader import (
    attach_pit_index_membership,
    attach_pit_sw_l1,
    attach_trade_date_index,
    attach_valuation_daily,
    load_index_membership,
    load_is_panel,
    load_pit_sw_l1_intervals,
    load_valuation_daily_is,
    normalize_member_symbol,
)
from research.auto_factor.formula_miner.compiler import compile_and_eval_batch
from research.factors.base import winsorize_mad, zscore_cs

__all__ = [
    "normalize_member_symbol",
    "load_index_membership",
    "attach_pit_index_membership",
    "load_pit_sw_l1_intervals",
    "attach_pit_sw_l1",
    "load_valuation_daily_is",
    "attach_valuation_daily",
    "attach_trade_date_index",
    "load_is_panel",
    "evaluate_candidate_fast",
    "evaluate_dsl_batch_fast",
]


def _prepare_clean_col(df: pl.DataFrame, col: str, out_col: str, date_col: str = "dt") -> pl.DataFrame:
    out = winsorize_mad(df, col=col, n_mad=5.0, date_col=date_col, out_col=out_col)
    return zscore_cs(out, col=out_col, date_col=date_col, out_col=out_col)


def evaluate_candidate_fast(
    panel: pl.DataFrame,
    factor_col: str,
    *,
    pool_cols: Sequence[str] = (),
    holding_days: int = 5,
    n_quantiles: int = 5,
    min_coverage: float = 0.80,
    max_pool_corr: float = 0.70,
    min_abs_rank_ic: float = 0.015,
    date_col: str = "dt",
    fwd_ret_col: str = "_fast_fwd_ret",
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    """在有效池截面内对单因子执行第 1 阶段极简快评，返回轻量可序列化指标字典。"""
    eligible_mask = pl.col("tradable") if "tradable" in panel.columns else pl.lit(True)
    if "in_index" in panel.columns:
        eligible_mask = eligible_mask & pl.col("in_index")
    if start_date is not None:
        eligible_mask = eligible_mask & (pl.col(date_col) >= start_date)
    if end_date is not None:
        eligible_mask = eligible_mask & (pl.col(date_col) <= end_date)

    keep_cols = ["symbol", date_col, factor_col]
    if fwd_ret_col in panel.columns:
        keep_cols.append(fwd_ret_col)
    elif "adj_close" in panel.columns:
        keep_cols.append("adj_close")
    for pcol in pool_cols:
        if pcol in panel.columns and pcol != factor_col and pcol not in keep_cols:
            keep_cols.append(pcol)

    sub = panel.filter(eligible_mask).select(keep_cols)
    if fwd_ret_col not in sub.columns:
        sub = sub.sort(["symbol", date_col]).with_columns(
            (pl.col("adj_close").shift(-holding_days).over("symbol") / pl.col("adj_close") - 1.0).alias(fwd_ret_col)
        )

    cov_df = sub.group_by(date_col).agg(
        pl.len().alias("_pool_n"),
        pl.col(factor_col).is_finite().cast(pl.Int32).sum().alias("_valid_n"),
    )
    if cov_df.height == 0:
        return {"passed": False, "fail_reasons": ["empty_eligible_panel"]}
    cov_stats = cov_df.select(
        (pl.col("_valid_n") / pl.col("_pool_n")).mean().alias("cov"),
        pl.col("_valid_n").mean().alias("avg_n"),
    ).row(0)
    coverage_rate = float(cov_stats[0] or 0.0)
    avg_cs_n = float(cov_stats[1] or 0.0)

    clean_col = f"_{factor_col}_z"
    sub = _prepare_clean_col(sub, col=factor_col, out_col=clean_col, date_col=date_col)

    # 非重叠 holding_days 调仓日上的截面 RankIC 与简单分组收益
    eval_df = sub.filter(pl.col(clean_col).is_finite() & pl.col(fwd_ret_col).is_finite())
    all_dates = eval_df.get_column(date_col).unique().sort().to_list()
    rebal_dates = all_dates[:: max(1, int(holding_days))]
    if not rebal_dates:
        return {
            "passed": False,
            "fail_reasons": ["no_valid_rebalance_dates"],
            "coverage_rate": round(coverage_rate, 4),
            "avg_cs_n": round(avg_cs_n, 1),
        }

    reb = eval_df.filter(pl.col(date_col).is_in(rebal_dates)).with_columns(
        pl.col(clean_col).rank(method="average").over(date_col).alias("_f_rk"),
        pl.col(fwd_ret_col).rank(method="average").over(date_col).alias("_r_rk"),
    )
    ic_rows = (
        reb.group_by(date_col)
        .agg(
            pl.len().alias("n"),
            pl.corr("_f_rk", "_r_rk").alias("ric"),
        )
        .filter(pl.col("n") >= 10)
        .sort(date_col)
    )
    if ic_rows.height == 0:
        return {
            "passed": False,
            "fail_reasons": ["insufficient_cross_section"],
            "coverage_rate": round(coverage_rate, 4),
            "avg_cs_n": round(avg_cs_n, 1),
        }

    ric_arr = ic_rows.get_column("ric").to_numpy().astype(float)
    ric_arr = ric_arr[np.isfinite(ric_arr)]
    mean_ric_raw = float(np.mean(ric_arr)) if len(ric_arr) else 0.0
    inferred_sign = 1 if mean_ric_raw >= 0.0 else -1
    aligned_ric = ric_arr * float(inferred_sign)

    mean_ric = float(np.mean(aligned_ric)) if len(aligned_ric) else 0.0
    std_ric = float(np.std(aligned_ric, ddof=1)) if len(aligned_ric) > 1 else 0.0
    periods_per_year = 252.0 / max(1, int(holding_days))
    rank_icir = float((mean_ric / std_ric) * np.sqrt(periods_per_year)) if std_ric > 1e-12 else 0.0
    pos_rate = float(np.mean(aligned_ric > 0.0)) if len(aligned_ric) else 0.0

    # 分年度 RankIC（按推断方向对齐）
    yearly_df = (
        ic_rows.with_columns(pl.col(date_col).dt.year().alias("_yr"))
        .group_by("_yr")
        .agg((pl.col("ric") * float(inferred_sign)).mean().alias("yr_ric"))
        .sort("_yr")
    )
    yearly_rank_ic = {str(int(r[0])): round(float(r[1] or 0.0), 4) for r in yearly_df.iter_rows()}

    # 简单五分组收益（按推断方向取 Top Q - Bottom Q）
    reb_q = reb.with_columns(
        (pl.col(clean_col) * float(inferred_sign)).alias("_sig_dir"),
        pl.len().over(date_col).alias("_n_dt"),
    ).with_columns(
        (
            (
                (pl.col("_sig_dir").rank(method="ordinal").over(date_col) - 1)
                * int(n_quantiles)
                // pl.col("_n_dt")
            )
            + 1
        ).alias("_q")
    )
    mkt_df = reb_q.group_by(date_col).agg(pl.col(fwd_ret_col).mean().alias("_mkt"))
    q_df = (
        reb_q.filter(pl.col("_q").is_in([1, int(n_quantiles)]))
        .group_by([date_col, "_q"])
        .agg(pl.col(fwd_ret_col).mean().alias("_q_ret"))
        .pivot(on="_q", index=date_col, values="_q_ret")
        .join(mkt_df, on=date_col, how="inner")
        .sort(date_col)
    )
    top_col = str(int(n_quantiles))
    bot_col = "1"
    ls_ann = top_ex_ann = 0.0
    if top_col in q_df.columns and bot_col in q_df.columns and q_df.height > 0:
        top_arr = q_df.get_column(top_col).to_numpy().astype(float)
        bot_arr = q_df.get_column(bot_col).to_numpy().astype(float)
        mkt_arr = q_df.get_column("_mkt").to_numpy().astype(float)
        ls_seq = top_arr - bot_arr
        ex_seq = top_arr - mkt_arr
        ls_seq = ls_seq[np.isfinite(ls_seq)]
        ex_seq = ex_seq[np.isfinite(ex_seq)]
        if len(ls_seq):
            nav = float(np.prod(1.0 + ls_seq))
            ls_ann = float(nav ** (periods_per_year / len(ls_seq)) - 1.0) if nav > 0 else -1.0
        if len(ex_seq):
            nav_ex = float(np.prod(1.0 + ex_seq))
            top_ex_ann = float(nav_ex ** (periods_per_year / len(ex_seq)) - 1.0) if nav_ex > 0 else -1.0

    # 与已有有效池计算截面 Rank 相关系数最大值
    max_corr = 0.0
    most_corr_with: str | None = None
    active_pool = [c for c in pool_cols if c in sub.columns and c != factor_col]
    if active_pool:
        corr_sub = sub.filter(pl.col(clean_col).is_finite()).select([date_col, clean_col, *active_pool])
        corr_sub = corr_sub.with_columns(pl.col(clean_col).rank(method="average").over(date_col).alias("_cand_rk"))
        for pcol in active_pool:
            p_df = (
                corr_sub.filter(pl.col(pcol).is_finite())
                .with_columns(pl.col(pcol).rank(method="average").over(date_col).alias("_p_rk"))
                .group_by(date_col)
                .agg(pl.corr("_cand_rk", "_p_rk").alias("c"))
            )
            c_vals = p_df.get_column("c").to_numpy().astype(float)
            c_vals = c_vals[np.isfinite(c_vals)]
            mean_c = float(np.mean(c_vals)) if len(c_vals) else 0.0
            if abs(mean_c) > abs(max_corr):
                max_corr = mean_c
                most_corr_with = pcol

    fail_reasons: list[str] = []
    if coverage_rate < min_coverage:
        fail_reasons.append(f"low_coverage({coverage_rate:.1%}<{min_coverage:.0%})")
    if mean_ric < min_abs_rank_ic:
        fail_reasons.append(f"weak_rank_ic({mean_ric:.4f}<{min_abs_rank_ic:.4f})")
    if abs(max_corr) >= max_pool_corr:
        fail_reasons.append(f"high_corr_with_{most_corr_with}({abs(max_corr):.3f}>={max_pool_corr:.2f})")

    return {
        "passed": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
        "n_periods": int(len(aligned_ric)),
        "coverage_rate": round(coverage_rate, 4),
        "avg_cs_n": round(avg_cs_n, 1),
        "inferred_sign": inferred_sign,
        "mean_rank_ic": round(mean_ric, 4),
        "rank_icir": round(rank_icir, 3),
        "rank_ic_pos_rate": round(pos_rate, 4),
        "ls_ann_ret": round(ls_ann, 4),
        "top_excess_ann_ret": round(top_ex_ann, 4),
        "max_abs_pool_corr": round(abs(max_corr), 4),
        "most_correlated_with": most_corr_with,
        "yearly_rank_ic": yearly_rank_ic,
    }


def evaluate_dsl_batch_fast(
    panel: pl.DataFrame,
    formulas: Mapping[str, str],
    *,
    pool_cols: Sequence[str] = (),
    cfg: Mapping[str, Any] | None = None,
    allow_min_k: bool | None = None,
    keep_passed_cols: bool = True,
) -> tuple[list[dict[str, Any]], pl.DataFrame]:
    """批量编译并快评 DSL 公式；立即丢弃未通过因子列，保持内存稳定。"""
    fe = (cfg or {}).get("fast_eval") or {}
    dsl_cfg = (cfg or {}).get("dsl") or {}
    use_min_k = bool(dsl_cfg.get("allow_min_k", False)) if allow_min_k is None else bool(allow_min_k)

    if not formulas:
        return [], panel

    work = compile_and_eval_batch(panel, formulas, allow_min_k=use_min_k)
    active_pool = list(pool_cols)
    results: list[dict[str, Any]] = []
    drop_cols: list[str] = []

    for fname, expr in formulas.items():
        metrics = evaluate_candidate_fast(
            work,
            fname,
            pool_cols=active_pool,
            holding_days=int(fe.get("holding_days", 5)),
            n_quantiles=int(fe.get("n_quantiles", 5)),
            min_coverage=float(fe.get("min_coverage", 0.80)),
            max_pool_corr=float(fe.get("max_pool_corr", 0.70)),
            min_abs_rank_ic=float(fe.get("min_abs_rank_ic", 0.015)),
        )
        results.append({"factor_name": fname, "expr": expr, **metrics})
        if metrics.get("passed") and keep_passed_cols:
            active_pool.append(fname)
        else:
            drop_cols.append(fname)

    if drop_cols:
        work = work.drop([c for c in drop_cols if c in work.columns])
    return results, work
