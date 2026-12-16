"""纯内存横截面因子快评引擎（IC / RankIC / T+1实战收益 / 全相位 / 扣费净超额 / IC衰减 / 信号平滑）。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

VALID_RET_MODES = frozenset({"open_to_open", "close_to_close"})


@dataclass
class PeriodSlice:
    name: str
    start: date | None
    end: date | None


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    nav = np.cumprod(1.0 + np.nan_to_num(returns, nan=0.0))
    peak = np.maximum.accumulate(nav)
    dd = nav / peak - 1.0
    return float(np.min(dd))


def _annualized_stats(returns: np.ndarray, periods_per_year: float) -> tuple[float, float, float]:
    """返回 (年化复合收益, 年化波动率, 夏普比率)."""
    clean = returns[np.isfinite(returns)]
    n = len(clean)
    if n == 0:
        return 0.0, 0.0, 0.0
    nav_end = float(np.prod(1.0 + clean))
    ann_ret = nav_end ** (periods_per_year / n) - 1.0 if nav_end > 0 else -1.0
    sd = float(np.std(clean, ddof=1)) if n > 1 else 0.0
    ann_vol = float(sd * np.sqrt(periods_per_year)) if n > 1 else 0.0
    sharpe = float(np.mean(clean) / sd * np.sqrt(periods_per_year)) if n > 1 and sd > 1e-12 else 0.0
    return ann_ret, ann_vol, sharpe


def _ordered_unique_cols(cols: Sequence[str | None], available: Sequence[str]) -> list[str]:
    avail_set = set(available)
    seen: set[str] = set()
    out: list[str] = []
    for c in cols:
        if c and c in avail_set and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _attach_forward_return(
    df: pl.DataFrame,
    holding_days: int,
    ret_mode: str,
    price_col: str = "adj_close",
    open_col: str = "adj_open",
    date_col: str = "dt",
    symbol_col: str = "symbol",
    out_col: str = "_fwd_ret",
    buyable_col: str = "_t1_buyable",
) -> pl.DataFrame:
    """严格先按 [symbol, dt] 排序再计算任意持有期前瞻收益与 T+1 可买入标记。"""
    h = int(holding_days)
    if h < 1:
        raise ValueError(f"holding_days must be >= 1, got {holding_days}")
    if ret_mode not in VALID_RET_MODES:
        raise ValueError(f"ret_mode must be one of {sorted(VALID_RET_MODES)}, got {ret_mode!r}")

    sorted_df = df.sort([symbol_col, date_col])
    if ret_mode == "close_to_close":
        ret_expr = (pl.col(price_col).shift(-h).over(symbol_col) / pl.col(price_col) - 1.0).alias(out_col)
        return sorted_df.with_columns(ret_expr, pl.lit(True).alias(buyable_col))

    next_open = pl.col(open_col).shift(-1).over(symbol_col)
    exit_open = pl.col(open_col).shift(-(h + 1)).over(symbol_col)
    ret_expr = (
        pl.when((next_open > 0) & exit_open.is_finite())
        .then(exit_open / next_open - 1.0)
        .otherwise(None)
        .alias(out_col)
    )
    buyable_expr = next_open.is_finite() & (next_open > 0)
    if "is_suspended" in sorted_df.columns:
        buyable_expr = buyable_expr & (~pl.col("is_suspended").shift(-1).over(symbol_col).fill_null(False))
    if "is_one_word" in sorted_df.columns and "is_limit_up" in sorted_df.columns:
        t1_one_word_up = pl.col("is_one_word").shift(-1).over(symbol_col).fill_null(False) & (
            pl.col("is_limit_up").shift(-1).over(symbol_col).fill_null(False)
        )
        buyable_expr = buyable_expr & (~t1_one_word_up)
    return sorted_df.with_columns(ret_expr, buyable_expr.alias(buyable_col))


def apply_signal_ema(
    df: pl.DataFrame,
    col: str,
    span: int = 5,
    date_col: str = "dt",
    symbol_col: str = "symbol",
    out_col: str | None = None,
    re_zscore: bool = True,
) -> pl.DataFrame:
    """严格因果时序 EMA 信号平滑（仅用截至 T 日历史值），并可选重做截面 Z-Score。"""
    s = int(span)
    if s < 1:
        raise ValueError(f"ema span must be >= 1, got {span}")
    target = out_col or f"{col}_ema{s}"
    sorted_df = df.sort([symbol_col, date_col])
    clean_in = pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)
    ema_expr = clean_in.ewm_mean(span=s, adjust=False, min_samples=1, ignore_nulls=True).over(symbol_col)
    out = sorted_df.with_columns(
        pl.when(pl.col(col).is_finite()).then(ema_expr).otherwise(None).alias(target)
    )
    if re_zscore:
        clean_out = pl.when(pl.col(target).is_finite()).then(pl.col(target)).otherwise(None)
        mu = clean_out.mean().over(date_col)
        sd = clean_out.std().over(date_col)
        out = out.with_columns(
            pl.when(clean_out.is_not_null() & (sd > 1e-12))
            .then((clean_out - mu) / sd)
            .otherwise(None)
            .alias(target)
        )
    return out


def _eval_single_phase(
    ph_dates: Sequence[date],
    ic_map: dict[date, tuple[float, float, int]],
    mkt_map: dict[date, float],
    q_map: dict[date, dict[int, float]],
    top_q_map: dict[date, set[str]],
    top_n_map: dict[date, tuple[float, set[str]]],
    ac_map: dict[date, float],
    n_quantiles: int | None,
    top_n: int | None,
    one_way_cost: float,
    periods_per_year: float,
) -> dict[str, Any]:
    """在单条非重叠调仓轨道上计算统计、扣费净超额与头部切片指标。"""
    dates = [d for d in ph_dates if d in ic_map]
    n = len(dates)
    if n == 0:
        return {}

    ics = np.array([ic_map[d][0] for d in dates], dtype=float)
    rics = np.array([ic_map[d][1] for d in dates], dtype=float)
    n_stocks = np.array([ic_map[d][2] for d in dates], dtype=float)
    ics = ics[np.isfinite(ics)]
    rics = rics[np.isfinite(rics)]

    mean_ic = float(np.mean(ics)) if len(ics) else 0.0
    std_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    icir = float(mean_ic / std_ic) if std_ic > 1e-12 else 0.0
    ic_pos = float(np.mean(ics > 0)) if len(ics) else 0.0

    mean_ric = float(np.mean(rics)) if len(rics) else 0.0
    std_ric = float(np.std(rics, ddof=1)) if len(rics) > 1 else 0.0
    ricir = float(mean_ric / std_ric) if std_ric > 1e-12 else 0.0
    ric_pos = float(np.mean(rics > 0)) if len(rics) else 0.0

    ac_vals = np.array([ac_map[d] for d in dates if d in ac_map and np.isfinite(ac_map[d])], dtype=float)
    factor_autocorr = float(np.mean(ac_vals)) if len(ac_vals) else 0.0

    mkt_arr = np.array([mkt_map.get(d, np.nan) for d in dates], dtype=float)

    q_ann_rets: dict[str, float] = {}
    ls_ann = ls_vol = ls_sharpe = ls_mdd = 0.0
    long_ex_ann = long_ex_sharpe = long_ex_mdd = 0.0
    net_long_ex_ann = net_long_ex_sharpe = net_long_ex_mdd = 0.0
    short_ex_ann = 0.0
    mono = 0.0
    top_turnover = 0.0

    if n_quantiles is not None and n_quantiles >= 2:
        for qi in range(1, n_quantiles + 1):
            r_q = np.array([q_map.get(d, {}).get(qi, np.nan) for d in dates], dtype=float)
            ann_r, _, _ = _annualized_stats(r_q, periods_per_year)
            q_ann_rets[f"Q{qi}"] = ann_r

        q_top_arr = np.array([q_map.get(d, {}).get(n_quantiles, np.nan) for d in dates], dtype=float)
        q_bot_arr = np.array([q_map.get(d, {}).get(1, np.nan) for d in dates], dtype=float)
        ls_ret = q_top_arr - q_bot_arr
        if np.any(np.isfinite(ls_ret)):
            ls_ann, ls_vol, ls_sharpe = _annualized_stats(ls_ret, periods_per_year)
            ls_mdd = _max_drawdown(ls_ret)

        long_ex = q_top_arr - mkt_arr
        if np.any(np.isfinite(long_ex)):
            long_ex_ann, _, long_ex_sharpe = _annualized_stats(long_ex, periods_per_year)
            long_ex_mdd = _max_drawdown(long_ex)

        short_ex = mkt_arr - q_bot_arr
        if np.any(np.isfinite(short_ex)):
            short_ex_ann, _, _ = _annualized_stats(short_ex, periods_per_year)

        q_vals = [q_ann_rets[f"Q{qi}"] for qi in range(1, n_quantiles + 1)]
        q_ranks = np.argsort(np.argsort(q_vals)) + 1
        mono = float(np.corrcoef(np.arange(1, n_quantiles + 1), q_ranks)[0, 1]) if np.std(q_vals) > 0 else 0.0

        turns: list[float] = []
        costs = np.zeros(n, dtype=float)
        prev_set: set[str] | None = None
        for idx, d in enumerate(dates):
            cur_set = top_q_map.get(d, set())
            if idx == 0:
                costs[idx] = float(one_way_cost) if cur_set else 0.0
            elif prev_set and cur_set:
                t_val = 1.0 - len(cur_set & prev_set) / max(len(cur_set), len(prev_set))
                turns.append(t_val)
                costs[idx] = 2.0 * t_val * float(one_way_cost)
            prev_set = cur_set
        top_turnover = float(np.mean(turns)) if turns else 0.0

        net_long_ex = long_ex - costs
        if np.any(np.isfinite(net_long_ex)):
            net_long_ex_ann, _, net_long_ex_sharpe = _annualized_stats(net_long_ex, periods_per_year)
            net_long_ex_mdd = _max_drawdown(net_long_ex)

    top_n_ex_ann = top_n_net_ex_ann = top_n_net_ex_sharpe = top_n_turn = 0.0
    if top_n is not None and top_n > 0:
        tn_arr = np.array([top_n_map[d][0] if d in top_n_map else np.nan for d in dates], dtype=float)
        tn_ex = tn_arr - mkt_arr
        if np.any(np.isfinite(tn_ex)):
            top_n_ex_ann, _, _ = _annualized_stats(tn_ex, periods_per_year)
        tn_turns: list[float] = []
        tn_costs = np.zeros(n, dtype=float)
        prev_tn: set[str] | None = None
        for idx, d in enumerate(dates):
            cur_tn = top_n_map[d][1] if d in top_n_map else set()
            if idx == 0:
                tn_costs[idx] = float(one_way_cost) if cur_tn else 0.0
            elif prev_tn and cur_tn:
                t_val = 1.0 - len(cur_tn & prev_tn) / max(len(cur_tn), len(prev_tn))
                tn_turns.append(t_val)
                tn_costs[idx] = 2.0 * t_val * float(one_way_cost)
            prev_tn = cur_tn
        top_n_turn = float(np.mean(tn_turns)) if tn_turns else 0.0
        tn_net_ex = tn_ex - tn_costs
        if np.any(np.isfinite(tn_net_ex)):
            top_n_net_ex_ann, _, top_n_net_ex_sharpe = _annualized_stats(tn_net_ex, periods_per_year)

    return {
        "n_periods": int(len(ics)),
        "avg_cs_n": float(np.mean(n_stocks)) if len(n_stocks) else 0.0,
        "mean_ic": mean_ic,
        "icir": icir,
        "ic_pos_rate": ic_pos,
        "mean_rank_ic": mean_ric,
        "rank_icir": ricir,
        "rank_ic_pos_rate": ric_pos,
        "ls_ann_ret": ls_ann,
        "ls_ann_vol": ls_vol,
        "ls_sharpe": ls_sharpe,
        "ls_max_dd": ls_mdd,
        "long_excess_ann_ret": long_ex_ann,
        "long_excess_sharpe": long_ex_sharpe,
        "long_excess_max_dd": long_ex_mdd,
        "net_long_excess_ann_ret": net_long_ex_ann,
        "net_long_excess_sharpe": net_long_ex_sharpe,
        "net_long_excess_max_dd": net_long_ex_mdd,
        "short_excess_ann_ret": short_ex_ann,
        "factor_autocorr": factor_autocorr,
        "monotonicity": mono,
        "top_turnover": top_turnover,
        "top_n_excess_ann_ret": top_n_ex_ann,
        "top_n_net_excess_ann_ret": top_n_net_ex_ann,
        "top_n_net_excess_sharpe": top_n_net_ex_sharpe,
        "top_n_turnover": top_n_turn,
        "quantiles_ann_ret": q_ann_rets,
    }


def _aggregate_phase_metrics(phase_dicts: list[dict[str, Any]], n_quantiles: int | None) -> dict[str, Any]:
    """对多条非重叠轨道结果取均值并记录最差/最优相位边界。"""
    if not phase_dicts:
        return {
            "n_periods": 0,
            "avg_cs_n": 0.0,
            "mean_ic": 0.0,
            "icir": 0.0,
            "ic_pos_rate": 0.0,
            "mean_rank_ic": 0.0,
            "rank_icir": 0.0,
            "rank_ic_pos_rate": 0.0,
            "ls_ann_ret": 0.0,
            "ls_ann_vol": 0.0,
            "ls_sharpe": 0.0,
            "ls_max_dd": 0.0,
            "long_excess_ann_ret": 0.0,
            "long_excess_sharpe": 0.0,
            "long_excess_max_dd": 0.0,
            "net_long_excess_ann_ret": 0.0,
            "net_long_excess_sharpe": 0.0,
            "net_long_excess_max_dd": 0.0,
            "short_excess_ann_ret": 0.0,
            "factor_autocorr": 0.0,
            "monotonicity": 0.0,
            "top_turnover": 0.0,
            "top_n_excess_ann_ret": 0.0,
            "top_n_net_excess_ann_ret": 0.0,
            "top_n_net_excess_sharpe": 0.0,
            "top_n_turnover": 0.0,
            "quantiles_ann_ret": {},
            "n_phases": 0,
            "worst_phase_net_long_ex": 0.0,
            "best_phase_net_long_ex": 0.0,
            "phase_net_long_ex_std": 0.0,
            "worst_phase_top_n_net_ex": 0.0,
            "worst_phase_rank_ic": 0.0,
        }

    scalar_keys = [k for k in phase_dicts[0].keys() if k != "quantiles_ann_ret"]
    agg: dict[str, Any] = {}
    for k in scalar_keys:
        vals = [float(d[k]) for d in phase_dicts]
        agg[k] = int(round(float(np.mean(vals)))) if k == "n_periods" else float(np.mean(vals))

    q_ann: dict[str, float] = {}
    if n_quantiles is not None and n_quantiles >= 2:
        for qi in range(1, n_quantiles + 1):
            qk = f"Q{qi}"
            q_ann[qk] = float(np.mean([d["quantiles_ann_ret"].get(qk, 0.0) for d in phase_dicts]))
    agg["quantiles_ann_ret"] = q_ann

    net_vals = [float(d["net_long_excess_ann_ret"]) for d in phase_dicts]
    tn_net_vals = [float(d["top_n_net_excess_ann_ret"]) for d in phase_dicts]
    ric_vals = [float(d["mean_rank_ic"]) for d in phase_dicts]
    agg["n_phases"] = len(phase_dicts)
    agg["worst_phase_net_long_ex"] = float(np.min(net_vals))
    agg["best_phase_net_long_ex"] = float(np.max(net_vals))
    agg["phase_net_long_ex_std"] = float(np.std(net_vals, ddof=1)) if len(net_vals) > 1 else 0.0
    agg["worst_phase_top_n_net_ex"] = float(np.min(tn_net_vals))
    agg["worst_phase_rank_ic"] = float(np.min(ric_vals))
    return agg


def evaluate_factor_cs(
    df: pl.DataFrame,
    factor_col: str,
    ret_col: str | None = "fwd_ret_1d",
    date_col: str = "dt",
    symbol_col: str = "symbol",
    n_quantiles: int | None = 5,
    tradable_only: bool = True,
    periods: Sequence[PeriodSlice] | None = None,
    holding_days: int = 1,
    ret_mode: str | None = None,
    eligible_col: str = "tradable",
    min_cs_n: int | None = None,
    one_way_cost: float = 0.0015,
    top_n: int | None = None,
    rebal_dates: Sequence[date] | None = None,
    price_col: str = "adj_close",
    open_col: str = "adj_open",
) -> dict[str, dict[str, Any]]:
    """对单个因子执行纯内存横截面评估（支持 T+1 开盘、全相位、扣费净超额、Top-N 与分年度）。"""
    if periods is None:
        periods = [PeriodSlice("ALL", None, None)]
    h = int(holding_days)
    if h < 1:
        raise ValueError(f"holding_days must be >= 1, got {holding_days}")

    min_cs = int(min_cs_n) if min_cs_n is not None else max(30, (n_quantiles or 5) * 5)

    need_cols = _ordered_unique_cols(
        [
            symbol_col,
            date_col,
            factor_col,
            ret_col if ret_mode is None else None,
            price_col if ret_mode == "close_to_close" else None,
            open_col if ret_mode == "open_to_open" else None,
            eligible_col if tradable_only else None,
            "is_suspended" if ret_mode == "open_to_open" else None,
            "is_one_word" if ret_mode == "open_to_open" else None,
            "is_limit_up" if ret_mode == "open_to_open" else None,
        ],
        df.columns,
    )
    work = df.select(need_cols)

    # 覆盖率必须在过滤 factor_col 空值之前、基于合格标的池计算
    cov_base = work.filter(pl.col(eligible_col)) if (tradable_only and eligible_col in work.columns) else work
    daily_cov = (
        cov_base.group_by(date_col)
        .agg((pl.col(factor_col).is_finite().sum() / pl.len()).alias("cov"))
        .sort(date_col)
    )
    cov_map = {r[date_col]: float(r["cov"]) for r in daily_cov.iter_rows(named=True)}

    if ret_mode is not None:
        work = _attach_forward_return(
            work,
            holding_days=h,
            ret_mode=ret_mode,
            price_col=price_col,
            open_col=open_col,
            date_col=date_col,
            symbol_col=symbol_col,
        )
        active_ret_col = "_fwd_ret"
        work = work.filter(pl.col("_t1_buyable"))
    else:
        if not ret_col or ret_col not in work.columns:
            raise ValueError(f"ret_col {ret_col!r} not found in DataFrame")
        active_ret_col = ret_col

    if tradable_only and eligible_col in work.columns:
        work = work.filter(pl.col(eligible_col))

    base = work.filter(pl.col(factor_col).is_finite() & pl.col(active_ret_col).is_finite())

    rank_exprs: list[pl.Expr] = [
        pl.col(factor_col).rank("average").over(date_col).alias("_f_rank"),
        pl.col(active_ret_col).rank("average").over(date_col).alias("_r_rank"),
        pl.col(factor_col).rank("ordinal", descending=True).over(date_col).alias("_desc_rank"),
        pl.len().over(date_col).alias("_cs_n"),
    ]
    if n_quantiles is not None and n_quantiles >= 2:
        rank_exprs.append(
            (
                ((pl.col(factor_col).rank("ordinal").over(date_col) - 1) * n_quantiles // pl.len().over(date_col))
                .clip(0, n_quantiles - 1)
                + 1
            ).alias("_q")
        )

    ranked = base.with_columns(rank_exprs).filter(pl.col("_cs_n") >= min_cs)

    daily_ic = (
        ranked.group_by(date_col)
        .agg(
            pl.corr(factor_col, active_ret_col, method="pearson").alias("ic"),
            pl.corr("_f_rank", "_r_rank", method="pearson").alias("rank_ic"),
            pl.len().alias("n_stocks"),
        )
        .sort(date_col)
    )
    ic_map = {
        r[date_col]: (float(r["ic"]), float(r["rank_ic"]), int(r["n_stocks"]))
        for r in daily_ic.iter_rows(named=True)
    }

    daily_mkt = ranked.group_by(date_col).agg(pl.col(active_ret_col).mean().alias("mkt_ret"))
    mkt_map = {r[date_col]: float(r["mkt_ret"]) for r in daily_mkt.iter_rows(named=True)}

    q_map: dict[date, dict[int, float]] = {}
    top_q_map: dict[date, set[str]] = {}
    if n_quantiles is not None and n_quantiles >= 2:
        daily_q = ranked.group_by([date_col, "_q"]).agg(pl.col(active_ret_col).mean().alias("q_ret"))
        for r in daily_q.iter_rows(named=True):
            q_map.setdefault(r[date_col], {})[int(r["_q"])] = float(r["q_ret"])

        top_q_df = (
            ranked.filter(pl.col("_q") == n_quantiles)
            .group_by(date_col)
            .agg(pl.col(symbol_col).alias("syms"))
        )
        top_q_map = {r[date_col]: set(r["syms"]) for r in top_q_df.iter_rows(named=True)}

    top_n_map: dict[date, tuple[float, set[str]]] = {}
    if top_n is not None and top_n > 0:
        top_n_df = (
            ranked.filter(pl.col("_desc_rank") <= int(top_n))
            .group_by(date_col)
            .agg(
                pl.col(active_ret_col).mean().alias("top_n_ret"),
                pl.col(symbol_col).alias("syms"),
            )
        )
        top_n_map = {
            r[date_col]: (float(r["top_n_ret"]), set(r["syms"]))
            for r in top_n_df.iter_rows(named=True)
        }

    all_dates = daily_ic.get_column(date_col).to_list()
    all_dates_set = set(all_dates)

    if rebal_dates is not None:
        custom_dates = sorted(set(rebal_dates) & all_dates_set)
        phase_date_lists = [custom_dates]
        ac_dates = custom_dates
        ac_step = 1
    elif h > 1:
        phase_date_lists = [all_dates[offset::h] for offset in range(h)]
        ac_dates = all_dates
        ac_step = h
    else:
        phase_date_lists = [list(all_dates)]
        ac_dates = all_dates
        ac_step = 1

    ac_map: dict[date, float] = {}
    if len(ac_dates) > ac_step:
        ac_source = (
            ranked.filter(pl.col(date_col).is_in(ac_dates)).select([symbol_col, date_col, "_f_rank"])
            if rebal_dates is not None
            else ranked.select([symbol_col, date_col, "_f_rank"])
        )
        date_idx_df = pl.DataFrame({date_col: ac_dates, "_d_idx": list(range(len(ac_dates)))})
        indexed = ac_source.join(date_idx_df, on=date_col, how="inner")
        prev_df = indexed.select(
            [
                pl.col(symbol_col),
                (pl.col("_d_idx") + ac_step).alias("_d_idx"),
                pl.col("_f_rank").alias("_f_rank_prev"),
            ]
        )
        daily_ac = (
            indexed.join(prev_df, on=[symbol_col, "_d_idx"], how="inner")
            .group_by(date_col)
            .agg(
                pl.corr("_f_rank_prev", "_f_rank", method="pearson").alias("autocorr"),
                pl.len().alias("_n_ac"),
            )
            .filter(pl.col("_n_ac") >= min_cs)
        )
        ac_map = {
            r[date_col]: float(r["autocorr"])
            for r in daily_ac.iter_rows(named=True)
            if np.isfinite(r["autocorr"])
        }

    periods_per_year = 252.0 / float(h)
    results: dict[str, dict[str, Any]] = {}

    for p in periods:
        slice_phases: list[list[date]] = []
        for ph in phase_date_lists:
            sub = [
                d
                for d in ph
                if (p.start is None or d >= p.start) and (p.end is None or d <= p.end)
            ]
            if sub:
                slice_phases.append(sub)

        phase_dicts = [
            d_res
            for ph in slice_phases
            if (
                d_res := _eval_single_phase(
                    ph,
                    ic_map=ic_map,
                    mkt_map=mkt_map,
                    q_map=q_map,
                    top_q_map=top_q_map,
                    top_n_map=top_n_map,
                    ac_map=ac_map,
                    n_quantiles=n_quantiles,
                    top_n=top_n,
                    one_way_cost=one_way_cost,
                    periods_per_year=periods_per_year,
                )
            )
        ]
        agg = _aggregate_phase_metrics(phase_dicts, n_quantiles=n_quantiles)

        cov_vals = [
            v
            for d, v in cov_map.items()
            if (p.start is None or d >= p.start) and (p.end is None or d <= p.end) and np.isfinite(v)
        ]
        agg["coverage_rate"] = float(np.mean(cov_vals)) if cov_vals else 0.0

        years_in_slice = sorted({d.year for ph in slice_phases for d in ph})
        yearly: dict[str, dict[str, float]] = {}
        for yr in years_in_slice:
            yr_dicts = [
                yr_res
                for ph in slice_phases
                if (yr_ph := [d for d in ph if d.year == yr])
                and (
                    yr_res := _eval_single_phase(
                        yr_ph,
                        ic_map=ic_map,
                        mkt_map=mkt_map,
                        q_map=q_map,
                        top_q_map=top_q_map,
                        top_n_map=top_n_map,
                        ac_map=ac_map,
                        n_quantiles=n_quantiles,
                        top_n=top_n,
                        one_way_cost=one_way_cost,
                        periods_per_year=periods_per_year,
                    )
                )
            ]
            if yr_dicts:
                yr_agg = _aggregate_phase_metrics(yr_dicts, n_quantiles=n_quantiles)
                yearly[str(yr)] = {
                    "n_periods": int(yr_agg["n_periods"]),
                    "mean_rank_ic": float(yr_agg["mean_rank_ic"]),
                    "long_excess_ann_ret": float(yr_agg["long_excess_ann_ret"]),
                    "net_long_excess_ann_ret": float(yr_agg["net_long_excess_ann_ret"]),
                    "top_n_net_excess_ann_ret": float(yr_agg["top_n_net_excess_ann_ret"]),
                    "top_turnover": float(yr_agg["top_turnover"]),
                }
        agg["yearly"] = yearly
        results[p.name] = agg

    return results


def compute_ic_decay(
    df: pl.DataFrame,
    factor_col: str,
    horizons: Sequence[int] = (1, 3, 5, 10, 20),
    price_col: str = "adj_close",
    open_col: str = "adj_open",
    date_col: str = "dt",
    symbol_col: str = "symbol",
    tradable_only: bool = True,
    periods: Sequence[PeriodSlice] | None = None,
    min_cs_n: int = 30,
    ret_mode: str = "close_to_close",
    eligible_col: str = "tradable",
) -> dict[str, dict[str, float]]:
    """纯内存计算因子在不同持有期（如 1/3/5/10/20 日）的前瞻 RankIC 衰减曲线，支持双口径。"""
    if periods is None:
        periods = [PeriodSlice("ALL", None, None)]
    clean_horizons = [int(h) for h in horizons]
    if any(h <= 0 for h in clean_horizons):
        raise ValueError(f"horizons must be positive integers, got {clean_horizons}")
    if ret_mode not in VALID_RET_MODES:
        raise ValueError(f"ret_mode must be one of {sorted(VALID_RET_MODES)}, got {ret_mode!r}")

    cols = _ordered_unique_cols(
        [
            symbol_col,
            date_col,
            factor_col,
            price_col if ret_mode == "close_to_close" else None,
            open_col if ret_mode == "open_to_open" else None,
            eligible_col if tradable_only else None,
            "is_suspended" if ret_mode == "open_to_open" else None,
            "is_one_word" if ret_mode == "open_to_open" else None,
            "is_limit_up" if ret_mode == "open_to_open" else None,
        ],
        df.columns,
    )
    base = df.select(cols).sort([symbol_col, date_col])

    exprs: list[pl.Expr] = []
    if ret_mode == "close_to_close":
        for h in clean_horizons:
            exprs.append(
                (pl.col(price_col).shift(-h).over(symbol_col) / pl.col(price_col) - 1.0).alias(f"_fwd_{h}d")
            )
        base = base.with_columns(exprs)
    else:
        next_open = pl.col(open_col).shift(-1).over(symbol_col)
        buyable = next_open.is_finite() & (next_open > 0)
        if "is_suspended" in base.columns:
            buyable = buyable & (~pl.col("is_suspended").shift(-1).over(symbol_col).fill_null(False))
        if "is_one_word" in base.columns and "is_limit_up" in base.columns:
            buyable = buyable & (
                ~(
                    pl.col("is_one_word").shift(-1).over(symbol_col).fill_null(False)
                    & pl.col("is_limit_up").shift(-1).over(symbol_col).fill_null(False)
                )
            )
        exprs.append(buyable.alias("_t1_buyable"))
        for h in clean_horizons:
            exit_open = pl.col(open_col).shift(-(h + 1)).over(symbol_col)
            exprs.append(
                pl.when((next_open > 0) & exit_open.is_finite())
                .then(exit_open / next_open - 1.0)
                .otherwise(None)
                .alias(f"_fwd_{h}d")
            )
        base = base.with_columns(exprs).filter(pl.col("_t1_buyable"))

    if tradable_only and eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))

    out: dict[str, dict[str, float]] = {p.name: {} for p in periods}
    for h in clean_horizons:
        r_col = f"_fwd_{h}d"
        sub = (
            base.select([date_col, factor_col, r_col])
            .filter(pl.col(factor_col).is_finite() & pl.col(r_col).is_finite())
            .with_columns(
                pl.col(factor_col).rank("average").over(date_col).alias("_fr"),
                pl.col(r_col).rank("average").over(date_col).alias("_rr"),
                pl.len().over(date_col).alias("_cs_n"),
            )
            .filter(pl.col("_cs_n") >= min_cs_n)
            .group_by(date_col)
            .agg(pl.corr("_fr", "_rr", method="pearson").alias("rank_ic"))
            .sort(date_col)
        )
        for p in periods:
            psub = sub
            if p.start is not None:
                psub = psub.filter(pl.col(date_col) >= p.start)
            if p.end is not None:
                psub = psub.filter(pl.col(date_col) <= p.end)
            arr = psub.get_column("rank_ic").to_numpy() if psub.height else np.array([], dtype=float)
            arr = arr[np.isfinite(arr)]
            out[p.name][f"{h}d"] = float(np.mean(arr)) if len(arr) else 0.0
    return out


def compute_active_correlations(
    df: pl.DataFrame,
    factor_col: str,
    reference_cols: Mapping[str, str] | Sequence[str],
    date_col: str = "dt",
    tradable_only: bool = True,
    top_k: int = 3,
    min_cs_n: int = 30,
    eligible_col: str = "tradable",
) -> list[list[Any]]:
    """计算候选因子与现役对照因子的平均横截面 Rank 相关系数，按绝对值降序返回 Top-K。"""
    ref_map = (
        dict(reference_cols)
        if isinstance(reference_cols, Mapping)
        else {str(c): str(c) for c in reference_cols}
    )
    base = df
    if tradable_only and eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))

    corrs: list[tuple[str, float]] = []
    for label, ref_col in ref_map.items():
        if ref_col == factor_col or ref_col not in base.columns:
            continue
        sub = (
            base.select([date_col, factor_col, ref_col])
            .filter(pl.col(factor_col).is_finite() & pl.col(ref_col).is_finite())
            .with_columns(
                pl.col(factor_col).rank("average").over(date_col).alias("_f1"),
                pl.col(ref_col).rank("average").over(date_col).alias("_f2"),
                pl.len().over(date_col).alias("_cs_n"),
            )
            .filter(pl.col("_cs_n") >= min_cs_n)
            .group_by(date_col)
            .agg(pl.corr("_f1", "_f2", method="pearson").alias("rho"))
        )
        arr = sub.get_column("rho").to_numpy() if sub.height else np.array([], dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr):
            corrs.append((str(label), float(np.mean(arr))))

    corrs.sort(key=lambda item: abs(item[1]), reverse=True)
    return [[label, round(val, 4)] for label, val in corrs[:top_k]]
