"""行业 ETF 轮动组合与归因层（Module 3 进攻组合 / Module 4 风控预留 / Module 5 四笔归因）。

纯内存、无 IO、不直接耦合 AKQuant 引擎；模块间遵循严格契约边界：
- Module 3 (`build_offensive_portfolio`): 仅负责进攻资产选基与归一化权重（sum == 1.0）；
- Module 4 (`apply_risk_overlay`): 统一承担组合级风控、仓位缩放与防御切换（当前仅执行 passthrough）；
- Module 5 (`compute_four_bucket_attribution`): NextOpen 对齐的外部四笔归因（Beta / Timing / Alpha / Friction）。
"""

from __future__ import annotations

from datetime import date
from typing import Any, Collection, Sequence

import numpy as np
import polars as pl


def select_rebalance_dates(
    sample_panel: pl.DataFrame,
    mode: str,
    phase: int = 0,
) -> list[date]:
    """按调仓频率 (`10d`/`5d`/`month_end`) 与起点相位生成调仓交易日列表。"""
    m = str(mode).strip().lower()
    if m == "month_end":
        if int(phase) != 0:
            raise ValueError(f"month_end mode only supports phase=0, got {phase}")
        return sorted(sample_panel.filter(pl.col("is_month_end")).select("dt").unique().get_column("dt").to_list())
    if m.endswith("d") and m[:-1].isdigit():
        step = int(m[:-1])
        ph = int(phase)
        if step < 1:
            raise ValueError(f"Invalid step in rebalance mode {mode!r}")
        if ph < 0 or ph >= step:
            raise ValueError(f"phase must be in [0, {step - 1}], got {phase}")
        all_dates = sorted(sample_panel.select("dt").unique().get_column("dt").to_list())
        return all_dates[ph::step]
    raise ValueError(f"Unsupported rebalance mode: {mode!r}")


def _select_with_buffer(
    ranked_syms: list[str],
    prev_held_pool: list[str],
    top_n: int,
    hold_top_n: int | None,
) -> list[str]:
    target_k = min(int(top_n), len(ranked_syms))
    if target_k == 0:
        return []
    if hold_top_n is not None and int(hold_top_n) > int(top_n) and prev_held_pool:
        hold_zone = set(ranked_syms[: int(hold_top_n)])
        rank_idx = {s: i for i, s in enumerate(ranked_syms)}
        kept = sorted([s for s in prev_held_pool if s in hold_zone], key=lambda s: rank_idx[s])[:target_k]
        kept_set = set(kept)
        fill = [s for s in ranked_syms if s not in kept_set][: target_k - len(kept)]
        return kept + fill
    return ranked_syms[:target_k]


def build_offensive_portfolio(
    panel: pl.DataFrame,
    rebal_dates: Sequence[date],
    score_col: str | None,
    top_n: int = 5,
    hold_top_n: int | None = 8,
    weighting: str = "equal",
    eligible_col: str = "in_pool",
) -> dict[date, dict[str, float]]:
    """Module 3：基于 Alpha 排序构建归一化进攻组合权重（每个调仓日权重严格之和为 1.0）。"""
    w_mode = str(weighting).strip().lower()
    if w_mode != "equal":
        raise NotImplementedError(
            f"Portfolio weighting {weighting!r} is reserved for Module 3 upgrade; currently supported: 'equal'."
        )

    rebal_sorted = sorted(set(rebal_dates))
    sub_all = panel.filter(pl.col("dt").is_in(rebal_sorted))
    day_map: dict[date, pl.DataFrame] = {
        k[0]: df_g for k, df_g in sub_all.partition_by("dt", as_dict=True).items()
    }
    weights_by_date: dict[date, dict[str, float]] = {}
    prev_held_pool: list[str] = []

    for dt_val in rebal_sorted:
        day_df = day_map.get(dt_val)
        if day_df is None or day_df.height == 0:
            continue
        pool_df = day_df.filter(pl.col(eligible_col).fill_null(False))

        if score_col is None:
            syms = pool_df.sort("symbol").get_column("symbol").to_list()
            if syms:
                w = 1.0 / len(syms)
                weights_by_date[dt_val] = {s: w for s in syms}
            continue

        scored = pool_df.filter(pl.col(score_col).is_finite()).sort(
            [score_col, "symbol"], descending=[True, False]
        )
        if scored.height == 0:
            continue

        ranked_syms = scored.get_column("symbol").to_list()
        picked_syms = _select_with_buffer(ranked_syms, prev_held_pool, top_n, hold_top_n)
        if not picked_syms:
            continue
        slot_w = 1.0 / len(picked_syms)
        weights_by_date[dt_val] = {s: slot_w for s in picked_syms}
        prev_held_pool = list(picked_syms)

    return weights_by_date


def apply_risk_overlay(
    offensive_weights_by_date: dict[date, dict[str, float]],
    panel: pl.DataFrame | None = None,
    risk_cfg: dict[str, Any] | None = None,
) -> dict[date, dict[str, float]]:
    """Module 4：独立风控覆盖层（保留四层风控配置契约，当前仅执行 passthrough + 现金缓冲）。"""
    del panel  # Reserved for dynamic Vol Targeting / Drawdown Guard / Defense Pool stages.
    cfg = risk_cfg or {}
    mode = str(cfg.get("mode", "passthrough")).strip().lower()
    max_total_weight = float(cfg.get("max_total_weight", 0.98))
    if not (0.0 < max_total_weight <= 1.0):
        raise ValueError(f"max_total_weight must be in (0, 1], got {max_total_weight}")

    vol_enabled = bool((cfg.get("vol_target") or {}).get("enabled", False))
    dd_enabled = bool((cfg.get("drawdown_guard") or {}).get("enabled", False))
    def_enabled = bool((cfg.get("defense_pool") or {}).get("enabled", False))

    if mode != "passthrough" or vol_enabled or dd_enabled or def_enabled:
        raise NotImplementedError(
            "Module 4 dynamic risk overlay (vol_target / drawdown_guard / defense_pool) is design-reserved "
            "and not executed yet; keep mode='passthrough' and sub-switches disabled."
        )

    out: dict[date, dict[str, float]] = {}
    for dt_val, w_map in offensive_weights_by_date.items():
        if not w_map:
            out[dt_val] = {}
            continue
        total_raw = sum(float(v) for v in w_map.values() if float(v) > 0.0)
        scale = (max_total_weight / total_raw) if total_raw > 0.0 else 0.0
        out[dt_val] = {str(s): float(v) * scale for s, v in w_map.items() if float(v) > 0.0}
    return out


def _segment_four_buckets(
    weights: dict[str, float],
    ret_map: dict[str, float],
    bm_ret: float,
    w_max: float,
    defense_symbols_set: set[str],
) -> tuple[float, float, float, float, float]:
    """计算单时段（整日/隔夜/日内）的 Beta、Timing、Alpha 及当前权益/防御权重。"""
    w_eq = sum(w for s, w in weights.items() if s not in defense_symbols_set)
    w_def = sum(w for s, w in weights.items() if s in defense_symbols_set)
    eq_ret_sum = sum(w * ret_map.get(s, 0.0) for s, w in weights.items() if s not in defense_symbols_set)
    def_ret_sum = sum(w * ret_map.get(s, 0.0) for s, w in weights.items() if s in defense_symbols_set)
    r_eq_pick = (eq_ret_sum / w_eq) if w_eq > 1e-12 else bm_ret

    beta = w_max * bm_ret
    timing = (w_eq - w_max) * bm_ret + def_ret_sum
    alpha = w_eq * (r_eq_pick - bm_ret)
    return beta, timing, alpha, w_eq, w_def


def _drift_weights(weights: dict[str, float], ret_map: dict[str, float]) -> dict[str, float]:
    if not weights:
        return {}
    port_ret = sum(w * ret_map.get(s, 0.0) for s, w in weights.items())
    denom = 1.0 + port_ret
    if denom <= 1e-12:
        return dict(weights)
    return {s: w * (1.0 + ret_map.get(s, 0.0)) / denom for s, w in weights.items() if w > 0.0}


def prepare_attribution_context(
    sample_panel: pl.DataFrame,
    eligible_col: str = "in_pool",
) -> dict[str, Any]:
    """预计算全样本期的个股/等权基准日度与隔夜/日内收益率查找表，供多相位归因复用。"""
    work = sample_panel.sort(["symbol", "dt"])
    if "prev_adj_close" not in work.columns:
        work = work.with_columns(pl.col("adj_close").shift(1).over("symbol").alias("prev_adj_close"))

    work = work.with_columns(
        pl.when(pl.col("prev_adj_close") > 0)
        .then(pl.col("adj_close") / pl.col("prev_adj_close") - 1.0)
        .otherwise(None)
        .alias("_ret_full"),
        pl.when(pl.col("prev_adj_close") > 0)
        .then(pl.col("adj_open") / pl.col("prev_adj_close") - 1.0)
        .otherwise(None)
        .alias("_ret_on"),
        pl.when(pl.col("adj_open") > 0)
        .then(pl.col("adj_close") / pl.col("adj_open") - 1.0)
        .otherwise(None)
        .alias("_ret_id"),
    )

    all_dates = sorted(work.select("dt").unique().get_column("dt").to_list())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    ret_full_by_dt: dict[date, dict[str, float]] = {d: {} for d in all_dates}
    ret_on_by_dt: dict[date, dict[str, float]] = {d: {} for d in all_dates}
    ret_id_by_dt: dict[date, dict[str, float]] = {d: {} for d in all_dates}
    bm_full_vals: dict[date, list[float]] = {d: [] for d in all_dates}
    bm_on_vals: dict[date, list[float]] = {d: [] for d in all_dates}
    bm_id_vals: dict[date, list[float]] = {d: [] for d in all_dates}

    for row in work.select(["symbol", "dt", eligible_col, "_ret_full", "_ret_on", "_ret_id"]).iter_rows(named=True):
        dt_val = row["dt"]
        sym = str(row["symbol"])
        in_p = bool(row[eligible_col])
        rf, ro, ri = row["_ret_full"], row["_ret_on"], row["_ret_id"]
        if rf is not None and np.isfinite(rf):
            ret_full_by_dt[dt_val][sym] = float(rf)
            if in_p:
                bm_full_vals[dt_val].append(float(rf))
        if ro is not None and np.isfinite(ro):
            ret_on_by_dt[dt_val][sym] = float(ro)
            if in_p:
                bm_on_vals[dt_val].append(float(ro))
        if ri is not None and np.isfinite(ri):
            ret_id_by_dt[dt_val][sym] = float(ri)
            if in_p:
                bm_id_vals[dt_val].append(float(ri))

    return {
        "all_dates": all_dates,
        "date_to_idx": date_to_idx,
        "ret_full_by_dt": ret_full_by_dt,
        "ret_on_by_dt": ret_on_by_dt,
        "ret_id_by_dt": ret_id_by_dt,
        "bm_full_by_dt": {d: (float(np.mean(v)) if v else 0.0) for d, v in bm_full_vals.items()},
        "bm_on_by_dt": {d: (float(np.mean(v)) if v else 0.0) for d, v in bm_on_vals.items()},
        "bm_id_by_dt": {d: (float(np.mean(v)) if v else 0.0) for d, v in bm_id_vals.items()},
    }


def compute_four_bucket_attribution(
    sample_panel: pl.DataFrame,
    target_weights_by_date: dict[date, dict[str, float]],
    akquant_daily_returns: dict[date, float],
    defense_symbol: str | None = "511010.SH",
    defense_symbols: Collection[str] | None = None,
    max_total_weight: float = 0.98,
    is_end: str | None = None,
    oos_start: str | None = None,
    eligible_col: str = "in_pool",
    context: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """严格对齐 NextOpen 时序的四笔外部归因：Beta + Timing + Alpha + Friction == AKQuant 真实日收益。"""
    if defense_symbols is not None:
        defense_symbols_set = {str(s) for s in defense_symbols if s}
    elif defense_symbol:
        defense_symbols_set = {str(defense_symbol)}
    else:
        defense_symbols_set = set()

    w_max = float(max_total_weight)
    ctx = context if context is not None else prepare_attribution_context(sample_panel, eligible_col=eligible_col)
    all_dates: list[date] = ctx["all_dates"]
    date_to_idx: dict[date, int] = ctx["date_to_idx"]
    ret_full_by_dt: dict[date, dict[str, float]] = ctx["ret_full_by_dt"]
    ret_on_by_dt: dict[date, dict[str, float]] = ctx["ret_on_by_dt"]
    ret_id_by_dt: dict[date, dict[str, float]] = ctx["ret_id_by_dt"]
    bm_full_by_dt: dict[date, float] = ctx["bm_full_by_dt"]
    bm_on_by_dt: dict[date, float] = ctx["bm_on_by_dt"]
    bm_id_by_dt: dict[date, float] = ctx["bm_id_by_dt"]

    exec_weights_by_date: dict[date, dict[str, float]] = {}
    for sig_dt, w_map in target_weights_by_date.items():
        idx = date_to_idx.get(sig_dt)
        if idx is not None and idx + 1 < len(all_dates):
            exec_weights_by_date[all_dates[idx + 1]] = dict(w_map)

    daily_records: list[dict[str, Any]] = []
    cur_w: dict[str, float] = {}

    for d in all_dates:
        bm_full = bm_full_by_dt[d]
        bm_on = bm_on_by_dt[d]
        bm_id = bm_id_by_dt[d]

        if d in exec_weights_by_date:
            if cur_w:
                b_on, t_on, a_on, _, _ = _segment_four_buckets(
                    cur_w, ret_on_by_dt[d], bm_on, w_max, defense_symbols_set
                )
            else:
                b_on, t_on, a_on = 0.0, 0.0, 0.0
            new_w = exec_weights_by_date[d]
            b_id, t_id, a_id, w_eq, w_def = _segment_four_buckets(
                new_w, ret_id_by_dt[d], bm_id, w_max, defense_symbols_set
            )
            beta = b_on + b_id
            timing = t_on + t_id
            alpha = a_on + a_id
            cur_w = _drift_weights(new_w, ret_id_by_dt[d])
        else:
            beta, timing, alpha, w_eq, w_def = _segment_four_buckets(
                cur_w, ret_full_by_dt[d], bm_full, w_max, defense_symbols_set
            )
            cur_w = _drift_weights(cur_w, ret_full_by_dt[d])

        theo_total = beta + timing + alpha
        r_real = float(akquant_daily_returns.get(d, 0.0))
        friction = r_real - theo_total
        sum_err = (beta + timing + alpha + friction) - r_real

        daily_records.append(
            {
                "dt": d,
                "real_ret": r_real,
                "beta": beta,
                "timing": timing,
                "alpha": alpha,
                "friction": friction,
                "sum_err": sum_err,
                "w_eq": w_eq,
                "w_def": w_def,
            }
        )

    is_end_dt = date.fromisoformat(is_end) if is_end else None
    oos_start_dt = date.fromisoformat(oos_start) if oos_start else None

    splits = {
        "ALL": daily_records,
        "IS": [r for r in daily_records if is_end_dt is None or r["dt"] <= is_end_dt],
        "OOS": [r for r in daily_records if oos_start_dt is None or r["dt"] >= oos_start_dt],
    }

    out: dict[str, dict[str, float]] = {}
    for sname, rows in splits.items():
        n = len(rows)
        if n == 0:
            out[sname] = {
                "n_days": 0,
                "real_arith_ann": 0.0,
                "beta_ann": 0.0,
                "timing_ann": 0.0,
                "alpha_ann": 0.0,
                "friction_ann": 0.0,
                "max_abs_daily_err": 0.0,
                "sum_err_ann": 0.0,
                "avg_eq_weight": 0.0,
                "avg_def_weight": 0.0,
            }
            continue
        out[sname] = {
            "n_days": n,
            "real_arith_ann": float(np.mean([r["real_ret"] for r in rows]) * 252.0),
            "beta_ann": float(np.mean([r["beta"] for r in rows]) * 252.0),
            "timing_ann": float(np.mean([r["timing"] for r in rows]) * 252.0),
            "alpha_ann": float(np.mean([r["alpha"] for r in rows]) * 252.0),
            "friction_ann": float(np.mean([r["friction"] for r in rows]) * 252.0),
            "max_abs_daily_err": float(np.max([abs(r["sum_err"]) for r in rows])),
            "sum_err_ann": float(np.mean([r["sum_err"] for r in rows]) * 252.0),
            "avg_eq_weight": float(np.mean([r["w_eq"] for r in rows])),
            "avg_def_weight": float(np.mean([r["w_def"] for r in rows])),
        }
    return out
