"""行业 ETF 轮动 · Module 2 Alpha 模型层（打分合成与非对称拥挤刹车）。

纯内存、无 IO、不耦合回测引擎；支持可插拔的多方法打分合成（等权中心化秩 / Missing-Safe 两层大类等权）与独立高位拥挤扣分。
"""

from __future__ import annotations

from datetime import date
from typing import Any, Callable, Sequence

import numpy as np
import polars as pl

from research.factors.etf_pv import apply_crowding_penalty, cs_centered_rank

AlphaMethodFn = Callable[..., tuple[pl.DataFrame, str | None]]
AlphaOverlayFn = Callable[..., tuple[pl.DataFrame, str, dict[str, Any] | None]]

ALPHA_METHOD_REGISTRY: dict[str, AlphaMethodFn] = {}
ALPHA_OVERLAY_REGISTRY: dict[str, AlphaOverlayFn] = {}


def register_alpha_method(name: str) -> Callable[[AlphaMethodFn], AlphaMethodFn]:
    """注册可插拔 Alpha 合成方法。"""

    def decorator(fn: AlphaMethodFn) -> AlphaMethodFn:
        ALPHA_METHOD_REGISTRY[name.strip().lower()] = fn
        return fn

    return decorator


def register_alpha_overlay(name: str) -> Callable[[AlphaOverlayFn], AlphaOverlayFn]:
    """注册可插拔 Alpha 信号后处理覆盖层（如拥挤刹车/护栏）。"""

    def decorator(fn: AlphaOverlayFn) -> AlphaOverlayFn:
        ALPHA_OVERLAY_REGISTRY[name.strip().lower()] = fn
        return fn

    return decorator


def build_equal_weight_rank_score(
    panel: pl.DataFrame,
    factor_directions: dict[str, float],
    out_col: str,
    eligible_col: str = "in_pool",
    allow_partial: bool = True,
) -> pl.DataFrame:
    """将多个不同量纲/方向因子统一转为候选池内中心化秩 (-0.5, +0.5)，再等权合并并重排。

    默认 `allow_partial=True`（Missing-Safe）：单个因子在冷启动预热期缺失时按当期有效因子均值重归一化，不阻断组合打分。
    """
    if not factor_directions:
        raise ValueError("factor_directions must not be empty")
    work = panel.sort(["symbol", "dt"])
    tmp_cols: list[str] = []
    rank_cols: list[str] = []
    for idx, (fcol, sign) in enumerate(factor_directions.items()):
        s_col = f"_ew_s_{out_col}_{idx}"
        r_col = f"_ew_r_{out_col}_{idx}"
        work = work.with_columns((pl.col(fcol) * float(sign)).alias(s_col))
        work = cs_centered_rank(work, col=s_col, out_col=r_col, eligible_col=eligible_col)
        tmp_cols.extend([s_col, r_col])
        rank_cols.append(r_col)

    raw_avg = f"_ew_avg_{out_col}"
    num_expr = pl.sum_horizontal(
        [pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(0.0) for c in rank_cols]
    )
    cnt_expr = pl.sum_horizontal([pl.col(c).is_finite().cast(pl.Float64) for c in rank_cols])
    cond_expr = (cnt_expr > 0.0) if allow_partial else (cnt_expr == float(len(rank_cols)))
    work = work.with_columns(
        pl.when(cond_expr).then(num_expr / cnt_expr).otherwise(None).alias(raw_avg)
    )
    tmp_cols.append(raw_avg)
    work = cs_centered_rank(work, col=raw_avg, out_col=out_col, eligible_col=eligible_col)
    return work.drop(tmp_cols)


def build_hierarchical_rank_score(
    panel: pl.DataFrame,
    pillars: Sequence[dict[str, Any]],
    out_col: str,
    eligible_col: str = "in_pool",
) -> pl.DataFrame:
    """两层结构化大类等权排序（Layer 1 组内中心化秩等权 → Layer 2 跨大类 Missing-Safe 加权合并 → 重排）。"""
    if not pillars:
        raise ValueError("pillars must not be empty when method='hierarchical_rank'")

    work = panel.sort(["symbol", "dt"])
    tmp_cols: list[str] = []
    pillar_terms: list[tuple[str, float]] = []

    for idx, pillar in enumerate(pillars):
        p_factors = {str(k): float(v) for k, v in (pillar.get("factors") or {}).items()}
        if not p_factors:
            raise ValueError(f"Pillar #{idx} ({pillar.get('name', idx)}) factors must not be empty")
        w_p = float(pillar.get("weight", 1.0))
        if w_p <= 0.0:
            raise ValueError(f"Pillar #{idx} weight must be positive, got {w_p}")
        p_col = f"_h_p_{out_col}_{idx}"
        work = build_equal_weight_rank_score(
            work,
            p_factors,
            out_col=p_col,
            eligible_col=eligible_col,
            allow_partial=True,
        )
        tmp_cols.append(p_col)
        pillar_terms.append((p_col, w_p))

    blend_col = f"_h_blend_{out_col}"
    w_num = pl.sum_horizontal(
        [pl.when(pl.col(c).is_finite()).then(pl.col(c) * w).otherwise(0.0) for c, w in pillar_terms]
    )
    w_den = pl.sum_horizontal(
        [pl.when(pl.col(c).is_finite()).then(pl.lit(w)).otherwise(0.0) for c, w in pillar_terms]
    )
    work = work.with_columns(
        pl.when(w_den > 1e-12).then(w_num / w_den).otherwise(None).alias(blend_col)
    )
    tmp_cols.append(blend_col)
    work = cs_centered_rank(work, col=blend_col, out_col=out_col, eligible_col=eligible_col)
    return work.drop(tmp_cols)


def apply_asymmetric_crowding_brake(
    panel: pl.DataFrame,
    signal_col: str,
    crowd_col: str = "crowd_amt_ts_pct",
    out_col: str = "score_braked",
    penalty_col: str = "crowd_penalty",
    threshold: float = 0.90,
    max_penalty: float = 0.25,
) -> pl.DataFrame:
    """非对称高位拥挤刹车：仅当拥挤度 > threshold 时线性扣分，其余区间 0 干预。"""
    return apply_crowding_penalty(
        panel,
        signal_col=signal_col,
        crowd_col=crowd_col,
        out_col=out_col,
        penalty_col=penalty_col,
        threshold=float(threshold),
        max_penalty=float(max_penalty),
    )


def summarize_crowding_triggers(
    panel: pl.DataFrame,
    rebal_dates: Sequence[date],
    signal_col: str,
    penalized_col: str,
    penalty_col: str = "crowd_penalty",
    top_n: int = 5,
    eligible_col: str = "in_pool",
) -> dict[str, Any]:
    """统计拥挤刹车在指定调仓日序列上的触发频次与对 Top-N 名单的实质影响。"""
    r_list = sorted(set(rebal_dates))
    sub_all = panel.filter(
        pl.col("dt").is_in(r_list)
        & pl.col(eligible_col).fill_null(False)
        & pl.col(signal_col).is_finite()
        & pl.col(penalized_col).is_finite()
    )
    day_map: dict[date, pl.DataFrame] = {
        k[0]: df_g for k, df_g in sub_all.partition_by("dt", as_dict=True).items()
    }
    total_periods = 0
    triggered_periods = 0
    pen_counts: list[int] = []
    top_changed_periods = 0

    for dt_val in r_list:
        day_df = day_map.get(dt_val)
        if day_df is None or day_df.height == 0:
            continue
        total_periods += 1
        k_pen = int(day_df.filter(pl.col(penalty_col) > 0.0).height)
        pen_counts.append(k_pen)
        if k_pen > 0:
            triggered_periods += 1
        top_before = set(
            day_df.sort([signal_col, "symbol"], descending=[True, False]).head(int(top_n)).get_column("symbol").to_list()
        )
        top_after = set(
            day_df.sort([penalized_col, "symbol"], descending=[True, False])
            .head(int(top_n))
            .get_column("symbol")
            .to_list()
        )
        if top_before != top_after:
            top_changed_periods += 1

    return {
        "total_periods": total_periods,
        "triggered_periods": triggered_periods,
        "trigger_rate": round(triggered_periods / total_periods, 4) if total_periods else 0.0,
        "avg_penalized_per_period": round(float(np.mean(pen_counts)), 3) if pen_counts else 0.0,
        "max_penalized_in_period": max(pen_counts) if pen_counts else 0,
        "top_n_changed_periods": top_changed_periods,
        "top_n_changed_rate": round(top_changed_periods / total_periods, 4) if total_periods else 0.0,
    }


@register_alpha_method("benchmark")
def _alpha_method_benchmark(
    panel: pl.DataFrame,
    cfg: dict[str, Any],
    out_col: str,
    eligible_col: str = "in_pool",
) -> tuple[pl.DataFrame, str | None]:
    del cfg, out_col, eligible_col
    return panel, None


@register_alpha_method("equal_weight_rank")
def _alpha_method_equal_weight_rank(
    panel: pl.DataFrame,
    cfg: dict[str, Any],
    out_col: str,
    eligible_col: str = "in_pool",
) -> tuple[pl.DataFrame, str | None]:
    factors = {str(k): float(v) for k, v in (cfg.get("factors") or {}).items()}
    if not factors:
        raise ValueError("alpha.factors must not be empty when method='equal_weight_rank'")
    work = build_equal_weight_rank_score(
        panel,
        factors,
        out_col=out_col,
        eligible_col=eligible_col,
        allow_partial=bool(cfg.get("allow_partial", True)),
    )
    return work, out_col


@register_alpha_method("hierarchical_rank")
def _alpha_method_hierarchical_rank(
    panel: pl.DataFrame,
    cfg: dict[str, Any],
    out_col: str,
    eligible_col: str = "in_pool",
) -> tuple[pl.DataFrame, str | None]:
    pillars = list(cfg.get("pillars") or [])
    work = build_hierarchical_rank_score(panel, pillars, out_col=out_col, eligible_col=eligible_col)
    return work, out_col


@register_alpha_overlay("crowding_brake")
def _alpha_overlay_crowding_brake(
    panel: pl.DataFrame,
    signal_col: str,
    overlay_cfg: dict[str, Any],
    out_prefix: str,
    rebal_dates_for_audit: Sequence[date] | None = None,
    top_n: int = 5,
    eligible_col: str = "in_pool",
) -> tuple[pl.DataFrame, str, dict[str, Any] | None]:
    braked_col = f"{out_prefix}_braked"
    pen_col = f"{out_prefix}_crowd_pen"
    work = apply_asymmetric_crowding_brake(
        panel,
        signal_col=signal_col,
        crowd_col=str(overlay_cfg.get("col", "crowd_amt_ts_pct")),
        out_col=braked_col,
        penalty_col=pen_col,
        threshold=float(overlay_cfg.get("threshold", 0.90)),
        max_penalty=float(overlay_cfg.get("max_penalty", 0.25)),
    )
    audit = (
        summarize_crowding_triggers(
            work,
            rebal_dates_for_audit,
            signal_col=signal_col,
            penalized_col=braked_col,
            penalty_col=pen_col,
            top_n=top_n,
            eligible_col=eligible_col,
        )
        if rebal_dates_for_audit
        else None
    )
    return work, braked_col, audit


def generate_alpha_scores(
    panel: pl.DataFrame,
    alpha_cfg: dict[str, Any] | None,
    out_prefix: str = "score",
    rebal_dates_for_audit: Sequence[date] | None = None,
    top_n: int = 5,
    eligible_col: str = "in_pool",
) -> tuple[pl.DataFrame, str | None, dict[str, Any] | None]:
    """Module 2 可插拔 Alpha 打分统一入口（基于方法与后处理插件注册表）。"""
    cfg = alpha_cfg or {}
    method = str(cfg.get("method", "benchmark")).strip().lower()
    method_fn = ALPHA_METHOD_REGISTRY.get(method)
    if method_fn is None:
        supported = ", ".join(repr(k) for k in sorted(ALPHA_METHOD_REGISTRY))
        raise NotImplementedError(
            f"Alpha method {method!r} is not implemented yet; supported: {supported}."
        )

    base_col = f"{out_prefix}_raw"
    work, cur_col = method_fn(panel, cfg, base_col, eligible_col=eligible_col)
    if cur_col is None:
        return work, None, None

    overlay_specs: list[tuple[str, dict[str, Any]]] = []
    brake_cfg = cfg.get("crowding_brake") or {}
    if bool(brake_cfg.get("enabled", False)):
        overlay_specs.append(("crowding_brake", dict(brake_cfg)))
    for ov in cfg.get("overlays") or []:
        if isinstance(ov, dict) and bool(ov.get("enabled", True)):
            ov_name = str(ov.get("name", "")).strip().lower()
            if ov_name:
                overlay_specs.append((ov_name, dict(ov)))

    if not overlay_specs:
        return work, cur_col, None

    audits: list[tuple[str, dict[str, Any]]] = []
    for idx, (ov_name, ov_cfg) in enumerate(overlay_specs):
        ov_fn = ALPHA_OVERLAY_REGISTRY.get(ov_name)
        if ov_fn is None:
            supported_ov = ", ".join(repr(k) for k in sorted(ALPHA_OVERLAY_REGISTRY))
            raise NotImplementedError(
                f"Alpha overlay {ov_name!r} is not implemented yet; supported: {supported_ov}."
            )
        ov_prefix = out_prefix if idx == 0 else f"{out_prefix}_ov{idx}"
        work, cur_col, ov_audit = ov_fn(
            work,
            cur_col,
            ov_cfg,
            out_prefix=ov_prefix,
            rebal_dates_for_audit=rebal_dates_for_audit,
            top_n=top_n,
            eligible_col=eligible_col,
        )
        if ov_audit is not None:
            audits.append((ov_name, ov_audit))

    if not audits:
        return work, cur_col, None
    if len(audits) == 1:
        return work, cur_col, audits[0][1]
    return work, cur_col, {name: aud for name, aud in audits}
