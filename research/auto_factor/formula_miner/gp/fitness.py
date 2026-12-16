"""GP 两阶段适应度评估器（Stage 1 向量化快评 + Stage 2 `pure_eval` v2.1 精确终审）。

设计要点：
- `compute_gp_fitness_score` 为纯 Python 评分函数（无 Polars 亦可单测）；
- `evaluate_candidate_gp_fast` 与 `PureEvalGPFitness` 复用同一份 `prepare_pure_eval_panel` PIT 面板
  与 `5x MAD + 31 申万一级 + log_circ_mv FWL OLS` 预处理，跳过 16 周期衰减谱/20 滞后半衰期/池内相关
  等重型画像，将演化期单因子评估压缩至 ~1s 级；
- Stage 2 `certify_elites` 将 Hall-of-Fame 精英全量送入 `evaluate_dsl_batch_pure` 终审 + TEDE 剪枝。
"""

from __future__ import annotations

import math
from datetime import date
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from research.auto_factor.formula_miner.ast_guard import parse_dsl
from research.auto_factor.formula_miner.gp.types import GPConfig, GPIndividual

if TYPE_CHECKING:
    import polars as pl


def compute_gp_fitness_score(
    metrics: Mapping[str, Any],
    *,
    ast_size: int,
    cfg: GPConfig,
    pure_eval_cfg: Mapping[str, Any] | None = None,
) -> tuple[float, bool, bool]:
    """根据 `pure_eval` v2.1 对齐指标计算抗膨胀复合适应度 `(fitness, hard_pass, sign_inverted)`。"""
    pe = pure_eval_cfg or {}
    min_cov = float(pe.get("min_coverage", 0.85))
    min_ret = float(pe.get("min_retention", 0.60))
    req_worst_phase = bool(pe.get("core_require_worst_phase_pos", True))

    cov = float(metrics.get("coverage_rate") or 0.0)
    o2o_ric = float(metrics.get("o2o_rank_ic") if metrics.get("o2o_rank_ic") is not None else (metrics.get("mean_rank_ic") or 0.0))
    retention = float(metrics.get("retention") or 0.0)
    long_ex = float(metrics.get("long_excess_ann_ret") or 0.0)
    mono = float(metrics.get("monotonicity") or 0.0)
    worst_phase = float(
        metrics.get("worst_phase_o2o_ric") if metrics.get("worst_phase_o2o_ric") is not None else o2o_ric
    )

    sign_inverted = o2o_ric < -0.005
    hard_pass = (
        cov >= min_cov
        and o2o_ric > 0.0
        and retention >= min_ret
        and long_ex > 0.0
        and (worst_phase > 0.0 if req_worst_phase else True)
    )
    bloat_penalty = float(cfg.parsimony_coef) * float(max(0, int(ast_size) - int(cfg.parsimony_free_nodes)))

    if hard_pass:
        mono_factor = math.sqrt(max(0.0, mono))
        fitness = o2o_ric * mono_factor - bloat_penalty
    else:
        # 保留轻微梯度以便锦标赛优先挑选接近及格线的个体，但严格低于任何 hard_pass 个体
        ic_hint = 0.25 * max(0.0, o2o_ric) if o2o_ric > 0.0 else o2o_ric
        fitness = ic_hint - 0.05 - bloat_penalty

    return round(float(fitness), 6), bool(hard_pass), bool(sign_inverted)


def _annualized_ret_and_sharpe(returns: Sequence[float], periods_per_year: float) -> tuple[float, float]:
    import numpy as np

    arr = np.asarray(returns, dtype=float)
    clean = arr[np.isfinite(arr)]
    n = len(clean)
    if n == 0:
        return 0.0, 0.0
    nav = float(np.prod(1.0 + clean))
    ann_ret = nav ** (periods_per_year / n) - 1.0 if nav > 0 else -1.0
    sd = float(np.std(clean, ddof=1)) if n > 1 else 0.0
    sharpe = float(np.mean(clean) / sd * math.sqrt(periods_per_year)) if n > 1 and sd > 1e-12 else 0.0
    return ann_ret, sharpe


def evaluate_candidate_gp_fast(
    panel: "pl.DataFrame",
    clean_col: str,
    *,
    holding_days: int = 5,
    n_quantiles: int = 10,
    eligible_col: str = "_eligible_is",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    """Stage 1 向量化快速评估（仅计算核心方向/全相位/10分组单调性与毛多头，严格对齐 v2.1）。"""
    import numpy as np
    import polars as pl

    h = int(holding_days)
    nq = int(n_quantiles)
    o2o_col = f"_o2o_fwd_{h}d"
    c2c_col = f"_c2c_fwd_{h}d"
    need_cols = [c for c in ("dt", clean_col, o2o_col, c2c_col, eligible_col) if c in panel.columns]
    work = panel.select(need_cols)

    if eligible_col in work.columns:
        work = work.filter(pl.col(eligible_col))
    if start_date is not None:
        work = work.filter(pl.col("dt") >= start_date)
    if end_date is not None:
        work = work.filter(pl.col("dt") <= end_date)

    if work.height == 0:
        return {
            "coverage_rate": 0.0,
            "o2o_rank_ic": 0.0,
            "c2c_rank_ic": 0.0,
            "retention": 0.0,
            "o2o_rank_icir": 0.0,
            "worst_phase_o2o_ric": 0.0,
            "long_excess_ann_ret": 0.0,
            "monotonicity": 0.0,
            "avg_cs_n": 0.0,
        }

    daily_cov = (
        work.group_by("dt")
        .agg((pl.col(clean_col).is_finite().sum() / pl.len()).alias("cov"))
        .get_column("cov")
        .to_numpy()
        .astype(float)
    )
    daily_cov = daily_cov[np.isfinite(daily_cov)]
    coverage_rate = float(np.mean(daily_cov)) if len(daily_cov) else 0.0

    # 计算 O2O 日度 RankIC + 10 分组收益
    o2o_sub = (
        work.filter(pl.col(clean_col).is_finite() & pl.col(o2o_col).is_finite())
        .with_columns(
            pl.col(clean_col).rank("average").over("dt").alias("_f_rk"),
            pl.col(o2o_col).rank("average").over("dt").alias("_r_rk"),
            (
                ((pl.col(clean_col).rank("ordinal").over("dt") - 1) * nq // pl.len().over("dt")).clip(0, nq - 1) + 1
            ).alias("_q"),
            pl.len().over("dt").alias("_cs_n"),
        )
        .filter(pl.col("_cs_n") >= int(min_cs_n))
    )
    if o2o_sub.height == 0:
        return {
            "coverage_rate": round(coverage_rate, 4),
            "o2o_rank_ic": 0.0,
            "c2c_rank_ic": 0.0,
            "retention": 0.0,
            "o2o_rank_icir": 0.0,
            "worst_phase_o2o_ric": 0.0,
            "long_excess_ann_ret": 0.0,
            "monotonicity": 0.0,
            "avg_cs_n": 0.0,
        }

    daily_o2o = (
        o2o_sub.group_by("dt")
        .agg(
            pl.corr("_f_rk", "_r_rk", method="pearson").alias("ric"),
            pl.col(o2o_col).mean().alias("mkt"),
            pl.len().alias("n"),
        )
        .sort("dt")
    )
    all_dates = daily_o2o.get_column("dt").to_list()
    ic_map = {r["dt"]: float(r["ric"]) for r in daily_o2o.iter_rows(named=True) if np.isfinite(r["ric"])}
    mkt_map = {r["dt"]: float(r["mkt"]) for r in daily_o2o.iter_rows(named=True) if np.isfinite(r["mkt"])}
    avg_cs_n = float(daily_o2o.get_column("n").mean() or 0.0)

    daily_q = o2o_sub.group_by(["dt", "_q"]).agg(pl.col(o2o_col).mean().alias("q_ret"))
    q_map: dict[date, dict[int, float]] = {}
    for row in daily_q.iter_rows(named=True):
        q_map.setdefault(row["dt"], {})[int(row["_q"])] = float(row["q_ret"])

    # 计算 C2C 日度 RankIC 留存基准
    c2c_ric = 0.0
    if c2c_col in work.columns:
        c2c_sub = (
            work.filter(pl.col(clean_col).is_finite() & pl.col(c2c_col).is_finite())
            .with_columns(
                pl.col(clean_col).rank("average").over("dt").alias("_f_rk"),
                pl.col(c2c_col).rank("average").over("dt").alias("_r_rk"),
                pl.len().over("dt").alias("_cs_n"),
            )
            .filter(pl.col("_cs_n") >= int(min_cs_n))
        )
        if c2c_sub.height > 0:
            c2c_daily = (
                c2c_sub.group_by("dt")
                .agg(pl.corr("_f_rk", "_r_rk", method="pearson").alias("ric"))
                .sort("dt")
            )
            c2c_dates = c2c_daily.get_column("dt").to_list()
            c2c_map = {r["dt"]: float(r["ric"]) for r in c2c_daily.iter_rows(named=True) if np.isfinite(r["ric"])}
            c2c_ph_means = []
            for offset in range(max(1, h)):
                vals = [c2c_map[d] for d in c2c_dates[offset::max(1, h)] if d in c2c_map]
                if vals:
                    c2c_ph_means.append(float(np.mean(vals)))
            if c2c_ph_means:
                c2c_ric = float(np.mean(c2c_ph_means))

    # 全相位聚合（与 research/factors/eval.py 一致）
    periods_per_year = 252.0 / float(max(1, h))
    phase_ric_means: list[float] = []
    phase_icirs: list[float] = []
    phase_long_exs: list[float] = []
    phase_monos: list[float] = []

    for offset in range(max(1, h)):
        ph_dates = [d for d in all_dates[offset::max(1, h)] if d in ic_map]
        if not ph_dates:
            continue
        rics = np.asarray([ic_map[d] for d in ph_dates], dtype=float)
        mean_r = float(np.mean(rics))
        sd_r = float(np.std(rics, ddof=1)) if len(rics) > 1 else 0.0
        icir = float(mean_r / sd_r) if sd_r > 1e-12 else 0.0
        phase_ric_means.append(mean_r)
        phase_icirs.append(icir)

        q_ann_vals = []
        for qi in range(1, nq + 1):
            r_seq = [q_map.get(d, {}).get(qi, float("nan")) for d in ph_dates]
            ann_r, _ = _annualized_ret_and_sharpe(r_seq, periods_per_year)
            q_ann_vals.append(ann_r)
        long_ex_seq = [q_map.get(d, {}).get(nq, float("nan")) - mkt_map.get(d, float("nan")) for d in ph_dates]
        long_ex_ann, _ = _annualized_ret_and_sharpe(long_ex_seq, periods_per_year)
        phase_long_exs.append(long_ex_ann)

        if np.std(q_ann_vals) > 0:
            q_ranks = np.argsort(np.argsort(q_ann_vals)) + 1
            mono = float(np.corrcoef(np.arange(1, nq + 1), q_ranks)[0, 1])
        else:
            mono = 0.0
        phase_monos.append(mono)

    o2o_ric = float(np.mean(phase_ric_means)) if phase_ric_means else 0.0
    worst_phase_ric = float(np.min(phase_ric_means)) if phase_ric_means else o2o_ric
    o2o_ricir_ann = (float(np.mean(phase_icirs)) * math.sqrt(periods_per_year)) if phase_icirs else 0.0
    long_ex = float(np.mean(phase_long_exs)) if phase_long_exs else 0.0
    mono_val = float(np.mean(phase_monos)) if phase_monos else 0.0
    retention = (o2o_ric / c2c_ric) if c2c_ric > 0.005 else (1.0 if o2o_ric > 0.0 else 0.0)

    return {
        "coverage_rate": round(coverage_rate, 4),
        "avg_cs_n": round(avg_cs_n, 1),
        "o2o_rank_ic": round(o2o_ric, 4),
        "c2c_rank_ic": round(c2c_ric, 4),
        "retention": round(retention, 4),
        "o2o_rank_icir": round(o2o_ricir_ann, 3),
        "worst_phase_o2o_ric": round(worst_phase_ric, 4),
        "long_excess_ann_ret": round(long_ex, 4),
        "monotonicity": round(mono_val, 4),
        "sign_inverted": bool(o2o_ric < -0.005),
    }


class PureEvalGPFitness:
    """实现 `CandidateEvaluator` 协议的 Polars 双阶段 GP 评估器。"""

    def __init__(
        self,
        panel: "pl.DataFrame",
        cfg: Mapping[str, Any],
        gp_cfg: GPConfig,
        *,
        ref_cols: Mapping[str, str] | None = None,
    ) -> None:
        from research.auto_factor.common.pure_eval import prepare_pure_eval_panel

        self.cfg = dict(cfg)
        self.gp_cfg = gp_cfg
        pe = self.cfg.get("pure_eval") or {}
        h = int(pe.get("holding_days", 5))
        if "_eligible_is" not in panel.columns or f"_o2o_fwd_{h}d" not in panel.columns or ref_cols is None:
            prep_panel, prep_refs = prepare_pure_eval_panel(panel, self.cfg)
            self.panel = prep_panel
            self.ref_cols = dict(ref_cols) if ref_cols is not None else prep_refs
        else:
            self.panel = panel
            self.ref_cols = dict(ref_cols)

    def evaluate_batch(self, exprs: Sequence[str], *, generation: int) -> list[dict[str, Any]]:
        """Stage 1 批量编译、行业市值中性化并快速打分（即算即弃，零列泄漏）。"""
        del generation
        if not exprs:
            return []

        from research.auto_factor.common.pure_eval import preprocess_in_pool
        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch

        win = self.cfg.get("window") or {}
        prep = self.cfg.get("preprocess") or {}
        pe = self.cfg.get("pure_eval") or {}

        start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else None
        is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else None
        holding_days = int(pe.get("holding_days", 5))
        n_quantiles = int(pe.get("n_quantiles", 10))
        min_cs_n = int(pe.get("min_cs_n", 30))

        elig_col = "_eligible_is" if "_eligible_is" in self.panel.columns else "eligible_pool"
        ind_raw = prep.get("industry_col")
        size_raw = prep.get("size_col")
        ind_col = str(ind_raw) if ind_raw and str(ind_raw) in self.panel.columns else None
        size_col = str(size_raw) if size_raw and str(size_raw) in self.panel.columns else None
        n_mad = float(prep.get("n_mad", 5.0))
        min_ind = int(prep.get("min_ind_count", 5))

        name_map = {f"_gp_raw_{idx}": expr for idx, expr in enumerate(exprs)}
        work = compile_and_eval_batch(self.panel, name_map, allow_min_k=self.gp_cfg.allow_min_k)

        out: list[dict[str, Any]] = []
        for idx, expr in enumerate(exprs):
            raw_col = f"_gp_raw_{idx}"
            clean_col = f"_gp_clean_{idx}"
            work = preprocess_in_pool(
                work,
                factor_col=raw_col,
                eligible_col=elig_col,
                out_col=clean_col,
                n_mad=n_mad,
                industry_col=ind_col,
                size_col=size_col,
                min_ind_count=min_ind,
                date_col="dt",
            )
            metrics = evaluate_candidate_gp_fast(
                work,
                clean_col,
                holding_days=holding_days,
                n_quantiles=n_quantiles,
                eligible_col=elig_col,
                min_cs_n=min_cs_n,
                start_date=start_dt,
                end_date=is_end_dt,
            )
            work = work.drop([raw_col, clean_col])
            ast_size = parse_dsl(expr, allow_min_k=self.gp_cfg.allow_min_k).size
            fitness, hard_pass, sign_inverted = compute_gp_fitness_score(
                metrics,
                ast_size=ast_size,
                cfg=self.gp_cfg,
                pure_eval_cfg=pe,
            )
            out.append(
                {
                    "expr": expr,
                    "fitness": fitness,
                    "hard_pass": hard_pass,
                    "sign_inverted": sign_inverted,
                    "metrics": metrics,
                }
            )
        return out

    def certify_elites(
        self,
        elites: Sequence[GPIndividual],
        *,
        existing_records: Sequence[Mapping[str, Any]] = (),
    ) -> list[dict[str, Any]]:
        """Stage 2 精确终审：将 Hall-of-Fame 精英送入完整 `pure_eval` v2.1 + TEDE 剪枝。"""
        if not elites:
            return []

        from research.auto_factor.common.pure_eval import evaluate_dsl_batch_pure

        formulas = {f"gp_elite_{idx:02d}": ind.expr for idx, ind in enumerate(elites, start=1)}
        eng_cfg = self.cfg.get("engine") or {}
        enable_tede = bool(eng_cfg.get("enable_tede_pruning", True))
        results, _ = evaluate_dsl_batch_pure(
            self.panel,
            formulas,
            ref_cols=self.ref_cols,
            existing_records=existing_records,
            cfg=self.cfg,
            allow_min_k=self.gp_cfg.allow_min_k,
            keep_passed_cols=False,
            enable_tede_pruning=enable_tede,
        )
        return results
