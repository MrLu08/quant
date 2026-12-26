"""GP 两阶段适应度评估器（Stage 1 向量化快评 + Stage 2 `pure_eval` v2.2 精确终审）。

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

from research.auto_factor.common.trajectory import compute_long_side_diagnostics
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
    """根据 `pure_eval` v2.2 对齐指标计算抗膨胀复合适应度 `(fitness, hard_pass, sign_inverted)`。"""
    pe = pure_eval_cfg or {}
    min_cov = float(pe.get("min_coverage", 0.85))
    min_ret = float(pe.get("min_retention", 0.60))
    req_worst_phase = bool(pe.get("core_require_worst_phase_pos", True))

    cov = float(metrics.get("coverage_rate") or 0.0)
    o2o_ric = float(metrics.get("o2o_rank_ic") if metrics.get("o2o_rank_ic") is not None else (metrics.get("mean_rank_ic") or 0.0))
    retention = float(metrics.get("retention") or 0.0)
    long_ex = float(metrics.get("long_excess_ann_ret") or 0.0)
    net_long_ex = (
        float(metrics["net_long_excess_ann_ret"])
        if metrics.get("net_long_excess_ann_ret") is not None
        else long_ex
    )
    q_top_turn = float(metrics.get("q_top_turnover") or 0.0)
    max_pool_corr = abs(float(metrics.get("max_pool_corr") or 0.0))
    mono = float(metrics.get("monotonicity") or 0.0)
    worst_phase = float(
        metrics.get("worst_phase_o2o_ric") if metrics.get("worst_phase_o2o_ric") is not None else o2o_ric
    )

    sign_inverted = o2o_ric < -0.005
    min_ic = float(pe.get("satellite_min_o2o_ric", 0.012))
    hard_pass = (
        cov >= min_cov
        and o2o_ric >= min_ic
        and retention >= min_ret
        and long_ex > 0.0
        and (worst_phase > 0.0 if req_worst_phase else True)
    )
    bloat_penalty = float(cfg.parsimony_coef) * float(max(0, int(ast_size) - int(cfg.parsimony_free_nodes)))

    if hard_pass:
        diag = compute_long_side_diagnostics(
            metrics,
            ic_weight=cfg.fitness_ic_weight,
            long_ex_weight=cfg.fitness_long_ex_weight,
            long_ex_cap=cfg.fitness_long_ex_cap,
            inversion_penalty=cfg.fitness_inversion_penalty,
        )
        long_ex_capped = min(max(long_ex, 0.0), float(cfg.fitness_long_ex_cap))
        net_ex_clipped = min(
            max(net_long_ex, float(cfg.fitness_net_long_ex_floor)),
            float(cfg.fitness_net_long_ex_cap),
        )
        base_alpha = (
            float(cfg.fitness_ic_weight) * o2o_ric
            + float(cfg.fitness_long_ex_weight) * long_ex_capped
            + float(cfg.fitness_net_long_ex_weight) * net_ex_clipped
        )
        mono_factor = math.sqrt(max(0.0, mono))
        raw_icir = metrics.get("o2o_rank_icir")
        icir_w = float(cfg.fitness_icir_weight)
        if raw_icir is not None and icir_w > 0.0:
            icir_val = min(max(float(raw_icir), 0.0), 5.0)
            icir_mult = 1.0 + icir_w * (icir_val / 3.0 - 1.0)
        else:
            icir_mult = 1.0
        inv_q69 = max(0.0, -float(diag["top_half_spread"])) if diag["top_half_spread"] is not None else 0.0
        inv_q5 = max(0.0, -float(diag["q10_minus_q5"])) if diag["q10_minus_q5"] is not None else 0.0
        inv_pen = float(cfg.fitness_inversion_penalty) * (inv_q69 + inv_q5)
        turn_pen = float(cfg.fitness_turnover_penalty) * max(0.0, q_top_turn - float(cfg.fitness_turnover_threshold))
        corr_pen = float(cfg.fitness_corr_penalty) * max(0.0, max_pool_corr - float(cfg.fitness_corr_threshold))
        fitness = base_alpha * mono_factor * icir_mult - inv_pen - turn_pen - corr_pen - bloat_penalty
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
    one_way_cost: float = 0.0015,
    eligible_col: str = "_eligible_is",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    """Stage 1 向量化快速评估（对齐 v2.2：含全相位/10分组/Q10换手与扣费净超额 NetLEx）。"""
    import numpy as np
    import polars as pl

    h = int(holding_days)
    nq = int(n_quantiles)
    o2o_col = f"_o2o_fwd_{h}d"
    c2c_col = f"_c2c_fwd_{h}d"
    need_cols = [c for c in ("symbol", "dt", clean_col, o2o_col, c2c_col, eligible_col) if c in panel.columns]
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
            "net_long_excess_ann_ret": 0.0,
            "q_top_turnover": 0.0,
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
            "net_long_excess_ann_ret": 0.0,
            "q_top_turnover": 0.0,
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

    top_q_map: dict[date, set[str]] = {}
    if "symbol" in o2o_sub.columns:
        top_q_df = (
            o2o_sub.filter(pl.col("_q") == nq)
            .group_by("dt")
            .agg(pl.col("symbol").alias("syms"))
        )
        for row in top_q_df.iter_rows(named=True):
            top_q_map[row["dt"]] = set(row["syms"])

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

    # 全相位聚合（与 research/factors/eval.py 严格一致，含 Q10 换手与 NetLEx）
    periods_per_year = 252.0 / float(max(1, h))
    phase_ric_means: list[float] = []
    phase_icirs: list[float] = []
    phase_long_exs: list[float] = []
    phase_net_long_exs: list[float] = []
    phase_turns: list[float] = []
    phase_short_exs: list[float] = []
    phase_monos: list[float] = []
    phase_q_ann: dict[int, list[float]] = {qi: [] for qi in range(1, nq + 1)}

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
            phase_q_ann[qi].append(ann_r)
        long_ex_arr = np.asarray(
            [q_map.get(d, {}).get(nq, float("nan")) - mkt_map.get(d, float("nan")) for d in ph_dates],
            dtype=float,
        )
        long_ex_ann, _ = _annualized_ret_and_sharpe(long_ex_arr, periods_per_year)
        phase_long_exs.append(long_ex_ann)

        turns: list[float] = []
        costs = np.zeros(len(ph_dates), dtype=float)
        prev_set: set[str] | None = None
        for idx_d, d in enumerate(ph_dates):
            cur_set = top_q_map.get(d, set())
            if idx_d == 0:
                costs[idx_d] = float(one_way_cost) if cur_set else 0.0
            elif prev_set and cur_set:
                t_val = 1.0 - len(cur_set & prev_set) / max(len(cur_set), len(prev_set))
                turns.append(t_val)
                costs[idx_d] = 2.0 * t_val * float(one_way_cost)
            prev_set = cur_set
        phase_turns.append(float(np.mean(turns)) if turns else 0.0)
        net_long_ex_ann, _ = _annualized_ret_and_sharpe(long_ex_arr - costs, periods_per_year)
        phase_net_long_exs.append(net_long_ex_ann)

        short_ex_seq = [mkt_map.get(d, float("nan")) - q_map.get(d, {}).get(1, float("nan")) for d in ph_dates]
        short_ex_ann, _ = _annualized_ret_and_sharpe(short_ex_seq, periods_per_year)
        phase_short_exs.append(short_ex_ann)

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
    net_long_ex = float(np.mean(phase_net_long_exs)) if phase_net_long_exs else 0.0
    top_turnover = float(np.mean(phase_turns)) if phase_turns else 0.0
    short_ex = float(np.mean(phase_short_exs)) if phase_short_exs else 0.0
    mono_val = float(np.mean(phase_monos)) if phase_monos else 0.0
    retention = (o2o_ric / c2c_ric) if c2c_ric > 0.005 else (1.0 if o2o_ric > 0.0 else 0.0)
    q_rets = {
        f"Q{qi}": round(float(np.mean(vals)), 4)
        for qi, vals in phase_q_ann.items()
        if vals
    }

    return {
        "coverage_rate": round(coverage_rate, 4),
        "avg_cs_n": round(avg_cs_n, 1),
        "o2o_rank_ic": round(o2o_ric, 4),
        "c2c_rank_ic": round(c2c_ric, 4),
        "retention": round(retention, 4),
        "o2o_rank_icir": round(o2o_ricir_ann, 3),
        "worst_phase_o2o_ric": round(worst_phase_ric, 4),
        "long_excess_ann_ret": round(long_ex, 4),
        "net_long_excess_ann_ret": round(net_long_ex, 4),
        "q_top_turnover": round(top_turnover, 4),
        "short_excess_ann_ret": round(short_ex, 4),
        "quantiles_ann_ret": q_rets,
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
        warm_start_records: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import prepare_pure_eval_panel
        from research.auto_factor.formula_miner.dsl import FIELD_SPECS

        self.cfg = dict(cfg)
        self.gp_cfg = gp_cfg
        win = self.cfg.get("window") or {}
        pe = self.cfg.get("pure_eval") or {}
        prep = self.cfg.get("preprocess") or {}
        h = int(pe.get("holding_days", 5))
        if "_eligible_is" not in panel.columns or f"_o2o_fwd_{h}d" not in panel.columns or ref_cols is None:
            prep_panel, prep_refs = prepare_pure_eval_panel(panel, self.cfg)
            self.panel = prep_panel
            self.ref_cols = dict(ref_cols) if ref_cols is not None else prep_refs
        else:
            self.panel = panel
            self.ref_cols = dict(ref_cols)

        elig_col = "_eligible_is" if "_eligible_is" in self.panel.columns else "eligible_pool"
        intra_cols = [c for c in self.panel.columns if c.startswith("__intra__")] if gp_cfg.allow_min_k else []
        cand_cols = [
            "symbol",
            "dt",
            elig_col,
            str(prep.get("industry_col") or ""),
            str(prep.get("size_col") or ""),
            f"_o2o_fwd_{h}d",
            f"_c2c_fwd_{h}d",
            *FIELD_SPECS.keys(),
            *intra_cols,
        ]
        keep_cols = [c for c in dict.fromkeys(cand_cols) if c and c in self.panel.columns]
        self._stage1_panel = self.panel.select(keep_cols).sort(["symbol", "dt"])
        self.available_fields: tuple[str, ...] = tuple(
            f for f in FIELD_SPECS.keys() if f in self._stage1_panel.columns
        )

        # 一次性建立合格样本键索引，所有缓存向量共享此 (symbol, dt) 顺序（零重复字符串键）
        start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else None
        is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else None
        elig_expr = pl.col(elig_col).fill_null(False) if elig_col in self._stage1_panel.columns else pl.lit(True)
        if start_dt is not None:
            elig_expr = elig_expr & (pl.col("dt") >= start_dt)
        if is_end_dt is not None:
            elig_expr = elig_expr & (pl.col("dt") <= is_end_dt)

        ref_keys = self._stage1_panel.filter(elig_expr).select(["symbol", "dt"]).sort(["dt", "symbol"])
        self._ref_keys: pl.DataFrame | None = ref_keys
        n_rows = ref_keys.height
        if n_rows > 0:
            dt_vals = ref_keys.get_column("dt").to_numpy()
            change_idx = np.flatnonzero(dt_vals[1:] != dt_vals[:-1]) + 1
            self._ref_dt_starts: Any = np.concatenate(([0], change_idx))
            self._ref_dt_ends: Any = np.concatenate((change_idx, [n_rows]))
        else:
            self._ref_dt_starts = np.empty(0, dtype=np.int64)
            self._ref_dt_ends = np.empty(0, dtype=np.int64)

        self._clean_cache: dict[str, Any] = {}
        self._cache_fitness: dict[str, float] = {}
        self._warm_exprs: list[str] = []
        self._warm_expr_set: set[str] = set()
        self._ref_expr_set: set[str] = set()
        self._ref_rank_mat: Any = None
        self._ref_mask_mat: Any = None
        self._max_cache_items = max(int(gp_cfg.max_evals) + len(warm_start_records), 256)
        if warm_start_records:
            self._seed_warm_start_cache(warm_start_records)

    def _seed_warm_start_cache(self, warm_start_records: Sequence[Mapping[str, Any]]) -> None:
        """将本批挖掘已挂载 `{fname}_clean` 的全部热启动精英预填进相关性缓存并建立快速秩矩阵（绝不触碰外部因子库）。"""
        import numpy as np
        import polars as pl

        from research.auto_factor.formula_miner.pruner import format_dsl, simplify_ast

        pe = self.cfg.get("pure_eval") or {}
        holding_days = int(pe.get("holding_days", 5))
        if self._ref_keys is None or self._ref_keys.height == 0:
            return

        ranked_warm = sorted(
            warm_start_records,
            key=lambda r: float(
                compute_long_side_diagnostics(
                    r.get("metrics") or {},
                    holding_days=holding_days,
                    ic_weight=self.gp_cfg.fitness_ic_weight,
                    long_ex_weight=self.gp_cfg.fitness_long_ex_weight,
                    net_long_ex_weight=self.gp_cfg.fitness_net_long_ex_weight,
                    long_ex_cap=self.gp_cfg.fitness_long_ex_cap,
                    net_long_ex_cap=self.gp_cfg.fitness_net_long_ex_cap,
                    net_long_ex_floor=self.gp_cfg.fitness_net_long_ex_floor,
                    inversion_penalty=self.gp_cfg.fitness_inversion_penalty,
                )["long_quality_score"]
                or 0.0
            ),
            reverse=True,
        )
        warm_entries: list[tuple[str, str]] = []
        seen_canon: set[str] = set()
        for rec in ranked_warm:
            fname = str(rec.get("factor_name") or "").strip()
            raw_expr = str(rec.get("expr") or "").strip()
            if not fname or not raw_expr:
                continue
            clean_col = f"{fname}_clean"
            if clean_col not in self.panel.columns:
                continue
            try:
                canon_expr = format_dsl(simplify_ast(parse_dsl(raw_expr, allow_min_k=bool(self.gp_cfg.allow_min_k))))
            except ValueError:
                continue
            if canon_expr in seen_canon:
                continue
            seen_canon.add(canon_expr)
            warm_entries.append((canon_expr, clean_col))
            if len(warm_entries) >= 200:
                break

        if not warm_entries:
            return

        warm_clean_cols = list(dict.fromkeys(col for _, col in warm_entries))
        elig_view = self._ref_keys.join(
            self.panel.select(["symbol", "dt", *warm_clean_cols]),
            on=["symbol", "dt"],
            how="left",
        )
        for canon_expr, clean_col in warm_entries:
            self._warm_exprs.append(canon_expr)
            self._warm_expr_set.add(canon_expr)
            self._ref_expr_set.add(canon_expr)
            arr = (
                elig_view.get_column(clean_col)
                .cast(pl.Float32)
                .fill_null(float("nan"))
                .to_numpy()
            )
            vec = np.array(arr, dtype=np.float32, copy=True)
            vec.setflags(write=False)
            self._clean_cache[canon_expr] = vec
        self._build_warm_ref_index(elig_view, warm_entries)

    def _compute_centered_rank_col(self, values_arr: Any) -> tuple[Any, Any]:
        """将已与 `_ref_keys` 对齐的 1D 因子向量转换为日度去均值截面平均秩与有效掩码 (Float32)。"""
        import numpy as np
        import polars as pl

        assert self._ref_keys is not None
        n_rows = self._ref_keys.height
        rk_col = np.zeros(n_rows, dtype=np.float32)
        mk_col = np.zeros(n_rows, dtype=np.float32)
        if n_rows == 0:
            return rk_col, mk_col

        tmp = pl.DataFrame(
            {
                "dt": self._ref_keys.get_column("dt"),
                "_v": pl.Series("_v", values_arr, dtype=pl.Float32),
            }
        )
        arr = (
            tmp.select(
                pl.when(pl.col("_v").is_finite())
                .then(pl.col("_v"))
                .otherwise(None)
                .rank("average")
                .over("dt")
                .alias("_rk")
            )
            .get_column("_rk")
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        fin = np.isfinite(arr)
        for s, e in zip(self._ref_dt_starts, self._ref_dt_ends):
            seg = arr[s:e]
            mf = fin[s:e]
            if np.any(mf):
                mu = float(np.mean(seg[mf]))
                rk_col[s:e] = np.where(mf, seg - mu, 0.0).astype(np.float32)
                mk_col[s:e] = mf.astype(np.float32)
        return rk_col, mk_col

    def _build_warm_ref_index(
        self,
        elig_view: "pl.DataFrame",
        warm_entries: Sequence[tuple[str, str]],
    ) -> None:
        """一次性将本批活跃 `warm_start` 精英预计算为 Float32 日度去均值截面平均秩矩阵。"""
        import numpy as np

        n_rows = elig_view.height
        k = len(warm_entries)
        if n_rows == 0 or k == 0:
            return

        rank_mat = np.zeros((n_rows, k), dtype=np.float32)
        mask_mat = np.zeros((n_rows, k), dtype=np.float32)
        for j, (canon_expr, _) in enumerate(warm_entries):
            rk_col, mk_col = self._compute_centered_rank_col(self._clean_cache[canon_expr])
            rank_mat[:, j] = rk_col
            mask_mat[:, j] = mk_col
        self._ref_rank_mat = rank_mat
        self._ref_mask_mat = mask_mat

    def append_ref_exprs(self, exprs: Sequence[str], *, max_total_refs: int = 240) -> int:
        """将新晋正交精英从 `_clean_cache` 动态追加至相关性参考矩阵（兼容冷启动 `_ref_rank_mat is None`）。"""
        import numpy as np

        if self._ref_keys is None or self._ref_keys.height == 0:
            return 0
        cur_k = int(self._ref_rank_mat.shape[1]) if self._ref_rank_mat is not None else 0
        room = max(0, int(max_total_refs) - cur_k)
        if room <= 0:
            return 0

        to_add = [
            ex
            for ex in dict.fromkeys(exprs)
            if ex not in self._ref_expr_set and ex in self._clean_cache
        ][:room]
        if not to_add:
            return 0

        rk_cols: list[Any] = []
        mk_cols: list[Any] = []
        for ex in to_add:
            rk_col, mk_col = self._compute_centered_rank_col(self._clean_cache[ex])
            rk_cols.append(rk_col)
            mk_cols.append(mk_col)
            self._ref_expr_set.add(ex)

        add_rk = np.column_stack(rk_cols)
        add_mk = np.column_stack(mk_cols)
        if self._ref_rank_mat is None or self._ref_mask_mat is None:
            self._ref_rank_mat = add_rk
            self._ref_mask_mat = add_mk
        else:
            self._ref_rank_mat = np.hstack([self._ref_rank_mat, add_rk])
            self._ref_mask_mat = np.hstack([self._ref_mask_mat, add_mk])
        return len(to_add)

    def _compute_max_warm_corr(
        self,
        elig_work: "pl.DataFrame",
        clean_col: str,
        *,
        min_cs_n: int = 30,
    ) -> float:
        """与本批挖掘活跃池 `warm_start` 矩阵做向量化单趟截面 Rank 相关，返回最大绝对值。"""
        import numpy as np
        import polars as pl

        if self._ref_keys is None or self._ref_rank_mat is None or self._ref_mask_mat is None:
            return 0.0

        aligned = self._ref_keys.join(
            elig_work.select(["symbol", "dt", clean_col]),
            on=["symbol", "dt"],
            how="left",
        )
        x_rk = (
            aligned.select(
                pl.when(pl.col(clean_col).is_finite())
                .then(pl.col(clean_col))
                .otherwise(None)
                .rank("average")
                .over("dt")
                .alias("_rk")
            )
            .get_column("_rk")
            .to_numpy()
            .astype(np.float64, copy=False)
        )

        k = self._ref_rank_mat.shape[1]
        rho_sum = np.zeros(k, dtype=np.float64)
        rho_cnt = np.zeros(k, dtype=np.int64)
        min_n = float(min_cs_n)

        for s, e in zip(self._ref_dt_starts, self._ref_dt_ends):
            if (e - s) < min_cs_n:
                continue
            seg_x = x_rk[s:e]
            mx = np.isfinite(seg_x)
            if int(mx.sum()) < min_cs_n:
                continue
            x0 = np.where(mx, seg_x - float(np.mean(seg_x[mx])), 0.0)
            mx_f = mx.astype(np.float64)

            Y = self._ref_rank_mat[s:e, :].astype(np.float64, copy=False)
            MY = self._ref_mask_mat[s:e, :].astype(np.float64, copy=False)
            M = MY * mx_f[:, None]

            c = M.sum(axis=0)
            sx = x0 @ M
            sxx = (x0 * x0) @ M
            sy = (Y * mx_f[:, None]).sum(axis=0)
            syy = ((Y * Y) * mx_f[:, None]).sum(axis=0)
            sxy = x0 @ Y

            num = c * sxy - sx * sy
            var_x = np.maximum(0.0, c * sxx - sx * sx)
            var_y = np.maximum(0.0, c * syy - sy * sy)
            den = np.sqrt(var_x * var_y)
            valid = (c >= min_n) & (den > 1e-12)
            rho_t = np.divide(num, den, out=np.zeros(k, dtype=np.float64), where=valid)
            rho_t = np.clip(rho_t, -1.0, 1.0)
            rho_sum += np.where(valid, rho_t, 0.0)
            rho_cnt += valid.astype(np.int64)

        mean_rho = np.divide(rho_sum, rho_cnt, out=np.zeros(k, dtype=np.float64), where=rho_cnt > 0)
        return round(float(np.max(np.abs(mean_rho))) if k else 0.0, 4)

    def _cache_cleaned_series(
        self,
        expr: str,
        elig_work: "pl.DataFrame",
        clean_col: str,
        *,
        fitness: float | None = None,
    ) -> None:
        import numpy as np
        import polars as pl

        if self._ref_keys is None or self._ref_keys.height == 0:
            vec = np.empty(0, dtype=np.float32)
            vec.setflags(write=False)
        else:
            aligned = self._ref_keys.join(
                elig_work.select(["symbol", "dt", clean_col]),
                on=["symbol", "dt"],
                how="left",
            )
            arr = aligned.get_column(clean_col).cast(pl.Float32).fill_null(float("nan")).to_numpy()
            vec = np.array(arr, dtype=np.float32, copy=True)
            vec.setflags(write=False)

        if expr not in self._clean_cache and len(self._clean_cache) >= self._max_cache_items:
            evict_candidates = [
                k for k in self._clean_cache if k not in self._warm_expr_set and k not in self._ref_expr_set
            ]
            if evict_candidates:
                evict_key = min(evict_candidates, key=lambda k: self._cache_fitness.get(k, float("-inf")))
                del self._clean_cache[evict_key]
                self._cache_fitness.pop(evict_key, None)
        self._clean_cache[expr] = vec
        if fitness is not None:
            self._cache_fitness[expr] = float(fitness)

    def compute_pairwise_corr(self, exprs: Sequence[str]) -> dict[tuple[str, str], float]:
        """基于共享 `_ref_keys` + Float32 1D 缓存向量零 join 计算成对秩相关矩阵。"""
        import polars as pl

        from research.auto_factor.common.pure_eval import compute_pairwise_rank_corr_matrix

        uniq = [e for e in dict.fromkeys(exprs) if e in self._clean_cache]
        if len(uniq) < 2 or self._ref_keys is None or self._ref_keys.height == 0:
            return {(e, e): 1.0 for e in uniq}
        alias_map = {e: f"_c_{i}" for i, e in enumerate(uniq)}
        data: dict[str, Any] = {"dt": self._ref_keys.get_column("dt")}
        for e in uniq:
            data[alias_map[e]] = pl.Series(alias_map[e], self._clean_cache[e], dtype=pl.Float32)
        mat_df = pl.DataFrame(data)
        raw_mat = compute_pairwise_rank_corr_matrix(
            mat_df,
            list(alias_map.values()),
            eligible_col="__none__",
            date_col="dt",
            min_cs_n=int((self.cfg.get("pure_eval") or {}).get("min_cs_n", 30)),
        )
        inv = {v: k for k, v in alias_map.items()}
        return {(inv[a], inv[b]): float(rho) for (a, b), rho in raw_mat.items()}

    def evaluate_batch(self, exprs: Sequence[str], *, generation: int) -> list[dict[str, Any]]:
        """Stage 1 逐条编译后直接裁出合格子集做扁平硬检、行业市值中性化与快评。"""
        del generation
        if not exprs:
            return []

        import polars as pl

        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch
        from research.factors.base import preprocess_factor

        win = self.cfg.get("window") or {}
        prep = self.cfg.get("preprocess") or {}
        pe = self.cfg.get("pure_eval") or {}

        start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else None
        is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else None
        holding_days = int(pe.get("holding_days", 5))
        n_quantiles = int(pe.get("n_quantiles", 10))
        one_way_cost = float(pe.get("one_way_cost", 0.0015))
        min_cs_n = int(pe.get("min_cs_n", 30))

        elig_col = "_eligible_is" if "_eligible_is" in self._stage1_panel.columns else "eligible_pool"
        ind_raw = prep.get("industry_col")
        size_raw = prep.get("size_col")
        ind_col = str(ind_raw) if ind_raw and str(ind_raw) in self._stage1_panel.columns else None
        size_col = str(size_raw) if size_raw and str(size_raw) in self._stage1_panel.columns else None
        n_mad = float(prep.get("n_mad", 5.0))
        min_ind = int(prep.get("min_ind_count", 5))

        o2o_col = f"_o2o_fwd_{holding_days}d"
        c2c_col = f"_c2c_fwd_{holding_days}d"
        elig_expr = pl.col(elig_col).fill_null(False) if elig_col in self._stage1_panel.columns else pl.lit(True)
        if start_dt is not None:
            elig_expr = elig_expr & (pl.col("dt") >= start_dt)
        if is_end_dt is not None:
            elig_expr = elig_expr & (pl.col("dt") <= is_end_dt)

        out: list[dict[str, Any]] = []
        for idx, expr in enumerate(exprs):
            raw_col = f"_gp_raw_{idx}"
            clean_col = f"_gp_clean_{idx}"
            work = compile_and_eval_batch(
                self._stage1_panel,
                {raw_col: expr},
                allow_min_k=bool(self.gp_cfg.allow_min_k),
                assume_sorted=True,
            )
            keep_cols = [
                c
                for c in dict.fromkeys(("symbol", "dt", raw_col, ind_col, size_col, o2o_col, c2c_col))
                if c and c in work.columns
            ]
            elig_work = work.filter(elig_expr).select(keep_cols)
            del work

            cs_std_df = (
                elig_work.filter(pl.col(raw_col).is_finite())
                .group_by("dt")
                .agg(pl.col(raw_col).cast(pl.Float64).std().alias("_cs_std"))
                if elig_work.height > 0
                else pl.DataFrame(schema={"dt": pl.Date, "_cs_std": pl.Float64})
            )
            mean_cs_std = float(cs_std_df.get_column("_cs_std").mean() or 0.0) if cs_std_df.height > 0 else 0.0
            is_flat = mean_cs_std < float(self.gp_cfg.min_cs_std)

            if elig_work.height > 0 and not is_flat:
                elig_work = preprocess_factor(
                    elig_work,
                    col=raw_col,
                    out_col=clean_col,
                    n_mad=n_mad,
                    industry_col=ind_col,
                    size_col=size_col,
                    min_ind_count=min_ind,
                    date_col="dt",
                ).drop(raw_col)
                metrics = evaluate_candidate_gp_fast(
                    elig_work,
                    clean_col,
                    holding_days=holding_days,
                    n_quantiles=n_quantiles,
                    one_way_cost=one_way_cost,
                    eligible_col="__none__",
                    min_cs_n=min_cs_n,
                    start_date=None,
                    end_date=None,
                )
                if (
                    self._ref_rank_mat is not None
                    and float(metrics.get("o2o_rank_ic") or 0.0) > 0.0
                    and float(metrics.get("long_excess_ann_ret") or 0.0) > 0.0
                ):
                    metrics["max_pool_corr"] = self._compute_max_warm_corr(
                        elig_work, clean_col, min_cs_n=min_cs_n
                    )
                else:
                    metrics["max_pool_corr"] = 0.0
            else:
                elig_work = elig_work.drop(raw_col).with_columns(pl.lit(None, dtype=pl.Float64).alias(clean_col))
                metrics = {
                    "coverage_rate": 0.0,
                    "o2o_rank_ic": 0.0,
                    "mean_rank_ic": 0.0,
                    "retention": 0.0,
                    "long_excess_ann_ret": 0.0,
                    "net_long_excess_ann_ret": 0.0,
                    "q_top_turnover": 0.0,
                    "max_pool_corr": 0.0,
                    "monotonicity": 0.0,
                    "worst_phase_o2o_ric": 0.0,
                    "is_flat": is_flat,
                    "mean_cs_std": round(mean_cs_std, 8),
                }

            metrics["is_flat"] = is_flat
            metrics["mean_cs_std"] = round(mean_cs_std, 8)
            orig_node = parse_dsl(expr, allow_min_k=bool(self.gp_cfg.allow_min_k))
            ast_size = orig_node.size
            if is_flat:
                fitness = -0.10 - float(self.gp_cfg.parsimony_coef) * float(max(0, ast_size - self.gp_cfg.parsimony_free_nodes))
                hard_pass = False
                sign_inverted = False
            else:
                fitness, hard_pass, sign_inverted = compute_gp_fitness_score(
                    metrics,
                    ast_size=ast_size,
                    cfg=self.gp_cfg,
                    pure_eval_cfg=pe,
                )

            flipped_candidate: dict[str, Any] | None = None
            if not is_flat and float(metrics.get("o2o_rank_ic") or 0.0) < -0.010:
                from research.auto_factor.formula_miner.gp.tree_ops import mutate_sign_flip
                from research.auto_factor.formula_miner.pruner import format_dsl

                flip_node = mutate_sign_flip(
                    orig_node,
                    allow_min_k=bool(self.gp_cfg.allow_min_k),
                    max_depth=int(self.gp_cfg.max_depth),
                    max_nodes=int(self.gp_cfg.max_nodes),
                )
                if flip_node is not None:
                    flip_expr = format_dsl(flip_node)
                    neg_col = f"_gp_neg_{idx}"
                    neg_work = elig_work.with_columns((-pl.col(clean_col)).alias(neg_col))
                    flip_metrics = evaluate_candidate_gp_fast(
                        neg_work,
                        neg_col,
                        holding_days=holding_days,
                        n_quantiles=n_quantiles,
                        one_way_cost=one_way_cost,
                        eligible_col="__none__",
                        min_cs_n=min_cs_n,
                        start_date=None,
                        end_date=None,
                    )
                    if (
                        self._ref_rank_mat is not None
                        and float(flip_metrics.get("o2o_rank_ic") or 0.0) > 0.0
                        and float(flip_metrics.get("long_excess_ann_ret") or 0.0) > 0.0
                    ):
                        flip_metrics["max_pool_corr"] = self._compute_max_warm_corr(
                            neg_work, neg_col, min_cs_n=min_cs_n
                        )
                    else:
                        flip_metrics["max_pool_corr"] = 0.0
                    flip_metrics["is_flat"] = False
                    flip_metrics["mean_cs_std"] = round(mean_cs_std, 8)
                    flip_fit, flip_hp, flip_si = compute_gp_fitness_score(
                        flip_metrics,
                        ast_size=flip_node.size,
                        cfg=self.gp_cfg,
                        pure_eval_cfg=pe,
                    )
                    if flip_fit > fitness:
                        if flip_hp:
                            self._cache_cleaned_series(flip_expr, neg_work, neg_col, fitness=flip_fit)
                        flipped_candidate = {
                            "expr": flip_expr,
                            "fitness": flip_fit,
                            "hard_pass": flip_hp,
                            "sign_inverted": flip_si,
                            "metrics": flip_metrics,
                        }
                    del neg_work

            if hard_pass and not is_flat:
                self._cache_cleaned_series(expr, elig_work, clean_col, fitness=fitness)
            del elig_work
            res_item: dict[str, Any] = {
                "expr": expr,
                "fitness": fitness,
                "hard_pass": hard_pass,
                "sign_inverted": sign_inverted,
                "metrics": metrics,
            }
            if flipped_candidate is not None:
                res_item["flipped_candidate"] = flipped_candidate
            out.append(res_item)
        return out

    def certify_elites(
        self,
        elites: Sequence[GPIndividual],
        *,
        existing_records: Sequence[Mapping[str, Any]] = (),
        pool_cols: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Stage 2 精确终审：将 Hall-of-Fame 精英送入完整 `pure_eval` v2.2 + TEDE 剪枝。"""
        if not elites:
            return []

        from research.auto_factor.common.pure_eval import evaluate_dsl_batch_pure

        formulas = {f"gp_elite_{idx:02d}": ind.expr for idx, ind in enumerate(elites, start=1)}
        eng_cfg = self.cfg.get("engine") or {}
        enable_tede = bool(eng_cfg.get("enable_tede_pruning", True))
        results, _ = evaluate_dsl_batch_pure(
            self.panel,
            formulas,
            pool_cols=pool_cols,
            ref_cols=self.ref_cols,
            existing_records=existing_records,
            cfg=self.cfg,
            allow_min_k=self.gp_cfg.allow_min_k,
            keep_passed_cols=False,
            enable_tede_pruning=enable_tede,
        )
        return results
