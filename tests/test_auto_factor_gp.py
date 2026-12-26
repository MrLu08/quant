"""DSL 原生强类型遗传编程（GP）子包单元测试（纯标准库内核 + Polars 两阶段终审）。"""

from __future__ import annotations

import importlib.util
import random
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestGPStdlib(unittest.TestCase):
    """纯标准库测试（跨平台通用）。"""

    def test_random_tree_generation_type_safe_and_reproducible(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.gp import random_dsl_node
        from research.auto_factor.formula_miner.pruner import format_dsl

        rng1 = random.Random(123)
        rng2 = random.Random(123)
        exprs1: list[str] = []
        exprs2: list[str] = []
        for idx in range(50):
            depth = 2 + (idx % 4)
            method = "full" if (idx % 2 == 0) else "grow"
            n1 = random_dsl_node(rng1, target_depth=depth, method=method, max_depth=7, max_nodes=20)
            n2 = random_dsl_node(rng2, target_depth=depth, method=method, max_depth=7, max_nodes=20)
            e1 = format_dsl(n1)
            e2 = format_dsl(n2)
            exprs1.append(e1)
            exprs2.append(e2)
            parsed = parse_dsl(e1, allow_min_k=False)
            self.assertLessEqual(parsed.depth, 7)
            self.assertLessEqual(parsed.size, 20)

        self.assertEqual(exprs1, exprs2)
        self.assertGreater(len(set(exprs1)), 25)
        # Step B：GP 随机建树不再生成冗余 ts_sum 与双层直接重复嵌套
        from research.auto_factor.formula_miner.ast_guard import check_redundant_nesting

        for expr in exprs1:
            for excluded_op in ("ts_sum(", "ts_cov(", "ts_argmax(", "ts_argmin("):
                self.assertNotIn(excluded_op, expr)
            self.assertIsNone(check_redundant_nesting(parse_dsl(expr, allow_min_k=False)), expr)

    def test_genetic_operators_closure_and_validity(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.gp import (
            crossover_trees,
            mutate_operator_or_hoist,
            mutate_param,
            mutate_sign_flip,
        )
        from research.auto_factor.formula_miner.pruner import format_dsl

        rng = random.Random(99)
        pa = parse_dsl("neg(ts_mean(mul(bar_pos(adj_close, adj_high, adj_low), safe_div(amount, ts_mean(amount, 20))), 20))")
        pb = parse_dsl("sub(cs_zscore(ts_mean(rel_diff(adj_open, ts_lag(adj_close, 1)), 10)), cs_zscore(ts_std(ts_pct_chg(adj_close, 1), 20)))")

        child_x = crossover_trees(pa, pb, rng, max_depth=7, max_nodes=20)
        self.assertIsNotNone(child_x)
        parsed_x = parse_dsl(format_dsl(child_x))
        self.assertLessEqual(parsed_x.depth, 7)
        self.assertLessEqual(parsed_x.size, 20)

        child_p = mutate_param(pa, rng, max_depth=7, max_nodes=20)
        self.assertIsNotNone(child_p)
        self.assertNotEqual(format_dsl(child_p), format_dsl(pa))
        self.assertIsNotNone(parse_dsl(format_dsl(child_p)))

        saw_hoist = False
        for _ in range(30):
            child_m, tag = mutate_operator_or_hoist(pa, rng, max_depth=7, max_nodes=20)
            if child_m is not None:
                parsed_m = parse_dsl(format_dsl(child_m))
                self.assertLessEqual(parsed_m.depth, 7)
                self.assertLessEqual(parsed_m.size, 20)
                if tag == "hoist_mut":
                    saw_hoist = True
                    self.assertLess(parsed_m.size, pa.size)
        self.assertTrue(saw_hoist)

        flipped_neg = mutate_sign_flip(pa)
        self.assertEqual(format_dsl(flipped_neg), "ts_mean(mul(bar_pos(adj_close, adj_high, adj_low), safe_div(amount, ts_mean(amount, 20))), 20)")
        flipped_sub = mutate_sign_flip(pb)
        self.assertEqual(
            format_dsl(flipped_sub),
            "sub(cs_zscore(ts_std(ts_pct_chg(adj_close, 1), 20)), cs_zscore(ts_mean(rel_diff(adj_open, ts_lag(adj_close, 1)), 10)))",
        )

    def test_unified_intra_gp_mutations_and_hof_corr_early_stop(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.gp import (
            GPConfig,
            mutate_operator_or_hoist,
            mutate_param,
            random_dsl_node,
            run_gp_evolution,
        )
        from research.auto_factor.formula_miner.pruner import format_dsl

        rng = random.Random(7)
        # 随机建树可生成含 intra_* 的统一公式
        nodes = [random_dsl_node(rng, allow_min_k=True, max_depth=7, max_nodes=20) for _ in range(40)]
        self.assertTrue(any("intra_" in format_dsl(n) for n in nodes))

        # intra_* 参数变异（sess / filt 切换）
        intra_node = parse_dsl("ts_mean(intra_ret(open30, all), 10)", allow_min_k=True)
        mut_params = set()
        for s in range(20):
            ch = mutate_param(intra_node, random.Random(s), allow_min_k=True)
            if ch is not None:
                mut_params.add(format_dsl(ch))
        self.assertTrue(any("intra_ret(close30, all)" in e or "intra_ret(am, all)" in e or "intra_ret(pm, all)" in e or "big_amt_15" in e for e in mut_params), mut_params)

        # intra_* 算子替换 & Hoist 剥壳直出裸 intra_*
        saw_op_swap = False
        saw_bare_hoist = False
        for s in range(40):
            ch, tag = mutate_operator_or_hoist(intra_node, random.Random(s), allow_min_k=True)
            if ch is None:
                continue
            txt = format_dsl(ch)
            if tag == "op_mut" and "intra_" in txt and "intra_ret(" not in txt:
                saw_op_swap = True
            if tag == "hoist_mut" and txt == "intra_ret(open30, all)":
                saw_bare_hoist = True
        self.assertTrue(saw_op_swap)
        self.assertTrue(saw_bare_hoist)

        # 名人堂高相关剪枝 + 早停
        class CorrMockEvaluator:
            def evaluate_batch(self, exprs, *, generation: int):
                return [
                    {
                        "expr": e,
                        "fitness": 0.05 + 0.0001 * len(e),
                        "hard_pass": True,
                        "sign_inverted": False,
                        "metrics": {"o2o_rank_ic": 0.04, "long_excess_ann_ret": 0.05},
                    }
                    for e in exprs
                ]

            def compute_pairwise_corr(self, exprs):
                return {(a, b): (1.0 if a == b else 0.92) for a in exprs for b in exprs}

        gp_cfg = GPConfig(
            population_size=8,
            generations=5,
            max_evals=50,
            elitism=2,
            hof_size=6,
            hof_max_corr=0.80,
            hof_stopping_corr=0.80,
            hof_prune_ratio=0.34,
            allow_min_k=True,
            seed=11,
        )
        res = run_gp_evolution(gp_cfg, CorrMockEvaluator(), certify=False)
        self.assertIsNotNone(res.early_stopped_reason)
        self.assertLess(res.generations_run, 5)
        self.assertLessEqual(len(res.hall_of_fame), 4)

    def test_fitness_score_parsimony_and_gates(self) -> None:
        from research.auto_factor.formula_miner.gp import GPConfig, compute_gp_fitness_score

        cfg = GPConfig(parsimony_coef=0.001, parsimony_free_nodes=8)
        pe_cfg = {"min_coverage": 0.85, "min_retention": 0.60, "core_require_worst_phase_pos": True}

        good_m = {
            "coverage_rate": 0.96,
            "o2o_rank_ic": 0.040,
            "retention": 0.90,
            "long_excess_ann_ret": 0.030,
            "worst_phase_o2o_ric": 0.032,
            "monotonicity": 0.81,
        }
        fit_short, pass_short, inv_short = compute_gp_fitness_score(good_m, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        fit_long, pass_long, _ = compute_gp_fitness_score(good_m, ast_size=14, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertTrue(pass_short and pass_long)
        self.assertFalse(inv_short)
        self.assertGreater(fit_short, fit_long)

        fail_m = {**good_m, "worst_phase_o2o_ric": -0.002}
        fit_fail, pass_fail, _ = compute_gp_fitness_score(fail_m, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertFalse(pass_fail)
        self.assertLess(fit_fail, fit_long)

        inv_m = {**good_m, "o2o_rank_ic": -0.040, "long_excess_ann_ret": -0.030}
        fit_inv, pass_inv, is_inv = compute_gp_fitness_score(inv_m, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertFalse(pass_inv)
        self.assertTrue(is_inv)
        self.assertLess(fit_inv, fit_fail)

        # v2.2：真多头因子应显著高于高 IC 但 Q10 倒挂的空头排雷因子
        true_long_m = {
            "coverage_rate": 0.96,
            "o2o_rank_ic": 0.045,
            "retention": 0.90,
            "long_excess_ann_ret": 0.050,
            "worst_phase_o2o_ric": 0.040,
            "monotonicity": 0.75,
            "quantiles_ann_ret": {"Q5": 0.10, "Q6": 0.11, "Q7": 0.12, "Q8": 0.13, "Q9": 0.13, "Q10": 0.14},
        }
        short_crash_m = {
            "coverage_rate": 0.96,
            "o2o_rank_ic": 0.0675,
            "retention": 0.90,
            "long_excess_ann_ret": 0.0157,
            "worst_phase_o2o_ric": 0.060,
            "monotonicity": 0.75,
            "quantiles_ann_ret": {"Q5": 0.116, "Q6": 0.124, "Q7": 0.156, "Q8": 0.142, "Q9": 0.150, "Q10": 0.112},
        }
        fit_true, hp_true, _ = compute_gp_fitness_score(true_long_m, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        fit_short_driven, hp_short, _ = compute_gp_fitness_score(short_crash_m, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertTrue(hp_true and hp_short)
        self.assertGreater(fit_true, fit_short_driven)

    def test_fitness_net_lex_turnover_and_pool_corr_penalties(self) -> None:
        from research.auto_factor.formula_miner.gp import GPConfig, compute_gp_fitness_score

        cfg = GPConfig()
        pe_cfg = {"min_coverage": 0.85, "min_retention": 0.60, "core_require_worst_phase_pos": True}

        clone_m = {
            "coverage_rate": 0.99,
            "o2o_rank_ic": 0.0736,
            "retention": 0.95,
            "long_excess_ann_ret": 0.0784,
            "net_long_excess_ann_ret": 0.0222,
            "q_top_turnover": 0.354,
            "max_pool_corr": 0.865,
            "worst_phase_o2o_ric": 0.060,
            "monotonicity": 0.90,
        }
        ortho_m = {
            "coverage_rate": 0.99,
            "o2o_rank_ic": 0.0450,
            "retention": 0.95,
            "long_excess_ann_ret": 0.0650,
            "net_long_excess_ann_ret": 0.0500,
            "q_top_turnover": 0.150,
            "max_pool_corr": 0.450,
            "worst_phase_o2o_ric": 0.038,
            "monotonicity": 0.90,
        }
        raw_hf_m = {
            "coverage_rate": 0.99,
            "o2o_rank_ic": 0.0455,
            "retention": 0.95,
            "long_excess_ann_ret": 0.0691,
            "net_long_excess_ann_ret": -0.0086,
            "q_top_turnover": 0.500,
            "max_pool_corr": 0.693,
            "worst_phase_o2o_ric": 0.035,
            "monotonicity": 0.90,
        }
        fit_clone, hp1, _ = compute_gp_fitness_score(clone_m, ast_size=12, cfg=cfg, pure_eval_cfg=pe_cfg)
        fit_ortho, hp2, _ = compute_gp_fitness_score(ortho_m, ast_size=8, cfg=cfg, pure_eval_cfg=pe_cfg)
        fit_raw_hf, hp3, _ = compute_gp_fitness_score(raw_hf_m, ast_size=3, cfg=cfg, pure_eval_cfg=pe_cfg)
        fit_raw_hf_ortho, hp4, _ = compute_gp_fitness_score({**raw_hf_m, "max_pool_corr": 0.45}, ast_size=3, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertTrue(hp1 and hp2 and hp3 and hp4)
        self.assertGreater(fit_ortho, fit_clone)
        # 正交高频原石仍为正分，而高相关 (0.693) + 高换手 (50%) + 负净超额在 0.55/0.18 惩罚下转负
        self.assertGreater(fit_raw_hf_ortho, 0.0)
        self.assertLess(fit_raw_hf, fit_raw_hf_ortho)
        self.assertLess(fit_raw_hf, 0.0)

        # 验证换手超过 0.30 与相关超过 0.55 会单调扣分
        base_ok = {**ortho_m, "q_top_turnover": 0.30, "max_pool_corr": 0.55}
        f_base, _, _ = compute_gp_fitness_score(base_ok, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        f_turn, _, _ = compute_gp_fitness_score({**base_ok, "q_top_turnover": 0.50}, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        f_corr, _, _ = compute_gp_fitness_score({**base_ok, "max_pool_corr": 0.75}, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertAlmostEqual(f_base - f_turn, 0.04 * 0.20, places=5)
        self.assertAlmostEqual(f_base - f_corr, 0.18 * 0.20, places=5)

    def test_v32_gp_icir_mult_floor_sampling_modes_and_flip_consumption(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.dsl import Dimension
        from research.auto_factor.formula_miner.gp import (
            GPConfig,
            compute_gp_fitness_score,
            mutate_param,
            random_dsl_node,
            run_gp_evolution,
        )
        from research.auto_factor.formula_miner.pruner import format_dsl

        cfg = GPConfig()
        pe_cfg = {"min_coverage": 0.85, "min_retention": 0.60, "core_require_worst_phase_pos": True}

        # 1) Stage 1 hard_pass IC 下限提升至 satellite_min_o2o_ric (0.012)
        base_m = {
            "coverage_rate": 0.96,
            "o2o_rank_ic": 0.010,
            "retention": 0.90,
            "long_excess_ann_ret": 0.030,
            "worst_phase_o2o_ric": 0.008,
            "monotonicity": 0.80,
        }
        _, hp_low, _ = compute_gp_fitness_score(base_m, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        _, hp_ok, _ = compute_gp_fitness_score({**base_m, "o2o_rank_ic": 0.012}, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertFalse(hp_low)
        self.assertTrue(hp_ok)

        # 2) 有界 icir_mult：缺省/3.0 等价 1.0，0.0 < 3.0 < 5.0
        good_m = {**base_m, "o2o_rank_ic": 0.040, "worst_phase_o2o_ric": 0.030}
        f_none, _, _ = compute_gp_fitness_score(good_m, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        f_3, _, _ = compute_gp_fitness_score({**good_m, "o2o_rank_icir": 3.0}, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        f_0, _, _ = compute_gp_fitness_score({**good_m, "o2o_rank_icir": 0.0}, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        f_5, _, _ = compute_gp_fitness_score({**good_m, "o2o_rank_icir": 5.0}, ast_size=6, cfg=cfg, pure_eval_cfg=pe_cfg)
        self.assertAlmostEqual(f_none, f_3, places=6)
        self.assertLess(f_0, f_3)
        self.assertGreater(f_5, f_3)

        # 3) random_dsl_node 根节点量纲收敛至 RATIO/RETURN，屏蔽 ts_cov/ts_argmax/ts_argmin，且 RATIO 不被 turn 独占
        rng = random.Random(2025)
        roots = [random_dsl_node(rng, allow_min_k=True, max_depth=7, max_nodes=20) for _ in range(80)]
        for node in roots:
            self.assertIn(node.dim, (Dimension.RATIO, Dimension.RETURN))
            self.assertNotIn(node.dim, (Dimension.PRICE, Dimension.INV_PRICE))
            expr = format_dsl(node)
            for bad_op in ("ts_sum(", "ts_cov(", "ts_argmax(", "ts_argmin("):
                self.assertNotIn(bad_op, expr)
        # 检查仅在日频模式下 RATIO 终端采样中 turn 占比显著低于 50%
        from research.auto_factor.formula_miner.gp.tree_ops import _pick_terminal

        rng_t = random.Random(17)
        picks = [_pick_terminal(rng_t, Dimension.RATIO, allow_min_k=False) for _ in range(200)]
        self.assertLess(picks.count("turn") / len(picks), 0.30)

        # 4) mutate_param mode="intra" / "window"
        intra_win = parse_dsl("ts_mean(intra_ret(open30, all), 10)", allow_min_k=True)
        for s in range(20):
            ch_i = mutate_param(intra_win, random.Random(s), mode="intra", allow_min_k=True)
            self.assertIsNotNone(ch_i)
            txt_i = format_dsl(ch_i)
            self.assertTrue(txt_i.endswith(", 10)"), txt_i)
            self.assertNotIn("intra_ret(open30, all)", txt_i)

            ch_w = mutate_param(intra_win, random.Random(s), mode="window", allow_min_k=True)
            self.assertIsNotNone(ch_w)
            txt_w = format_dsl(ch_w)
            self.assertIn("intra_ret(open30, all)", txt_w)
            self.assertFalse(txt_w.endswith(", 10)"), txt_w)

        # 5) flipped_candidate 消费（计 1 次 eval、不重复、origin 带 _flip）+ warm_start 放行 intra_param_mut
        class FlipAndAppendMock:
            def __init__(self) -> None:
                self.appended: list[str] = []

            def evaluate_batch(self, exprs, *, generation):
                del generation
                rows = []
                for ex in exprs:
                    m_good = {
                        "coverage_rate": 0.96,
                        "o2o_rank_ic": 0.035,
                        "retention": 0.95,
                        "long_excess_ann_ret": 0.040,
                        "worst_phase_o2o_ric": 0.025,
                        "monotonicity": 0.85,
                    }
                    rows.append(
                        {
                            "expr": ex,
                            "fitness": -0.08,
                            "hard_pass": False,
                            "sign_inverted": True,
                            "metrics": {**m_good, "o2o_rank_ic": -0.035},
                            "flipped_candidate": {
                                "expr": f"neg({ex})" if not ex.startswith("neg(") else ex[4:-1],
                                "fitness": 0.055,
                                "hard_pass": True,
                                "sign_inverted": False,
                                "metrics": m_good,
                            },
                        }
                    )
                return rows

            def append_ref_exprs(self, exprs, *, max_total_refs: int = 240) -> int:
                del max_total_refs
                self.appended.extend(exprs)
                return len(exprs)

        warm_intra = [
            {
                "expr": "ts_mean(intra_ret(open30, all), 10)",
                "passed": True,
                "metrics": {
                    "coverage_rate": 0.99,
                    "o2o_rank_ic": 0.045,
                    "retention": 0.95,
                    "long_excess_ann_ret": 0.045,
                    "worst_phase_o2o_ric": 0.035,
                    "monotonicity": 0.85,
                },
            }
        ]
        ev = FlipAndAppendMock()
        gp_flip_cfg = GPConfig(
            population_size=10,
            generations=2,
            max_evals=20,
            elitism=2,
            param_mut_prob=0.80,
            crossover_prob=0.05,
            op_hoist_mut_prob=0.10,
            sign_flip_prob=0.05,
            allow_min_k=True,
            seed=13,
        )
        res = run_gp_evolution(
            gp_flip_cfg,
            ev,
            warm_start_records=warm_intra,
            existing_records=warm_intra,
            certify=False,
        )
        origins = [ind.origin for ind in res.all_evaluated]
        self.assertTrue(any(o.endswith("_flip") for o in origins), origins)
        self.assertTrue(any("intra_param_mut" in o for o in origins), origins)
        self.assertGreater(len(ev.appended), 0)
        self.assertEqual(res.total_new_evals, len(res.all_evaluated))

        # 6) _validate_candidate_expr 必须守住 simplify_ast 往返 parse_dsl 不变量
        from research.auto_factor.formula_miner.gp.tree_ops import _validate_candidate_expr

        for bad_rt in (
            "add(abs(cs_rank(amount)), ts_std(amount, 20))",
            "sub(ts_pct_chg(adj_close, 1), neg(neg(ts_pct_chg(adj_close, 1))))",
            "ts_mean(neg(ts_mean(amount, 5)), 5)",
        ):
            self.assertIsNone(_validate_candidate_expr(bad_rt, allow_min_k=True), bad_rt)
        good_rt = _validate_candidate_expr(
            "neg(abs(cs_zscore(ts_mean(safe_div(sub(buy_value, sell_value), circ_mv), 20))))",
            allow_min_k=True,
        )
        self.assertIsNotNone(good_rt)
        self.assertIsNotNone(parse_dsl(format_dsl(good_rt), allow_min_k=True))

    def test_cert_elite_greedy_corr_dedup_and_immigration(self) -> None:
        from research.auto_factor.formula_miner.gp.evolution import _select_diverse_elites_for_cert
        from research.auto_factor.formula_miner.gp import GPConfig, run_gp_evolution
        from research.auto_factor.formula_miner.gp.types import GPIndividual

        warm_ex = "neg(ts_mean(amount, 20))"
        c_clone_warm = GPIndividual("neg(ts_std(amount, 20))", 0.08, 1, "op_mut", "liquidity_volume", 3, 4, "k1", "n1", True, False)
        c_ortho_1 = GPIndividual("neg(ts_mean(turn, 10))", 0.06, 1, "random", "liquidity_volume", 3, 4, "k2", "n2", True, False)
        c_clone_o1 = GPIndividual("neg(ts_median(turn, 10))", 0.055, 1, "op_mut", "liquidity_volume", 3, 4, "k3", "n3", True, False)
        c_ortho_2 = GPIndividual("safe_div(sub(buy_value, sell_value), circ_mv)", 0.05, 1, "random", "volume_price", 4, 6, "k4", "n4", True, False)

        class PairCorrMock:
            def compute_pairwise_corr(self, exprs):
                high_pairs = {
                    frozenset((warm_ex, c_clone_warm.expr)): 0.88,
                    frozenset((c_ortho_1.expr, c_clone_o1.expr)): 0.91,
                }
                out = {}
                for a in exprs:
                    for b in exprs:
                        if a == b:
                            out[(a, b)] = 1.0
                        else:
                            out[(a, b)] = high_pairs.get(frozenset((a, b)), 0.25)
                return out

        gp_cfg = GPConfig(hof_size=5, hof_max_corr=0.75)
        chosen = _select_diverse_elites_for_cert(
            [c_clone_warm, c_ortho_1, c_clone_o1, c_ortho_2],
            [warm_ex],
            PairCorrMock(),  # type: ignore[arg-type]
            gp_cfg,
        )
        # 宁缺毋滥：只保留正交的两个，拒绝与 warm 或已选精英高相关的克隆体
        self.assertEqual([ind.expr for ind in chosen], [c_ortho_1.expr, c_ortho_2.expr])

        # max_pool_corr 已超阈值的候选即使不在 corr_map 中也必须被剔除；且校验 evaluator._warm_exprs
        c_high_metric = GPIndividual(
            "neg(ts_mean(turn, 3))",
            0.09,
            1,
            "op_mut",
            "liquidity_volume",
            3,
            4,
            "k5",
            "n5",
            True,
            False,
            metrics={"max_pool_corr": 0.84},
        )
        c_clone_extra_warm = GPIndividual("neg(ts_mean(volume, 5))", 0.07, 1, "op_mut", "liquidity_volume", 3, 4, "k6", "n6", True, False)

        class ExtraWarmMock:
            _warm_exprs = ("neg(ts_mean(volume, 10))",)

            def compute_pairwise_corr(self, exprs):
                out = {(a, a): 1.0 for a in exprs}
                if "neg(ts_mean(volume, 5))" in exprs and "neg(ts_mean(volume, 10))" in exprs:
                    out[("neg(ts_mean(volume, 5))", "neg(ts_mean(volume, 10))")] = 0.93
                    out[("neg(ts_mean(volume, 10))", "neg(ts_mean(volume, 5))")] = 0.93
                return out

        chosen_extra = _select_diverse_elites_for_cert(
            [c_high_metric, c_clone_extra_warm, c_ortho_2],
            [warm_ex],
            ExtraWarmMock(),  # type: ignore[arg-type]
            gp_cfg,
        )
        self.assertEqual([ind.expr for ind in chosen_extra], [c_ortho_2.expr])

        # 验证每代移民机制在 gen >= 1 时会注入 origin="random" 个体
        class SimpleMock:
            def evaluate_batch(self, exprs, *, generation):
                del generation
                return [
                    {
                        "expr": ex,
                        "fitness": 0.01,
                        "hard_pass": True,
                        "sign_inverted": False,
                        "metrics": {"coverage_rate": 0.95, "o2o_rank_ic": 0.02, "retention": 0.9, "long_excess_ann_ret": 0.02, "worst_phase_o2o_ric": 0.01, "monotonicity": 0.6},
                    }
                    for ex in exprs
                ]

        imm_cfg = GPConfig(population_size=10, generations=2, max_evals=30, elitism=2, immigration_ratio=0.25, seed=9)
        res = run_gp_evolution(imm_cfg, SimpleMock(), certify=False)
        gen1_origins = [ind.origin for ind in res.all_evaluated if ind.generation >= 1]
        self.assertIn("random", gen1_origins)

    def test_evolution_cold_start_budget_niching_and_sign_repair(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.gp import GPConfig, compute_gp_fitness_score, run_gp_evolution

        class MockEvaluator:
            def __init__(self) -> None:
                self.cfg = GPConfig(population_size=12, generations=4, max_evals=36, elitism=2, seed=7)

            def evaluate_batch(self, exprs: Sequence[str], *, generation: int) -> list[dict[str, Any]]:
                del generation
                rows: list[dict[str, Any]] = []
                for ex in exprs:
                    node = parse_dsl(ex)
                    if "amount" in ex and ex.startswith("neg("):
                        o2o = 0.048
                        mono = 0.85
                        lex = 0.032
                    elif "amount" in ex:
                        o2o = -0.035
                        mono = -0.60
                        lex = -0.025
                    elif "ret_1d" in ex:
                        o2o = 0.026
                        mono = 0.72
                        lex = 0.018
                    else:
                        o2o = 0.010
                        mono = 0.40
                        lex = 0.005
                    metrics = {
                        "coverage_rate": 0.96,
                        "o2o_rank_ic": o2o,
                        "c2c_rank_ic": o2o,
                        "retention": 0.95,
                        "worst_phase_o2o_ric": o2o - 0.002,
                        "long_excess_ann_ret": lex,
                        "monotonicity": mono,
                    }
                    fit, hard_pass, sign_inv = compute_gp_fitness_score(metrics, ast_size=node.size, cfg=self.cfg)
                    rows.append(
                        {
                            "expr": ex,
                            "fitness": fit,
                            "hard_pass": hard_pass,
                            "sign_inverted": sign_inv,
                            "metrics": metrics,
                        }
                    )
                return rows

        ev = MockEvaluator()
        with tempfile.TemporaryDirectory() as tmp:
            res1 = run_gp_evolution(ev.cfg, ev, run_dir=Path(tmp) / "gp1", certify=False)
            res2 = run_gp_evolution(ev.cfg, ev, run_dir=Path(tmp) / "gp2", certify=False)
            self.assertTrue((Path(tmp) / "gp1" / "gp_history.jsonl").exists())
            self.assertTrue((Path(tmp) / "gp1" / "gp_summary.md").exists())

        self.assertLessEqual(res1.total_new_evals, ev.cfg.max_evals)
        self.assertEqual([ind.expr for ind in res1.hall_of_fame], [ind.expr for ind in res2.hall_of_fame])
        # 语义生态位去重：hall_of_fame 中每个 niche_key 最多出现 1 次
        niches = [ind.semantic_niche_key for ind in res1.hall_of_fame]
        self.assertEqual(len(niches), len(set(niches)))

    def test_evolution_warm_start_skips_existing_and_tede_orig(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.gp import GPConfig, compute_gp_fitness_score, run_gp_evolution

        seen_in_eval: list[str] = []

        class RecordingEvaluator:
            def evaluate_batch(self, exprs: Sequence[str], *, generation: int) -> list[dict[str, Any]]:
                del generation
                out: list[dict[str, Any]] = []
                for ex in exprs:
                    seen_in_eval.append(ex)
                    node = parse_dsl(ex)
                    m = {
                        "coverage_rate": 0.95,
                        "o2o_rank_ic": 0.030,
                        "retention": 0.90,
                        "worst_phase_o2o_ric": 0.025,
                        "long_excess_ann_ret": 0.020,
                        "monotonicity": 0.75,
                    }
                    fit, hp, si = compute_gp_fitness_score(m, ast_size=node.size, cfg=GPConfig())
                    out.append({"expr": ex, "fitness": fit, "hard_pass": hp, "sign_inverted": si, "metrics": m})
                return out

        warm_records = [
            {
                "expr": "neg(ts_mean(amount, 20))",
                "passed": True,
                "metrics": {
                    "coverage_rate": 0.99,
                    "o2o_rank_ic": 0.052,
                    "retention": 0.95,
                    "worst_phase_o2o_ric": 0.050,
                    "long_excess_ann_ret": 0.035,
                    "monotonicity": 0.88,
                    "tede_pruned_from": "neg(ts_mean(safe_div(amount, amt_ma20), 20))",
                },
            }
        ]
        gp_cfg = GPConfig(population_size=8, generations=2, max_evals=12, elitism=2, seed=21)
        res = run_gp_evolution(
            gp_cfg,
            RecordingEvaluator(),
            warm_start_records=warm_records,
            existing_records=warm_records,
            certify=False,
        )
        self.assertLessEqual(res.total_new_evals, 12)
        self.assertGreater(res.total_new_evals, 0)
        self.assertNotIn("neg(ts_mean(amount, 20))", seen_in_eval)
        self.assertNotIn("neg(ts_mean(safe_div(amount, amt_ma20), 20))", seen_in_eval)

    def test_warm_start_does_not_crowd_out_new_elites_and_blocks_passed_window_variants(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.gp import GPConfig, compute_gp_fitness_score, run_gp_evolution
        from research.auto_factor.formula_miner.pruner import semantic_key, simplify_ast

        class CertifyingMockEvaluator:
            def __init__(self) -> None:
                self.evaluated_exprs: list[str] = []
                self.certified_elites: list[Any] = []
                self.received_pool_cols: tuple[str, ...] = ()

            def evaluate_batch(self, exprs: Sequence[str], *, generation: int) -> list[dict[str, Any]]:
                del generation
                rows: list[dict[str, Any]] = []
                for ex in exprs:
                    self.evaluated_exprs.append(ex)
                    node = parse_dsl(ex)
                    m = {
                        "coverage_rate": 0.96,
                        "o2o_rank_ic": 0.030,
                        "retention": 0.90,
                        "worst_phase_o2o_ric": 0.025,
                        "long_excess_ann_ret": 0.020,
                        "monotonicity": 0.75,
                    }
                    fit, hp, si = compute_gp_fitness_score(m, ast_size=node.size, cfg=GPConfig())
                    rows.append({"expr": ex, "fitness": fit, "hard_pass": hp, "sign_inverted": si, "metrics": m})
                return rows

            def certify_elites(
                self,
                elites: Sequence[Any],
                *,
                existing_records: Sequence[Any] = (),
                pool_cols: Sequence[str] = (),
            ) -> list[dict[str, Any]]:
                del existing_records
                self.certified_elites.extend(elites)
                self.received_pool_cols = tuple(pool_cols)
                return [{"expr": ind.expr, "passed": True} for ind in elites]

        warm_exprs = [
            "cs_rank(neg(ts_mean(amount, 20)))",
            "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))",
            "neg(ts_std(ts_pct_chg(adj_close, 1), 20))",
            "ts_mean(bar_pos(adj_close, adj_high, adj_low), 10)",
        ]
        warm_records = [
            {
                "expr": ex,
                "passed": True,
                "metrics": {
                    "coverage_rate": 0.99,
                    "o2o_rank_ic": 0.090,
                    "retention": 0.98,
                    "worst_phase_o2o_ric": 0.080,
                    "long_excess_ann_ret": 0.060,
                    "monotonicity": 0.95,
                },
            }
            for ex in warm_exprs
        ]
        blocked_niches = {
            semantic_key(simplify_ast(parse_dsl(ex)), normalize_windows=True, strip_outer_sign=True)
            for ex in warm_exprs
        }

        ev = CertifyingMockEvaluator()
        gp_cfg = GPConfig(population_size=8, generations=2, max_evals=16, elitism=2, hof_size=3, seed=31)
        res = run_gp_evolution(
            gp_cfg,
            ev,
            warm_start_records=warm_records,
            existing_records=warm_records,
            pool_cols=("f_pool_1", "f_pool_2"),
            certify=True,
        )
        self.assertGreater(len(res.certified_results), 0)
        self.assertGreater(len(ev.certified_elites), 0)
        self.assertTrue(all(ind.origin != "warm_start" for ind in ev.certified_elites))
        self.assertEqual(ev.received_pool_cols, ("f_pool_1", "f_pool_2"))

        for ex in [*ev.evaluated_exprs, *(ind.expr for ind in ev.certified_elites)]:
            niche = semantic_key(simplify_ast(parse_dsl(ex)), normalize_windows=True, strip_outer_sign=True)
            self.assertNotIn(niche, blocked_niches)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for GP fitness tests")
class TestGPPolars(unittest.TestCase):
    """Polars 两阶段 GP 适应度与 `pure_eval` v2.1 终审集成测试。"""

    def test_two_stage_gp_fitness_and_pure_eval_certification(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.formula_miner.gp import GPConfig, PureEvalGPFitness, run_gp_evolution

        rng = np.random.default_rng(17)
        n_stocks = 80
        n_days = 95
        dates = [date(2023, 2, 1) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备", "计算机"]
        base_mv = rng.normal(22.0, 0.7, size=n_stocks)

        syms, dts, sws, log_mvs = [], [], [], []
        opens, highs, lows, closes, vols, amts, rets = [], [], [], [], [], [], []
        for s_idx in range(n_stocks):
            sym = f"60{s_idx:04d}.SH"
            ind = industries[s_idx % len(industries)]
            px = 10.0
            state_r = float(rng.normal(0.0, 0.01))
            for d_idx, dt_val in enumerate(dates):
                new_r = 0.68 * state_r + 0.32 * float(rng.normal(0.0, 0.011))
                prev_px = px
                if d_idx > 0:
                    px = px * math.exp(new_r)
                state_r = new_r
                syms.append(sym)
                dts.append(dt_val)
                sws.append(ind)
                log_mvs.append(float(base_mv[s_idx]))
                opens.append(px * 0.999)
                highs.append(px * 1.01)
                lows.append(px * 0.99)
                closes.append(px)
                vols.append(float(100_000.0 + rng.uniform(0, 8_000.0)))
                amts.append(px * vols[-1])
                rets.append((px / prev_px - 1.0) if d_idx > 0 else None)

        panel = pl.DataFrame(
            {
                "symbol": syms,
                "dt": dts,
                "sw_l1_name": sws,
                "log_circ_mv": log_mvs,
                "adj_open": opens,
                "adj_high": highs,
                "adj_low": lows,
                "adj_close": closes,
                "volume": vols,
                "amount": amts,
                "amt_ma20": amts,
                "ret_1d": rets,
                "tradable": [True] * len(syms),
                "in_index": [True] * len(syms),
                "eligible_pool": [True] * len(syms),
                "is_suspended": [False] * len(syms),
                "is_one_word": [False] * len(syms),
                "is_limit_up": [False] * len(syms),
            }
        )
        cfg = {
            "window": {"start_date": dates[25].isoformat(), "is_end": dates[-1].isoformat()},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "dsl": {"max_depth": 7, "max_nodes": 20, "max_similarity": 0.75, "allow_min_k": False},
            "pure_eval": {
                "holding_days": 5,
                "n_quantiles": 10,
                "one_way_cost": 0.0015,
                "min_coverage": 0.80,
                "core_min_o2o_ric": 0.02,
                "core_min_mono": 0.50,
                "core_require_net_long_pos": False,
                "core_require_worst_phase_pos": True,
                "satellite_min_o2o_ric": 0.012,
                "min_retention": 0.50,
                "decay_horizons": [1, 5, 10],
                "half_life_max_lag": 10,
                "min_cs_n": 30,
            },
            "engine": {"enable_tede_pruning": True},
        }
        gp_cfg = GPConfig(population_size=6, generations=2, max_evals=12, elitism=2, hof_size=4, seed=42)
        panel_with_stale = panel.with_columns(pl.lit(1.23).alias("hist_f1_clean"))
        evaluator = PureEvalGPFitness(panel_with_stale, cfg, gp_cfg)
        self.assertNotIn("hist_f1_clean", evaluator._stage1_panel.columns)
        cols_before = set(evaluator.panel.columns)

        result = run_gp_evolution(
            gp_cfg,
            evaluator,
            pure_eval_cfg=cfg["pure_eval"],
            certify=True,
        )
        self.assertEqual(set(evaluator.panel.columns), cols_before)
        self.assertLessEqual(result.total_new_evals, 12)
        self.assertGreater(len(result.hall_of_fame), 0)
        self.assertGreater(len(result.certified_results), 0)

        cert_first = result.certified_results[0]
        self.assertIn("o2o_rank_ic", cert_first)
        self.assertIn("net_long_excess_ann_ret", cert_first)
        self.assertIn("worst_phase_o2o_ric", cert_first)
        self.assertIn("ic_half_life_d", cert_first)

    def test_architecture_a1_sandwich_e2e_and_idempotent_resume(self) -> None:
        import json
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.llm_client import LLMClient, LLMConfig
        from research.auto_factor.common.trajectory import load_records
        from research.auto_factor.formula_miner.engine import run_mining_loop

        rng = np.random.default_rng(23)
        n_stocks = 80
        n_days = 95
        dates = [date(2023, 2, 1) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备", "计算机"]
        base_mv = rng.normal(22.0, 0.7, size=n_stocks)

        syms, dts, sws, log_mvs = [], [], [], []
        opens, highs, lows, closes, vols, amts, rets = [], [], [], [], [], [], []
        for s_idx in range(n_stocks):
            sym = f"60{s_idx:04d}.SH"
            ind = industries[s_idx % len(industries)]
            px = 10.0
            state_r = float(rng.normal(0.0, 0.01))
            for d_idx, dt_val in enumerate(dates):
                new_r = 0.68 * state_r + 0.32 * float(rng.normal(0.0, 0.011))
                prev_px = px
                if d_idx > 0:
                    px = px * math.exp(new_r)
                state_r = new_r
                syms.append(sym)
                dts.append(dt_val)
                sws.append(ind)
                log_mvs.append(float(base_mv[s_idx]))
                opens.append(px * 0.999)
                highs.append(px * 1.01)
                lows.append(px * 0.99)
                closes.append(px)
                vols.append(float(100_000.0 + rng.uniform(0, 8_000.0)))
                amts.append(px * vols[-1])
                rets.append((px / prev_px - 1.0) if d_idx > 0 else None)

        panel = pl.DataFrame(
            {
                "symbol": syms,
                "dt": dts,
                "sw_l1_name": sws,
                "log_circ_mv": log_mvs,
                "adj_open": opens,
                "adj_high": highs,
                "adj_low": lows,
                "adj_close": closes,
                "volume": vols,
                "amount": amts,
                "amt_ma20": amts,
                "ret_1d": rets,
                "tradable": [True] * len(syms),
                "in_index": [True] * len(syms),
                "eligible_pool": [True] * len(syms),
                "is_suspended": [False] * len(syms),
                "is_one_word": [False] * len(syms),
                "is_limit_up": [False] * len(syms),
            }
        )

        messages_seen: list[list[dict[str, str]]] = []

        def fake_post(url: str, headers: dict, payload: dict, timeout_s: float):
            msgs = [dict(m) for m in payload["messages"]]
            messages_seen.append(msgs)
            user_prompt = msgs[-1]["content"]
            if "Round 1:" in user_prompt:
                body = [{"name": "r1_mom", "logic": "5d drift", "expr": "cs_rank(ts_mean(ret_1d, 5))"}]
            else:
                body = [{"name": "r2_post_gp", "logic": "post gp follow up", "expr": "cs_rank(ts_mean(intraday_ret, 10))"}]
            return (
                200,
                {
                    "model": payload["model"],
                    "choices": [{"message": {"content": json.dumps(body)}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
                },
                "",
            )

        cfg = {
            "experiment": "test_a1_sandwich",
            "window": {"start_date": dates[25].isoformat(), "is_end": dates[-1].isoformat(), "oos_start": "2026-01-01"},
            "universe": {"id": "synth", "index_code": "SYNTH"},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "dsl": {"max_depth": 7, "max_nodes": 20, "max_similarity": 0.75, "allow_min_k": False},
            "pure_eval": {
                "holding_days": 5,
                "n_quantiles": 10,
                "one_way_cost": 0.0015,
                "min_coverage": 0.80,
                "core_min_o2o_ric": 0.02,
                "core_min_mono": 0.50,
                "core_require_net_long_pos": False,
                "core_require_worst_phase_pos": True,
                "satellite_min_o2o_ric": 0.012,
                "min_retention": 0.50,
                "decay_horizons": [1, 5, 10],
                "half_life_max_lag": 10,
                "min_cs_n": 30,
            },
            "engine": {
                "enable_tede_pruning": False,
                "rounds": 1,
                "batch_size": 1,
                "max_output_tokens": 4096,
            },
            "gp_refine": {
                "enabled": True,
                "population_size": 6,
                "generations": 1,
                "max_evals": 8,
                "hof_size": 3,
                "post_llm_rounds": 1,
                "seed": 42,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run_a1"
            client = LLMClient(
                LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", min_interval_s=0.0),
                run_id="test_a1_sandwich",
                log_path=rdir / "llm_calls.jsonl",
                post_fn=fake_post,
                sleep_fn=lambda _: None,
            )
            s1 = run_mining_loop(cfg, run_id="test_a1_sandwich", run_dir=rdir, llm_client=client, panel=panel)
            self.assertEqual(s1["rounds_completed"], 2)
            self.assertEqual(len(messages_seen), 2)
            # KV 前缀锁死：Round 2 消息列表前 2 条必须与 Round 1 严格字节一致
            self.assertEqual(messages_seen[1][:2], messages_seen[0][:2])
            self.assertIn("GP Warm-Start Refinement Discoveries", messages_seen[1][3]["content"])

            recs1 = load_records(rdir)
            gp_recs = [r for r in recs1 if r.get("source") == "gp_refine"]
            self.assertGreater(len(gp_recs), 0)
            self.assertTrue((rdir / "gp_refine" / "gp_summary.md").exists())
            self.assertTrue((rdir / "run_meta.json").exists())
            meta1 = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(float(meta1["elapsed_s"]), 0.0)
            md = Path(s1["summary_path"]).read_text(encoding="utf-8")
            self.assertIn("GP 精炼", md)

            # 续跑幂等：再跑一次绝不重跑 LLM 或 GP，且保留既有耗时统计
            s2 = run_mining_loop(cfg, run_id="test_a1_sandwich", run_dir=rdir, llm_client=client, panel=panel)
            self.assertEqual(s2["usage"]["total_calls"], 2)
            self.assertEqual(len(load_records(rdir)), len(recs1))
            meta2 = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta2["elapsed_s"], meta1["elapsed_s"])

    def test_warm_start_clean_cache_and_hof_corr_monitoring(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import prepare_pure_eval_panel, preprocess_in_pool
        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch
        from research.auto_factor.formula_miner.gp.evolution import _prune_hof_by_corr
        from research.auto_factor.formula_miner.gp.fitness import PureEvalGPFitness
        from research.auto_factor.formula_miner.gp.types import GPConfig, GPIndividual

        rng = np.random.default_rng(123)
        n_stocks, n_days = 45, 70
        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备", "计算机"]
        syms, dts, sws, log_mvs, opens, highs, lows, closes, vols, amts, td_idxs = ([] for _ in range(11))
        base_mv = rng.normal(22.0, 0.7, size=n_stocks)
        for s_idx in range(n_stocks):
            px = 10.0
            for d_idx, dt_val in enumerate(dates):
                px *= math.exp(float(rng.normal(0.0, 0.015)))
                syms.append(f"60{s_idx:04d}.SH")
                dts.append(dt_val)
                sws.append(industries[s_idx % len(industries)])
                log_mvs.append(float(base_mv[s_idx]))
                opens.append(px * 0.998)
                highs.append(px * 1.01)
                lows.append(px * 0.99)
                closes.append(px)
                v = float(max(1e4, 1e6 * math.exp(rng.normal(0.0, 0.2))))
                vols.append(v)
                amts.append(v * px)
                td_idxs.append(d_idx)

        panel = pl.DataFrame(
            {
                "symbol": syms,
                "dt": dts,
                "_td_idx": td_idxs,
                "sw_l1_name": sws,
                "log_circ_mv": log_mvs,
                "adj_open": opens,
                "adj_high": highs,
                "adj_low": lows,
                "adj_close": closes,
                "volume": vols,
                "amount": amts,
                "tradable": [True] * len(syms),
                "in_index": [True] * len(syms),
                "eligible_pool": [True] * len(syms),
            }
        )
        cfg = {
            "window": {"start_date": dates[25].isoformat(), "is_end": dates[-1].isoformat(), "oos_start": "2026-01-01"},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "pure_eval": {"holding_days": 5, "n_quantiles": 10, "decay_horizons": [1, 5], "min_cs_n": 20},
        }
        panel, ref_cols = prepare_pure_eval_panel(panel, cfg)
        warm_expr = "neg(ts_pct_chg(adj_close, 5))"
        panel = compile_and_eval_batch(panel, {"warm_f1": warm_expr}, allow_min_k=False)
        panel = preprocess_in_pool(
            panel,
            factor_col="warm_f1",
            eligible_col="_eligible_is",
            out_col="warm_f1_clean",
            n_mad=5.0,
            industry_col="sw_l1_name",
            size_col="log_circ_mv",
            min_ind_count=3,
            date_col="dt",
        ).drop("warm_f1")

        warm_recs = [{"factor_name": "warm_f1", "expr": warm_expr, "passed": True}]
        gp_cfg = GPConfig(
            population_size=6,
            generations=2,
            max_evals=10,
            hof_size=5,
            hof_max_corr=0.80,
            hof_prune_ratio=0.50,
            allow_min_k=False,
        )
        evaluator = PureEvalGPFitness(panel, cfg, gp_cfg, ref_cols=ref_cols, warm_start_records=warm_recs)
        self.assertIn(warm_expr, evaluator._clean_cache)

        # 用同方向高度相关的变体 ts_pct_chg(adj_close, 5) 放进缓存测试相关性裁剪
        dup_expr = "neg(ts_mean(ts_pct_chg(adj_close, 1), 5))"
        panel_dup = compile_and_eval_batch(evaluator._stage1_panel, {"dup_f": dup_expr}, allow_min_k=False, assume_sorted=True)
        elig_dup = panel_dup.filter(pl.col("_eligible_is")).select("symbol", "dt", "dup_f", "sw_l1_name", "log_circ_mv")
        elig_dup = preprocess_in_pool(
            elig_dup,
            factor_col="dup_f",
            eligible_col="__none__",
            out_col="dup_f_clean",
            n_mad=5.0,
            industry_col="sw_l1_name",
            size_col="log_circ_mv",
            min_ind_count=3,
            date_col="dt",
        )
        evaluator._cache_cleaned_series(dup_expr, elig_dup, "dup_f_clean")

        corr_map = evaluator.compute_pairwise_corr([warm_expr, dup_expr])
        pair_rho = corr_map.get((warm_expr, dup_expr), corr_map.get((dup_expr, warm_expr), 0.0))
        self.assertGreater(abs(pair_rho), 0.90)

        ind_warm = GPIndividual(warm_expr, 0.05, 0, "warm_start", "reversal_trend", 3, 4, "k1", "n1", True, False)
        ind_dup = GPIndividual(dup_expr, 0.04, 1, "random", "reversal_trend", 4, 6, "k2", "n2", True, False)
        kept, _ = _prune_hof_by_corr([ind_warm, ind_dup], evaluator, gp_cfg, generation=1)
        self.assertEqual([ind.expr for ind in kept], [warm_expr])

    def test_stage1_net_lex_turnover_parity_and_warm_corr_penalty(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import (
            evaluate_factor_pure,
            prepare_pure_eval_panel,
            preprocess_in_pool,
        )
        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch
        from research.auto_factor.formula_miner.gp.fitness import PureEvalGPFitness, evaluate_candidate_gp_fast
        from research.auto_factor.formula_miner.gp.types import GPConfig

        rng = np.random.default_rng(77)
        n_stocks, n_days = 60, 80
        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备", "计算机"]
        base_mv = rng.normal(22.0, 0.7, size=n_stocks)

        syms, dts, sws, log_mvs, opens, highs, lows, closes, vols, amts, td_idxs = ([] for _ in range(11))
        for s_idx in range(n_stocks):
            px = 10.0
            for d_idx, dt_val in enumerate(dates):
                px *= math.exp(float(rng.normal(0.0, 0.015)))
                syms.append(f"60{s_idx:04d}.SH")
                dts.append(dt_val)
                sws.append(industries[s_idx % len(industries)])
                log_mvs.append(float(base_mv[s_idx]))
                opens.append(px * 0.998)
                highs.append(px * 1.01)
                lows.append(px * 0.99)
                closes.append(px)
                v = float(max(1e4, 1e6 * math.exp(rng.normal(0.0, 0.2))))
                vols.append(v)
                amts.append(v * px)
                td_idxs.append(d_idx)

        panel = pl.DataFrame(
            {
                "symbol": syms,
                "dt": dts,
                "_td_idx": td_idxs,
                "sw_l1_name": sws,
                "log_circ_mv": log_mvs,
                "adj_open": opens,
                "adj_high": highs,
                "adj_low": lows,
                "adj_close": closes,
                "volume": vols,
                "amount": amts,
                "tradable": [True] * len(syms),
                "in_index": [True] * len(syms),
                "eligible_pool": [True] * len(syms),
            }
        )
        cfg = {
            "window": {"start_date": dates[25].isoformat(), "is_end": dates[-1].isoformat(), "oos_start": "2026-01-01"},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "pure_eval": {"holding_days": 5, "n_quantiles": 10, "one_way_cost": 0.0015, "decay_horizons": [1, 5], "min_cs_n": 20},
        }
        panel, ref_cols = prepare_pure_eval_panel(panel, cfg)
        warm_expr = "neg(ts_pct_chg(adj_close, 5))"
        cand_expr = "neg(ts_mean(ts_pct_chg(adj_close, 1), 5))"
        panel = compile_and_eval_batch(panel, {"warm_f1": warm_expr, "cand_f1": cand_expr}, allow_min_k=False)
        for col in ("warm_f1", "cand_f1"):
            panel = preprocess_in_pool(
                panel,
                factor_col=col,
                eligible_col="_eligible_is",
                out_col=f"{col}_clean",
                n_mad=5.0,
                industry_col="sw_l1_name",
                size_col="log_circ_mv",
                min_ind_count=3,
                date_col="dt",
            ).drop(col)

        # 1) Stage 1 与 Stage 2 的 q_top_turnover 与 net_long_excess_ann_ret 严格对齐
        start_dt = date.fromisoformat(cfg["window"]["start_date"])
        is_end_dt = date.fromisoformat(cfg["window"]["is_end"])
        s1 = evaluate_candidate_gp_fast(
            panel,
            "cand_f1_clean",
            holding_days=5,
            n_quantiles=10,
            one_way_cost=0.0015,
            eligible_col="_eligible_is",
            min_cs_n=20,
            start_date=start_dt,
            end_date=is_end_dt,
        )
        s2 = evaluate_factor_pure(
            panel,
            "cand_f1_clean",
            eligible_col="_eligible_is",
            holding_days=5,
            n_quantiles=10,
            decay_horizons=[1, 5],
            one_way_cost=0.0015,
            min_cs_n=20,
            start_date=start_dt,
            end_date=is_end_dt,
        )
        self.assertAlmostEqual(s1["q_top_turnover"], s2["q_top_turnover"], delta=1e-4)
        self.assertAlmostEqual(s1["net_long_excess_ann_ret"], s2["net_long_excess_ann_ret"], delta=1e-4)

        # 2) 快速 _compute_max_warm_corr 与 compute_pairwise_corr 严格等价，且 warm_start 不被缓存淘汰
        gp_cfg = GPConfig(population_size=6, generations=1, max_evals=6, hof_size=3, allow_min_k=False)
        evaluator = PureEvalGPFitness(
            panel,
            cfg,
            gp_cfg,
            ref_cols=ref_cols,
            warm_start_records=[{"factor_name": "warm_f1", "expr": warm_expr, "passed": True}],
        )
        elig_cand = panel.filter(pl.col("_eligible_is")).select("symbol", "dt", "cand_f1_clean")
        fast_max_rho = evaluator._compute_max_warm_corr(elig_cand, "cand_f1_clean", min_cs_n=20)
        evaluator._cache_cleaned_series(cand_expr, elig_cand, "cand_f1_clean")
        mat = evaluator.compute_pairwise_corr([warm_expr, cand_expr])
        exact_rho = abs(mat.get((warm_expr, cand_expr), mat.get((cand_expr, warm_expr), 0.0)))
        self.assertAlmostEqual(fast_max_rho, exact_rho, delta=1e-3)

        evaluator._max_cache_items = 2
        evaluator._cache_cleaned_series("dummy_evict_1", elig_cand, "cand_f1_clean")
        evaluator._cache_cleaned_series("dummy_evict_2", elig_cand, "cand_f1_clean")
        self.assertIn(warm_expr, evaluator._clean_cache)

        # 验证缓存为 1D Float32 NumPy 向量，fitness 驱逐优先淘汰低分非 warm 候选，且 >40 个 warm 不截断
        evaluator._clean_cache.clear()
        evaluator._cache_fitness.clear()
        evaluator._clean_cache[warm_expr] = np.zeros(evaluator._ref_keys.height, dtype=np.float32)
        evaluator._max_cache_items = 3
        evaluator._cache_cleaned_series("low_fit", elig_cand, "cand_f1_clean", fitness=0.01)
        evaluator._cache_cleaned_series("high_fit", elig_cand, "cand_f1_clean", fitness=0.09)
        evaluator._cache_cleaned_series("mid_fit", elig_cand, "cand_f1_clean", fitness=0.05)
        self.assertIsInstance(evaluator._clean_cache["high_fit"], np.ndarray)
        self.assertEqual(evaluator._clean_cache["high_fit"].dtype, np.float32)
        self.assertIn(warm_expr, evaluator._clean_cache)
        self.assertIn("high_fit", evaluator._clean_cache)
        self.assertIn("mid_fit", evaluator._clean_cache)
        self.assertNotIn("low_fit", evaluator._clean_cache)

        # 45 个 warm_start 全部保留（取消旧的 40 硬截断）
        many_warm_cols = {f"w_{i}_clean": pl.col("warm_f1_clean") + float(i) * 1e-4 for i in range(45)}
        panel_many = panel.with_columns([expr.alias(name) for name, expr in many_warm_cols.items()])
        many_recs = [
            {
                "factor_name": f"w_{i}",
                "expr": f"safe_div(amount, {i + 1})",
                "passed": True,
                "metrics": {"o2o_rank_ic": 0.03, "long_excess_ann_ret": 0.04, "net_long_excess_ann_ret": 0.02},
            }
            for i in range(45)
        ]
        ev_many = PureEvalGPFitness(panel_many, cfg, gp_cfg, ref_cols=ref_cols, warm_start_records=many_recs)
        self.assertEqual(len(ev_many._warm_exprs), 45)
        self.assertEqual(ev_many._ref_rank_mat.shape[1], 45)

        # 冷启动 append_ref_exprs：从 _ref_rank_mat is None 动态建立并防缓存驱逐
        ev_cold = PureEvalGPFitness(panel, cfg, gp_cfg, ref_cols=ref_cols)
        self.assertIsNone(ev_cold._ref_rank_mat)
        ev_cold._cache_cleaned_series(warm_expr, elig_cand, "cand_f1_clean", fitness=0.05)
        added = ev_cold.append_ref_exprs([warm_expr])
        self.assertEqual(added, 1)
        self.assertIsNotNone(ev_cold._ref_rank_mat)
        self.assertEqual(ev_cold._ref_rank_mat.shape[1], 1)
        self.assertAlmostEqual(ev_cold._compute_max_warm_corr(elig_cand, "cand_f1_clean", min_cs_n=20), 1.0, delta=1e-3)
        ev_cold._max_cache_items = 2
        ev_cold._cache_cleaned_series("ev_drop_1", elig_cand, "cand_f1_clean", fitness=0.01)
        ev_cold._cache_cleaned_series("ev_drop_2", elig_cand, "cand_f1_clean", fitness=0.02)
        self.assertIn(warm_expr, ev_cold._clean_cache)
        self.assertNotIn("ev_drop_1", ev_cold._clean_cache)

        # Stage 1 对称符号探测：对强负 IC 因子自动附带 flipped_candidate
        inv_res = ev_cold.evaluate_batch(["ts_pct_chg(adj_close, 5)"], generation=1)
        pos_res = ev_cold.evaluate_batch(["neg(ts_pct_chg(adj_close, 5))"], generation=1)
        if float(inv_res[0]["metrics"].get("o2o_rank_ic") or 0.0) < -0.010 and pos_res[0]["fitness"] > inv_res[0]["fitness"]:
            self.assertIn("flipped_candidate", inv_res[0])


if __name__ == "__main__":
    unittest.main()
