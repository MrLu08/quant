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
    """纯标准库测试（无 Polars 环境亦可直接运行）。"""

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
        pa = parse_dsl("neg(ts_mean(mul(clv, safe_div(amount, amt_ma20)), 20))")
        pb = parse_dsl("sub(cs_zscore(ts_mean(overnight_ret, 10)), cs_zscore(ts_std(ret_1d, 20)))")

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
        self.assertEqual(format_dsl(flipped_neg), "ts_mean(mul(clv, safe_div(amount, amt_ma20)), 20)")
        flipped_sub = mutate_sign_flip(pb)
        self.assertEqual(
            format_dsl(flipped_sub),
            "sub(cs_zscore(ts_std(ret_1d, 20)), cs_zscore(ts_mean(overnight_ret, 10)))",
        )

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
        evaluator = PureEvalGPFitness(panel, cfg, gp_cfg)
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
                "eval_mode": "pure_v2",
                "conversation_mode": "multi_turn",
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
            md = Path(s1["summary_path"]).read_text(encoding="utf-8")
            self.assertIn("GP 精炼", md)

            # 续跑幂等：再跑一次绝不重跑 LLM 或 GP
            s2 = run_mining_loop(cfg, run_id="test_a1_sandwich", run_dir=rdir, llm_client=client, panel=panel)
            self.assertEqual(s2["usage"]["total_calls"], 2)
            self.assertEqual(len(load_records(rdir)), len(recs1))


if __name__ == "__main__":
    unittest.main()
