"""Batch 2B 单元测试：语义查重、经济家族识别、方向反转豁免、TEDE 剪枝与 pure_v2 闭环演进。"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestAutoFactorBatch2BStdlib(unittest.TestCase):
    """纯标准库测试（跨平台通用）。"""

    def test_pruner_simplify_and_semantic_dedup(self) -> None:
        from research.auto_factor.formula_miner.ast_guard import parse_dsl
        from research.auto_factor.formula_miner.pruner import (
            check_semantic_duplicate,
            format_dsl,
            semantic_key,
            simplify_ast,
        )

        r1 = "ts_pct_chg(adj_close, 1)"
        ov = "rel_diff(adj_open, ts_lag(adj_close, 1))"
        ir = "rel_diff(adj_close, adj_open)"
        clv = "bar_pos(adj_close, adj_high, adj_low)"

        # 等价外壳：cs_rank(neg(x)) 与 neg(cs_rank(x)) 语义完全一致
        k1 = semantic_key(parse_dsl(f"cs_rank(neg({r1}))"))
        k2 = semantic_key(parse_dsl(f"neg(cs_rank({r1}))"))
        self.assertEqual(k1, k2)

        # 尺度等价：ts_sum(x, 20) 与 ts_mean(x, 20) 截面 Z-Score 后一致
        k3 = semantic_key(parse_dsl(f"neg(cs_rank(ts_sum({r1}, 20)))"))
        k4 = semantic_key(parse_dsl(f"neg(cs_zscore(ts_mean({r1}, 20)))"))
        self.assertEqual(k3, k4)

        # 差值取反简化：neg(sub(a, b)) -> sub(b, a)
        simp = simplify_ast(parse_dsl(f"neg(sub({ov}, {ir}))"))
        self.assertEqual(format_dsl(simp), f"sub({ir}, {ov})")

        history = [
            {"expr": f"neg(cs_rank(ts_mean({r1}, 20)))", "passed": True, "fail_reasons": [], "metrics": {"o2o_rank_ic": 0.035}},
            {
                "expr": f"neg(cs_rank(ts_mean({ov}, 10)))",
                "passed": False,
                "fail_reasons": ["G2_sign_inverted(raw_o2o=-0.0210; flip/remove neg())"],
                "metrics": {"o2o_rank_ic": -0.021, "sign_inverted": True},
            },
            {
                "expr": f"cs_rank(ts_std({clv}, 20))",
                "passed": False,
                "fail_reasons": ["G3_neg_long"],
                "metrics": {"o2o_rank_ic": 0.004, "sign_inverted": False},
            },
            {
                "expr": f"neg(ts_mean({r1}, 20))",
                "passed": True,
                "fail_reasons": [],
                "metrics": {
                    "o2o_rank_ic": 0.042,
                    "tede_pruned_from": f"neg(ts_mean(add({r1}, {ov}), 20))",
                },
            },
        ]

        self.assertTrue(check_semantic_duplicate(f"cs_rank(neg(ts_sum({r1}, 20)))", history).is_dup)
        self.assertTrue(check_semantic_duplicate(f"neg(cs_rank(ts_mean({r1}, 10)))", history).is_dup)
        self.assertTrue(check_semantic_duplicate(f"cs_zscore(ts_std({clv}, 40))", history).is_dup)
        self.assertTrue(check_semantic_duplicate(f"neg(ts_mean(add({r1}, {ov}), 20))", history).is_dup)

        # 线性负号穿透规约
        self.assertEqual(
            semantic_key(parse_dsl(f"ts_mean(mul(neg({clv}), safe_div(sub(adj_high, adj_low), adj_close)), 20)")),
            semantic_key(parse_dsl(f"neg(ts_mean(mul(safe_div(sub(adj_high, adj_low), adj_close), {clv}), 20))")),
        )
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"ts_std(neg({r1}), 20)"))), f"ts_std({r1}, 20)")
        self.assertEqual(
            format_dsl(simplify_ast(parse_dsl(f"ts_max(neg({r1}), 20)"))),
            f"neg(ts_min({r1}, 20))",
        )
        self.assertEqual(
            format_dsl(simplify_ast(parse_dsl(f"mul(neg({r1}), neg({clv}))"))),
            f"mul({r1}, {clv})",
        )
        self.assertEqual(
            format_dsl(simplify_ast(parse_dsl(f"add({r1}, neg({ov}))"))),
            f"sub({r1}, {ov})",
        )
        self.assertEqual(
            format_dsl(simplify_ast(parse_dsl(f"ts_rank(neg({r1}), 20)"))),
            f"ts_rank(neg({r1}), 20)",
        )
        # abs() 剥离天然非负算子（含 intra_*）与符号穿透规则
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"abs(ts_std({ov}, 20))"))), f"ts_std({ov}, 20)")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl("abs(intra_ret_vol(all_day, all))", allow_min_k=True))), "intra_ret_vol(all_day, all)")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"neg(abs(neg(ts_std({ov}, 20))))"))), f"neg(ts_std({ov}, 20))")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"abs(cs_rank({r1}))"))), f"cs_rank({r1})")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"cs_neutralize({r1}, neg({clv}))"))), f"cs_neutralize({r1}, {clv})")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"cs_neutralize(neg({r1}), {clv})"))), f"neg(cs_neutralize({r1}, {clv}))")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"mask_pos(neg({clv}), neg({r1}))"))), f"neg(mask_pos(neg({clv}), {r1}))")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"ts_slope(neg({r1}), 20)"))), f"neg(ts_slope({r1}, 20))")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"ts_median(neg({r1}), 10)"))), f"neg(ts_median({r1}, 10))")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"ts_lag(neg({r1}), 5)"))), f"neg(ts_lag({r1}, 5))")
        self.assertEqual(format_dsl(simplify_ast(parse_dsl(f"ts_beta(neg({r1}), {clv}, 20)"))), f"neg(ts_beta({r1}, {clv}, 20))")

        # 方向反转豁免
        res_fix = check_semantic_duplicate(f"cs_rank(ts_mean({ov}, 10))", history)
        self.assertFalse(res_fix.is_dup, res_fix)
        res_same_sign_win = check_semantic_duplicate(f"neg(cs_rank(ts_mean({ov}, 20)))", history)
        self.assertTrue(res_same_sign_win.is_dup)

    def test_family_classification_and_tede_candidates(self) -> None:
        from research.auto_factor.formula_miner.pruner import (
            ECONOMIC_FAMILIES,
            classify_factor_family,
            generate_tede_pruned_candidates,
        )

        r1 = "ts_pct_chg(adj_close, 1)"
        ov = "rel_diff(adj_open, ts_lag(adj_close, 1))"
        ir = "rel_diff(adj_close, adj_open)"
        self.assertEqual(classify_factor_family(f"neg(cs_rank(ts_mean({r1}, 20)))"), "reversal_trend")
        self.assertEqual(classify_factor_family(f"neg(cs_rank(ts_std({r1}, 20)))"), "volatility_tail")
        self.assertEqual(classify_factor_family("neg(cs_rank(safe_log1p(ts_mean(amount, 20))))"), "liquidity_volume")
        self.assertEqual(
            classify_factor_family(f"neg(cs_rank(ts_corr({r1}, ts_pct_chg(volume, 5), 20)))"),
            "volume_price",
        )
        self.assertEqual(
            classify_factor_family(f"cs_rank(ts_mean(sub({ov}, {ir}), 5))"),
            "intraday_overnight",
        )
        self.assertEqual(len(ECONOMIC_FAMILIES), 5)

        long_expr = f"cs_rank(add(ts_mean({r1}, 10), ts_std({r1}, 20)))"
        cands = generate_tede_pruned_candidates(long_expr, min_size=6, max_candidates=3)
        self.assertTrue(len(cands) >= 2, cands)
        self.assertIn(f"cs_rank(ts_mean({r1}, 10))", cands)
        self.assertIn(f"cs_rank(ts_std({r1}, 20))", cands)

        # TEDE 剪枝支持将 ts_*(intra_*, d) 剪回裸 intra_*
        intra_long = "cs_rank(ts_mean(intra_ret(close30, all), 10))"
        intra_cands = generate_tede_pruned_candidates(intra_long, allow_min_k=True, min_size=6, max_candidates=4)
        self.assertIn("cs_rank(intra_ret(close30, all))", intra_cands)

        # TEDE 剪枝不得绕过 check_factor_hygiene 或 check_redundant_nesting
        from research.auto_factor.formula_miner.ast_guard import (
            check_factor_hygiene,
            check_redundant_nesting,
            parse_dsl,
        )

        for expr in (
            "neg(cs_rank(ts_mean(safe_div(mul(adj_close, turn), ts_max(adj_high, 20)), 20)))",
            "neg(cs_rank(ts_mean(safe_div(sub(buy_value, sell_value), circ_mv), 20)))",
        ):
            pruned = generate_tede_pruned_candidates(expr, allow_min_k=True, min_size=6, max_candidates=10)
            for cand in pruned:
                node = parse_dsl(cand, allow_min_k=True)
                self.assertIsNone(check_factor_hygiene(node), f"TEDE emitted hygiene violation {cand!r} from {expr!r}")
                self.assertIsNone(check_redundant_nesting(node), f"TEDE emitted redundant nesting {cand!r} from {expr!r}")

    def test_v2_feedback_context_and_prompt(self) -> None:
        from research.auto_factor.common.trajectory import format_feedback_context_v2
        from research.auto_factor.formula_miner.engine import build_multiturn_messages

        records = [
            {
                "round_id": 0,
                "source": "pdf_seed",
                "factor_name": "af_r1_01_vol",
                "expr": "neg(cs_rank(ts_std(ts_pct_chg(adj_close, 1), 20)))",
                "ast_ok": True,
                "passed": True,
                "fail_reasons": [],
                "metrics": {
                    "tier": "CORE",
                    "family": "volatility_tail",
                    "o2o_rank_ic": 0.065,
                    "o2o_rank_icir": 3.8,
                    "long_excess_ann_ret": 0.032,
                    "monotonicity": 0.88,
                    "q_top_turnover": 0.29,
                    "best_horizon_o2o": "20d",
                    "max_abs_active_corr": 0.21,
                },
            },
            {
                "round_id": 0,
                "source": "pdf_seed",
                "factor_name": "af_r1_02_gap",
                "expr": "neg(cs_rank(ts_mean(rel_diff(adj_open, ts_lag(adj_close, 1)), 10)))",
                "ast_ok": True,
                "passed": False,
                "fail_reasons": ["G2_sign_inverted(raw_o2o=-0.0250; flip/remove neg())"],
                "metrics": {
                    "tier": "WATCH",
                    "o2o_rank_ic": -0.025,
                    "sign_inverted": True,
                },
            },
        ]
        ctx = format_feedback_context_v2(records)
        self.assertIn("[CORE]", ctx)
        self.assertIn("Sign-Inverted Leads", ctx)
        self.assertIn("Under-explored / EMPTY families", ctx)
        self.assertIn("volume_price", ctx)

        msgs = build_multiturn_messages(1, 10, all_records=records)
        self.assertIn("31 Shenwan L1", msgs[0]["content"])
        self.assertIn("Exploit", msgs[1]["content"])
        self.assertIn("turn` hitchhiking", msgs[0]["content"])
        self.assertIn("neg(abs(cs_zscore(", msgs[0]["content"])

        from research.auto_factor.common.trajectory import (
            format_gp_discoveries_for_prompt,
            format_round_delta_feedback,
        )

        # Turn=、MaxCorr=0.xxx(ref_name) 与 3 权重 NetLEx 排序
        rec_gross_hi = {
            "round_id": 1,
            "source": "gp_refine",
            "factor_name": "f_gross_hi",
            "expr": "neg(ts_mean(amount, 5))",
            "ast_ok": True,
            "passed": True,
            "fail_reasons": [],
            "metrics": {
                "tier": "CORE",
                "family": "liquidity_volume",
                "o2o_rank_ic": 0.060,
                "o2o_rank_icir": 3.2,
                "long_excess_ann_ret": 0.070,
                "net_long_excess_ann_ret": -0.020,
                "monotonicity": 0.85,
                "q_top_turnover": 0.55,
                "max_abs_active_corr": 0.812,
                "active_corrs": [["seed_01_amt", 0.812]],
            },
        }
        rec_net_hi = {
            "round_id": 1,
            "source": "gp_refine",
            "factor_name": "f_net_hi",
            "expr": "neg(ts_mean(amount, 20))",
            "ast_ok": True,
            "passed": True,
            "fail_reasons": [],
            "metrics": {
                "tier": "CORE",
                "family": "liquidity_volume",
                "o2o_rank_ic": 0.050,
                "o2o_rank_icir": 3.5,
                "long_excess_ann_ret": 0.060,
                "net_long_excess_ann_ret": 0.050,
                "monotonicity": 0.88,
                "q_top_turnover": 0.18,
                "max_abs_active_corr": 0.420,
                "active_corrs": [["seed_02_vol", -0.420]],
            },
        }
        delta_txt = format_round_delta_feedback([rec_gross_hi, rec_net_hi], [rec_gross_hi, rec_net_hi], round_id=1)
        self.assertIn("Turn=55.0%", delta_txt)
        self.assertIn("MaxCorr=0.812(seed_01_amt)", delta_txt)
        self.assertIn("MaxCorr=0.420(seed_02_vol)", delta_txt)

        fb_2w = format_feedback_context_v2([rec_gross_hi, rec_net_hi])
        self.assertLess(fb_2w.index("f_gross_hi"), fb_2w.index("f_net_hi"))
        fb_3w = format_feedback_context_v2(
            [rec_gross_hi, rec_net_hi],
            ic_weight=0.35,
            long_ex_weight=0.30,
            net_long_ex_weight=0.35,
        )
        self.assertLess(fb_3w.index("f_net_hi"), fb_3w.index("f_gross_hi"))
        self.assertIn("MaxCorr=0.420(seed_02_vol)", fb_3w)

        gp_txt = format_gp_discoveries_for_prompt(
            [rec_gross_hi, rec_net_hi],
            ic_weight=0.35,
            long_ex_weight=0.30,
            net_long_ex_weight=0.35,
        )
        self.assertIn("Turn=18.0%", gp_txt)
        self.assertIn("MaxCorr=0.420(seed_02_vol)", gp_txt)
        self.assertLess(gp_txt.index("f_net_hi"), gp_txt.index("f_gross_hi"))

        # 动态软提示：家族集中、cross_freq 偏低与 ts_std 集中
        skewed_pool = [
            {
                "round_id": 1,
                "source": "llm",
                "factor_name": f"f_vol_{i}",
                "expr": f"neg(ts_std(intra_ret_vol(all_day, all), {5 if i % 2 == 0 else 20}))",
                "ast_ok": True,
                "passed": True,
                "fail_reasons": [],
                "metrics": {"tier": "CORE", "family": "volatility_tail", "o2o_rank_ic": 0.04, "long_excess_ann_ret": 0.05},
            }
            for i in range(9)
        ] + [
            {
                "round_id": 1,
                "source": "llm",
                "factor_name": "f_cross_1",
                "expr": "neg(cs_rank(ts_corr(intra_ret_vol(all_day, all), turn, 20)))",
                "ast_ok": True,
                "passed": True,
                "fail_reasons": [],
                "metrics": {"tier": "CORE", "family": "liquidity_volume", "o2o_rank_ic": 0.03, "long_excess_ann_ret": 0.04},
            }
        ]
        fb_skew = format_feedback_context_v2(skewed_pool, show_freq_mix=True)
        self.assertIn("Concentration hint:", fb_skew)
        self.assertIn("Cross-frequency hint:", fb_skew)
        self.assertIn("Operator diversity hint:", fb_skew)

        # 小规模均衡池不应触发集中度 / 跨频 / ts_std 告警
        balanced_small = [
            {
                "round_id": 1,
                "source": "llm",
                "factor_name": "f_bal_1",
                "expr": "neg(cs_rank(ts_corr(intra_ret_vol(all_day, all), turn, 20)))",
                "ast_ok": True,
                "passed": True,
                "fail_reasons": [],
                "metrics": {"tier": "CORE", "family": "liquidity_volume", "o2o_rank_ic": 0.03, "long_excess_ann_ret": 0.04},
            },
            {
                "round_id": 1,
                "source": "llm",
                "factor_name": "f_bal_2",
                "expr": "neg(ts_mean(ts_pct_chg(adj_close, 1), 20))",
                "ast_ok": True,
                "passed": True,
                "fail_reasons": [],
                "metrics": {"tier": "CORE", "family": "reversal_trend", "o2o_rank_ic": 0.03, "long_excess_ann_ret": 0.04},
            },
        ]
        fb_bal = format_feedback_context_v2(balanced_small, show_freq_mix=True)
        self.assertNotIn("Concentration hint:", fb_bal)
        self.assertNotIn("Cross-frequency hint:", fb_bal)
        self.assertNotIn("Operator diversity hint:", fb_bal)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for pure_v2 engine e2e tests")
class TestAutoFactorBatch2BPolars(unittest.TestCase):
    """Polars pure_v2 挖掘闭环端到端测试（方向纠错 + 语义去重 + TEDE 精简 + 断点续跑）。"""

    def test_engine_pure_v2_e2e_sign_fix_dedup_and_resume(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.llm_client import LLMClient, LLMConfig
        from research.auto_factor.formula_miner.engine import run_mining_loop

        rng = np.random.default_rng(42)
        n_stocks = 90
        n_days = 110
        dates = [date(2023, 1, 3) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备", "计算机", "基础化工"]

        syms: list[str] = []
        dts: list[date] = []
        sws: list[str] = []
        log_mvs: list[float] = []
        opens: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        closes: list[float] = []
        vols: list[float] = []
        amts: list[float] = []
        rets: list[float] = []
        base_mv = rng.normal(22.0, 0.7, size=n_stocks)

        # 构造稳定可预测面板：使 past-5d positive return (+ret_1d 均值) 温和正向预示次日收益
        for s_idx in range(n_stocks):
            sym = f"60{s_idx:04d}.SH"
            ind = industries[s_idx % len(industries)]
            px = 10.0
            state_r = float(rng.normal(0.0, 0.01))
            for d_idx, dt_val in enumerate(dates):
                new_r = 0.65 * state_r + 0.35 * float(rng.normal(0.0, 0.012))
                if d_idx == 0:
                    prev_px = px
                else:
                    prev_px = px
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
                vols.append(float(100_000.0 + rng.uniform(0, 10_000.0)))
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

        # Round 1 返回：
        # 1) inv_mom: neg(cs_rank(ts_mean(ret_1d, 5))) -> 触发 G2_sign_inverted；
        # 2) dup_mom: cs_rank(neg(ts_sum(ret_1d, 5))) -> 与 (1) 语义等价，直接被 pruner 静态拦截；
        # Round 2 看到 Sign-Inverted Leads 后翻转符号提交 fixed_mom: cs_rank(ts_mean(ret_1d, 5)) -> 成功放行并入选 CORE!
        prompts_seen: list[str] = []

        def fake_post(url: str, headers: dict, payload: dict, timeout_s: float):
            user_prompt = payload["messages"][-1]["content"]
            prompts_seen.append(user_prompt)
            if "Round 1:" in user_prompt:
                body = [
                    {"name": "inv_mom", "logic": "5d mean reversion", "expr": "neg(cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5)))"},
                    {"name": "dup_mom", "logic": "equivalent shell", "expr": "cs_rank(neg(ts_sum(ts_pct_chg(adj_close, 1), 5)))"},
                ]
            else:
                body = [
                    {"name": "fixed_mom", "logic": "flipped positive momentum", "expr": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))"},
                ]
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
            "experiment": "test_v2_e2e",
            "window": {
                "start_date": dates[25].isoformat(),
                "is_end": dates[-1].isoformat(),
                "oos_start": "2026-01-01",
            },
            "universe": {"id": "synth", "index_code": "SYNTH"},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "dsl": {"max_depth": 5, "max_nodes": 15, "max_similarity": 0.75, "allow_min_k": False},
            "pure_eval": {
                "holding_days": 5,
                "n_quantiles": 10,
                "min_coverage": 0.80,
                "core_min_o2o_ric": 0.02,
                "satellite_min_o2o_ric": 0.012,
                "satellite_max_corr": 0.50,
                "max_pool_corr": 0.99,  # 不让合成面板内置对照 rev_20d 挡住测试因子
                "min_retention": 0.50,
                "decay_horizons": [1, 5, 10],
                "min_cs_n": 30,
            },
            "engine": {
                "enable_tede_pruning": True,
                "rounds": 2,
                "batch_size": 2,
                "max_output_tokens": 2000,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run_v2"
            client = LLMClient(
                LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", min_interval_s=0.0),
                run_id="test_v2_e2e",
                log_path=rdir / "llm_calls.jsonl",
                post_fn=fake_post,
                sleep_fn=lambda _: None,
            )
            summary = run_mining_loop(cfg, run_id="test_v2_e2e", run_dir=rdir, llm_client=client, panel=panel)
            self.assertEqual(summary["rounds_completed"], 2)
            self.assertGreaterEqual(summary["accepted_count"], 1)
            self.assertIn("Sign-Inverted Leads", prompts_seen[1])

            md_text = Path(summary["summary_path"]).read_text(encoding="utf-8")
            self.assertIn("AutoFactor v3 统一因子挖掘报告", md_text)
            self.assertIn("af_r2_01_fixed_mom", md_text)
            self.assertIn("Semantic:", md_text)

            # 续跑：rounds=2 再跑一次应直接跳过不重复发请求
            summary2 = run_mining_loop(cfg, run_id="test_v2_e2e", run_dir=rdir, llm_client=client, panel=panel, rounds=2)
            self.assertEqual(summary2["usage"]["total_calls"], 2)


if __name__ == "__main__":
    unittest.main()
