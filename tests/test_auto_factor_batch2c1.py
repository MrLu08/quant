"""Batch 2C-1 单元测试：研报种子 Schema/去重、Round 0 直测、Round 1 反馈衔接、续跑幂等与白名单。"""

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


class TestAutoFactorBatch2C1Stdlib(unittest.TestCase):
    """纯标准库测试（跨平台通用）。"""

    def test_round1_receives_round0_feedback_and_seed_context(self) -> None:
        from research.auto_factor.formula_miner.engine import build_multiturn_messages

        # 无反馈且无种子上下文时，Round 1 仍走冷启动提示词
        cold_msgs = build_multiturn_messages(1, 10, all_records=[])
        self.assertIn("covering all 5 distinct families", cold_msgs[1]["content"])

        # Round 0 种子直测完成后，Round 1 必须拿到反馈与研报假设，不能走冷启动
        r0_records = [
            {
                "round_id": 0,
                "source": "pdf_seed",
                "factor_name": "seed_01",
                "expr": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))",
                "passed": True,
                "metrics": {
                    "tier": "CORE",
                    "family": "reversal_trend",
                    "o2o_rank_ic": 0.04,
                    "o2o_rank_icir": 2.5,
                    "long_excess_ann_ret": 0.04,
                    "monotonicity": 0.85,
                    "max_abs_active_corr": 0.15,
                },
            }
        ]
        seed_cards = [
            {
                "seed_id": "seed_01",
                "family": "reversal_trend",
                "report_source": "report",
                "hypothesis": "test hyp",
                "expr": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))",
            },
            {
                "seed_id": "seed_02",
                "family": "volatility_tail",
                "report_source": "report",
                "hypothesis": "untested seed hyp",
                "expr": "neg(ts_std(ts_pct_chg(adj_close, 1), 20))",
            },
        ]
        warm_msgs = build_multiturn_messages(1, 10, all_records=r0_records, seed_cards=seed_cards)
        user_txt = warm_msgs[1]["content"]
        self.assertIn("Based on the structured IS feedback below", user_txt)
        self.assertIn("Refine, fix, or combine the distilled research-report seeds", user_txt)
        self.assertIn("[CORE][SEED]", user_txt)
        self.assertIn("Remaining Research Report Hypotheses", user_txt)
        self.assertNotIn("covering all 5 distinct families", user_txt)

    def test_resume_state_idempotent_after_round0_and_seed_tag(self) -> None:
        from research.auto_factor.common.trajectory import (
            append_record,
            build_trajectory_record,
            format_feedback_context_v2,
            get_resume_state,
            load_records,
        )
        from research.auto_factor.formula_miner.engine import render_summary_md

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run_seed"
            rec_pass = build_trajectory_record(
                run_id="run_seed",
                round_id=0,
                factor_name="seed_01_demo",
                expr="cs_rank(ts_mean(ret_1d, 5))",
                source="pdf_seed",
                ast_ok=True,
                passed=True,
                metrics={
                    "tier": "CORE",
                    "family": "reversal_trend",
                    "o2o_rank_ic": 0.041,
                    "o2o_rank_icir": 3.1,
                    "long_excess_ann_ret": 0.038,
                    "monotonicity": 0.85,
                    "q_top_turnover": 0.42,
                    "best_horizon_o2o": "5d",
                    "max_abs_active_corr": 0.25,
                },
                economic_logic="demo seed",
            )
            rec_fail = build_trajectory_record(
                run_id="run_seed",
                round_id=0,
                factor_name="seed_02_fail",
                expr="neg(cs_rank(ts_mean(overnight_ret, 10)))",
                source="pdf_seed",
                ast_ok=True,
                passed=False,
                fail_reasons=["G2_sign_inverted(raw_o2o=-0.0210; flip/remove neg())"],
                metrics={"tier": "WATCH", "o2o_rank_ic": -0.021, "sign_inverted": True},
                economic_logic="inverted seed",
            )
            append_record(rdir, rec_pass)
            append_record(rdir, rec_fail)

            state = get_resume_state(rdir)
            self.assertEqual(state.last_round, 0)
            self.assertTrue(state.seed_round_done)
            self.assertEqual(
                state.tested_seed_exprs,
                ("cs_rank(ts_mean(ret_1d, 5))", "neg(cs_rank(ts_mean(overnight_ret, 10)))"),
            )
            self.assertEqual(len(state.accepted_records), 1)
            self.assertEqual(len(state.failed_records), 1)

            records = load_records(rdir)
            ctx = format_feedback_context_v2(records)
            self.assertIn("[CORE][SEED]", ctx)
            self.assertIn("Sign-Inverted Leads", ctx)

            md = render_summary_md(
                "run_seed",
                {
                    "experiment": "test",
                    "window": {"start_date": "2021-01-04", "is_end": "2025-12-31", "oos_start": "2026-01-01"},
                    "universe": {"id": "csi1000_pit_v3", "index_code": "000852.XSHG"},
                },
                records,
                {"total_calls": 0, "ok_calls": 0, "total_tokens": 0, "total_latency_s": 0.0},
            )
            self.assertIn("**来源拆解**：研报种子直测 `1/2` 通过 | LLM 探索 `0/0` 通过", md)

    def test_pdf_distill_schema_dedup_save_load_and_prompt(self) -> None:
        from research.auto_factor.formula_miner.pdf_distill import (
            SEED_CARD_REQUIRED_FIELDS,
            build_factor_record_draft,
            format_seed_context_for_prompt,
            infer_data_deps_and_freq,
            load_seed_cards,
            save_seed_cards,
            validate_seed_card,
            validate_seed_cards,
        )
        from research.factors.store import _validate_factor_record

        self.assertEqual(
            SEED_CARD_REQUIRED_FIELDS,
            ("seed_id", "report_source", "family", "hypothesis", "expr", "dsl_approximation_note"),
        )

        # AST 自动推导数据依赖与频率
        deps_vol, freq_vol = infer_data_deps_and_freq("neg(cs_rank(ts_mean(amount, 20)))")
        self.assertEqual(freq_vol, "daily")
        self.assertEqual(deps_vol, ["raw/day_k", "raw/stock_directory"])

        deps_px, freq_px = infer_data_deps_and_freq("neg(cs_rank(ts_pct_chg(adj_close, 1)))")
        self.assertEqual(freq_px, "daily")
        self.assertEqual(deps_px, ["raw/day_k", "raw/stock_adj_factor", "raw/stock_directory"])

        deps_mk, freq_mk = infer_data_deps_and_freq("cs_rank(ts_mean(intra_vwap_bias(all_day, all), 20))", allow_min_k=True)
        self.assertEqual(freq_mk, "min1_agg")
        self.assertEqual(deps_mk, ["raw/min_k", "raw/stock_directory"])

        deps_turn, freq_turn = infer_data_deps_and_freq("neg(cs_rank(ts_std(turn, 20)))")
        self.assertEqual(freq_turn, "daily")
        self.assertEqual(deps_turn, ["raw/valuation_daily", "raw/stock_directory"])

        deps_ff, freq_ff = infer_data_deps_and_freq("safe_div(sub(buy_value, sell_value), circ_mv)")
        self.assertEqual(freq_ff, "daily")
        self.assertEqual(deps_ff, ["raw/day_k", "raw/valuation_daily", "raw/fund_flow_daily", "raw/stock_directory"])

        bad_ff_card = {
            "seed_id": "missing_ff_dep",
            "report_source": "test",
            "family": "volume_price",
            "hypothesis": "missing valuation/fund_flow deps",
            "expr": "safe_div(sub(buy_value, sell_value), circ_mv)",
            "dsl_approximation_note": "none",
            "data_deps": ["raw/day_k", "raw/stock_directory"],
        }
        bad_ff_res = validate_seed_card(bad_ff_card)
        self.assertFalse(bad_ff_res.ok)
        bad_ff_txt = " | ".join(bad_ff_res.errors)
        self.assertIn("raw/valuation_daily", bad_ff_txt)
        self.assertIn("raw/fund_flow_daily", bad_ff_txt)

        r1 = "ts_pct_chg(adj_close, 1)"
        cards = [
            {
                "seed_id": "valid_rev_01",
                "report_source": "20260101-sample-price-regime",
                "family": "reversal_trend",
                "hypothesis": "路径调整反转提升多头超额。",
                "expr": f"sub(cs_rank(safe_div(ts_sum({r1}, 20), ts_sum(abs({r1}), 20))), cs_rank(ts_sum({r1}, 20)))",
                "dsl_approximation_note": "用直接做差近似截面回归残差。",
            },
            {
                "seed_id": "bad_missing_field",
                "report_source": "test",
                "family": "reversal_trend",
                "hypothesis": "",
                "expr": f"cs_rank({r1})",
                "dsl_approximation_note": "missing hypothesis",
            },
            {
                "seed_id": "Bad-ID",
                "report_source": "test",
                "family": "reversal_trend",
                "hypothesis": "invalid seed_id format",
                "expr": f"cs_rank(ts_mean({r1}, 10))",
                "dsl_approximation_note": "none",
            },
            {
                "seed_id": "valid_rev_01",
                "report_source": "test",
                "family": "volume_price",
                "hypothesis": "duplicate id",
                "expr": f"neg(ts_corr({r1}, volume, 20))",
                "dsl_approximation_note": "none",
            },
            {
                "seed_id": "sem_dup_01",
                "report_source": "test",
                "family": "reversal_trend",
                "hypothesis": "semantic dup",
                "expr": f"cs_zscore(sub(cs_rank(safe_div(ts_mean({r1}, 10), ts_sum(abs({r1}), 10))), cs_rank(ts_mean({r1}, 10))))",
                "dsl_approximation_note": "same semantic skeleton with outer cs_zscore & ts_mean/ts_sum",
            },
            {
                "seed_id": "min_k_forbidden",
                "report_source": "test",
                "family": "intraday_overnight",
                "hypothesis": "min_k disabled by default",
                "expr": "cs_rank(ts_mean(intra_vwap_bias(all_day, all), 20))",
                "dsl_approximation_note": "requires allow_min_k",
            },
        ]

        accepted, results = validate_seed_cards(cards, allow_min_k=False, max_depth=7, max_nodes=20)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["seed_id"], "valid_rev_01")
        self.assertEqual(accepted[0]["asset_class"], "cn_stock")
        self.assertEqual(accepted[0]["paradigm"], "cross_section")
        self.assertEqual(accepted[0]["freq"], "daily")
        self.assertIn("raw/stock_adj_factor", accepted[0]["data_deps"])
        self.assertTrue(results[0].ok)
        self.assertFalse(results[1].ok)
        self.assertFalse(results[2].ok)
        self.assertFalse(results[3].ok)
        self.assertFalse(results[4].ok)
        self.assertFalse(results[5].ok)

        # 治理字段非法值拦截
        bad_gov = dict(accepted[0])
        bad_gov["asset_class"] = "invalid_asset"
        bad_gov["paradigm"] = "invalid_paradigm"
        bad_gov["expected_sign"] = 0
        bad_gov["freq"] = "min1_agg"
        bad_res = validate_seed_card(bad_gov)
        self.assertFalse(bad_res.ok)
        err_text = " | ".join(bad_res.errors)
        self.assertIn("asset_class", err_text)
        self.assertIn("paradigm", err_text)
        self.assertIn("expected_sign", err_text)
        self.assertIn("mismatches", err_text)

        # 正式库草稿对接校验（零落盘，直接通过 store._validate_factor_record）
        draft = build_factor_record_draft(accepted[0])
        self.assertEqual(_validate_factor_record(draft), [])
        self.assertEqual(draft["factor_id"], "valid_rev_01")
        self.assertEqual(draft["category"], "reversal")
        self.assertEqual(draft["status"], "proposed")

        with tempfile.TemporaryDirectory() as tmp:
            p_json = Path(tmp) / "tmp_seeds.json"
            save_seed_cards(p_json, accepted, metadata={"version": "test"})
            reloaded_json = load_seed_cards(p_json, validate=True, allow_min_k=False, max_depth=7, max_nodes=20)
            self.assertEqual(reloaded_json, accepted)

            p_jsonl = Path(tmp) / "tmp_seeds.jsonl"
            save_seed_cards(p_jsonl, accepted)
            lines = [ln for ln in p_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1)
            reloaded_jsonl = load_seed_cards(p_jsonl, validate=True, allow_min_k=False, max_depth=7, max_nodes=20)
            self.assertEqual(reloaded_jsonl, accepted)

        prompt_ctx = format_seed_context_for_prompt(
            accepted,
            tested_records=[{"expr": accepted[0]["expr"], "passed": False, "fail_reasons": ["G3_neg_long"]}],
        )
        self.assertIn("valid_rev_01", prompt_ctx)
        self.assertIn("FAIL(G3_neg_long)", prompt_ctx)
        self.assertEqual(
            format_seed_context_for_prompt(
                accepted,
                tested_records=[{"expr": accepted[0]["expr"], "passed": True, "fail_reasons": []}],
            ),
            "",
        )

        v3_cfg = json.loads((REPO_ROOT / "research" / "configs" / "auto_factor_v3_unified.json").read_text(encoding="utf-8"))
        self.assertIn(v3_cfg["llm"]["reasoning_effort"], ("high", "max"))

    def test_seed_cards_validator_with_unified_v3_dsl(self) -> None:
        from research.auto_factor.formula_miner.pdf_distill import (
            build_factor_record_draft,
            validate_seed_cards,
        )
        from research.auto_factor.formula_miner.pruner import ECONOMIC_FAMILIES
        from research.factors.store import _validate_factor_record

        cards = [
            {
                "seed_id": "u_rev_01",
                "report_source": "test_v3",
                "family": "reversal_trend",
                "hypothesis": "20d reversal",
                "expr": "neg(ts_pct_chg(adj_close, 20))",
                "dsl_approximation_note": "exact",
            },
            {
                "seed_id": "u_vol_01",
                "report_source": "test_v3",
                "family": "volatility_tail",
                "hypothesis": "intraday vol of vol",
                "expr": "neg(ts_std(intra_ret_vol(all_day, all), 20))",
                "dsl_approximation_note": "exact",
            },
            {
                "seed_id": "u_liq_01",
                "report_source": "test_v3",
                "family": "liquidity_volume",
                "hypothesis": "amount ratio",
                "expr": "neg(safe_div(amount, ts_mean(amount, 20)))",
                "dsl_approximation_note": "exact",
            },
            {
                "seed_id": "u_vp_01",
                "report_source": "test_v3",
                "family": "volume_price",
                "hypothesis": "smart money spread",
                "expr": "ts_mean(sub(intra_ret(all_day, big_amt_15), intra_ret(all_day, small_amt_05)), 10)",
                "dsl_approximation_note": "exact",
            },
            {
                "seed_id": "u_io_01",
                "report_source": "test_v3",
                "family": "intraday_overnight",
                "hypothesis": "bare tail30 reversal",
                "expr": "neg(intra_ret(close30, all))",
                "dsl_approximation_note": "bare intra",
            },
        ]
        accepted, results = validate_seed_cards(cards, allow_min_k=True, max_depth=7, max_nodes=20)
        self.assertEqual(len(accepted), 5, results)
        self.assertTrue(all(r.ok for r in results), results)
        self.assertEqual({c["family"] for c in accepted}, set(ECONOMIC_FAMILIES))
        for card in accepted:
            draft = build_factor_record_draft(card)
            self.assertEqual(_validate_factor_record(draft), [], card["seed_id"])

    def test_seed_context_and_feedback_v2_smart_ranking_and_tede_matching(self) -> None:
        from research.auto_factor.common.trajectory import format_feedback_context_v2
        from research.auto_factor.formula_miner.pdf_distill import format_seed_context_for_prompt

        cards = [
            {
                "seed_id": "aaa_g4_fail",
                "family": "volume_price",
                "hypothesis": "g4 redundant",
                "expr": "ts_mean(amount, 10)",
                "dsl_approximation_note": "",
            },
            {
                "seed_id": "bbb_tede_pass",
                "family": "liquidity_volume",
                "hypothesis": "tede passed seed should be skipped",
                "expr": "neg(ts_mean(safe_div(amount, ts_mean(amount, 60)), 20))",
                "dsl_approximation_note": "",
            },
            {
                "seed_id": "ccc_weak_invert",
                "family": "volume_price",
                "hypothesis": "weak inverted",
                "expr": "ts_mean(ret_1d, 10)",
                "dsl_approximation_note": "",
            },
            {
                "seed_id": "zzz_strong_invert",
                "family": "volume_price",
                "hypothesis": "strongest inverted lead",
                "expr": "ts_mean(clv, 20)",
                "dsl_approximation_note": "",
            },
            {
                "seed_id": "mmm_scarce_rev",
                "family": "reversal_trend",
                "hypothesis": "scarce reversal watch",
                "expr": "ts_zscore(adj_close, 20)",
                "dsl_approximation_note": "",
            },
            {
                "seed_id": "nnn_untested",
                "family": "volatility_tail",
                "hypothesis": "not yet tested",
                "expr": "ts_std(ret_1d, 10)",
                "dsl_approximation_note": "",
            },
        ]
        records = [
            {
                "factor_name": "seed_tede_pass",
                "expr": "neg(ts_mean(amount, 20))",
                "source": "pdf_seed",
                "ast_ok": True,
                "passed": True,
                "fail_reasons": [],
                "metrics": {
                    "tier": "CORE",
                    "family": "liquidity_volume",
                    "o2o_rank_ic": 0.0516,
                    "tede_pruned_from": "neg(ts_mean(safe_div(amount, ts_mean(amount, 60)), 20))",
                },
            },
            {
                "factor_name": "seed_g4",
                "expr": "ts_mean(amount, 10)",
                "source": "pdf_seed",
                "ast_ok": True,
                "passed": False,
                "fail_reasons": ["G4_corr>=0.70"],
                "metrics": {"family": "volume_price", "o2o_rank_ic": 0.038},
            },
            {
                "factor_name": "seed_weak_inv",
                "expr": "ts_mean(ret_1d, 10)",
                "source": "pdf_seed",
                "ast_ok": True,
                "passed": False,
                "fail_reasons": ["G2_sign_inverted(raw_o2o=-0.0150; flip/remove neg())"],
                "metrics": {"family": "volume_price", "o2o_rank_ic": -0.015, "sign_inverted": True},
            },
            {
                "factor_name": "seed_scarce_rev",
                "expr": "ts_zscore(adj_close, 20)",
                "source": "pdf_seed",
                "ast_ok": True,
                "passed": False,
                "fail_reasons": ["WATCH_STRENGTH"],
                "metrics": {"family": "reversal_trend", "o2o_rank_ic": 0.019},
            },
            {
                "factor_name": "seed_strong_inv",
                "expr": "ts_mean(clv, 20)",
                "source": "pdf_seed",
                "ast_ok": True,
                "passed": False,
                "fail_reasons": ["G2_sign_inverted(raw_o2o=-0.0670; flip/remove neg())"],
                "metrics": {"family": "volume_price", "o2o_rank_ic": -0.067, "sign_inverted": True},
            },
        ]

        # 添加 5 条低优先级倒置线索以验证 format_feedback_context_v2 严格按 |o2o| 降序取前 5（而非按时间取末 4）
        extra_recs = [
            {
                "factor_name": f"inv_extra_{i}",
                "expr": f"ts_mean(overnight_ret, {w})",
                "source": "llm",
                "ast_ok": True,
                "passed": False,
                "fail_reasons": [f"G2_sign_inverted(raw_o2o=-0.01{i}0; flip/remove neg())"],
                "metrics": {"family": "intraday_overnight", "o2o_rank_ic": -0.012 - i * 0.001, "sign_inverted": True},
            }
            for i, w in enumerate((3, 5, 10, 40), start=1)
        ]

        seed_ctx = format_seed_context_for_prompt(cards, tested_records=records, max_cards=4)
        self.assertNotIn("bbb_tede_pass", seed_ctx)
        self.assertNotIn("aaa_g4_fail", seed_ctx)
        idx_untested = seed_ctx.index("nnn_untested")
        idx_strong = seed_ctx.index("zzz_strong_invert")
        idx_weak = seed_ctx.index("ccc_weak_invert")
        idx_scarce = seed_ctx.index("mmm_scarce_rev")
        self.assertLess(idx_untested, idx_strong)
        self.assertLess(idx_strong, idx_weak)
        self.assertLess(idx_weak, idx_scarce)

        fb_v2 = format_feedback_context_v2(records + extra_recs)
        self.assertIn("Scarce families (count=1, reinforce diversity!): liquidity_volume", fb_v2)
        self.assertIn("`ts_mean(clv, 20)` [fam=volume_price] got raw O2O=-0.0670", fb_v2)
        self.assertLess(fb_v2.index("ts_mean(clv, 20)"), fb_v2.index("ts_mean(overnight_ret, 40)"))

    def test_resume_state_captures_tede_pruned_from(self) -> None:
        from research.auto_factor.common.trajectory import append_record, build_trajectory_record, get_resume_state

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run_tede"
            append_record(
                rdir,
                build_trajectory_record(
                    run_id="run_tede",
                    round_id=0,
                    factor_name="seed_42",
                    expr="neg(ts_mean(amount, 20))",
                    source="pdf_seed",
                    ast_ok=True,
                    passed=True,
                    metrics={"tede_pruned_from": "neg(ts_mean(safe_div(amount, ts_mean(amount, 60)), 20))"},
                ),
            )
            state = get_resume_state(rdir)
            self.assertTrue(state.seed_round_done)
            self.assertIn("neg(ts_mean(amount, 20))", state.tested_seed_exprs)
            self.assertIn("neg(ts_mean(safe_div(amount, ts_mean(amount, 60)), 20))", state.tested_seed_exprs)

    def test_pdf_distill_page_range_merge_and_seed_audit(self) -> None:
        from research.auto_factor.formula_miner.pdf_distill import (
            format_seed_audit_markdown,
            merge_seed_cards,
            parse_page_range,
            summarize_seed_audit,
        )

        self.assertEqual(parse_page_range("4-14"), (4, 14))
        self.assertEqual(parse_page_range("7"), (7, 7))
        with self.assertRaises(ValueError):
            parse_page_range("10-3")

        existing = [
            {
                "seed_id": "seed_a",
                "report_source": "r1",
                "family": "liquidity_volume",
                "hypothesis": "existing liquidity",
                "expr": "neg(ts_mean(safe_div(amount, ts_mean(amount, 60)), 20))",
                "dsl_approximation_note": "note",
            }
        ]
        incoming = [
            {
                "seed_id": "seed_dup_sem",
                "report_source": "r2",
                "family": "liquidity_volume",
                "hypothesis": "semantic dup",
                "expr": "cs_rank(neg(ts_mean(safe_div(amount, ts_mean(amount, 40)), 10)))",
                "dsl_approximation_note": "note",
            },
            {
                "seed_id": "seed_new_ok",
                "report_source": "r2",
                "family": "reversal_trend",
                "hypothesis": "new rev",
                "expr": "neg(ts_delta(ts_pct_chg(adj_close, 20), 20))",
                "dsl_approximation_note": "note",
            },
        ]
        merged, newly_acc, new_res = merge_seed_cards(existing, incoming, allow_min_k=False)
        self.assertEqual(len(merged), 2)
        self.assertEqual([c["seed_id"] for c in newly_acc], ["seed_new_ok"])
        self.assertFalse(new_res[0].ok)
        self.assertTrue(new_res[1].ok)

        records = [
            {
                "factor_name": "seed_01_a",
                "expr": "neg(ts_mean(amount, 20))",
                "source": "pdf_seed",
                "passed": True,
                "fail_reasons": [],
                "metrics": {
                    "tier": "CORE",
                    "family": "liquidity_volume",
                    "o2o_rank_ic": 0.0516,
                    "o2o_rank_icir": 3.94,
                    "tede_pruned_from": existing[0]["expr"],
                },
            },
            {
                "factor_name": "seed_02_b",
                "expr": incoming[1]["expr"],
                "source": "pdf_seed",
                "passed": False,
                "fail_reasons": ["G2_sign_inverted(raw_o2o=-0.0320; flip/remove neg())"],
                "metrics": {"family": "reversal_trend", "o2o_rank_ic": -0.032, "o2o_rank_icir": -2.5, "sign_inverted": True},
            },
        ]
        audit = summarize_seed_audit(merged, records)
        self.assertEqual(audit["summary"]["passed"], 1)
        self.assertEqual(audit["summary"]["tede_pruned"], 1)
        self.assertEqual(audit["summary"]["sign_inverted"], 1)
        md = format_seed_audit_markdown(audit)
        self.assertIn("TEDE 精简过检 `1` 条", md)
        self.assertIn("seed_new_ok", md)

    def test_multiturn_messages_prefix_immutable_and_resume_deterministic(self) -> None:
        from research.auto_factor.formula_miner.engine import build_multiturn_messages

        seed_cards = [
            {
                "seed_id": "s_rev_01",
                "report_source": "r0",
                "family": "reversal_trend",
                "hypothesis": "short reversal",
                "expr": "neg(ts_mean(ret_1d, 5))",
                "dsl_approximation_note": "demo",
            }
        ]
        r0_rec = {
            "round_id": 0,
            "source": "pdf_seed",
            "factor_name": "seed_01_s_rev_01",
            "expr": "neg(ts_mean(ret_1d, 5))",
            "passed": False,
            "fail_reasons": ["G2_sign_inverted(raw_o2o=-0.0250; flip/remove neg())"],
            "metrics": {"family": "reversal_trend", "o2o_rank_ic": -0.025, "sign_inverted": True},
        }
        r1_rec_pass = {
            "round_id": 1,
            "source": "llm",
            "factor_name": "af_r1_01_rev_fix",
            "expr": "ts_mean(ret_1d, 5)",
            "economic_logic": "flipped direction",
            "passed": True,
            "fail_reasons": [],
            "metrics": {
                "tier": "CORE",
                "family": "reversal_trend",
                "o2o_rank_ic": 0.031,
                "o2o_rank_icir": 2.9,
                "long_excess_ann_ret": 0.025,
                "monotonicity": 0.81,
                "max_abs_active_corr": 0.31,
                "tede_pruned_from": "cs_rank(ts_mean(ret_1d, 5))",
            },
        }
        r2_rec_fail = {
            "round_id": 2,
            "source": "llm",
            "factor_name": "af_r2_01_weak",
            "expr": "neg(ts_std(ret_1d, 10))",
            "economic_logic": "low vol",
            "passed": False,
            "fail_reasons": ["G3_neg_long"],
            "metrics": {"family": "volatility_tail", "o2o_rank_ic": 0.011},
        }

        msgs_r1 = build_multiturn_messages(
            1,
            10,
            all_records=[r0_rec],
            seed_cards=seed_cards,
            max_depth=7,
            max_nodes=20,
        )
        self.assertEqual([m["role"] for m in msgs_r1], ["system", "user"])
        self.assertIn("Max AST depth <= 7, max AST nodes <= 20", msgs_r1[0]["content"])

        msgs_r2 = build_multiturn_messages(
            2,
            10,
            all_records=[r0_rec, r1_rec_pass],
            seed_cards=seed_cards,
            max_depth=7,
            max_nodes=20,
        )
        self.assertEqual([m["role"] for m in msgs_r2], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs_r2[:2], msgs_r1)
        self.assertIn("cs_rank(ts_mean(ret_1d, 5))", msgs_r2[2]["content"])
        self.assertIn("PASS [CORE] `af_r1_01_rev_fix`", msgs_r2[3]["content"])
        self.assertIn("TEDE pruned from `cs_rank(ts_mean(ret_1d, 5))`", msgs_r2[3]["content"])

        msgs_r3 = build_multiturn_messages(
            3,
            10,
            all_records=[r0_rec, r1_rec_pass, r2_rec_fail],
            seed_cards=seed_cards,
            max_depth=7,
            max_nodes=20,
        )
        self.assertEqual([m["role"] for m in msgs_r3], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(msgs_r3[:4], msgs_r2)
        self.assertIn("FAIL `af_r2_01_weak`", msgs_r3[5]["content"])
        self.assertIn("raw_o2o=+0.0110", msgs_r3[5]["content"])

    def test_pdf_distill_validate_uses_config_dsl_limits(self) -> None:
        from research.auto_factor.formula_miner.pdf_distill import _load_dsl_limits, main as pdf_distill_main, save_seed_cards

        v3_cfg = REPO_ROOT / "research" / "configs" / "auto_factor_v3_unified.json"
        allow_mk, max_d, max_n, max_sim = _load_dsl_limits(v3_cfg)
        self.assertTrue(allow_mk)
        self.assertEqual(max_d, 7)
        self.assertEqual(max_n, 20)
        self.assertEqual(max_sim, 0.75)

        # 构造深度为 7（超过严格配置 5、符合 v3 配置 7）的合法种子卡片，验证 --validate 读取 --config
        depth6_card = {
            "seed_id": "depth6_test_card",
            "report_source": "2026-test",
            "family": "volume_price",
            "hypothesis": "depth 7 test card validated against v3 config.",
            "expr": "cs_rank(neg(ts_mean(safe_div(abs(rel_diff(adj_close, adj_open)), safe_div(amount, ts_mean(amount, 20))), 20)))",
            "dsl_approximation_note": "depth 7 formula",
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_jsonl = Path(tmp) / "depth7.jsonl"
            strict_cfg = Path(tmp) / "strict_d5.json"
            strict_cfg.write_text(json.dumps({"dsl": {"max_depth": 5, "max_nodes": 15, "max_similarity": 0.75}}), encoding="utf-8")
            save_seed_cards(tmp_jsonl, [depth6_card])
            # 使用 v3 配置（depth=7）应校验通过
            pdf_distill_main(["--validate", str(tmp_jsonl), "--config", str(v3_cfg)])
            # 若配置收紧到 depth=5，应校验失败触发 SystemExit(1)
            with self.assertRaises(SystemExit) as ctx:
                pdf_distill_main(["--validate", str(tmp_jsonl), "--config", str(strict_cfg)])
            self.assertEqual(ctx.exception.code, 1)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for Round 0 engine e2e tests")
class TestAutoFactorBatch2C1Polars(unittest.TestCase):
    """Polars Round 0 研报种子直测 + Round 1 衔接 + 续跑幂等端到端测试。"""

    def test_engine_round0_seeds_feed_round1_and_resume_idempotent(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.llm_client import LLMClient, LLMConfig
        from research.auto_factor.common.trajectory import load_records
        from research.auto_factor.formula_miner.engine import run_mining_loop

        rng = np.random.default_rng(7)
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

        for s_idx in range(n_stocks):
            sym = f"60{s_idx:04d}.SH"
            ind = industries[s_idx % len(industries)]
            px = 10.0
            state_r = float(rng.normal(0.0, 0.01))
            for d_idx, dt_val in enumerate(dates):
                new_r = 0.65 * state_r + 0.35 * float(rng.normal(0.0, 0.012))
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

        seed_cards = [
            {
                "seed_id": "synth_mom_5d",
                "report_source": "2026-test-report",
                "family": "reversal_trend",
                "hypothesis": "5d persistent drift in synthetic panel",
                "expr": "cs_rank(ts_mean(ret_1d, 5))",
                "dsl_approximation_note": "synthetic seed",
            }
        ]

        prompts_seen: list[str] = []
        message_lens_seen: list[int] = []

        def fake_post(url: str, headers: dict, payload: dict, timeout_s: float):
            message_lens_seen.append(len(payload["messages"]))
            user_prompt = payload["messages"][-1]["content"]
            prompts_seen.append(user_prompt)
            if "Round 1:" in user_prompt:
                body = [
                    {"name": "llm_r1_vol", "logic": "low vol", "expr": "neg(cs_rank(ts_std(ret_1d, 20)))"},
                ]
            else:
                body = [
                    {"name": "llm_r2_amt", "logic": "low amt", "expr": "neg(cs_rank(ts_mean(amount, 20)))"},
                ]
            return (
                200,
                {
                    "model": payload["model"],
                    "choices": [{"message": {"content": json.dumps(body)}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                },
                "",
            )

        cfg = {
            "experiment": "test_2c1_seed_e2e",
            "window": {
                "start_date": dates[25].isoformat(),
                "is_end": dates[-1].isoformat(),
                "oos_start": "2026-01-01",
            },
            "universe": {"id": "synth", "index_code": "SYNTH"},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "dsl": {"max_depth": 7, "max_nodes": 20, "max_similarity": 0.75, "allow_min_k": False},
            "pure_eval": {
                "holding_days": 5,
                "n_quantiles": 10,
                "min_coverage": 0.80,
                "core_min_o2o_ric": 0.02,
                "satellite_min_o2o_ric": 0.012,
                "satellite_max_corr": 0.50,
                "max_pool_corr": 0.99,
                "min_retention": 0.50,
                "decay_horizons": [1, 5, 10],
                "min_cs_n": 30,
            },
            "engine": {
                "enable_tede_pruning": False,
                "rounds": 1,
                "batch_size": 1,
                "max_output_tokens": 4096,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run_seed_e2e"
            client = LLMClient(
                LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", min_interval_s=0.0),
                run_id="test_2c1_seed_e2e",
                log_path=rdir / "llm_calls.jsonl",
                post_fn=fake_post,
                sleep_fn=lambda _: None,
            )
            run_mining_loop(
                cfg,
                run_id="test_2c1_seed_e2e",
                run_dir=rdir,
                llm_client=client,
                panel=panel,
                rounds=1,
                seed_cards=seed_cards,
            )
            recs1 = load_records(rdir)
            r0_recs1 = [r for r in recs1 if r.get("round_id") == 0 and r.get("source") == "pdf_seed"]
            self.assertEqual(len(r0_recs1), 1)
            self.assertIn("Based on the structured IS feedback below", prompts_seen[0])
            if r0_recs1[0]["passed"]:
                self.assertIn("seed_01_synth_mom_5d", prompts_seen[0])
            else:
                self.assertIn("synth_mom_5d", prompts_seen[0])

            # 续跑到 rounds=2：Round 0 绝不能重复执行
            run_mining_loop(
                cfg,
                run_id="test_2c1_seed_e2e",
                run_dir=rdir,
                llm_client=client,
                panel=panel,
                rounds=2,
                seed_cards=seed_cards,
            )
            recs2 = load_records(rdir)
            r0_recs2 = [r for r in recs2 if r.get("round_id") == 0 and r.get("source") == "pdf_seed"]
            self.assertEqual(len(r0_recs2), 1)
            self.assertEqual(len(prompts_seen), 2)
            self.assertEqual(message_lens_seen, [2, 4])

    def test_distill_prompt_and_from_text_mixed_freq(self) -> None:
        from research.auto_factor.common.llm_client import LLMClient, LLMConfig
        from research.auto_factor.formula_miner.pdf_distill import (
            build_distill_messages,
            distill_text_with_llm,
            main as pdf_distill_main,
        )

        # allow_min_k=True, require_min_k_fields=False 不得强制要求 intra_*
        msgs_free = build_distill_messages("excerpt", report_source="r1", allow_min_k=True, require_min_k_fields=False)
        self.assertNotIn("MUST reference at least one", msgs_free[1]["content"])
        self.assertIn("Freely choose bare", msgs_free[1]["content"])

        msgs_req = build_distill_messages("excerpt", report_source="r1", allow_min_k=True, require_min_k_fields=True)
        self.assertIn("MUST reference at least one", msgs_req[1]["content"])

        # 验证 distill_text_with_llm + seed_id slug 清洗 + 纯日频/日内混合校验通过
        mock_cards = [
            {
                "seed_id": "Test-Daily-CLV",
                "report_source": "demo_report",
                "family": "intraday_overnight",
                "hypothesis": "Close location value captures intraday buying pressure.",
                "expr": "bar_pos(adj_close, adj_high, adj_low)",
                "dsl_approximation_note": "Direct daily CLV formula.",
            },
            {
                "seed_id": "test_intra_tail",
                "report_source": "demo_report",
                "family": "intraday_overnight",
                "hypothesis": "Late-session return reverses next week.",
                "expr": "neg(intra_ret(close30, all))",
                "dsl_approximation_note": "Direct close30 return.",
            },
        ]

        def fake_post(url: str, headers: dict, payload: dict, timeout_s: float):
            self.assertGreaterEqual(payload["max_tokens"], 65536)
            return (
                200,
                {
                    "model": payload["model"],
                    "choices": [{"message": {"content": json.dumps(mock_cards)}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200},
                },
                "",
            )

        client = LLMClient(
            LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", min_interval_s=0.0),
            run_id="test_distill_text",
            post_fn=fake_post,
            sleep_fn=lambda _: None,
        )
        accepted = distill_text_with_llm(
            "Sample report text.",
            client,
            report_source="demo_report",
            allow_min_k=True,
            require_min_k_fields=False,
        )
        self.assertEqual(len(accepted), 2)
        self.assertEqual(accepted[0]["seed_id"], "test_daily_clv")
        self.assertEqual(accepted[0]["freq"], "daily")
        self.assertEqual(accepted[1]["freq"], "min1_agg")

        # CLI --from-text 烟测
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            txt_p = Path(tmp) / "rpt.txt"
            out_p = Path(tmp) / "out_seeds.jsonl"
            txt_p.write_text("Sample extracted report text.", encoding="utf-8")
            with patch(
                "research.auto_factor.common.llm_client.resolve_llm_config",
                return_value=LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", min_interval_s=0.0),
            ), patch(
                "research.auto_factor.common.llm_client.LLMClient",
                return_value=client,
            ), redirect_stdout(io.StringIO()):
                pdf_distill_main(
                    [
                        "--from-text",
                        str(txt_p),
                        "--report-source",
                        "demo_report",
                        "--merge-into",
                        str(out_p),
                        "--config",
                        str(REPO_ROOT / "research" / "configs" / "auto_factor_v3_unified.json"),
                    ]
                )
            self.assertTrue(out_p.exists())
            self.assertEqual(len(out_p.read_text(encoding="utf-8").strip().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
