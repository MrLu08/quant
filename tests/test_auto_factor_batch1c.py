"""Batch 1C-Lite 单元测试：v3 单轨提示词构造、候选解析、端到端多轮闭环、断点续跑与预算熔断。"""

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


class TestAutoFactorBatch1CStdlib(unittest.TestCase):
    """纯标准库测试（跨平台通用）。"""

    def test_prompt_candidate_parser_and_summary_render(self) -> None:
        from research.auto_factor.formula_miner.engine import (
            build_multiturn_messages,
            parse_candidate_list,
            render_summary_md,
        )

        m1 = build_multiturn_messages(1, 10, all_records=[], allow_min_k=False)
        self.assertEqual(len(m1), 2)
        self.assertIn("adj_close", m1[0]["content"])
        self.assertIn("Round 1", m1[1]["content"])

        m2 = build_multiturn_messages(
            2,
            10,
            all_records=[
                {
                    "round_id": 1,
                    "source": "llm",
                    "factor_name": "af_r1_01_f1",
                    "expr": "neg(ts_pct_chg(adj_close, 1))",
                    "economic_logic": "rev",
                    "passed": True,
                    "metrics": {
                        "tier": "CORE",
                        "family": "reversal_trend",
                        "o2o_rank_ic": 0.04,
                        "o2o_rank_icir": 2.5,
                        "long_excess_ann_ret": 0.05,
                        "monotonicity": 0.85,
                        "max_abs_active_corr": 0.1,
                    },
                }
            ],
        )
        self.assertIn("Round 2", m2[3]["content"])
        self.assertIn("af_r1_01_f1", m2[3]["content"])

        parsed_list = parse_candidate_list(
            [
                {"name": "Rev 20D!!", "logic": "mean reversion", "expr": "neg(ts_pct_chg(adj_close, 20))"},
                {"name": "empty", "expr": ""},
            ],
            round_id=1,
        )
        self.assertEqual(len(parsed_list), 1)
        self.assertEqual(parsed_list[0]["factor_name"], "af_r1_01_rev_20d")

        parsed_wrapped = parse_candidate_list(
            {"candidates": [{"name": "low_vol", "expr": "neg(ts_std(ts_pct_chg(adj_close, 1), 20))"}]},
            round_id=2,
        )
        self.assertEqual(len(parsed_wrapped), 1)
        self.assertEqual(parsed_wrapped[0]["factor_name"], "af_r2_01_low_vol")

        parsed_dedup_prefix = parse_candidate_list(
            [{"name": "af_r3_08_my_alpha", "expr": "neg(ts_pct_chg(adj_close, 1))"}],
            round_id=3,
        )
        self.assertEqual(parsed_dedup_prefix[0]["factor_name"], "af_r3_01_my_alpha")

        cfg = {
            "experiment": "test_v3_summary",
            "window": {"start_date": "2021-01-04", "is_end": "2025-12-31", "oos_start": "2026-01-01"},
            "universe": {"id": "csi1000_pit", "index_code": "000852.XSHG"},
            "dsl": {"max_depth": 7, "max_nodes": 20, "max_similarity": 0.75, "allow_min_k": False},
            "pure_eval": {"holding_days": 5, "n_quantiles": 10, "half_life_max_lag": 20},
            "engine": {"rounds": 2, "batch_size": 3},
        }
        md = render_summary_md(
            "demo_run",
            cfg,
            [
                {
                    "factor_name": "af_r1_01_rev",
                    "expr": "neg(ts_pct_chg(adj_close, 1))",
                    "source": "llm",
                    "round_id": 1,
                    "ast_ok": True,
                    "passed": True,
                    "metrics": {
                        "tier": "CORE",
                        "family": "reversal_trend",
                        "o2o_rank_ic": 0.045,
                        "o2o_rank_icir": 2.1,
                        "long_excess_ann_ret": 0.08,
                        "net_long_excess_ann_ret": 0.05,
                        "worst_phase_o2o_ric": 0.02,
                        "monotonicity": 0.85,
                        "q_top_turnover": 0.32,
                        "max_abs_active_corr": 0.12,
                    },
                },
                {
                    "factor_name": "af_r1_02_bad",
                    "expr": "add(adj_close, volume)",
                    "ast_ok": False,
                    "passed": False,
                    "fail_reasons": ["Incompatible dimensions for 'add': PRICE vs VOLUME"],
                },
            ],
            {"total_calls": 2, "ok_calls": 2, "total_tokens": 1200, "total_latency_s": 3.4},
        )
        self.assertIn("AutoFactor v3", md)
        self.assertIn("af_r1_01_rev", md)
        self.assertIn("1,200", md)
        self.assertIn("AST:", md)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for engine e2e tests")
class TestAutoFactorBatch1CEndToEnd(unittest.TestCase):
    """端到端多轮闭环、断点续跑与预算停机测试（需要 Polars）。"""

    def _build_mock_panel(self):
        import math
        import numpy as np
        import polars as pl

        rng = np.random.default_rng(77)
        n_stocks = 60
        n_days = 100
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
        td_idxs: list[int] = []
        base_mv = rng.normal(22.0, 0.7, size=n_stocks)

        for s_idx in range(n_stocks):
            sym = f"60{s_idx:04d}.SH"
            ind = industries[s_idx % len(industries)]
            px = 10.0
            state_r = float(rng.normal(0.0, 0.01))
            for d_idx, dt_val in enumerate(dates):
                new_r = 0.65 * state_r + 0.35 * float(rng.normal(0.0, 0.012))
                px = px * math.exp(new_r) if d_idx > 0 else px
                state_r = new_r
                syms.append(sym)
                dts.append(dt_val)
                sws.append(ind)
                log_mvs.append(float(base_mv[s_idx]))
                opens.append(px * 0.999)
                highs.append(px * 1.01)
                lows.append(px * 0.99)
                closes.append(px)
                v = float(max(1e4, 1e6 * math.exp(rng.normal(0.0, 0.25))))
                vols.append(v)
                amts.append(v * px)
                td_idxs.append(d_idx)

        return (
            pl.DataFrame(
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
            ),
            dates,
        )

    def test_mining_loop_resume_and_budget_stop(self) -> None:
        from research.auto_factor.common.llm_client import LLMClient, LLMConfig
        from research.auto_factor.common.trajectory import load_records
        from research.auto_factor.formula_miner.engine import run_mining_loop

        panel, dates = self._build_mock_panel()
        cfg = {
            "experiment": "test_v3_loop",
            "window": {"start_date": dates[25].isoformat(), "is_end": dates[-1].isoformat(), "oos_start": "2026-01-01"},
            "universe": {"id": "csi1000_pit", "index_code": "000852.XSHG"},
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
            "engine": {"enable_tede_pruning": False, "rounds": 2, "batch_size": 3, "max_output_tokens": 2000},
        }

        round_payloads = [
            # Round 1: 1 good + 1 forbidden lookahead + 1 bad dimension
            [
                {"name": "mom_1d", "logic": "momentum", "expr": "ts_pct_chg(adj_close, 1)"},
                {"name": "leak_try", "logic": "bad", "expr": "cs_rank(fwd_ret_5d)"},
                {"name": "bad_dim", "logic": "bad", "expr": "add(adj_close, volume)"},
            ],
            # Round 2: 1 duplicate skeleton + 1 liquidity formula
            [
                {"name": "mom_1d_dup", "logic": "dup", "expr": "ts_pct_chg(adj_close, 1)"},
                {"name": "amt_shrink", "logic": "liquidity", "expr": "neg(safe_log1p(safe_div(amount, ts_mean(amount, 20))))"},
            ],
            # Round 3 (on resume): 1 new formula
            [
                {"name": "intraday_rev", "logic": "intraday", "expr": "neg(rel_diff(adj_close, adj_open))"},
            ],
        ]
        call_counter = {"n": 0}

        def fake_post(url: str, headers: dict, payload: dict, timeout_s: float):
            idx = call_counter["n"]
            call_counter["n"] += 1
            return (
                200,
                {
                    "model": payload["model"],
                    "choices": [{"message": {"content": json.dumps(round_payloads[idx])}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
                },
                "",
            )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "mvp_test"
            llm_cfg = LLMConfig(
                base_url="http://127.0.0.1:13425/v1",
                api_key="dummy_key",
                model="deepseek-chat",
                min_interval_s=0.0,
                max_calls_per_run=10,
                max_total_tokens_per_run=50000,
            )
            client1 = LLMClient(llm_cfg, run_id="mvp_test", log_path=run_dir / "llm_calls.jsonl", post_fn=fake_post)
            res1 = run_mining_loop(cfg, run_id="mvp_test", run_dir=run_dir, llm_client=client1, panel=panel, rounds=2)
            self.assertEqual(res1["rounds_completed"], 2)
            self.assertFalse(res1["stopped_by_budget"])
            self.assertEqual(call_counter["n"], 2)
            self.assertGreaterEqual(res1["accepted_count"], 1)
            self.assertTrue((run_dir / "summary.md").exists())
            self.assertIn("AutoFactor v3", (run_dir / "summary.md").read_text(encoding="utf-8"))

            # Resume same run_dir to rounds=3: only Round 3 should call LLM
            client2 = LLMClient(llm_cfg, run_id="mvp_test", log_path=run_dir / "llm_calls.jsonl", post_fn=fake_post)
            res2 = run_mining_loop(cfg, run_id="mvp_test", run_dir=run_dir, llm_client=client2, panel=panel, rounds=3)
            self.assertEqual(res2["rounds_completed"], 3)
            self.assertEqual(call_counter["n"], 3)
            self.assertEqual(len(load_records(run_dir)), 6)

            # Budget stop on Round 4: existing 3 calls == max_calls_per_run=3
            tight_cfg = LLMConfig(
                base_url="http://127.0.0.1:13425/v1",
                api_key="dummy_key",
                model="deepseek-chat",
                min_interval_s=0.0,
                max_calls_per_run=3,
                max_total_tokens_per_run=50000,
            )
            client3 = LLMClient(tight_cfg, run_id="mvp_test", log_path=run_dir / "llm_calls.jsonl", post_fn=fake_post)
            res3 = run_mining_loop(cfg, run_id="mvp_test", run_dir=run_dir, llm_client=client3, panel=panel, rounds=4)
            self.assertTrue(res3["stopped_by_budget"])
            self.assertEqual(res3["rounds_completed"], 3)
            self.assertEqual(call_counter["n"], 3)


if __name__ == "__main__":
    unittest.main()
