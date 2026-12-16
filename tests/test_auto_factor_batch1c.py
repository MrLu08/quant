"""Batch 1C-Lite 单元测试：提示词构造、候选解析、端到端 3 轮闭环、断点续跑与预算熔断。"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestAutoFactorBatch1CStdlib(unittest.TestCase):
    """纯标准库测试（无 Polars 环境亦可直接运行）。"""

    def test_prompt_candidate_parser_and_summary_render(self) -> None:
        from research.auto_factor.formula_miner.engine import (
            build_round_messages,
            parse_candidate_list,
            render_summary_md,
        )

        m1 = build_round_messages(1, 10, allow_min_k=False)
        self.assertEqual(len(m1), 2)
        self.assertIn("adj_close", m1[0]["content"])
        self.assertIn("Round 1", m1[1]["content"])

        m2 = build_round_messages(2, 10, feedback_context="### Accepted Pool\n- `f1`")
        self.assertIn("Round 2", m2[1]["content"])
        self.assertIn("Accepted Pool", m2[1]["content"])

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
            {"candidates": [{"name": "low_vol", "expr": "neg(ts_std(ret_1d, 20))"}]},
            round_id=2,
        )
        self.assertEqual(len(parsed_wrapped), 1)
        self.assertEqual(parsed_wrapped[0]["factor_name"], "af_r2_01_low_vol")

        parsed_dedup_prefix = parse_candidate_list(
            [{"name": "af_r3_08_my_alpha", "expr": "neg(ret_1d)"}],
            round_id=3,
        )
        self.assertEqual(parsed_dedup_prefix[0]["factor_name"], "af_r3_01_my_alpha")

        cfg = json.loads((REPO_ROOT / "research" / "configs" / "auto_factor_v1.json").read_text(encoding="utf-8"))
        md = render_summary_md(
            "demo_run",
            cfg,
            [
                {
                    "factor_name": "af_r1_01_rev",
                    "expr": "neg(ret_1d)",
                    "ast_ok": True,
                    "passed": True,
                    "metrics": {
                        "mean_rank_ic": 0.045,
                        "rank_icir": 2.1,
                        "ls_ann_ret": 0.15,
                        "top_excess_ann_ret": 0.03,
                        "max_abs_pool_corr": 0.12,
                        "yearly_rank_ic": {"2024": 0.04},
                    },
                },
                {
                    "factor_name": "af_r1_02_bad",
                    "expr": "add(adj_close, volume)",
                    "ast_ok": False,
                    "passed": False,
                    "fail_reasons": ["Incompatible dimensions for 'add': PRICE vs VOLUME_AMOUNT"],
                },
            ],
            {"total_calls": 2, "ok_calls": 2, "total_tokens": 1200, "total_latency_s": 3.4},
        )
        self.assertIn("af_r1_01_rev", md)
        self.assertIn("1,200", md)
        self.assertIn("AST:", md)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for engine e2e tests")
class TestAutoFactorBatch1CEndToEnd(unittest.TestCase):
    """端到端 3 轮闭环、断点续跑与预算停机测试。"""

    def _build_mock_panel(self):
        import numpy as np
        import polars as pl

        from research.auto_factor.common.lookahead_guard import build_synthetic_ohlcv_panel

        panel, _ = build_synthetic_ohlcv_panel(n_stocks=24, n_days=120, seed=77, include_min_k=False)
        rng = np.random.default_rng(77)
        return panel.with_columns(
            pl.lit(True).alias("in_index"),
            (
                0.5 * (-pl.col("ret_1d").fill_null(0.0))
                + 0.3 * (-pl.col("amount") / pl.col("amt_ma20") + 1.0)
                + pl.Series("_eps", rng.normal(0.0, 0.001, size=panel.height))
            ).alias("_fast_fwd_ret"),
        )

    def test_mining_loop_resume_and_budget_stop(self) -> None:
        from research.auto_factor.common.llm_client import LLMClient, LLMConfig
        from research.auto_factor.common.trajectory import load_records
        from research.auto_factor.formula_miner.engine import run_mining_loop

        panel = self._build_mock_panel()
        cfg = json.loads((REPO_ROOT / "research" / "configs" / "auto_factor_v1.json").read_text(encoding="utf-8"))
        cfg["fast_eval"]["min_abs_rank_ic"] = 0.15

        round_payloads = [
            # Round 1: 1 good + 1 forbidden lookahead + 1 bad dimension
            [
                {"name": "rev_1d", "logic": "reversal", "expr": "neg(ret_1d)"},
                {"name": "leak_try", "logic": "bad", "expr": "cs_rank(fwd_ret_5d)"},
                {"name": "bad_dim", "logic": "bad", "expr": "add(adj_close, volume)"},
            ],
            # Round 2: 1 duplicate skeleton + 1 good orthogonal
            [
                {"name": "rev_1d_dup", "logic": "dup", "expr": "neg(ret_1d)"},
                {"name": "amt_shrink", "logic": "liquidity", "expr": "neg(safe_log1p(safe_div(amount, amt_ma20)))"},
            ],
            # Round 3 (on resume): 1 new formula
            [
                {"name": "intraday_rev", "logic": "intraday", "expr": "neg(intraday_ret)"},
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
                base_url="http://127.0.0.1:8000/v1",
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

            # Resume same run_dir to rounds=3: only Round 3 should call LLM
            client2 = LLMClient(llm_cfg, run_id="mvp_test", log_path=run_dir / "llm_calls.jsonl", post_fn=fake_post)
            res2 = run_mining_loop(cfg, run_id="mvp_test", run_dir=run_dir, llm_client=client2, panel=panel, rounds=3)
            self.assertEqual(res2["rounds_completed"], 3)
            self.assertEqual(call_counter["n"], 3)
            self.assertEqual(len(load_records(run_dir)), 6)

            # Budget stop on Round 4: existing 3 calls == max_calls_per_run=3
            tight_cfg = LLMConfig(
                base_url="http://127.0.0.1:8000/v1",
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
