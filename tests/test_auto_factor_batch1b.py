"""Batch 1B 单元测试：配置契约、LLM 客户端与预算熔断、轨迹账本、PIT 成分股对齐与快评逻辑。"""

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


class TestAutoFactorBatch1BStdlib(unittest.TestCase):
    """纯标准库测试（无 Polars 环境亦可直接运行）。"""

    def test_config_is_oos_non_overlap_and_csi1000(self) -> None:
        cfg_path = REPO_ROOT / "research" / "configs" / "auto_factor_v1.json"
        self.assertTrue(cfg_path.exists())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["universe"]["index_code"], "000852.XSHG")
        self.assertLess(date.fromisoformat(cfg["window"]["is_end"]), date.fromisoformat(cfg["window"]["oos_start"]))
        self.assertEqual(cfg["window"]["is_end"], "2025-12-31")
        self.assertEqual(cfg["window"]["oos_start"], "2026-01-01")

    def test_llm_client_json_extract_retry_budget_and_sanitized_log(self) -> None:
        from research.auto_factor.common.llm_client import (
            BudgetExceededError,
            LLMClient,
            LLMConfig,
            extract_json_block,
            load_env_file,
            summarize_usage,
        )

        # JSON 解析兼容多种格式
        self.assertEqual(extract_json_block('{"a": 1}'), {"a": 1})
        self.assertEqual(extract_json_block('Here:\n```json\n[{"expr": "neg(ret_1d)"}]\n```\nDone.'), [{"expr": "neg(ret_1d)"}])
        self.assertEqual(extract_json_block('Prefix text {"ok": true} suffix'), {"ok": True})

        from research.auto_factor.common.llm_client import parse_sse_lines

        sse_lines = [
            'data: {"model":"deepseek-chat","choices":[{"delta":{"reasoning_content":"think..."}}]}',
            'data: {"model":"deepseek-chat","choices":[{"delta":{"content":"[{\\"expr\\":"}}]}',
            'data: {"model":"deepseek-chat","choices":[{"delta":{"content":"\\"neg(ret_1d)\\"}]"}}]}',
            'data: {"model":"deepseek-chat","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}',
            "data: [DONE]",
        ]
        sse_parsed = parse_sse_lines(sse_lines, default_model="fallback")
        self.assertEqual(sse_parsed["choices"][0]["message"]["content"], '[{"expr":"neg(ret_1d)"}]')
        self.assertEqual(sse_parsed["usage"]["total_tokens"], 30)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            secret_token = "SECRET_SHOULD_NEVER_APPEAR_IN_LOGS"
            env_file = tmp_dir / ".secrets.env"
            env_file.write_text(f"TEST_AF_KEY={secret_token}\n", encoding="utf-8")
            loaded = load_env_file(env_file)
            self.assertEqual(loaded["TEST_AF_KEY"], secret_token)

            calls = {"n": 0}
            seen_payloads: list[dict] = []

            def fake_post(url: str, headers: dict, payload: dict, timeout_s: float):
                calls["n"] += 1
                seen_payloads.append(dict(payload))
                if calls["n"] == 1:
                    return 429, {"error": "rate_limit"}, "rate limit"
                return (
                    200,
                    {
                        "model": payload["model"],
                        "choices": [{"message": {"content": '```json\n{"status": "ok"}\n```'}}],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 50,
                            "total_tokens": 150,
                            "prompt_tokens_details": {"cached_tokens": 60},
                            "completion_tokens_details": {"reasoning_tokens": 30},
                        },
                    },
                    "",
                )

            log_path = tmp_dir / "llm_calls.jsonl"
            client = LLMClient(
                LLMConfig(
                    base_url="http://127.0.0.1:8000/v1",
                    api_key=secret_token,
                    model="deepseek-chat",
                    min_interval_s=0.0,
                    max_retries=2,
                    max_calls_per_run=2,
                    max_total_tokens_per_run=200,
                    reasoning_effort="max",
                ),
                run_id="test_run",
                log_path=log_path,
                post_fn=fake_post,
                sleep_fn=lambda _: None,
            )

            parsed, resp = client.chat_json([{"role": "user", "content": "ping"}], round_id=1, stage="seed")
            self.assertEqual(parsed, {"status": "ok"})
            self.assertEqual(resp.total_tokens, 150)
            self.assertEqual(calls["n"], 2)  # 429 重试后成功
            self.assertEqual(seen_payloads[-1].get("reasoning_effort"), "max")
            self.assertNotIn("reasoning", seen_payloads[-1])
            self.assertEqual(resp.reasoning_tokens, 30)
            self.assertEqual(resp.cached_tokens, 60)

            # 第 2 次调用成功并触及 token 预算上限 (150 + 150 = 300 >= 200)
            client.chat([{"role": "user", "content": "ping2"}], round_id=1, stage="gen")
            with self.assertRaises(BudgetExceededError):
                client.chat([{"role": "user", "content": "ping3"}], round_id=1, stage="gen")

            # 日志严禁包含 API Key，且 summarize_usage 统计准确
            log_text = log_path.read_text(encoding="utf-8")
            self.assertNotIn(secret_token, log_text)
            self.assertIn('"reasoning_effort": "max"', log_text)
            self.assertIn('"reasoning_tokens": 30', log_text)
            self.assertIn('"cached_tokens": 60', log_text)
            summary = summarize_usage(log_path)
            self.assertEqual(summary["total_calls"], 2)
            self.assertEqual(summary["ok_calls"], 2)
            self.assertEqual(summary["total_tokens"], 300)
            self.assertEqual(summary["cached_tokens"], 120)
            self.assertEqual(summary["reasoning_tokens"], 60)
            self.assertAlmostEqual(summary["cache_hit_rate"], 0.6, places=4)
            self.assertEqual(summary["by_stage"]["seed"]["calls"], 1)

    def test_trajectory_snapshot_append_and_resume(self) -> None:
        from research.auto_factor.common.trajectory import (
            append_record,
            build_trajectory_record,
            format_feedback_context,
            get_resume_state,
            save_config_snapshot,
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_001"
            cfg = {"window": {"is_end": "2025-12-31"}, "universe": {"index_code": "000852.XSHG"}}
            save_config_snapshot(run_dir, cfg)
            # 口径一致允许续跑，不一致应报错
            save_config_snapshot(run_dir, cfg)
            with self.assertRaises(ValueError):
                save_config_snapshot(run_dir, {"window": {"is_end": "2024-12-31"}, "universe": {"index_code": "000852.XSHG"}})

            append_record(
                run_dir,
                build_trajectory_record(
                    run_id="run_001",
                    round_id=1,
                    factor_name="f1",
                    expr="neg(ret_1d)",
                    source="seed",
                    ast_ok=True,
                    passed=True,
                    metrics={"mean_rank_ic": 0.032, "rank_icir": 1.4, "ls_ann_ret": 0.12},
                ),
            )
            append_record(
                run_dir,
                build_trajectory_record(
                    run_id="run_001",
                    round_id=2,
                    factor_name="f2",
                    expr="cs_rank(volume)",
                    source="gen",
                    ast_ok=True,
                    passed=False,
                    fail_reasons=["weak_rank_ic(0.0050<0.0150)"],
                ),
            )

            state = get_resume_state(run_dir)
            self.assertEqual(state.last_round, 2)
            self.assertEqual(state.tested_exprs, ("neg(ret_1d)", "cs_rank(volume)"))
            self.assertEqual(len(state.accepted_records), 1)
            self.assertEqual(len(state.failed_records), 1)

            ctx = format_feedback_context([*state.accepted_records, *state.failed_records])
            self.assertIn("neg(ret_1d)", ctx)
            self.assertIn("weak_rank_ic", ctx)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for fast_eval tests")
class TestAutoFactorBatch1BPolars(unittest.TestCase):
    """Polars PIT 成分股对齐与极简快评测试。"""

    def test_pit_index_membership_is_strictly_causal(self) -> None:
        import polars as pl

        from research.auto_factor.common.fast_eval import attach_pit_index_membership, normalize_member_symbol

        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(10)]
        panel = pl.DataFrame(
            {
                "symbol": ["600001.SH"] * 10 + ["000002.SZ"] * 10 + ["600003.SH"] * 10,
                "dt": dates * 3,
            }
        )
        # 2024-01-04 起 600001.SH & 000002.SZ 入池；2024-01-08 调样换成 600001.SH & 600003.SH
        mem_orig = pl.DataFrame(
            {
                "index_code": ["000852.XSHG"] * 4,
                "effective_date": [date(2024, 1, 4), date(2024, 1, 4), date(2024, 1, 8), date(2024, 1, 8)],
                "member": ["600001.XSHG", "000002.XSHE", "600001.XSHG", "600003.XSHE".replace(".XSHE", ".XSHG")],
            }
        ).with_columns(normalize_member_symbol("member"))

        # 扰动 2024-01-08 及之后的未来成分股
        mem_pert = pl.DataFrame(
            {
                "index_code": ["000852.XSHG"] * 3,
                "effective_date": [date(2024, 1, 4), date(2024, 1, 4), date(2024, 1, 8)],
                "member": ["600001.XSHG", "000002.XSHE", "000002.XSHE"],
            }
        ).with_columns(normalize_member_symbol("member"))

        res_orig = attach_pit_index_membership(panel, mem_orig, index_code="000852.XSHG")
        res_pert = attach_pit_index_membership(panel, mem_pert, index_code="000852.XSHG")

        # cutoff = 2024-01-07 之前严格一致，且 2024-01-02/03 尚无生效名单为 False
        cutoff = date(2024, 1, 7)
        a = res_orig.filter(pl.col("dt") <= cutoff).sort(["symbol", "dt"]).get_column("in_index").to_list()
        b = res_pert.filter(pl.col("dt") <= cutoff).sort(["symbol", "dt"]).get_column("in_index").to_list()
        self.assertEqual(a, b)

        # 验证生效切换日
        d3 = res_orig.filter((pl.col("dt") == date(2024, 1, 3)) & (pl.col("symbol") == "000002.SZ")).get_column("in_index").item()
        d4 = res_orig.filter((pl.col("dt") == date(2024, 1, 4)) & (pl.col("symbol") == "000002.SZ")).get_column("in_index").item()
        d8 = res_orig.filter((pl.col("dt") == date(2024, 1, 8)) & (pl.col("symbol") == "000002.SZ")).get_column("in_index").item()
        self.assertFalse(d3)
        self.assertTrue(d4)
        self.assertFalse(d8)

    def test_fast_eval_and_batch_drop_rejected_cols(self) -> None:
        import numpy as np
        import polars as pl

        from research.auto_factor.common.fast_eval import evaluate_candidate_fast, evaluate_dsl_batch_fast
        from research.auto_factor.common.lookahead_guard import build_synthetic_ohlcv_panel

        panel, dates = build_synthetic_ohlcv_panel(n_stocks=24, n_days=120, seed=123, include_min_k=False)
        # 构造强预测前向收益与一个正相关因子、一个重复因子、一个低覆盖因子
        rng = np.random.default_rng(123)
        panel = panel.with_columns(
            pl.lit(True).alias("in_index"),
            (
                0.5 * (pl.col("ret_1d").fill_null(0.0) * -1.0)
                + pl.Series("_eps", rng.normal(0.0, 0.001, size=panel.height))
            ).alias("_fast_fwd_ret"),
        )
        panel = panel.with_columns(
            (-pl.col("ret_1d").fill_null(0.0)).alias("good_f"),
            (-pl.col("ret_1d").fill_null(0.0) * 1.01).alias("dup_f"),
            pl.when(pl.col("dt") > dates[100]).then(pl.col("ret_1d")).otherwise(None).alias("sparse_f"),
        )

        m_good = evaluate_candidate_fast(panel, "good_f", min_abs_rank_ic=0.05)
        self.assertTrue(m_good["passed"], m_good)
        self.assertGreater(m_good["mean_rank_ic"], 0.3)
        self.assertGreater(m_good["ls_ann_ret"], 0.0)

        m_dup = evaluate_candidate_fast(panel, "dup_f", pool_cols=["good_f"], max_pool_corr=0.70)
        self.assertFalse(m_dup["passed"])
        self.assertTrue(any("high_corr" in r for r in m_dup["fail_reasons"]))

        m_sparse = evaluate_candidate_fast(panel, "sparse_f", min_coverage=0.80)
        self.assertFalse(m_sparse["passed"])
        self.assertTrue(any("low_coverage" in r for r in m_sparse["fail_reasons"]))

        # evaluate_dsl_batch_fast 只保留通过的列（signed_pow 保持单调排序，与原列 Rank 相关为 1.0）
        results, out_df = evaluate_dsl_batch_fast(
            panel,
            {"cand_a": "neg(ret_1d)", "cand_dup": "signed_pow(neg(ret_1d), 2.0)"},
            cfg={"fast_eval": {"min_abs_rank_ic": 0.25, "max_pool_corr": 0.70}},
            allow_min_k=False,
        )
        self.assertEqual(len(results), 2)
        self.assertIn("cand_a", out_df.columns)
        self.assertNotIn("cand_dup", out_df.columns)


if __name__ == "__main__":
    unittest.main()
