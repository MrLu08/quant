"""Batch 2C-2 三路同预算公平消融与去重聚类单元测试。"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestBenchmarkStdlib(unittest.TestCase):
    """纯标准库测试（无 Polars 环境亦可直接运行）。"""

    def test_greedy_corr_dedup_clusters_high_corr_clones(self) -> None:
        from research.auto_factor.formula_miner.benchmark import greedy_corr_dedup

        ranked = ["f_best", "f_clone1", "f_ortho", "f_clone2"]
        corr = {
            ("f_best", "f_clone1"): 0.92,
            ("f_best", "f_clone2"): -0.81,
            ("f_best", "f_ortho"): 0.25,
            ("f_ortho", "f_clone2"): 0.15,
        }
        selected, clusters = greedy_corr_dedup(ranked, corr, threshold=0.70)
        self.assertEqual(selected, ["f_best", "f_ortho"])
        self.assertEqual(clusters["f_best"], ["f_best", "f_clone1", "f_clone2"])
        self.assertEqual(clusters["f_ortho"], ["f_ortho"])

    def test_prepare_arm3_resume_dir_does_not_modify_source(self) -> None:
        from research.auto_factor.formula_miner.benchmark import prepare_arm3_resume_dir

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "seed_r4"
            dst = Path(tmp) / "arm3"
            src.mkdir()
            (src / "trajectory.jsonl").write_text('{"expr":"ret_1d"}\n', encoding="utf-8")
            (src / "config_snapshot.json").write_text('{"experiment":"v2"}\n', encoding="utf-8")
            (src / "llm_calls.jsonl").write_text('{"total_tokens":100}\n', encoding="utf-8")

            prepare_arm3_resume_dir(src, dst)
            self.assertEqual((dst / "trajectory.jsonl").read_text(encoding="utf-8"), '{"expr":"ret_1d"}\n')
            self.assertTrue((dst / "config_snapshot.json").exists())
            self.assertTrue((dst / "llm_calls.jsonl").exists())

            # 修改 dst 不得覆盖（重新调用不重写已有 trajectory）并绝不污染 src
            (dst / "trajectory.jsonl").write_text('{"expr":"edited"}\n', encoding="utf-8")
            prepare_arm3_resume_dir(src, dst)
            self.assertEqual((dst / "trajectory.jsonl").read_text(encoding="utf-8"), '{"expr":"edited"}\n')
            self.assertEqual((src / "trajectory.jsonl").read_text(encoding="utf-8"), '{"expr":"ret_1d"}\n')

    def test_render_ablation_report_md_sections_and_metrics(self) -> None:
        from research.auto_factor.formula_miner.benchmark import render_ablation_report_md

        cfg = {
            "window": {"start_date": "2021-01-04", "is_end": "2025-12-31"},
            "pure_eval": {"half_life_max_lag": 20},
        }
        audits = [
            {
                "arm_id": "arm1",
                "label": "Arm 1 · RandomGP",
                "total_evals": 160,
                "claimed_passed": 8,
                "core_count": 6,
                "satellite_count": 1,
                "false_positive_rate": 0.125,
                "unique_core_count": 2,
                "unique_core_per_100_evals": 1.25,
                "families_covered": 2,
                "family_counts_unique_core": {
                    "reversal_trend": 0,
                    "volatility_tail": 1,
                    "liquidity_volume": 1,
                    "volume_price": 0,
                    "intraday_overnight": 0,
                },
                "llm_tokens": 0,
                "elapsed_s": 120.5,
                "top5_mean_o2o_ric": 0.031,
                "top5_mean_icir": 2.8,
                "top5_mean_long_ex": 0.025,
                "top5_mean_net_lex": -0.012,
                "avg_unique_core_nodes": 9.5,
                "composite": {
                    "n_components": 2,
                    "o2o_rank_ic": 0.038,
                    "o2o_rank_icir": 3.4,
                    "long_excess_ann_ret": 0.033,
                    "net_long_excess_ann_ret": 0.005,
                    "q_top_turnover": 0.34,
                },
                "unique_core_rows": [
                    {
                        "factor_name": "rgp_01_vol",
                        "source": "random_gp",
                        "family": "volatility_tail",
                        "expr": "neg(ts_std(ret_1d, 20))",
                        "o2o_rank_ic": 0.041,
                        "o2o_rank_icir": 3.2,
                        "long_excess_ann_ret": 0.03,
                        "net_long_excess_ann_ret": -0.01,
                        "worst_phase_o2o_ric": 0.035,
                        "ic_half_life_d": 21,
                        "cluster_size": 5,
                    }
                ],
            }
        ]
        md = render_ablation_report_md(audits, cfg=cfg)
        self.assertIn("## 一、三路总览对比", md)
        self.assertIn("## 二、精英均值", md)
        self.assertIn("## 三、5 大家族独立 CORE 覆盖矩阵", md)
        self.assertIn("## 四、各路独立 CORE 明细清单", md)
        self.assertIn(">20d", md)
        self.assertIn("Arm 1 · RandomGP", md)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for benchmark Polars tests")
class TestBenchmarkPolars(unittest.TestCase):
    """Polars 统一裁判、贪心去重与 IS 等权合成集成测试。"""

    def test_audit_arm_on_shared_panel_dedup_and_composite(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import prepare_pure_eval_panel
        from research.auto_factor.formula_miner.benchmark import ArmSpec, audit_arm_on_shared_panel, run_ablation_benchmark

        rng = np.random.default_rng(29)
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
            "window": {"start_date": dates[25].isoformat(), "is_end": dates[-1].isoformat(), "oos_start": "2026-01-01"},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "dsl": {"max_depth": 7, "max_nodes": 20, "allow_min_k": False},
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
        }
        prep_panel, ref_cols = prepare_pure_eval_panel(panel, cfg)
        cols_before = set(prep_panel.columns)

        # arm_dup 包含高度相关的 5d/10d 动量变体 + 一个反向假阳性因子
        arm_dup = ArmSpec(
            arm_id="arm_dup",
            label="Arm · CloneTest",
            records=(
                {"factor_name": "f_5d", "expr": "cs_rank(ts_mean(ret_1d, 5))", "passed": True, "source": "llm", "round_id": 1},
                {"factor_name": "f_10d", "expr": "cs_rank(ts_mean(ret_1d, 10))", "passed": True, "source": "llm", "round_id": 1},
                {"factor_name": "f_inv", "expr": "neg(cs_rank(ts_mean(ret_1d, 5)))", "passed": True, "source": "llm", "round_id": 1},
            ),
            total_evals=10,
        )
        audit = audit_arm_on_shared_panel(prep_panel, arm_dup, cfg, corr_threshold=0.70, ref_cols=ref_cols)
        self.assertEqual(set(prep_panel.columns), cols_before)
        self.assertEqual(audit["claimed_passed"], 3)
        self.assertGreaterEqual(audit["sign_inverted_in_claimed"], 1)
        self.assertLessEqual(audit["unique_core_count"], audit["core_count"])
        self.assertGreater(audit["false_positive_rate"], 0.0)
        if audit["unique_core_count"] > 0:
            self.assertIn("o2o_rank_ic", audit["composite"])

        with tempfile.TemporaryDirectory() as tmp:
            res = run_ablation_benchmark(cfg, [arm_dup], bench_dir=Path(tmp) / "b1", panel=prep_panel)
            self.assertTrue(Path(res["report_path"]).exists())
            self.assertTrue(Path(res["summary_json_path"]).exists())


if __name__ == "__main__":
    unittest.main()
