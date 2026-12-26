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
    """纯标准库测试（跨平台通用）。"""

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

    def test_long_quality_score_ranking_prefers_true_long_alpha(self) -> None:
        from research.auto_factor.common.trajectory import compute_long_side_diagnostics

        candidates = [
            {
                "name": "short_driven",
                "o2o_rank_ic": 0.0675,
                "long_excess_ann_ret": 0.0157,
                "quantiles_ann_ret": {"Q5": 0.116, "Q6": 0.124, "Q7": 0.156, "Q8": 0.142, "Q9": 0.150, "Q10": 0.112},
            },
            {
                "name": "true_long",
                "o2o_rank_ic": 0.045,
                "long_excess_ann_ret": 0.052,
                "quantiles_ann_ret": {"Q5": 0.10, "Q6": 0.11, "Q7": 0.12, "Q8": 0.13, "Q9": 0.135, "Q10": 0.145},
            },
        ]
        ranked = sorted(
            candidates,
            key=lambda r: float(compute_long_side_diagnostics(r)["long_quality_score"] or 0.0),
            reverse=True,
        )
        self.assertEqual([r["name"] for r in ranked], ["true_long", "short_driven"])

        # 验证三权重模式下 NetLEx 参与排序（低换手正净超额胜出）
        two_net = [
            {"name": "high_turn_neg_net", "o2o_rank_ic": 0.06, "long_excess_ann_ret": 0.06, "net_long_excess_ann_ret": -0.02},
            {"name": "low_turn_pos_net", "o2o_rank_ic": 0.045, "long_excess_ann_ret": 0.055, "net_long_excess_ann_ret": 0.04},
        ]
        ranked_3w = sorted(
            two_net,
            key=lambda r: float(
                compute_long_side_diagnostics(
                    r,
                    ic_weight=0.35,
                    long_ex_weight=0.30,
                    net_long_ex_weight=0.35,
                )["long_quality_score"]
                or 0.0
            ),
            reverse=True,
        )
        self.assertEqual([r["name"] for r in ranked_3w], ["low_turn_pos_net", "high_turn_neg_net"])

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

    def test_load_arm_spec_from_dir_eval_count_and_run_meta(self) -> None:
        import json
        from research.auto_factor.formula_miner.benchmark import load_arm_spec_from_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Case 1: LLM-only dir deducts ast_ok=False rows and reads run_meta.json
            llm_dir = root / "llm_only"
            llm_dir.mkdir()
            (llm_dir / "trajectory.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"expr": "ret_1d", "ast_ok": True, "source": "llm"}),
                        json.dumps({"expr": "bad(", "ast_ok": False, "source": "llm"}),
                        json.dumps({"expr": "clv", "ast_ok": True, "source": "llm"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (llm_dir / "run_meta.json").write_text(json.dumps({"elapsed_s": 42.5}), encoding="utf-8")
            arm_llm = load_arm_spec_from_dir("arm2", "Arm 2", llm_dir)
            self.assertEqual(arm_llm.total_evals, 2)
            self.assertEqual(arm_llm.elapsed_s, 42.5)

            # Case 2: Arm 1 RandomGP offline dir counts gp_history.jsonl lines and reads run_meta.json
            rgp_dir = root / "arm1_rgp"
            rgp_dir.mkdir()
            (rgp_dir / "trajectory.jsonl").write_text(
                "\n".join(json.dumps({"expr": f"f{i}", "ast_ok": True, "source": "random_gp"}) for i in range(3)) + "\n",
                encoding="utf-8",
            )
            (rgp_dir / "gp_history.jsonl").write_text(
                "\n".join(json.dumps({"expr": f"g{i}"}) for i in range(12)) + "\n",
                encoding="utf-8",
            )
            (rgp_dir / "run_meta.json").write_text(json.dumps({"elapsed_s": 88.2}), encoding="utf-8")
            arm_rgp = load_arm_spec_from_dir("arm1", "Arm 1", rgp_dir)
            self.assertEqual(arm_rgp.total_evals, 12)
            self.assertEqual(arm_rgp.elapsed_s, 88.2)

            # Case 3: Arm 3 dir sums ast_ok non-GP records + gp_refine/gp_history.jsonl lines
            arm3_dir = root / "arm3"
            (arm3_dir / "gp_refine").mkdir(parents=True)
            (arm3_dir / "trajectory.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"expr": "s1", "ast_ok": True, "source": "pdf_seed"}),
                        json.dumps({"expr": "l1", "ast_ok": True, "source": "llm"}),
                        json.dumps({"expr": "l_dup", "ast_ok": False, "source": "llm"}),
                        json.dumps({"expr": "l2", "ast_ok": True, "source": "llm"}),
                        json.dumps({"expr": "gp1", "ast_ok": True, "source": "gp_refine"}),
                        json.dumps({"expr": "gp2", "ast_ok": True, "source": "gp_refine"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (arm3_dir / "gp_refine" / "gp_history.jsonl").write_text(
                "\n".join(json.dumps({"expr": f"gp_cand_{i}"}) for i in range(10)) + "\n",
                encoding="utf-8",
            )
            (arm3_dir / "run_meta.json").write_text(json.dumps({"elapsed_s": 310.4}), encoding="utf-8")
            arm3 = load_arm_spec_from_dir("arm3", "Arm 3", arm3_dir)
            self.assertEqual(arm3.total_evals, 13)
            self.assertEqual(arm3.elapsed_s, 310.4)

    def test_default_data_root_env_fallback(self) -> None:
        from unittest.mock import patch

        from research.auto_factor.formula_miner.benchmark import _default_data_root

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(_default_data_root(), "data/raw")
        with patch.dict("os.environ", {"QUANT_DATA_ROOT": "/custom/data/raw"}, clear=False):
            self.assertEqual(_default_data_root(), "/custom/data/raw")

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
                {"factor_name": "f_5d", "expr": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))", "passed": True, "source": "llm", "round_id": 1},
                {"factor_name": "f_10d", "expr": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 10))", "passed": True, "source": "llm", "round_id": 1},
                {"factor_name": "f_inv", "expr": "neg(cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5)))", "passed": True, "source": "llm", "round_id": 1},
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

    def test_audit_single_run_writes_json_and_md(self) -> None:
        import json
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import prepare_pure_eval_panel
        from research.auto_factor.formula_miner.benchmark import audit_single_run

        rng = np.random.default_rng(31)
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

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_demo"
            run_dir.mkdir()
            recs = [
                {"factor_name": "f_5d", "expr": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))", "passed": True, "source": "llm", "round_id": 1},
                {"factor_name": "f_10d", "expr": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 10))", "passed": True, "source": "llm", "round_id": 1},
            ]
            (run_dir / "trajectory.jsonl").write_text(
                "\n".join(json.dumps(r) for r in recs) + "\n",
                encoding="utf-8",
            )
            res = audit_single_run(cfg, run_dir, panel=prep_panel, ref_cols=ref_cols)
            self.assertEqual(set(prep_panel.columns), cols_before)
            self.assertTrue(Path(res["report_path"]).exists())
            self.assertTrue(Path(res["summary_json_path"]).exists())
            payload = json.loads(Path(res["summary_json_path"]).read_text(encoding="utf-8"))
            self.assertIn("summary_counts", payload)
            self.assertIn("clusters_070_lqs", payload)
            self.assertEqual(
                [c["label"] for c in payload["composites"]],
                ["C1_all_unique_070", "C2_top5_unique_070", "C3_pos_net_unique_070", "C4_all_unique_060"],
            )
            md_text = Path(res["report_path"]).read_text(encoding="utf-8")
            self.assertIn("C1_all_unique_070", md_text)

    def test_blas_pairwise_rank_corr_exact_match_with_nans(self) -> None:
        import numpy as np
        import polars as pl
        from scipy.stats import rankdata

        from research.auto_factor.formula_miner.benchmark import compute_pairwise_rank_corr_matrix

        rng = np.random.default_rng(77)
        n_days = 10
        n_stocks = 45
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]
        dts = [d for d in dates for _ in range(n_stocks)]
        f1 = rng.normal(size=n_days * n_stocks)
        f2 = 0.7 * f1 + 0.3 * rng.normal(size=n_days * n_stocks)
        f3 = -0.5 * f1 + 0.5 * rng.normal(size=n_days * n_stocks)
        f4 = np.ones(n_days * n_stocks, dtype=float)  # 常数列边界

        # 刻意注入不同位置的缺失值
        f1[rng.random(len(f1)) < 0.15] = np.nan
        f2[rng.random(len(f2)) < 0.10] = np.nan
        f3[rng.random(len(f3)) < 0.20] = np.nan

        df = pl.DataFrame(
            {
                "dt": dts,
                "eligible_pool": [True] * len(dts),
                "f1": f1,
                "f2": f2,
                "f3": f3,
                "f4": f4,
            }
        )
        cols = ["f1", "f2", "f3", "f4"]
        got = compute_pairwise_rank_corr_matrix(df, cols, eligible_col="eligible_pool", date_col="dt", min_cs_n=25)

        # 对齐原 Polars 语义：先在各列当日有限值上独立算平均秩，再在成对共同非空交集上做 Pearson
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                ci, cj = cols[i], cols[j]
                daily_vals: list[float] = []
                for d_idx in range(n_days):
                    s, e = d_idx * n_stocks, (d_idx + 1) * n_stocks
                    a = df.get_column(ci).to_numpy()[s:e]
                    b = df.get_column(cj).to_numpy()[s:e]
                    ra = np.full_like(a, np.nan, dtype=float)
                    rb = np.full_like(b, np.nan, dtype=float)
                    oka = np.isfinite(a)
                    okb = np.isfinite(b)
                    if np.any(oka):
                        ra[oka] = rankdata(a[oka], method="average")
                    if np.any(okb):
                        rb[okb] = rankdata(b[okb], method="average")
                    ok = oka & okb
                    if int(ok.sum()) >= 25 and np.std(ra[ok]) > 1e-12 and np.std(rb[ok]) > 1e-12:
                        rho = float(np.corrcoef(ra[ok], rb[ok])[0, 1])
                        if np.isfinite(rho):
                            daily_vals.append(rho)
                expected = round(float(np.mean(daily_vals)) if daily_vals else 0.0, 4)
                self.assertAlmostEqual(got[(ci, cj)], expected, delta=1e-4, msg=f"mismatch for ({ci}, {cj})")
                self.assertEqual(got[(ci, cj)], got[(cj, ci)])


if __name__ == "__main__":
    unittest.main()
