"""Unit tests for research/factors/etf_pv.py, data_loader month-end fix, buffer, and reject audit."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestEtfRotation(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for ETF factor tests")
    def test_cross_sectional_transforms_and_crowding_penalty(self) -> None:
        import numpy as np
        import polars as pl
        from research.factors.etf_pv import (
            apply_crowding_penalty,
            compute_etf_pv_factors,
            cs_centered_rank,
            cs_pct_rank,
            cs_zscore,
        )

        dt0 = date(2025, 1, 2)
        df = pl.DataFrame(
            {
                "symbol": ["A.SH", "B.SH", "C.SH", "D.SH", "511010.SH"],
                "dt": [dt0] * 5,
                "in_pool": [True, True, True, True, False],
                "x": [1.0, 2.0, 3.0, 4.0, 999.0],
                "crowd": [0.50, 0.90, 0.95, 1.00, 0.99],
            }
        )
        out = cs_zscore(df, "x", "z")
        out = cs_pct_rank(out, "x", "pct")
        out = cs_centered_rank(out, "x", "crank")
        out = apply_crowding_penalty(out, signal_col="crank", crowd_col="crowd", out_col="pen_score")

        def_row = out.filter(pl.col("symbol") == "511010.SH").to_dicts()[0]
        self.assertIsNone(def_row["z"])
        self.assertIsNone(def_row["pct"])
        self.assertIsNone(def_row["crank"])

        pool_rows = out.filter(pl.col("in_pool")).sort("symbol").to_dicts()
        self.assertAlmostEqual(pool_rows[0]["pct"], 0.125, places=6)
        self.assertAlmostEqual(pool_rows[3]["pct"], 0.875, places=6)
        self.assertAlmostEqual(pool_rows[0]["crank"], -0.375, places=6)
        self.assertAlmostEqual(pool_rows[3]["crank"], 0.375, places=6)
        self.assertAlmostEqual(sum(r["z"] for r in pool_rows), 0.0, places=6)

        self.assertAlmostEqual(pool_rows[0]["crowd_penalty"], 0.0, places=6)
        self.assertAlmostEqual(pool_rows[1]["crowd_penalty"], 0.0, places=6)
        self.assertAlmostEqual(pool_rows[2]["crowd_penalty"], 0.125, places=6)
        self.assertAlmostEqual(pool_rows[3]["crowd_penalty"], 0.25, places=6)
        self.assertAlmostEqual(pool_rows[2]["pen_score"], pool_rows[2]["crank"] - 0.125, places=6)

        rows = []
        base_d = date(2024, 1, 1)
        rng = np.random.default_rng(42)
        for sym, drift, in_p in (("E1.SH", 0.001, True), ("E2.SH", 0.0002, True), ("E3.SH", -0.0005, True), ("511010.SH", 0.0001, False)):
            price = 1.0
            for i in range(280):
                ret = drift + float(rng.normal(0.0, 0.01))
                price *= 1.0 + ret
                rows.append(
                    {
                        "symbol": sym,
                        "dt": base_d + timedelta(days=i),
                        "adj_close": price,
                        "ret_1d": ret if i > 0 else None,
                        "amt_ma20": 1e8 + i * 1e5,
                        "in_pool": in_p,
                    }
                )
        syn_df = pl.DataFrame(rows)
        fac_df = compute_etf_pv_factors(syn_df)
        last_dt = base_d + timedelta(days=279)
        last_pool = fac_df.filter((pl.col("dt") == last_dt) & pl.col("in_pool"))
        self.assertEqual(last_pool.height, 3)
        for col in ("etf_mom_continuity", "etf_trend_r2", "etf_crowd_amt"):
            self.assertTrue(last_pool.get_column(col).is_finite().all(), f"{col} should be finite")
        last_def = fac_df.filter((pl.col("dt") == last_dt) & (~pl.col("in_pool"))).to_dicts()[0]
        self.assertIsNone(last_def["etf_mom_continuity"])

    @unittest.skipUnless(
        importlib.util.find_spec("polars") is not None and importlib.util.find_spec("akquant") is not None,
        "polars and akquant required",
    )
    def test_completed_month_end_buffer_cash_and_reject_summary(self) -> None:
        import pandas as pd
        import polars as pl
        from research.backtest.akquant_runner import _extract_reject_summary
        from research.core.data_loader import mark_completed_month_ends
        from research.strategies.etf_rotation.portfolio import apply_risk_overlay, build_offensive_portfolio

        # 1. Month-end detection picks 2026-10-27 when 2026-10-30 is missing, and skips incomplete 2026-12
        df_dates = pl.DataFrame(
            {
                "symbol": ["A.SH"] * 4,
                "dt": [date(2026, 10, 26), date(2026, 10, 27), date(2026, 11, 30), date(2026, 12, 4)],
            }
        )
        me_marked = mark_completed_month_ends(df_dates, ["2026-10", "2026-11"])
        flags = dict(zip(me_marked["dt"].to_list(), me_marked["is_month_end"].to_list()))
        self.assertFalse(flags[date(2026, 10, 26)])
        self.assertTrue(flags[date(2026, 10, 27)])
        self.assertTrue(flags[date(2026, 11, 30)])
        self.assertFalse(flags[date(2026, 12, 4)])

        # 2. Cash buffer (0.98) + Buy-2 / Hold-3 turnover buffer retention
        d1, d2 = date(2026, 1, 30), date(2026, 2, 27)
        panel = pl.DataFrame(
            {
                "symbol": ["A", "B", "C", "D", "A", "B", "C", "D"],
                "dt": [d1] * 4 + [d2] * 4,
                "in_pool": [True] * 8,
                "tradable": [True] * 8,
                "score": [0.9, 0.8, 0.2, 0.1, 0.2, 0.9, 0.85, 0.1],  # On d2: rank is B, C, A, D -> A is rank #3 (in Hold-3)
            }
        )
        risk_cfg = {"mode": "passthrough", "max_total_weight": 0.98}
        tw_no_buf = apply_risk_overlay(build_offensive_portfolio(panel, [d1, d2], "score", top_n=2, hold_top_n=None), risk_cfg=risk_cfg)
        self.assertAlmostEqual(sum(tw_no_buf[d2].values()), 0.98, places=6)
        self.assertEqual(set(tw_no_buf[d2].keys()), {"B", "C"})

        tw_buf = apply_risk_overlay(build_offensive_portfolio(panel, [d1, d2], "score", top_n=2, hold_top_n=3), risk_cfg=risk_cfg)
        self.assertAlmostEqual(sum(tw_buf[d2].values()), 0.98, places=6)
        self.assertEqual(set(tw_buf[d2].keys()), {"A", "B"})

        # 3. _extract_reject_summary counts real rejected orders from orders_df
        mock_res = SimpleNamespace(
            orders_df=pd.DataFrame(
                {
                    "symbol": ["A", "B", "C"],
                    "status": ["filled", "rejected", "rejected"],
                    "reject_reason": [
                        None,
                        "Risk: Insufficient margin at execution. Required: 4350.6, Available: 80.0",
                        "Risk: Insufficient margin at execution. Required: 5516.2, Available: 81.5",
                    ],
                }
            )
        )
        cnt, reasons = _extract_reject_summary(mock_res)
        self.assertEqual(cnt, 2)
        self.assertEqual(reasons[0]["count"], 2)
        self.assertIn("Insufficient margin", reasons[0]["reason"])

    def test_etf_eval_config_schema_matches_universe(self) -> None:
        cfg_fw = json.loads((REPO_ROOT / "research" / "configs" / "etf_sw_l1_framework_v1.json").read_text(encoding="utf-8"))
        cfg_ev = json.loads((REPO_ROOT / "research" / "configs" / "etf_eval_sw_l1_24.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_ev["universe"]["etf_to_sector"], cfg_fw["universe"])
        self.assertEqual(len(cfg_ev["factors"]), 11)
        self.assertEqual(set(cfg_ev["factor_directions"].keys()), set(cfg_ev["factors"]))
        self.assertEqual(cfg_ev["eval"]["ret_mode"], "open_to_open")
        self.assertEqual(cfg_ev["eval"]["compare_horizons"], [5, 10, 20])

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for PIT and sector factor tests")
    def test_pit_intervals_sector_exit_and_sector_factors(self) -> None:
        import numpy as np
        import polars as pl
        from research.core.data_loader import build_pit_intervals_from_df
        from research.factors.etf_pv import compute_etf_sector_factors

        # 1. Verify PIT intervals compute next_start_dt BEFORE filtering target sectors
        hist_df = pl.DataFrame(
            {
                "code": ["000001", "000001", "000002"],
                "start_date": ["2020-01-01", "2022-06-01", "2021-01-01"],
                "industry_code": ["480101", "990101", "270101"],
                "update_time": ["2020-01-02", "2022-06-02", "2021-01-02"],
            }
        )
        prefix_map = {"48": "银行", "27": "电子", "99": "非目标行业"}
        pit = build_pit_intervals_from_df(hist_df, prefix_map=prefix_map, target_sectors={"银行", "电子"})
        rows_pit = pit.sort(["code", "start_dt"]).to_dicts()
        self.assertEqual(len(rows_pit), 2)
        # 000001 left 银行 -> 非目标行业 on 2022-06-01, so next_start_dt MUST be 2022-06-01 (not 2099-12-31)
        self.assertEqual(rows_pit[0]["code"], "000001")
        self.assertEqual(rows_pit[0]["sw_l1_name"], "银行")
        self.assertEqual(rows_pit[0]["next_start_dt"], date(2022, 6, 1))
        self.assertEqual(rows_pit[1]["code"], "000002")
        self.assertEqual(rows_pit[1]["next_start_dt"], date(2099, 12, 31))

        # 2. Verify bottom-up sector factors values, signs, and defense exclusion
        base_d = date(2024, 1, 1)
        rows = []
        for sym, br, dv, clv, in_p in (
            ("E1.SH", 0.80, 0.25, 0.60, True),
            ("E2.SH", 0.50, 0.50, 0.10, True),
            ("E3.SH", 0.20, 0.75, -0.40, True),
            ("511010.SH", 0.99, 0.01, 0.99, False),
        ):
            for i in range(40):
                rows.append(
                    {
                        "symbol": sym,
                        "dt": base_d + timedelta(days=i),
                        "sec_breadth_above_ma20": br,
                        "sec_down_vol_ratio_aw": dv,
                        "sec_clv_aw": clv,
                        "in_pool": in_p,
                    }
                )
        out = compute_etf_sector_factors(pl.DataFrame(rows))
        last_dt = base_d + timedelta(days=39)
        pool_last = out.filter((pl.col("dt") == last_dt) & pl.col("in_pool")).sort("symbol").to_dicts()
        self.assertEqual(len(pool_last), 3)
        for col in ("sec_breadth_20d", "sec_down_vol_20d", "sec_intraday_clv_20d"):
            self.assertGreater(pool_last[0][col], pool_last[1][col])
            self.assertGreater(pool_last[1][col], pool_last[2][col])
            for r in pool_last:
                self.assertTrue(-0.5 < float(r[col]) < 0.5)
                self.assertTrue(np.isfinite(r[col]))
        def_last = out.filter((pl.col("dt") == last_dt) & (~pl.col("in_pool"))).to_dicts()[0]
        self.assertIsNone(def_last["sec_breadth_20d"])
        self.assertIsNone(def_last["sec_down_vol_20d"])
        self.assertIsNone(def_last["sec_intraday_clv_20d"])

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for helper tests")
    def test_rebalance_dates_and_equal_weight_rank_score(self) -> None:
        import polars as pl
        from research.strategies.etf_rotation.alpha_model import build_equal_weight_rank_score
        from research.strategies.etf_rotation.portfolio import select_rebalance_dates

        # 1. select_rebalance_dates across 5d / 10d / month_end
        dts = [date(2025, 1, 2) + timedelta(days=i) for i in range(15)]
        rows = []
        for i, d in enumerate(dts):
            rows.append({"symbol": "A.SH", "dt": d, "is_month_end": i in (4, 14)})
        df_dates = pl.DataFrame(rows)
        self.assertEqual(select_rebalance_dates(df_dates, "5d", phase=0), [dts[0], dts[5], dts[10]])
        self.assertEqual(select_rebalance_dates(df_dates, "5d", phase=2), [dts[2], dts[7], dts[12]])
        self.assertEqual(select_rebalance_dates(df_dates, "10d", phase=0), [dts[0], dts[10]])
        self.assertEqual(select_rebalance_dates(df_dates, "month_end", phase=0), [dts[4], dts[14]])
        with self.assertRaises(ValueError):
            select_rebalance_dates(df_dates, "5d", phase=5)

        # 2. build_equal_weight_rank_score unifies (0,1) neg-direction and (-0.5,+0.5) pos-direction
        d0 = date(2025, 2, 3)
        panel = pl.DataFrame(
            {
                "symbol": ["E1.SH", "E2.SH", "E3.SH", "E4.SH", "511010.SH"],
                "dt": [d0] * 5,
                "in_pool": [True, True, True, True, False],
                "etf_crowd_amt": [0.1, 0.4, 0.7, 0.9, 0.01],  # -1 dir: E1 best (least crowded)
                "sec_intraday_clv_20d": [0.4, 0.1, -0.1, -0.4, 0.5],  # +1 dir: E1 best
            }
        )
        scored = build_equal_weight_rank_score(
            panel,
            {"etf_crowd_amt": -1.0, "sec_intraday_clv_20d": 1.0},
            out_col="score_combo_2f",
        )
        pool_scores = scored.filter(pl.col("in_pool")).sort("symbol").get_column("score_combo_2f").to_list()
        self.assertGreater(pool_scores[0], pool_scores[1])
        self.assertGreater(pool_scores[1], pool_scores[2])
        self.assertGreater(pool_scores[2], pool_scores[3])
        self.assertTrue(all(-0.5 < float(v) < 0.5 for v in pool_scores))
        def_score = scored.filter(~pl.col("in_pool")).get_column("score_combo_2f").to_list()[0]
        self.assertIsNone(def_score)

    def test_framework_v1_config_schema_matches_universe(self) -> None:
        cfg_ev = json.loads((REPO_ROOT / "research" / "configs" / "etf_eval_sw_l1_24.json").read_text(encoding="utf-8"))
        cfg_fw = json.loads((REPO_ROOT / "research" / "configs" / "etf_sw_l1_framework_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_fw["mode"], "framework_v1")
        self.assertEqual(cfg_fw["start_date"], "2021-01-04")
        self.assertEqual(cfg_fw["end_date"], "2026-10-27")
        self.assertEqual(cfg_fw["is_end"], "2025-12-31")
        self.assertEqual(cfg_fw["oos_start"], "2026-01-01")
        self.assertEqual(len(cfg_fw["universe"]), 24)
        self.assertEqual(cfg_fw["universe"], cfg_ev["universe"]["etf_to_sector"])
        self.assertNotIn("511010.SH", cfg_fw["universe"])
        self.assertEqual(cfg_fw["rebalance_modes"], ["5d", "10d"])
        self.assertEqual(cfg_fw["portfolio"], {"top_n": 5, "hold_top_n": 8, "weighting": "equal"})
        risk = cfg_fw["risk"]
        self.assertEqual(risk["mode"], "passthrough")
        self.assertAlmostEqual(risk["max_total_weight"], 0.98, places=6)
        self.assertFalse(risk["vol_target"]["enabled"])
        self.assertFalse(risk["drawdown_guard"]["enabled"])
        self.assertFalse(risk["defense_pool"]["enabled"])
        self.assertEqual(set(risk["defense_pool"]["weights"].keys()), {"511010.SH", "518880.SH"})
        self.assertEqual(
            [s["name"] for s in cfg_fw["strategies"]],
            ["Benchmark_EW24", "S1_clv_brake", "S2_pv_2f_brake", "S3_hier_2pillar"],
        )
        self.assertEqual(cfg_fw["akquant"]["stamp_tax_rate"], 0.0)
        self.assertEqual(cfg_fw["akquant"]["transfer_fee_rate"], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for 5-module contract tests")
    def test_five_module_pipeline_contracts_and_multi_defense_attribution(self) -> None:
        import polars as pl
        from research.strategies.etf_rotation.alpha_model import (
            apply_asymmetric_crowding_brake,
            generate_alpha_scores,
        )
        from research.strategies.etf_rotation.portfolio import (
            apply_risk_overlay,
            build_offensive_portfolio,
            compute_four_bucket_attribution,
        )

        # 1. Module 2 generate_alpha_scores + crowding brake contracts (10 in-pool ETFs so rank gap 1/10 < max_penalty)
        d1, d2, d3 = date(2025, 1, 2), date(2025, 1, 9), date(2025, 1, 16)
        syms_m2 = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "511010.SH", "518880.SH"]
        in_p_m2 = [True] * 10 + [False, False]
        clv_d1 = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.99, 0.99]
        clv_d2 = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.99, 0.99]
        clv_d3 = [0.8, 1.0, 0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.99, 0.99]  # A drops to #3 (within Hold-3)
        crowd_d1 = [0.99] + [0.50] * 9 + [None, None]
        crowd_rest = [0.50] * 10 + [None, None]
        crowd_cs_d1 = [0.98] + [0.50] * 9 + [None, None]
        p_df = pl.DataFrame(
            {
                "symbol": syms_m2 * 3,
                "dt": [d1] * 12 + [d2] * 12 + [d3] * 12,
                "in_pool": in_p_m2 * 3,
                "tradable": [True] * 36,
                "sec_intraday_clv_20d": clv_d1 + clv_d2 + clv_d3,
                "crowd_ts": crowd_d1 + crowd_rest + crowd_rest,
                "crowd_cs": crowd_cs_d1 + crowd_rest + crowd_rest,
            }
        )
        _, bm_col, bm_audit = generate_alpha_scores(p_df, {"method": "benchmark"})
        self.assertIsNone(bm_col)
        self.assertIsNone(bm_audit)

        p_df, raw_col, raw_audit = generate_alpha_scores(
            p_df, {"method": "equal_weight_rank", "factors": {"sec_intraday_clv_20d": 1.0}}, out_prefix="s1"
        )
        self.assertEqual(raw_col, "s1_raw")
        self.assertIsNone(raw_audit)

        p_df, brk_col, brk_audit = generate_alpha_scores(
            p_df,
            {
                "method": "equal_weight_rank",
                "factors": {"sec_intraday_clv_20d": 1.0},
                "crowding_brake": {"enabled": True, "col": "crowd_ts", "threshold": 0.90, "max_penalty": 0.25},
            },
            out_prefix="s2",
            rebal_dates_for_audit=[d1, d2, d3],
            top_n=2,
        )
        self.assertEqual(brk_col, "s2_braked")
        self.assertEqual(brk_audit["total_periods"], 3)
        self.assertEqual(brk_audit["triggered_periods"], 1)
        self.assertEqual(brk_audit["top_n_changed_periods"], 1)

        p_df = apply_asymmetric_crowding_brake(p_df, "s1_raw", "crowd_cs", "s1_cs", "pen_cs")
        d1_a = p_df.filter((pl.col("dt") == d1) & (pl.col("symbol") == "A")).to_dicts()[0]
        self.assertAlmostEqual(d1_a["s2_braked"], d1_a["s2_raw"] - 0.225, places=6)
        self.assertAlmostEqual(d1_a["s1_cs"], d1_a["s1_raw"] - 0.20, places=6)

        with self.assertRaises(NotImplementedError):
            generate_alpha_scores(p_df, {"method": "linear_ridge"})

        # 2. Module 3 build_offensive_portfolio (sum == 1.0, buffer retention, equal benchmark)
        off_bm = build_offensive_portfolio(p_df, [d1], score_col=None)
        self.assertEqual(set(off_bm[d1].keys()), set(syms_m2[:10]))
        self.assertAlmostEqual(sum(off_bm[d1].values()), 1.0, places=6)

        off_brk = build_offensive_portfolio(p_df, [d1], score_col=brk_col, top_n=2, hold_top_n=3, weighting="equal")
        self.assertEqual(set(off_brk[d1].keys()), {"B", "C"})
        self.assertAlmostEqual(sum(off_brk[d1].values()), 1.0, places=6)

        # On d1: raw picks A, B; on d2: rank is A, B, C (still holds A, B); on d3: rank is B, C, A -> A rank #3 kept in Hold-3
        off_buf = build_offensive_portfolio(p_df, [d1, d2, d3], score_col=raw_col, top_n=2, hold_top_n=3, weighting="equal")
        self.assertEqual(set(off_buf[d3].keys()), {"A", "B"})
        self.assertAlmostEqual(sum(off_buf[d3].values()), 1.0, places=6)

        with self.assertRaises(NotImplementedError):
            build_offensive_portfolio(p_df, [d1], score_col=raw_col, weighting="inverse_vol")

        # 3. Module 4 apply_risk_overlay (passthrough scaling to 0.98 + reserved modes raise NotImplementedError)
        exec_tw = apply_risk_overlay(off_buf, panel=p_df, risk_cfg={"mode": "passthrough", "max_total_weight": 0.98})
        self.assertAlmostEqual(sum(exec_tw[d1].values()), 0.98, places=6)
        self.assertAlmostEqual(exec_tw[d1]["A"], 0.49, places=6)
        with self.assertRaises(NotImplementedError):
            apply_risk_overlay(off_buf, risk_cfg={"mode": "vol_target", "max_total_weight": 0.98})
        with self.assertRaises(NotImplementedError):
            apply_risk_overlay(off_buf, risk_cfg={"mode": "passthrough", "vol_target": {"enabled": True}})
        with self.assertRaises(NotImplementedError):
            apply_risk_overlay(off_buf, risk_cfg={"mode": "passthrough", "drawdown_guard": {"enabled": True}})
        with self.assertRaises(NotImplementedError):
            apply_risk_overlay(off_buf, risk_cfg={"mode": "passthrough", "defense_pool": {"enabled": True}})

        # 4. Module 5 Four-bucket attribution (single defense & multi-defense + benchmark closure)
        a0, a1, a2 = date(2025, 2, 3), date(2025, 2, 4), date(2025, 2, 5)
        attr_panel = pl.DataFrame(
            {
                "symbol": ["E1", "E2", "511010.SH", "518880.SH"] * 3,
                "dt": [a0] * 4 + [a1] * 4 + [a2] * 4,
                "in_pool": [True, True, False, False] * 3,
                "tradable": [True] * 12,
                "adj_open": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 9.8, 9.4, 10.02, 10.10],
                "adj_close": [10.0, 10.0, 10.0, 10.0, 9.8, 9.4, 10.02, 10.10, 9.8, 9.4, 10.02, 10.10],
            }
        )
        # Single defense exact check (w_max = 0.98)
        # a1 intraday: E1=-2%, E2=-6% (bm=-4%), 511010=+0.2%, 518880=+1.0%
        tw_attr_single = {a0: {"E1": 0.49, "511010.SH": 0.49}}
        theo_single = 0.49 * (-0.02) + 0.49 * 0.002
        real_single = {a0: 0.0, a1: theo_single - 0.0008, a2: 0.0}
        res_single = compute_four_bucket_attribution(
            attr_panel, tw_attr_single, real_single, defense_symbol="511010.SH", max_total_weight=0.98
        )["ALL"]
        self.assertLess(res_single["max_abs_daily_err"], 1e-12)
        scale = 252.0 / 3.0
        self.assertAlmostEqual(res_single["beta_ann"], (0.98 * -0.04) * scale, places=8)
        self.assertAlmostEqual(res_single["timing_ann"], ((0.49 - 0.98) * -0.04 + 0.49 * 0.002) * scale, places=8)
        self.assertAlmostEqual(res_single["alpha_ann"], (0.49 * (-0.02 - (-0.04))) * scale, places=8)
        self.assertAlmostEqual(res_single["friction_ann"], (-0.0008) * scale, places=8)

        # Multi-defense pool exact check: 50% E1 + 24% 511010.SH + 24% 518880.SH
        tw_attr_multi = {a0: {"E1": 0.50, "511010.SH": 0.24, "518880.SH": 0.24}}
        theo_multi = 0.50 * (-0.02) + 0.24 * 0.002 + 0.24 * 0.01
        real_multi = {a0: 0.0, a1: theo_multi - 0.0005, a2: 0.0}
        res_multi = compute_four_bucket_attribution(
            attr_panel,
            tw_attr_multi,
            real_multi,
            defense_symbols=["511010.SH", "518880.SH"],
            max_total_weight=0.98,
        )["ALL"]
        self.assertLess(res_multi["max_abs_daily_err"], 1e-12)
        self.assertAlmostEqual(res_multi["beta_ann"], (0.98 * -0.04) * scale, places=8)
        self.assertAlmostEqual(
            res_multi["timing_ann"], ((0.50 - 0.98) * -0.04 + 0.24 * 0.002 + 0.24 * 0.01) * scale, places=8
        )
        self.assertAlmostEqual(res_multi["alpha_ann"], (0.50 * (-0.02 - (-0.04))) * scale, places=8)
        self.assertAlmostEqual(res_multi["friction_ann"], (-0.0005) * scale, places=8)

        # Equal-weight benchmark case: alpha == 0 and timing == 0 on established days
        tw_bm = {a0: {"E1": 0.49, "E2": 0.49}}
        real_bm = {a0: 0.0, a1: 0.98 * -0.04 - 0.0003, a2: 0.0}
        res_bm = compute_four_bucket_attribution(
            attr_panel, tw_bm, real_bm, defense_symbols=[], max_total_weight=0.98
        )["ALL"]
        self.assertLess(res_bm["max_abs_daily_err"], 1e-12)
        self.assertAlmostEqual(res_bm["timing_ann"], 0.0, places=8)
        self.assertAlmostEqual(res_bm["alpha_ann"], 0.0, places=8)
        self.assertAlmostEqual(res_bm["friction_ann"], (-0.0003) * scale, places=8)

    def test_nonpv_eval_config_schema_matches_universe(self) -> None:
        cfg_24 = json.loads((REPO_ROOT / "research" / "configs" / "etf_eval_sw_l1_24.json").read_text(encoding="utf-8"))
        cfg_npv = json.loads((REPO_ROOT / "research" / "configs" / "etf_eval_sw_l1_nonpv.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_npv["universe"]["etf_to_sector"], cfg_24["universe"]["etf_to_sector"])
        self.assertEqual(cfg_npv["window"]["end_date"], "2026-10-27")
        self.assertEqual(cfg_npv["window"]["is_end"], "2025-12-31")
        self.assertEqual(cfg_npv["window"]["oos_start"], "2026-01-01")
        self.assertEqual(len(cfg_npv["factors"]), 8)
        self.assertEqual(set(cfg_npv["factor_directions"].keys()), set(cfg_npv["factors"]))

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for non-pv tests")
    def test_pit_financial_snapshots_and_fundamental_factors(self) -> None:
        import numpy as np
        import polars as pl
        from research.core.data_loader import build_pit_financial_snapshots
        from research.factors.etf_fundamental import compute_etf_fundamental_factors

        # 1. PIT financial snapshot test: retroactive restatement of old end_date does NOT overwrite newer end_date;
        #    and restatement of latest end_date only takes effect on its new announcement date.
        fin_df = pl.DataFrame(
            {
                "symbol": ["600000.SH"] * 5,
                "date": ["2024-04-01", "2024-04-28", "2024-06-01", "2024-08-15", "2024-09-01"],
                "end_date": ["2023-12-31", "2024-03-31", "2023-12-31", "2024-06-30", "2024-06-30"],
                "if_adjusted": [0, 0, 1, 0, 1],
                "np_ttm": [100.0, 110.0, 95.0, 120.0, 125.0],
            }
        )
        snaps = build_pit_financial_snapshots(fin_df, value_col="np_ttm")
        # 2024-06-01 restatement of 2023-12-31 must NOT overwrite 2024-03-31 already announced on 2024-04-28
        self.assertEqual(
            snaps.get_column("effective_dt").to_list(),
            [date(2024, 4, 1), date(2024, 4, 28), date(2024, 8, 15), date(2024, 9, 1)],
        )
        self.assertEqual(snaps.get_column("np_ttm").to_list(), [100.0, 110.0, 120.0, 125.0])

        # 2. All 6 fundamental factors strictly in (-0.5, +0.5) and defense ETF is None
        base_d = date(2024, 1, 1)
        rows = []
        for sym, ff, bp, ep, roe, in_p in (
            ("E1.SH", 0.05, 1.2, 0.12, 0.18, True),
            ("E2.SH", 0.01, 0.8, 0.06, 0.10, True),
            ("E3.SH", -0.04, 0.4, 0.01, 0.04, True),
            ("511010.SH", 0.20, 2.0, 0.20, 0.50, False),
        ):
            for i in range(90):
                rows.append(
                    {
                        "symbol": sym,
                        "dt": base_d + timedelta(days=i),
                        "sec_ff_net_ratio": ff + (0.0005 * i if sym == "E1.SH" else -0.0002 * i),
                        "sec_bp_agg": bp + 0.001 * i,
                        "sec_ep_agg": ep + 0.0005 * i,
                        "sec_roe_ttm_agg": roe + (0.0005 * i if sym == "E1.SH" else 0.0),
                        "in_pool": in_p,
                    }
                )
        out = compute_etf_fundamental_factors(pl.DataFrame(rows))
        last_dt = base_d + timedelta(days=89)
        pool_last = out.filter((pl.col("dt") == last_dt) & pl.col("in_pool")).sort("symbol").to_dicts()
        self.assertEqual(len(pool_last), 3)
        cols = (
            "sec_fund_flow_20d",
            "sec_fund_flow_accel",
            "sec_val_bp_pct",
            "sec_val_ep_pct",
            "sec_roe_ttm_level",
            "sec_roe_ttm_delta",
        )
        for c in cols:
            for r in pool_last:
                self.assertTrue(np.isfinite(r[c]) and -0.5 < float(r[c]) < 0.5, f"Invalid {c}={r[c]}")
        def_last = out.filter((pl.col("dt") == last_dt) & (~pl.col("in_pool"))).to_dicts()[0]
        for c in cols:
            self.assertIsNone(def_last[c])

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for M2 PV factor tests")
    def test_m2_pv_candidate_factors_bounds_and_defense_exclusion(self) -> None:
        import numpy as np
        import polars as pl
        from research.factors.etf_pv import compute_etf_pv_factors, compute_etf_sector_factors

        base_d = date(2024, 1, 1)
        rows = []
        for sym, id_r, on_r, lead, amt_slope, in_p in (
            ("E1.SH", 0.008, -0.001, 0.015, 0.02, True),
            ("E2.SH", 0.001, 0.000, 0.000, 0.005, True),
            ("E3.SH", -0.006, 0.004, -0.015, -0.02, True),
            ("511010.SH", 0.001, 0.000, 0.050, 0.01, False),
        ):
            prev_c = 10.0
            for i in range(90):
                noise = 0.001 * ((i % 3) - 1)
                o = prev_c * (1.0 + on_r)
                c = o * (1.0 + id_r + noise)
                r1 = c / prev_c - 1.0 if i > 0 else None
                amt = 1e8 * np.exp(amt_slope * i)
                rows.append(
                    {
                        "symbol": sym,
                        "dt": base_d + timedelta(days=i),
                        "adj_open": o,
                        "adj_close": c,
                        "ret_1d": r1,
                        "amount": amt,
                        "amt_ma20": amt,
                        "sec_leader_spread": lead,
                        "in_pool": in_p,
                    }
                )
                prev_c = c

        out = compute_etf_sector_factors(compute_etf_pv_factors(pl.DataFrame(rows)))
        last_dt = base_d + timedelta(days=89)
        pool_last = out.filter((pl.col("dt") == last_dt) & pl.col("in_pool")).sort("symbol").to_dicts()
        self.assertEqual(len(pool_last), 3)

        new_cols = (
            "etf_intraday_vs_on_20d",
            "sec_leader_spread_20d",
            "etf_sharpe_20d",
            "etf_mom_60d_skip5",
            "etf_pv_corr_20d",
            "etf_up_vol_ratio_20d",
        )
        for col in new_cols:
            for r in pool_last:
                self.assertTrue(np.isfinite(r[col]) and -0.5 < float(r[col]) < 0.5, f"Invalid {col}={r[col]}")
            self.assertGreater(pool_last[0][col], pool_last[2][col], f"Expected E1 > E3 on {col}")

        def_last = out.filter((pl.col("dt") == last_dt) & (~pl.col("in_pool"))).to_dicts()[0]
        for col in new_cols:
            self.assertIsNone(def_last[col])

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for hierarchical_rank tests")
    def test_hierarchical_rank_missing_safe(self) -> None:
        import polars as pl
        from research.strategies.etf_rotation.alpha_model import generate_alpha_scores

        d1, d2 = date(2021, 1, 15), date(2021, 5, 10)
        # Pillar 1 favors A > B > C on both d1 & d2; Pillar 2 (val) is None on d1 (warmup) and favors C > B > A on d2
        df = pl.DataFrame(
            {
                "symbol": ["A", "B", "C", "511010.SH"] * 2,
                "dt": [d1] * 4 + [d2] * 4,
                "in_pool": [True, True, True, False] * 2,
                "sec_intraday_clv_20d": [0.9, 0.5, 0.1, 0.99] * 2,
                "etf_sharpe_20d": [0.8, 0.4, 0.1, 0.99] * 2,
                "sec_val_bp_pct": [None, None, None, None, -0.4, 0.0, 0.9, 0.5],
                "crowd_amt_ts_pct": [0.5, 0.5, 0.5, None] * 2,
            }
        )
        df, hier_col, _ = generate_alpha_scores(
            df,
            {
                "method": "hierarchical_rank",
                "pillars": [
                    {"name": "pv", "weight": 0.5, "factors": {"sec_intraday_clv_20d": 1.0, "etf_sharpe_20d": 1.0}},
                    {"name": "val", "weight": 0.5, "factors": {"sec_val_bp_pct": 1.0}},
                ],
                "crowding_brake": {"enabled": True, "col": "crowd_amt_ts_pct"},
            },
            out_prefix="h2",
        )
        df, flat_col, _ = generate_alpha_scores(
            df,
            {
                "method": "equal_weight_rank",
                "factors": {"sec_intraday_clv_20d": 1.0, "etf_sharpe_20d": 1.0, "sec_val_bp_pct": 1.0},
                "crowding_brake": {"enabled": True, "col": "crowd_amt_ts_pct"},
            },
            out_prefix="f3",
        )
        # Missing-Safe check on d1 (when val is None): both still yield A > B > C finite scores; defense is None
        d1_rows = {r["symbol"]: r for r in df.filter(pl.col("dt") == d1).to_dicts()}
        self.assertGreater(d1_rows["A"][str(hier_col)], d1_rows["B"][str(hier_col)])
        self.assertGreater(d1_rows["B"][str(hier_col)], d1_rows["C"][str(hier_col)])
        self.assertGreater(d1_rows["A"][str(flat_col)], d1_rows["C"][str(flat_col)])
        self.assertIsNone(d1_rows["511010.SH"][str(hier_col)])

        # On d2 (when both pillars present): A wins flat_3f (2/3 PV vs 1/3 Val), while C ties/beats A in hier_2pillar (50/50)
        d2_rows = {r["symbol"]: r for r in df.filter(pl.col("dt") == d2).to_dicts()}
        self.assertGreater(d2_rows["A"][str(flat_col)], d2_rows["C"][str(flat_col)])
        self.assertGreaterEqual(d2_rows["C"][str(hier_col)], d2_rows["A"][str(hier_col)])

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for registry and factor tests")
    def test_pluggable_alpha_registry_deep_merge_and_cross_category_factors(self) -> None:
        import numpy as np
        import polars as pl
        from research.factors.etf_fundamental import compute_etf_fundamental_factors
        from research.factors.etf_pv import compute_etf_pv_factors
        from research.strategies.etf_rotation.alpha_model import (
            ALPHA_METHOD_REGISTRY,
            ALPHA_OVERLAY_REGISTRY,
            generate_alpha_scores,
        )
        from research.strategies.etf_rotation.run import _deep_merge_dict

        # 1. Registry & deep merge contracts
        self.assertTrue({"benchmark", "equal_weight_rank", "hierarchical_rank"}.issubset(ALPHA_METHOD_REGISTRY))
        self.assertIn("crowding_brake", ALPHA_OVERLAY_REGISTRY)

        base_risk = {
            "mode": "passthrough",
            "max_total_weight": 0.98,
            "vol_target": {"enabled": False, "target_ann_vol": 0.12, "lookback_days": 20},
            "defense_pool": {"enabled": False, "weights": {"511010.SH": 0.5, "518880.SH": 0.5}},
        }
        merged_risk = _deep_merge_dict(base_risk, {"vol_target": {"enabled": True}})
        self.assertTrue(merged_risk["vol_target"]["enabled"])
        self.assertEqual(merged_risk["vol_target"]["target_ann_vol"], 0.12)
        self.assertEqual(merged_risk["vol_target"]["lookback_days"], 20)
        self.assertFalse(base_risk["vol_target"]["enabled"])

        # 2. Cross-category candidate factors: bounds (-0.5, +0.5), monotonicity, and defense ETF exclusion
        base_d = date(2024, 1, 1)
        rows = []
        # E1: highest SP (cheapest), lowest/falling turnover (least crowded), lowest vol
        # E3: lowest SP (most expensive), highest/rising turnover (most crowded), highest vol
        specs = (
            ("E1.SH", 0.05, 0.02, 0.002, True),
            ("E2.SH", 0.03, 0.04, 0.010, True),
            ("E3.SH", 0.01, 0.06, 0.030, True),
            ("511010.SH", 0.10, 0.01, 0.001, False),
        )
        for sym, sp_base, turn_base, vol_scale, in_p in specs:
            px = 10.0
            for i in range(110):
                ret = (0.001 + vol_scale * (1 if i % 2 == 0 else -1)) if i > 0 else None
                if ret is not None:
                    px *= 1.0 + ret
                # Trend SP upward for E1, flat for E2, downward for E3; turnover downward for E1, upward for E3
                sp_val = sp_base + (0.0004 * i if sym == "E1.SH" else (-0.0001 * i if sym == "E3.SH" else 0.0))
                turn_val = turn_base + (-0.00015 * i if sym == "E1.SH" else (0.0004 * i if sym == "E3.SH" else 0.0))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": base_d + timedelta(days=i),
                        "adj_close": px,
                        "ret_1d": ret,
                        "amt_ma20": 1e8,
                        "sec_sp_agg": max(0.001, sp_val),
                        "sec_turn_agg": max(0.001, turn_val),
                        "in_pool": in_p,
                    }
                )

        out = compute_etf_fundamental_factors(compute_etf_pv_factors(pl.DataFrame(rows)))
        last_dt = base_d + timedelta(days=109)
        pool_last = out.filter((pl.col("dt") == last_dt) & pl.col("in_pool")).sort("symbol").to_dicts()
        self.assertEqual(len(pool_last), 3)
        for col in ("sec_val_sp_pct", "sec_turn_pct", "etf_low_vol_60d"):
            for r in pool_last:
                self.assertTrue(np.isfinite(r[col]) and -0.5 < float(r[col]) < 0.5, f"Invalid {col}={r[col]}")
            self.assertGreater(pool_last[0][col], pool_last[2][col], f"Expected E1 > E3 on {col}")

        def_last = out.filter((pl.col("dt") == last_dt) & (~pl.col("in_pool"))).to_dicts()[0]
        for col in ("sec_val_sp_pct", "sec_turn_pct", "etf_low_vol_60d"):
            self.assertIsNone(def_last[col])

        # 3. Overlay list pipeline matches crowding_brake behavior
        scored, sc_col, _ = generate_alpha_scores(
            out,
            {
                "method": "equal_weight_rank",
                "factors": {"etf_low_vol_60d": 1.0, "sec_val_sp_pct": 1.0},
                "overlays": [{"name": "crowding_brake", "enabled": True, "col": "crowd_amt_ts_pct"}],
            },
            out_prefix="ov",
        )
        self.assertEqual(sc_col, "ov_braked")
        self.assertTrue(scored.filter((pl.col("dt") == last_dt) & pl.col("in_pool")).get_column(sc_col).is_finite().all())


if __name__ == "__main__":
    unittest.main()
