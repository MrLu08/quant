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
    def test_config_universe_and_etf_fee_rules(self) -> None:
        cfg_path = REPO_ROOT / "research" / "configs" / "etf_sw_l1_v1.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        univ = cfg["universe"]
        self.assertEqual(len(univ), 24)
        self.assertEqual(len(set(univ.keys())), 24)
        self.assertEqual(cfg["defense_symbol"], "511010.SH")
        self.assertNotIn(cfg["defense_symbol"], univ)
        self.assertEqual(cfg["akquant"]["stamp_tax_rate"], 0.0)
        self.assertEqual(cfg["akquant"]["transfer_fee_rate"], 0.0)
        self.assertEqual(cfg["crowding_threshold"], 0.90)
        self.assertEqual(cfg["crowding_max_penalty"], 0.25)
        self.assertEqual(cfg["crowding_col"], "crowd_amt_ts_pct")
        self.assertEqual(cfg["hold_top_n"], 8)
        self.assertAlmostEqual(cfg["max_total_weight"], 0.99, places=6)
        self.assertEqual(cfg["is_end"], "2025-12-31")
        self.assertEqual(cfg["oos_start"], "2026-01-01")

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
        from research.strategies.etf_rotation.run import build_target_weights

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

        # 2. Cash buffer (0.99) + Buy-2 / Hold-3 turnover buffer retention
        d1, d2 = date(2026, 1, 30), date(2026, 2, 27)
        panel = pl.DataFrame(
            {
                "symbol": ["A", "B", "C", "D", "A", "B", "C", "D"],
                "dt": [d1] * 4 + [d2] * 4,
                "in_pool": [True] * 8,
                "tradable": [True] * 8,
                "score": [0.9, 0.8, 0.2, 0.1, 0.2, 0.9, 0.85, 0.1],  # On d2: rank is B, C, A, D -> A is rank #3 (in Hold-3)
                "ret_60d": [0.05] * 8,
            }
        )
        tw_no_buf = build_target_weights(panel, [d1, d2], "score", top_n=2, hold_top_n=None, max_total_weight=0.99)
        self.assertAlmostEqual(sum(tw_no_buf[d2].values()), 0.99, places=6)
        self.assertEqual(set(tw_no_buf[d2].keys()), {"B", "C"})

        tw_buf = build_target_weights(panel, [d1, d2], "score", top_n=2, hold_top_n=3, max_total_weight=0.99)
        self.assertAlmostEqual(sum(tw_buf[d2].values()), 0.99, places=6)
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
        cfg_v1 = json.loads((REPO_ROOT / "research" / "configs" / "etf_sw_l1_v1.json").read_text(encoding="utf-8"))
        cfg_ev = json.loads((REPO_ROOT / "research" / "configs" / "etf_eval_sw_l1_24.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_ev["universe"]["etf_to_sector"], cfg_v1["universe"])
        self.assertEqual(len(cfg_ev["factors"]), 6)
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

    def test_v2_config_schema_matches_universe(self) -> None:
        cfg_v1 = json.loads((REPO_ROOT / "research" / "configs" / "etf_sw_l1_v1.json").read_text(encoding="utf-8"))
        cfg_v2 = json.loads((REPO_ROOT / "research" / "configs" / "etf_sw_l1_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_v2["mode"], "v2_multifactor")
        self.assertEqual(cfg_v2["universe"], cfg_v1["universe"])
        self.assertEqual(cfg_v2["rebalance_modes"], ["10d", "5d", "month_end"])
        self.assertEqual(cfg_v2["akquant"]["stamp_tax_rate"], 0.0)
        self.assertEqual(cfg_v2["akquant"]["transfer_fee_rate"], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for v2 helper tests")
    def test_v2_rebalance_dates_and_equal_weight_rank_score(self) -> None:
        import polars as pl
        from research.strategies.etf_rotation.run import (
            build_equal_weight_rank_score,
            select_rebalance_dates,
        )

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


if __name__ == "__main__":
    unittest.main()
