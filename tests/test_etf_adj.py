"""Offline unit tests for ETF geometric back-adjustment (HFQ) calculation."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.etf_adj_factor import compute_etf_adj_factors


class TestEtfAdjEvents(unittest.TestCase):
    def test_compute_split_and_reverse_split_and_dividend(self) -> None:
        day_k = pd.DataFrame(
            [
                # 513100: 1-for-5 split on 2022-01-13 -> applies on 2022-01-14
                {"market": "SH", "code": "513100", "date": "2022-01-12", "raw_close": 5.192},
                {"market": "SH", "code": "513100", "date": "2022-01-13", "raw_close": 5.192},
                {"market": "SH", "code": "513100", "date": "2022-01-14", "raw_close": 1.014},
                # 510500: halted on 2015-04-14, reverse split applies on 2015-04-15; pre-listing ignored
                {"market": "SH", "code": "510500", "date": "2015-04-13", "raw_close": 2.243},
                {"market": "SH", "code": "510500", "date": "2015-04-15", "raw_close": 7.818},
                # 510300: dividend 0.088 on 2025-06-18
                {"market": "SH", "code": "510300", "date": "2025-06-17", "raw_close": 3.989},
                {"market": "SH", "code": "510300", "date": "2025-06-18", "raw_close": 3.904},
            ]
        )
        splits = pd.DataFrame(
            [
                {"code": "513100", "split_date": "2022-01-13", "split_ratio": 5.0},
                {"code": "510500", "split_date": "2013-01-01", "split_ratio": 0.5},  # pre-listing -> ignored
                {"code": "510500", "split_date": "2015-04-14", "split_ratio": 0.280325},
            ]
        )
        divs = pd.DataFrame(
            [
                {"code": "510300", "record_date": "2025-06-17", "ex_dividend_date": "2025-06-18", "cash_div": 0.040},
                {"code": "510300", "record_date": "2025-06-17", "ex_dividend_date": "2025-06-18", "cash_div": 0.048},
            ]
        )

        out, stats = compute_etf_adj_factors(day_k, splits, divs)
        self.assertEqual(stats["matched_split_events"], 2)
        self.assertEqual(stats["matched_dividend_events"], 2)
        self.assertEqual(stats["skipped_anomalous_divs"], 0)

        by_key = out.set_index(["code", "date"])
        # 513100 check
        self.assertAlmostEqual(float(by_key.loc[("513100", "2022-01-13"), "adj_factor"]), 1.0)
        self.assertAlmostEqual(float(by_key.loc[("513100", "2022-01-14"), "adj_factor"]), 5.0)
        self.assertAlmostEqual(float(by_key.loc[("513100", "2022-01-14"), "hfq_close"]), 5.070)

        # 510500 check
        self.assertAlmostEqual(float(by_key.loc[("510500", "2015-04-13"), "adj_factor"]), 1.0)
        self.assertAlmostEqual(float(by_key.loc[("510500", "2015-04-15"), "adj_factor"]), 0.280325)
        self.assertAlmostEqual(float(by_key.loc[("510500", "2015-04-15"), "hfq_close"]), 7.818 * 0.280325, places=6)

        # 510300 dividend check: factor = 3.989 / (3.989 - 0.088)
        expected_f = 3.989 / (3.989 - 0.088)
        self.assertAlmostEqual(float(by_key.loc[("510300", "2025-06-17"), "adj_factor"]), 1.0)
        self.assertAlmostEqual(float(by_key.loc[("510300", "2025-06-18"), "adj_factor"]), expected_f, places=6)
        self.assertTrue(math.isfinite(float(by_key.loc[("510300", "2025-06-18"), "hfq_close"])))
        self.assertTrue((out["source"] == "local_geometric(day_k+fund_events)").all())


if __name__ == "__main__":
    unittest.main()
