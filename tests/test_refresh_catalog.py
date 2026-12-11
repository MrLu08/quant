"""Offline unit tests for data_pipeline/refresh_catalog.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.refresh_catalog import format_catalog_table, refresh_catalog


class TestRefreshCatalog(unittest.TestCase):
    def test_refresh_catalog_detects_counts_sources_and_staleness(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            (data_dir / "meta").mkdir(parents=True)

            # 1. Anchor day_k up to 2026-12-04 (no source col)
            day_k_dir = data_dir / "raw" / "day_k"
            day_k_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "market": ["SH", "SH"],
                    "code": ["510300", "510300"],
                    "date": ["2024-01-02 00:00:00", "2026-12-04 00:00:00"],
                    "close": [3500, 4080],
                }
            ).to_parquet(day_k_dir / "day_k_2026.parquet", index=False)

            # 2. Stale stock_adj_factor stopped at 2026-10-30 (with source col)
            adj_dir = data_dir / "raw" / "stock_adj_factor"
            adj_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "symbol": ["600519.SH", "830799.BJ"],
                    "date": ["2021-01-04", "2026-10-30"],
                    "factor": [5.1, 1.2],
                    "source": ["feed_a", "feed_b"],
                }
            ).to_parquet(adj_dir / "stock_adj_factor_2026.parquet", index=False)

            # 3. Snapshot sw_l1_info (with source col)
            sw_dir = data_dir / "raw" / "sw_l1_info"
            sw_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "sw_l1_code": ["801010.SI"],
                    "sw_l1_name": ["农林牧渔"],
                    "source": ["sector_clf"],
                }
            ).to_parquet(sw_dir / "sw_l1_info.parquet", index=False)

            # 4. Event series fund_split_events in current year 2026 -> ok
            split_dir = data_dir / "raw" / "fund_split_events"
            split_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "code": ["512480"],
                    "split_date": ["2026-07-02"],
                    "split_ratio": [2.0],
                    "source": ["fund_events"],
                }
            ).to_parquet(split_dir / "year=2026.parquet", index=False)

            # 5. Derived etf_adj_factor up to 2026-12-04 -> ok
            etf_adj_dir = data_dir / "derived" / "etf_adj_factor"
            etf_adj_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "market": ["SH"],
                    "code": ["510300"],
                    "symbol": ["510300.SH"],
                    "date": ["2026-12-04"],
                    "adj_factor": [1.2671],
                    "source": ["local_geometric(day_k+fund_events)"],
                }
            ).to_parquet(etf_adj_dir / "etf_adj_factor.parquet", index=False)

            catalog = refresh_catalog(data_dir)
            cat_file = data_dir / "meta" / "dataset_catalog.json"
            self.assertTrue(cat_file.exists())
            loaded = json.loads(cat_file.read_text(encoding="utf-8"))

            self.assertEqual(loaded["anchor_day_k_max_date"], "2026-12-04")
            self.assertEqual(loaded["summary"]["raw_datasets"], 4)
            self.assertEqual(loaded["summary"]["derived_datasets"], 1)
            self.assertEqual(loaded["summary"]["stale_datasets"], ["raw/stock_adj_factor"])

            ds = loaded["datasets"]
            self.assertEqual(ds["raw/day_k"]["status"], "ok")
            self.assertFalse(ds["raw/day_k"]["has_source_col"])
            self.assertEqual(ds["raw/day_k"]["min_date"], "2024-01-02")

            self.assertEqual(ds["raw/stock_adj_factor"]["status"], "stale")
            self.assertEqual(ds["raw/stock_adj_factor"]["observed_sources"], ["feed_a", "feed_b"])
            self.assertEqual(ds["raw/sw_l1_info"]["status"], "snapshot")
            self.assertEqual(ds["raw/fund_split_events"]["status"], "ok")
            self.assertTrue(ds["derived/etf_adj_factor"]["rebuildable_locally"])
            self.assertEqual(ds["derived/etf_adj_factor"]["status"], "ok")

            table = format_catalog_table(catalog)
            self.assertIn("raw/stock_adj_factor", table)
            self.assertIn("derived/etf_adj_factor", table)

    def test_historical_series_and_new_snapshots_are_not_marked_stale(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            (data_dir / "meta").mkdir(parents=True)

            day_k_dir = data_dir / "raw" / "day_k"
            day_k_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "market": ["SH"],
                    "code": ["600000"],
                    "date": ["2026-12-08 00:00:00"],
                    "close": [10000],
                }
            ).to_parquet(day_k_dir / "day_k_2026.parquet", index=False)

            val_dir = data_dir / "raw" / "valuation_daily"
            val_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "symbol": ["600000.SH"],
                    "date": ["2026-10-30"],
                    "close": [10.0],
                    "source": ["feed_a"],
                }
            ).to_parquet(val_dir / "valuation_daily_2026.parquet", index=False)

            ff_dir = data_dir / "raw" / "fund_flow_daily"
            ff_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "symbol": ["600000.SH"],
                    "date": ["2026-10-30"],
                    "net_value": [1234.0],
                    "source": ["feed_b"],
                }
            ).to_parquet(ff_dir / "fund_flow_daily_2026.parquet", index=False)

            fin_dir = data_dir / "raw" / "financial_balance"
            fin_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "symbol": ["600000.SH"],
                    "date": ["2026-08-31"],
                    "end_date": ["2026-06-30"],
                    "total_assets": [1e9],
                    "source": ["feed_b"],
                }
            ).to_parquet(fin_dir / "financial_balance_2026.parquet", index=False)

            im_dir = data_dir / "raw" / "index_membership"
            im_dir.mkdir(parents=True)
            pd.DataFrame(
                {
                    "index_code": ["000300.XSHG"],
                    "effective_date": ["2026-09-14"],
                    "member": ["600000.XSHG"],
                    "source": ["feed_b"],
                }
            ).to_parquet(im_dir / "index_membership.parquet", index=False)

            catalog = refresh_catalog(data_dir)
            self.assertEqual(catalog["summary"]["stale_datasets"], [])
            ds = catalog["datasets"]
            self.assertEqual(ds["raw/valuation_daily"]["status"], "historical")
            self.assertEqual(ds["raw/fund_flow_daily"]["status"], "historical")
            self.assertEqual(ds["raw/financial_balance"]["status"], "historical")
            self.assertEqual(ds["raw/index_membership"]["status"], "snapshot")
            self.assertEqual(ds["raw/index_membership"]["max_date"], "2026-09-14")


if __name__ == "__main__":
    unittest.main()
