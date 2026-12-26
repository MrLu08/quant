"""统一 v3 `min_k` 集成测试：Polars eager_grid vs DuckDB 精确一致性、配置快照防漂移与频段统计。"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write_synthetic_min_k_file(
    path: Path,
    *,
    market: str,
    code: str,
    dt_str: str,
    price_mult: float = 1.0,
    flat_price: bool = False,
) -> None:
    import polars as pl

    times = ["09:30:00", "09:35:00", "09:55:00", "10:00:00", "11:00:00", "13:30:00", "14:25:00", "14:35:00", "14:55:00"]
    if flat_price:
        opens = [int(round(10000 * price_mult))] * len(times)
        closes = list(opens)
    else:
        opens = [int(round(10000 * price_mult + i * 100)) for i in range(len(times))]
        closes = [o + 50 * ((i % 2) * 2 - 1) for i, o in enumerate(opens)]
    vols = [1000 + i * 200 for i in range(len(times))]
    amts = [int(round((closes[i] / 1000.0) * (vols[i] / 10.0))) for i in range(len(times))]
    pl.DataFrame(
        {
            "market": [market] * len(times),
            "code": [code] * len(times),
            "date": [f"{dt_str} {t}" for t in times],
            "open": opens,
            "high": [max(o, c) for o, c in zip(opens, closes)],
            "low": [min(o, c) for o, c in zip(opens, closes)],
            "close": closes,
            "amount": amts,
            "volume": vols,
        }
    ).write_parquet(path)


class TestUnifiedMinKConfigAndStdlib(unittest.TestCase):
    """纯标准库测试：验证 v3 统一配置、快照防漂移与 AST 频段分布统计。"""

    def test_v3_unified_config_and_snapshot_guard(self) -> None:
        from research.auto_factor.common.trajectory import format_feedback_context_v2, save_config_snapshot

        cfg = json.loads((REPO_ROOT / "research" / "configs" / "auto_factor_v3_unified.json").read_text(encoding="utf-8"))
        self.assertTrue(cfg["universe"]["load_min_k"])
        self.assertTrue(cfg["universe"]["load_fund_flow_daily"])
        self.assertNotIn("min_k_cache_mode", cfg["universe"])
        self.assertNotIn("min_amt_ma20", cfg["universe"])
        self.assertTrue(cfg["universe"]["min_k_float32_cache"])
        self.assertEqual(cfg["universe"]["min_k_chunk_months"], 1)
        self.assertTrue(cfg["dsl"]["allow_min_k"])
        self.assertEqual(cfg["dsl"]["max_depth"], 7)
        self.assertEqual(cfg["dsl"]["max_nodes"], 20)
        self.assertLess(date.fromisoformat(cfg["window"]["is_end"]), date.fromisoformat(cfg["window"]["oos_start"]))

        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run_v3"
            save_config_snapshot(rdir, cfg)
            save_config_snapshot(rdir, cfg)
            daily_cfg = json.loads(json.dumps(cfg))
            daily_cfg["universe"]["load_min_k"] = False
            daily_cfg["dsl"]["allow_min_k"] = False
            with self.assertRaises(ValueError):
                save_config_snapshot(rdir, daily_cfg)
            ff_flip_cfg = json.loads(json.dumps(cfg))
            ff_flip_cfg["universe"]["load_fund_flow_daily"] = False
            with self.assertRaises(ValueError):
                save_config_snapshot(rdir, ff_flip_cfg)

        recs = [
            {"factor_name": "d1", "expr": "neg(ts_std(ts_pct_chg(adj_close, 1), 20))", "passed": True, "metrics": {"tier": "CORE", "o2o_rank_ic": 0.03, "long_excess_ann_ret": 0.04, "family": "volatility_tail"}},
            {"factor_name": "i1", "expr": "neg(intra_ret(close30, all))", "passed": True, "metrics": {"tier": "CORE", "o2o_rank_ic": 0.03, "long_excess_ann_ret": 0.04, "family": "intraday_overnight"}},
            {"factor_name": "c1", "expr": "ts_beta(ts_pct_chg(adj_close, 1), intra_pv_corr(all_day, big_amt_15), 20)", "passed": True, "metrics": {"tier": "CORE", "o2o_rank_ic": 0.03, "long_excess_ann_ret": 0.04, "family": "volume_price"}},
        ]
        fb_on = format_feedback_context_v2(recs, show_freq_mix=True)
        fb_off = format_feedback_context_v2(recs, show_freq_mix=False)
        self.assertIn("pure_daily=1, pure_intra=1, cross_freq=1", fb_on)
        self.assertIn("Under-used raw fields", fb_on)
        self.assertIn("circ_mv", fb_on)
        self.assertIn("buy_value", fb_on)
        self.assertIn("Under-used structural ops", fb_on)
        self.assertNotIn("Frequency Mix", fb_off)

    def test_family_classification_with_unified_intra_ops(self) -> None:
        from research.auto_factor.formula_miner.pruner import classify_factor_family

        expected = {
            "ts_pct_chg(adj_close, 20)": "reversal_trend",
            "neg(ts_std(ts_pct_chg(adj_close, 1), 20))": "volatility_tail",
            "neg(ts_mean(amount, 20))": "liquidity_volume",
            "rel_diff(adj_close, adj_open)": "intraday_overnight",
            "intra_ret(open30, all)": "intraday_overnight",
            "intra_ret(all_day, big_amt_15)": "volume_price",
            "intra_pv_corr(all_day, all)": "volume_price",
            "intra_ret_vol(all_day, all)": "volatility_tail",
            "intra_ret_skew(all_day, all)": "volatility_tail",
            "intra_down_vol_ratio(all_day, all)": "volatility_tail",
            "intra_amt_ratio(open30, all)": "intraday_overnight",
            "intra_vwap_bias(close30, all)": "intraday_overnight",
        }
        for expr, fam in expected.items():
            self.assertEqual(classify_factor_family(expr, allow_min_k=True), fam, expr)


@unittest.skipUnless(
    importlib.util.find_spec("polars") is not None and importlib.util.find_spec("duckdb") is not None,
    "polars and duckdb required for min_k streaming tests",
)
class TestUnifiedMinKMaterialization(unittest.TestCase):
    """验证 Polars eager_grid vs DuckDB 逐列精确等价、平价涨停防幻觉、文件名裁剪与防前视。"""

    def test_polars_vs_duckdb_parity_and_oos_filename_pruning(self) -> None:
        import numpy as np
        import polars as pl

        from research.auto_factor.formula_miner.dsl import enumerate_valid_intra_calls, intra_cache_col
        from research.core.data_loader import QuantDataLoader
        from research.core.intraday_engine import intra_call_to_spec, materialize_eager_grid

        with tempfile.TemporaryDirectory() as tmp:
            min_dir = Path(tmp) / "min_k"
            min_dir.mkdir()
            _write_synthetic_min_k_file(min_dir / "min_k_2025-10_SH.parquet", market="SH", code="600001", dt_str="2025-10-10")
            # 刻意植入平价一字板股票，验证 intra_pv_corr 不会把浮点噪声误算成相关系数
            _write_synthetic_min_k_file(min_dir / "min_k_2025-11_SH.parquet", market="SH", code="600002", dt_str="2025-11-10", flat_price=True)
            _write_synthetic_min_k_file(min_dir / "min_k_2025-12_SZ.parquet", market="SZ", code="000001", dt_str="2025-12-10")
            # 伪造损坏的 2026-01 文件：若文件名裁剪失效则必报错
            (min_dir / "min_k_2026-01_SH.parquet").write_bytes(b"NOT_A_PARQUET_OOS_GUARD")

            loader = QuantDataLoader(data_root=tmp)
            calls = enumerate_valid_intra_calls()
            specs = tuple(intra_call_to_spec(*c) for c in calls)

            pl_df = materialize_eager_grid(
                loader,
                start_date="2025-10-01",
                end_date="2025-12-31",
                markets=("SH", "SZ"),
                exclude_0930=True,
                warmup_days=0,
                symbols=["600001.SH", "600002.SH", "000001.SZ"],
                chunk_months=1,
                threads=2,
                float32_cache=False,
            )
            dk_df = loader.aggregate_intraday_features(
                "2025-10-01",
                "2025-12-31",
                markets=("SH", "SZ"),
                exclude_0930=True,
                warmup_days=0,
                symbols=["600001.SH", "600002.SH", "000001.SZ"],
                feature_specs=specs,
                chunk_months=1,
                threads=2,
            )
            self.assertEqual(pl_df.height, 3)
            self.assertEqual(dk_df.height, 3)

            joined = pl_df.join(dk_df, on=["symbol", "dt"], how="inner", suffix="_dk")
            for op, s, f in calls:
                cn = intra_cache_col(op, s, f)
                a = joined.get_column(cn).to_numpy().astype(float)
                b = joined.get_column(f"{cn}_dk").to_numpy().astype(float)
                a[~np.isfinite(a)] = np.nan
                b[~np.isfinite(b)] = np.nan
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=f"Null mismatch on {cn}")
                both = ~(np.isnan(a) | np.isnan(b))
                if np.any(both):
                    np.testing.assert_allclose(a[both], b[both], atol=1e-10, rtol=1e-10, err_msg=cn)

            # 平价日 600002.SH 的 intra_pv_corr 必须为 null
            flat_row = pl_df.filter(pl.col("symbol") == "600002.SH")
            self.assertIsNone(flat_row.get_column(intra_cache_col("intra_pv_corr", "all_day", "all"))[0])

            # 验证 Float32 缓存类型
            pl_f32 = materialize_eager_grid(
                loader,
                start_date="2025-10-01",
                end_date="2025-10-31",
                markets=("SH",),
                warmup_days=0,
                symbols=["600001.SH"],
                float32_cache=True,
            )
            self.assertEqual(pl_f32.schema[intra_cache_col("intra_ret", "open30", "all")], pl.Float32)

    def test_load_is_panel_rejects_removed_lazy_batch(self) -> None:
        from unittest.mock import patch

        from research.auto_factor.common.panel_loader import load_is_panel

        cfg = {
            "window": {"start_date": "2025-10-01", "is_end": "2025-10-31", "oos_start": "2026-01-01", "warmup_days": 0},
            "universe": {"load_min_k": True, "min_k_cache_mode": "lazy_batch"},
        }
        empty_df = __import__("polars").DataFrame({"symbol": [], "dt": []}, schema={"symbol": __import__("polars").Utf8, "dt": __import__("polars").Date})
        with patch("research.auto_factor.common.panel_loader.QuantDataLoader") as mock_cls:
            mock_cls.return_value.load_daily_panel.return_value = empty_df
            with self.assertRaisesRegex(ValueError, "lazy_batch has been removed"):
                load_is_panel(cfg, data_root="/tmp/unused")


if __name__ == "__main__":
    unittest.main()
