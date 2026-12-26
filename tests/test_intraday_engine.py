"""Layer A `research.core.intraday_engine` 单元测试（纯标准库 + DuckDB/Polars 实算）。"""

from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.core.intraday_engine import (
    DEFAULT_MINK_V1_SPECS,
    FILTER_ALL,
    SESSION_ALL_DAY,
    SESSION_CLOSE30,
    SESSION_OPEN30,
    AggSpec,
    BarFilterSpec,
    IntradayFeatureSpec,
    SessionSpec,
    TimeWindow,
    compile_intraday_sql,
)


class TestIntradayEngineStdlib(unittest.TestCase):
    """纯标准库校验：输入合法性、防注入、按需窗口 CTE 与跳跃区间 SQL 编译。"""

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            TimeWindow("25:00", "25:10")
        with self.assertRaises(ValueError):
            TimeWindow("10:60", "11:00")
        with self.assertRaises(ValueError):
            TimeWindow("14:30", "10:00")
        with self.assertRaises(ValueError):
            BarFilterSpec("bad", "unknown_kind")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BarFilterSpec("bad_nan", "big_amt", float("nan"))
        with self.assertRaises(ValueError):
            BarFilterSpec("bad_mult", "big_amt", 0.0)
        with self.assertRaises(ValueError):
            BarFilterSpec("bad_thr", "up", -0.01)
        with self.assertRaises(ValueError):
            AggSpec("bad", "unknown_op")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            IntradayFeatureSpec("a; DROP TABLE x", SESSION_ALL_DAY, FILTER_ALL, AggSpec("cnt", "bar_count"))
        with self.assertRaises(ValueError):
            IntradayFeatureSpec("1bad_start", SESSION_ALL_DAY, FILTER_ALL, AggSpec("cnt", "bar_count"))

        dup = (
            IntradayFeatureSpec("same_col", SESSION_ALL_DAY, FILTER_ALL, AggSpec("vwap", "vwap")),
            IntradayFeatureSpec("same_col", SESSION_ALL_DAY, FILTER_ALL, AggSpec("cnt", "bar_count")),
        )
        with self.assertRaises(ValueError):
            compile_intraday_sql(
                dup,
                chunk_files=["a.parquet"],
                markets=("SH",),
                load_start=date(2025, 10, 1),
                end_dt=date(2025, 12, 31),
            )
        with self.assertRaises(ValueError):
            compile_intraday_sql(
                (),
                chunk_files=["a.parquet"],
                markets=("SH",),
                load_start=date(2025, 10, 1),
                end_dt=date(2025, 12, 31),
            )
        with self.assertRaises(ValueError):
            compile_intraday_sql(
                DEFAULT_MINK_V1_SPECS,
                chunk_files=["a.parquet"],
                markets=("SH'; DROP TABLE x; --",),
                load_start=date(2025, 10, 1),
                end_dt=date(2025, 12, 31),
            )

    def test_default_v1_sql_skips_window_cte_and_hl_cols(self) -> None:
        sql = compile_intraday_sql(
            DEFAULT_MINK_V1_SPECS,
            chunk_files=["/tmp/min_k_2025-10_SH.parquet"],
            markets=("SH", "SZ"),
            load_start=date(2025, 10, 1),
            end_dt=date(2025, 12, 31),
            exclude_0930=True,
            use_target_syms_table=True,
        )
        self.assertNotIn("OVER", sql)
        self.assertNotIn("m_enriched", sql)
        self.assertNotIn("high / 1000.0 AS h", sql)
        self.assertNotIn("low / 1000.0 AS l", sql)
        self.assertIn("INNER JOIN _target_syms", sql)
        self.assertIn("arg_max(c, hm)", sql)

    def test_conditional_window_cte_and_skip_interval_sql(self) -> None:
        skip_sess = SessionSpec("open_close", (TimeWindow("09:31", "10:00"), TimeWindow("14:30", "15:00")))
        specs = (
            IntradayFeatureSpec("big_skip_ret", skip_sess, BarFilterSpec("big", "big_amt", 1.2), AggSpec("ret", "ret_cum")),
            IntradayFeatureSpec("above_vwap_cnt", SESSION_ALL_DAY, BarFilterSpec("av", "above_vwap"), AggSpec("c", "bar_count")),
        )
        sql = compile_intraday_sql(
            specs,
            chunk_files=["/tmp/a.parquet"],
            markets=("SH",),
            load_start=date(2025, 10, 1),
            end_dt=date(2025, 10, 31),
        )
        self.assertIn("_day_avg_a", sql)
        self.assertIn("_day_vwap", sql)
        self.assertIn("c > _day_vwap)", sql)
        self.assertNotIn("_day_avg_v", sql)
        self.assertNotIn("_day_high", sql)
        self.assertNotIn("high / 1000.0 AS h", sql)
        self.assertIn("(hm BETWEEN '09:31' AND '10:00' OR hm BETWEEN '14:30' AND '15:00')", sql)
        self.assertIn("exp(sum(ln(1.0 + r))", sql)
        self.assertIn("r > -1.0", sql)

        # 仅加 price_pos_mean 时应引入 high/low 与 _day_high/_day_low
        hl_sql = compile_intraday_sql(
            (IntradayFeatureSpec("ppos", SESSION_ALL_DAY, FILTER_ALL, AggSpec("pp", "price_pos_mean")),),
            chunk_files=["/tmp/a.parquet"],
            markets=("SH",),
            load_start=date(2025, 10, 1),
            end_dt=date(2025, 10, 31),
        )
        self.assertIn("high / 1000.0 AS h", hl_sql)
        self.assertIn("low / 1000.0 AS l", hl_sql)
        self.assertIn("_day_high", hl_sql)
        self.assertIn("_day_low", hl_sql)
        self.assertNotIn("_day_avg_a", hl_sql)
        self.assertNotIn("_day_vwap", hl_sql)


@unittest.skipUnless(
    importlib.util.find_spec("polars") is not None and importlib.util.find_spec("duckdb") is not None,
    "polars and duckdb required for intraday_engine execution tests",
)
class TestIntradayEngineDuckDB(unittest.TestCase):
    """验证全部 9 类 Filter、12 类 Agg、默认值等价性与跳跃区间无泄漏。"""

    def _write_bars(self, path: Path) -> None:
        import polars as pl

        # 6 条 bar，刻意在被跳过的 11:00 bar 植入 +50% 跳涨以检验跳跃区间 ret_cum 不泄漏
        bars = [
            # (hm, o, h, l, c, v_raw, a)  注：o/h/l/c raw /1000, v raw /10
            ("09:30:00", 10000, 10050, 9950, 10000, 1000, 1000),
            ("09:35:00", 10000, 10300, 9900, 10200, 2000, 2040),   # r=+0.02, high vol/amt
            ("09:55:00", 10200, 10250, 10000, 10098, 1000, 1010),  # r=-0.01
            ("11:00:00", 10098, 15500, 10098, 15147, 500, 757),    # 跳跃区间外 r=+0.50!
            ("14:35:00", 15147, 15600, 15000, 15450, 3000, 4635),  # r=+0.02, big amt/vol
            ("14:55:00", 15450, 15500, 15200, 15295, 1000, 1530),  # r≈-0.01
        ]
        pl.DataFrame(
            {
                "market": ["SH"] * len(bars),
                "code": ["600001"] * len(bars),
                "date": [f"2025-10-10 {b[0]}" for b in bars],
                "open": [b[1] for b in bars],
                "high": [b[2] for b in bars],
                "low": [b[3] for b in bars],
                "close": [b[4] for b in bars],
                "volume": [b[5] for b in bars],
                "amount": [b[6] for b in bars],
            }
        ).write_parquet(path)

    def test_all_filters_aggs_and_skip_interval_no_leak(self) -> None:
        from research.core.data_loader import QuantDataLoader

        skip_sess = SessionSpec("open_close", (TimeWindow("09:31", "10:00"), TimeWindow("14:30", "15:00")))
        specs = (
            IntradayFeatureSpec("f_all_vwap", SESSION_ALL_DAY, FILTER_ALL, AggSpec("vwap", "vwap")),
            IntradayFeatureSpec("f_all_amt_sum", SESSION_ALL_DAY, FILTER_ALL, AggSpec("amt_sum", "amt_sum")),
            IntradayFeatureSpec("f_up_amt_ratio", SESSION_ALL_DAY, BarFilterSpec("up", "up", 0.0), AggSpec("ar", "amt_ratio")),
            IntradayFeatureSpec("f_down_vol_ratio", SESSION_ALL_DAY, BarFilterSpec("dn", "down", 0.0), AggSpec("vr", "vol_ratio")),
            IntradayFeatureSpec("f_big_amt_cnt", SESSION_ALL_DAY, BarFilterSpec("ba", "big_amt", 1.2), AggSpec("bc", "bar_count")),
            IntradayFeatureSpec("f_small_amt_cnt", SESSION_ALL_DAY, BarFilterSpec("sa", "small_amt", 0.8), AggSpec("sc", "bar_count")),
            IntradayFeatureSpec("f_high_vol_cnt", SESSION_ALL_DAY, BarFilterSpec("hv", "high_vol", 1.2), AggSpec("hc", "bar_count")),
            IntradayFeatureSpec("f_low_vol_cnt", SESSION_ALL_DAY, BarFilterSpec("lv", "low_vol", 0.8), AggSpec("lc", "bar_count")),
            IntradayFeatureSpec("f_above_vwap_cnt", SESSION_ALL_DAY, BarFilterSpec("av", "above_vwap", 0.0), AggSpec("ac", "bar_count")),
            IntradayFeatureSpec("f_below_vwap_cnt", SESSION_ALL_DAY, BarFilterSpec("bv", "below_vwap", 0.0), AggSpec("bc2", "bar_count")),
            IntradayFeatureSpec("f_skip_ret_cum", skip_sess, FILTER_ALL, AggSpec("rc", "ret_cum")),
            IntradayFeatureSpec("f_all_ret_vol", SESSION_ALL_DAY, FILTER_ALL, AggSpec("rv", "ret_vol")),
            IntradayFeatureSpec("f_all_ret_skew", SESSION_ALL_DAY, FILTER_ALL, AggSpec("rs", "ret_skew")),
            IntradayFeatureSpec("f_all_dvr", SESSION_ALL_DAY, FILTER_ALL, AggSpec("dv", "down_vol_ratio")),
            IntradayFeatureSpec("f_all_pvc", SESSION_ALL_DAY, FILTER_ALL, AggSpec("pv", "pv_corr")),
            IntradayFeatureSpec("f_all_ppos", SESSION_ALL_DAY, FILTER_ALL, AggSpec("pp", "price_pos_mean")),
            IntradayFeatureSpec("f_all_vbias", SESSION_ALL_DAY, FILTER_ALL, AggSpec("vb", "vwap_bias_mean")),
            IntradayFeatureSpec("f_open_amt_ratio", SESSION_OPEN30, FILTER_ALL, AggSpec("oar", "amt_ratio")),
            IntradayFeatureSpec("f_close_ret_cum", SESSION_CLOSE30, FILTER_ALL, AggSpec("crc", "ret_cum")),
        )

        with tempfile.TemporaryDirectory() as tmp:
            min_dir = Path(tmp) / "min_k"
            min_dir.mkdir()
            self._write_bars(min_dir / "min_k_2025-10_SH.parquet")
            loader = QuantDataLoader(data_root=tmp)
            df = loader.aggregate_intraday_features(
                "2025-10-01",
                "2025-10-31",
                markets=("SH",),
                exclude_0930=True,
                warmup_days=0,
                symbols=["600001.SH"],
                feature_specs=specs,
            )
            self.assertEqual(df.height, 1)
            row = df.to_dicts()[0]

            # 手工核验 exclude_0930=True 后剩余 5 条 bar
            # r = [+0.02, -0.01, +0.50, +0.02, -0.01]
            # 跳跃区间不含 11:00 (+50%)，几何累乘应接近 (1+0.02)*(1-0.01)*(1+0.02)*(1-0.01) - 1 ≈ +0.0199
            expected_skip_ret = (
                (10200 / 10000) * (10098 / 10200) * (15450 / 15147) * (15295 / 15450) - 1.0
            )
            self.assertAlmostEqual(float(row["f_skip_ret_cum"]), expected_skip_ret, places=10)
            self.assertLess(abs(float(row["f_skip_ret_cum"])), 0.05)

            self.assertAlmostEqual(float(row["f_all_amt_sum"]), 2040 + 1010 + 757 + 4635 + 1530, places=6)
            # avg_a = 9972 / 5 = 1994.4 -> >=2393.28: {4635} (1); <=1595.52: {1010, 757, 1530} (3)
            self.assertEqual(float(row["f_big_amt_cnt"]), 1.0)
            self.assertEqual(float(row["f_small_amt_cnt"]), 3.0)
            # avg_v = 750 / 5 = 150.0 -> >=180: {200, 300} (2); <=120: {100, 50, 100} (3)
            self.assertEqual(float(row["f_high_vol_cnt"]), 2.0)
            self.assertEqual(float(row["f_low_vol_cnt"]), 3.0)
            # _day_vwap = 9972 / 750 = 13.296 -> c > vwap: 3 bars; c < vwap: 2 bars
            self.assertEqual(float(row["f_above_vwap_cnt"]), 3.0)
            self.assertEqual(float(row["f_below_vwap_cnt"]), 2.0)
            self.assertAlmostEqual(float(row["f_all_ppos"]), (
                ((10.2 - 9.9) + (10.098 - 9.9) + (15.147 - 9.9) + (15.450 - 9.9) + (15.295 - 9.9))
                / 5.0
                / (15.6 - 9.9)
            ), places=10)
            self.assertGreater(float(row["f_all_dvr"]), 0.0)
            self.assertLess(float(row["f_all_dvr"]), 1.0)
            self.assertTrue(all(math.isfinite(float(row[s.col_name])) for s in specs))

    def test_explicit_intra_specs_sql_and_duckdb(self) -> None:
        from research.core.data_loader import QuantDataLoader
        from research.core.intraday_engine import intra_call_to_spec

        specs = (
            *DEFAULT_MINK_V1_SPECS,
            intra_call_to_spec("intra_ret", "open30", "all"),
            intra_call_to_spec("intra_ret", "all_day", "big_amt_15"),
            intra_call_to_spec("intra_ret", "all_day", "small_amt_05"),
            intra_call_to_spec("intra_amt_ratio", "all_day", "big_amt_15"),
            intra_call_to_spec("intra_amt_ratio", "all_day", "up"),
            intra_call_to_spec("intra_amt_ratio", "all_day", "above_vwap"),
            intra_call_to_spec("intra_price_pos", "all_day", "all"),
            intra_call_to_spec("intra_pv_corr", "all_day", "big_amt_15"),
        )
        sql = compile_intraday_sql(
            specs,
            chunk_files=["/tmp/min_k_2025-10_SH.parquet"],
            markets=("SH",),
            load_start=date(2025, 10, 1),
            end_dt=date(2025, 10, 31),
        )
        for token in ("_day_avg_a", "_day_vwap", "_day_high", "_day_low"):
            self.assertIn(token, sql)

        with tempfile.TemporaryDirectory() as tmp:
            min_dir = Path(tmp) / "min_k"
            min_dir.mkdir()
            self._write_bars(min_dir / "min_k_2025-10_SH.parquet")
            loader = QuantDataLoader(data_root=tmp)
            df = loader.aggregate_intraday_features(
                "2025-10-01",
                "2025-10-31",
                markets=("SH",),
                exclude_0930=True,
                warmup_days=0,
                symbols=["600001.SH"],
                feature_specs=specs,
                chunk_months=1,
            )
            self.assertEqual(df.height, 1)
            self.assertEqual(len(df.columns), 18)  # symbol, dt + 16 features
            row = df.to_dicts()[0]
            # 合成样本中 big_amt(1.5x) 仅命中 1 条 bar，corr 返回 NaN/None 属预期；其余 15 列必须全部有限
            for s in specs:
                val = row[s.col_name]
                if s.col_name.endswith("intra_pv_corr__all_day__big_amt_15"):
                    continue
                self.assertIsNotNone(val, f"Unexpected NULL for {s.col_name}")
                self.assertTrue(math.isfinite(float(val)), f"{s.col_name}={val!r}")

    def test_close_vwap_bias_and_raw_chunk_iterator(self) -> None:
        from research.core.data_loader import QuantDataLoader
        from research.core.intraday_engine import intra_call_to_spec

        with tempfile.TemporaryDirectory() as tmp:
            min_dir = Path(tmp) / "min_k"
            min_dir.mkdir()
            self._write_bars(min_dir / "min_k_2025-10_SH.parquet")
            loader = QuantDataLoader(data_root=tmp)

            chunks = list(
                loader.iter_min_k_raw_chunks(
                    start_date="2025-10-01",
                    end_date="2025-10-31",
                    markets=("SH",),
                    exclude_0930=True,
                    warmup_days=0,
                    symbols=["600001.SH"],
                    need_hl=True,
                )
            )
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].height, 5)

            spec = intra_call_to_spec("intra_vwap_bias", "all_day", "all")
            df = loader.aggregate_intraday_features(
                "2025-10-01",
                "2025-10-31",
                markets=("SH",),
                exclude_0930=True,
                warmup_days=0,
                symbols=["600001.SH"],
                feature_specs=(spec,),
            )
            self.assertEqual(df.height, 1)
            expected_bias = 15.295 / (9972.0 / 750.0) - 1.0
            self.assertAlmostEqual(float(df.get_column(spec.col_name)[0]), expected_bias, places=10)


if __name__ == "__main__":
    unittest.main()
