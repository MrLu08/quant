"""Batch 1A 单元测试：DSL 解析、AST 四道拦截与查重、Polars 编译及 26 算子防前视校验。"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestAutoFactorDSLGuard(unittest.TestCase):
    """纯标准库测试（无 Polars 环境亦可直接运行）。"""

    def test_valid_formula_and_prompt_reference(self) -> None:
        from research.auto_factor.formula_miner import (
            OPERATOR_SPECS,
            format_dsl_prompt_reference,
            parse_dsl,
            validate_formula,
        )

        self.assertEqual(len(OPERATOR_SPECS), 26)
        ref_daily = format_dsl_prompt_reference(allow_min_k=False)
        self.assertIn("adj_close", ref_daily)
        self.assertNotIn("intra_pv_corr", ref_daily)
        ref_mink = format_dsl_prompt_reference(allow_min_k=True)
        self.assertIn("intra_pv_corr", ref_mink)
        self.assertIn("Max AST depth <= 5, max AST nodes <= 15", ref_mink)
        ref_v21 = format_dsl_prompt_reference(allow_min_k=False, max_depth=7, max_nodes=20)
        self.assertIn("Max AST depth <= 7, max AST nodes <= 20", ref_v21)

        expr = "cs_rank(safe_div(sub(adj_close, ts_mean(adj_close, 20)), ts_std(adj_close, 20)))"
        res = validate_formula(expr, max_depth=5, max_nodes=15)
        self.assertTrue(res.ok, res.reason)
        self.assertLessEqual(res.depth, 5)
        self.assertLessEqual(res.size, 15)
        node = parse_dsl(expr)
        self.assertEqual(node.name, "cs_rank")

    def test_reject_forbidden_lookahead_and_min_k_toggle(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        r_fwd = validate_formula("cs_rank(fwd_ret_5d)")
        self.assertFalse(r_fwd.ok)
        self.assertIn("Forbidden", r_fwd.reason)

        r_mink_off = validate_formula("neg(ts_mean(intra_pv_corr, 20))", allow_min_k=False)
        self.assertFalse(r_mink_off.ok)
        self.assertIn("min_k", r_mink_off.reason)

        r_mink_on = validate_formula("neg(ts_mean(intra_pv_corr, 20))", allow_min_k=True)
        self.assertTrue(r_mink_on.ok, r_mink_on.reason)

    def test_reject_complexity_bounds_and_bad_syntax(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        # 深度超过 5: cs_rank -> neg -> abs -> safe_log1p -> ts_mean -> ts_delta -> adj_close (depth=7)
        deep = "cs_rank(neg(abs(safe_log1p(ts_mean(ts_delta(adj_close, 5), 10)))))"
        r_deep = validate_formula(deep, max_depth=5, max_nodes=15)
        self.assertFalse(r_deep.ok)
        self.assertIn("depth", r_deep.reason)

        # 节点数超过 15 (depth=5, size=17)
        wide = (
            "add(add(add(abs(ret_1d), neg(ret_1d)), add(overnight_ret, intraday_ret)), "
            "add(add(ret_1d, overnight_ret), add(intraday_ret, ret_1d)))"
        )
        r_wide = validate_formula(wide, max_depth=5, max_nodes=15)
        self.assertFalse(r_wide.ok)
        self.assertIn("node count", r_wide.reason)

        # 非法窗口 / 幂次 / 关键字参数 / 属性调用
        self.assertFalse(validate_formula("ts_mean(adj_close, 17)").ok)
        self.assertFalse(validate_formula("signed_pow(ret_1d, 3.0)").ok)
        self.assertFalse(validate_formula("ts_mean(adj_close, d=20)").ok)
        self.assertFalse(validate_formula("adj_close + volume").ok)
        self.assertFalse(validate_formula("ts_mean(1.0, 20)").ok)

    def test_reject_incompatible_dimensions_and_redundancy(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        for bad in (
            "add(adj_close, volume)",
            "sub(adj_close, ret_1d)",
            "add(adj_close, clv)",
            "sub(amount, ret_1d)",
            "cs_rank(cs_rank(ret_1d))",
            "cs_rank(cs_zscore(ret_1d))",
            "cs_zscore(cs_zscore(ret_1d))",
            "abs(abs(ret_1d))",
            "neg(neg(ret_1d))",
            "sub(adj_close, adj_close)",
            "safe_div(amount, amount)",
            "ts_corr(adj_close, adj_close, 20)",
        ):
            res = validate_formula(bad)
            self.assertFalse(res.ok, f"Expected failure for {bad!r}")

        # 合理量纲组合应放行
        for good in (
            "sub(adj_close, ts_mean(adj_close, 20))",
            "safe_div(sub(adj_close, ts_mean(adj_close, 20)), ts_std(adj_close, 20))",
            "add(ret_1d, overnight_ret)",
            "sub(cs_rank(ret_1d), 0.5)",
        ):
            res = validate_formula(good)
            self.assertTrue(res.ok, f"Expected ok for {good!r}, got {res.reason}")

    def test_structural_skeleton_jaccard_dedup(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        base = "cs_rank(ts_mean(ret_1d, 20))"
        # 仅改窗口 20 -> 10 应判为高度同构并拦截
        same_skel = "cs_rank(ts_mean(ret_1d, 10))"
        r_dup = validate_formula(same_skel, existing_exprs=[base], max_similarity=0.75)
        self.assertFalse(r_dup.ok)
        self.assertGreaterEqual(r_dup.max_similarity, 0.99)

        # 交换律算子顺序调换也应识别同构
        comm_a = "cs_rank(ts_corr(adj_close, volume, 20))"
        comm_b = "cs_rank(ts_corr(volume, adj_close, 10))"
        r_comm = validate_formula(comm_b, existing_exprs=[comm_a], max_similarity=0.75)
        self.assertFalse(r_comm.ok)
        self.assertGreaterEqual(r_comm.max_similarity, 0.99)

        # 不同逻辑应放行
        diff = "neg(ts_std(intraday_ret, 20))"
        r_ok = validate_formula(diff, existing_exprs=[base], max_similarity=0.75)
        self.assertTrue(r_ok.ok, r_ok.reason)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for compiler & lookahead tests")
class TestAutoFactorCompilerAndLookahead(unittest.TestCase):
    """Polars 编译与防前视单测。"""

    def test_all_26_operators_compile_and_pass_lookahead(self) -> None:
        import numpy as np
        import polars as pl

        from research.auto_factor.common.lookahead_guard import check_no_lookahead
        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch

        test_formulas = {
            "f_add": "add(ret_1d, overnight_ret)",
            "f_sub": "sub(adj_close, ts_mean(adj_close, 10))",
            "f_mul": "mul(ret_1d, clv)",
            "f_div": "safe_div(sub(adj_close, ts_mean(adj_close, 20)), ts_std(adj_close, 20))",
            "f_neg": "neg(ret_1d)",
            "f_abs": "abs(intraday_ret)",
            "f_log1p": "safe_log1p(amount)",
            "f_pow_half": "signed_pow(ret_1d, 0.5)",
            "f_pow_sq": "signed_pow(clv, 2.0)",
            "f_ts_mean": "ts_mean(ret_1d, 10)",
            "f_ts_std": "ts_std(ret_1d, 10)",
            "f_ts_sum": "ts_sum(amount, 5)",
            "f_ts_min": "ts_min(adj_low, 10)",
            "f_ts_max": "ts_max(adj_high, 10)",
            "f_ts_delta": "ts_delta(adj_close, 5)",
            "f_ts_pct_chg": "ts_pct_chg(adj_close, 20)",
            "f_ts_rank": "ts_rank(adj_close, 20)",
            "f_ts_zscore": "ts_zscore(amount, 20)",
            "f_ts_decay": "ts_decay_linear(ret_1d, 5)",
            "f_ts_corr": "ts_corr(adj_close, volume, 20)",
            "f_ts_cov": "ts_cov(ret_1d, intra_pv_corr, 20)",
            "f_ts_skew": "ts_skew(ret_1d, 20)",
            "f_ts_argmax": "ts_argmax(adj_high, 10)",
            "f_ts_argmin": "ts_argmin(adj_low, 10)",
            "f_ts_ema": "ts_ema(ret_1d, 10)",
            "f_cs_rank": "cs_rank(ret_1d)",
            "f_cs_zscore": "cs_zscore(intra_vwap_bias)",
            # 交叉嵌套：先截面后时序 & 先时序后截面
            "f_nested_ts_in_cs": "cs_rank(ts_zscore(amount, 20))",
            "f_nested_cs_in_ts": "ts_mean(cs_rank(ret_1d), 10)",
        }

        def _run(df: pl.DataFrame) -> pl.DataFrame:
            return compile_and_eval_batch(df, test_formulas, allow_min_k=True)

        report = check_no_lookahead(_run, list(test_formulas.keys()), include_min_k=True)
        self.assertTrue(report.ok, f"Lookahead failed: {report.failed_cols} -> {report.max_abs_diff_by_col}")

        from research.auto_factor.common.lookahead_guard import build_synthetic_ohlcv_panel

        panel, _ = build_synthetic_ohlcv_panel(include_min_k=True)
        out = _run(panel)
        for col in test_formulas:
            arr = out.get_column(col).to_numpy().astype(float)
            self.assertTrue(np.any(np.isfinite(arr)), f"Column {col} has no finite values")
            self.assertFalse(np.any(np.isinf(arr)), f"Column {col} contains inf")

    def test_numerical_spot_checks(self) -> None:
        from datetime import date, timedelta
        import numpy as np
        import polars as pl

        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch

        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(5)]
        df = pl.DataFrame(
            {
                "symbol": ["000001.SZ"] * 5 + ["000002.SZ"] * 5,
                "dt": dates * 2,
                "adj_open": [10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 20.0],
                "adj_high": [11.0, 12.0, 15.0, 13.0, 12.0, 22.0, 21.0, 20.0, 25.0, 24.0],
                "adj_low": [9.0, 8.0, 10.0, 7.0, 11.0, 18.0, 17.0, 19.0, 20.0, 16.0],
                "adj_close": [10.0, 11.0, 14.0, 12.0, 12.0, 20.0, 19.0, 20.0, 24.0, 20.0],
                "volume": [100.0, 200.0, 0.0, 300.0, 400.0] * 2,
                "amount": [1000.0] * 10,
                "amt_ma20": [1000.0] * 10,
                "ret_1d": [0.0, 0.1, 0.2, 0.3, 0.4, 0.0, -0.1, 0.0, 0.2, -0.1],
            }
        )
        out = compile_and_eval_batch(
            df,
            {
                "div_zero": "safe_div(amount, volume)",
                "decay3": "ts_decay_linear(adj_close, 3)",
                "argmax3": "ts_argmax(adj_high, 3)",
                "argmin3": "ts_argmin(adj_low, 3)",
                "cs_r": "cs_rank(adj_close)",
            },
            allow_min_k=False,
        ).filter(pl.col("symbol") == "000001.SZ").sort("dt")

        # volume[2] == 0.0 -> safe_div returns None
        self.assertIsNone(out.get_column("div_zero").to_list()[2])
        # decay3 at idx=2: (1*10 + 2*11 + 3*14)/6 = 74/6
        np.testing.assert_allclose(out.get_column("decay3").to_list()[2], 74.0 / 6.0, atol=1e-12)
        # argmax3 at idx=2: window [11, 12, 15], max=15 is most recent -> 1.0; at idx=3: [12, 15, 13], max=15 is 1 ago -> 0.5
        np.testing.assert_allclose(out.get_column("argmax3").to_list()[2], 1.0, atol=1e-12)
        np.testing.assert_allclose(out.get_column("argmax3").to_list()[3], 0.5, atol=1e-12)
        # argmin3 at idx=3: window [8, 10, 7], min=7 is most recent -> 1.0
        np.testing.assert_allclose(out.get_column("argmin3").to_list()[3], 1.0, atol=1e-12)
        # cs_rank: 000001.SZ always < 000002.SZ -> rank 1 / 2 = 0.5
        np.testing.assert_allclose(out.get_column("cs_r").to_list()[-1], 0.5, atol=1e-12)

    def test_lookahead_guard_catches_leaky_function(self) -> None:
        import polars as pl

        from research.auto_factor.common.lookahead_guard import check_no_lookahead

        def leaky_fn(df: pl.DataFrame) -> pl.DataFrame:
            return df.sort(["symbol", "dt"]).with_columns(
                (pl.col("adj_close").shift(-1).over("symbol") / pl.col("adj_close") - 1.0).alias("bad_col")
            )

        report = check_no_lookahead(leaky_fn, ["bad_col"], include_min_k=False)
        self.assertFalse(report.ok)
        self.assertEqual(report.failed_cols, ("bad_col",))


if __name__ == "__main__":
    unittest.main()
