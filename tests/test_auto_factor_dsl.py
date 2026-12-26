"""统一 v3 DSL 单元测试：6 原始列、42 算子、140 合法日内格点、AST 防退化与 Polars 编译防前视。"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestAutoFactorDSLGuard(unittest.TestCase):
    """纯标准库测试（跨平台通用）。"""

    def test_unified_specs_and_prompt_reference(self) -> None:
        from research.auto_factor.formula_miner import (
            FIELD_SPECS,
            INTRA_OP_NAMES,
            OPERATOR_SPECS,
            enumerate_valid_intra_calls,
            format_dsl_prompt_reference,
            get_allowed_ops,
            parse_dsl,
            validate_formula,
        )

        self.assertEqual(
            set(FIELD_SPECS.keys()),
            {
                "adj_open",
                "adj_high",
                "adj_low",
                "adj_close",
                "volume",
                "amount",
                "turn",
                "circ_mv",
                "buy_value",
                "sell_value",
            },
        )
        self.assertEqual(len(OPERATOR_SPECS), 42)
        self.assertEqual(len(INTRA_OP_NAMES), 8)
        self.assertEqual(len(get_allowed_ops(allow_min_k=False)), 34)
        self.assertEqual(len(get_allowed_ops(allow_min_k=True)), 42)
        self.assertEqual(len(enumerate_valid_intra_calls()), 140)

        ref_daily = format_dsl_prompt_reference(allow_min_k=False)
        self.assertIn("adj_close", ref_daily)
        self.assertNotIn("intra_pv_corr", ref_daily)
        self.assertIn("rel_diff", ref_daily)
        self.assertIn("bar_pos", ref_daily)
        self.assertIn("{1, 3, 5, 10, 20, 40, 60}", ref_daily)

        ref_mink = format_dsl_prompt_reference(allow_min_k=True)
        self.assertIn("intra_pv_corr", ref_mink)
        self.assertIn("open30", ref_mink)
        self.assertIn("big_amt_15", ref_mink)
        self.assertIn("Max AST depth <= 7, max AST nodes <= 20", ref_mink)
        self.assertIn("log_circ_mv", ref_mink)
        self.assertIn("buy_value", ref_mink)
        self.assertIn("sell_value", ref_mink)
        self.assertIn("turn", ref_mink)
        self.assertIn("zero-crossing/signed", ref_mink)

        expr = "cs_rank(safe_div(sub(adj_close, ts_mean(adj_close, 20)), ts_std(adj_close, 20)))"
        res = validate_formula(expr)
        self.assertTrue(res.ok, res.reason)
        node = parse_dsl(expr)
        self.assertEqual(node.name, "cs_rank")

    def test_legacy_pseudo_fields_removed_and_lookahead_blocked(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        r_fwd = validate_formula("cs_rank(fwd_ret_5d)")
        self.assertFalse(r_fwd.ok)
        self.assertIn("Forbidden", r_fwd.reason)

        for legacy in ("amt_ma20", "ret_1d", "overnight_ret", "intraday_ret", "clv", "open30_ret", "tail30_ret", "big_amt_ret"):
            res = validate_formula(legacy, allow_min_k=True)
            self.assertFalse(res.ok, f"Legacy field {legacy!r} should be rejected")

        # intra_* 算子在 allow_min_k=False 时必须拒绝，True 时支持裸用
        self.assertFalse(validate_formula("neg(intra_ret(close30, all))", allow_min_k=False).ok)
        self.assertTrue(validate_formula("neg(intra_ret(close30, all))", allow_min_k=True).ok)
        self.assertTrue(validate_formula("intra_ret(close30, all)", allow_min_k=True).ok)

    def test_reject_degenerate_intra_and_constant_misuse(self) -> None:
        from research.auto_factor.formula_miner import parse_dsl, validate_formula

        for bad in (
            "intra_amt_ratio(all_day, all)",
            "intra_vwap_bias(all_day, up)",
            "intra_down_vol_ratio(all_day, up)",
            "intra_down_vol_ratio(all_day, down)",
            "intra_ret_skew(open30, all)",
            "intra_ret_skew(all_day, big_amt_15)",
            "intra_ret_vol(open30, big_amt_15)",
            "intra_pv_corr(close30, up)",
            "intra_ret(close30, above_vwap)",
            "intra_ret(pm, above_vwap)",
            "intra_ret(open30, small_amt_05)",
            "intra_price_pos(open30, above_vwap)",
            "intra_ret('open30', all)",
            # 常数项误用拦截
            "ts_corr(adj_close, 0.98, 20)",
            "ts_beta(adj_close, 1, 20)",
            "cs_neutralize(adj_close, 1)",
            "rel_diff(adj_close, 1)",
            "bar_pos(adj_close, 10, 5)",
            "mask_pos(1, adj_close)",
            "ts_mean(1.0, 20)",
        ):
            res = validate_formula(bad, allow_min_k=True)
            self.assertFalse(res.ok, f"Expected failure for {bad!r}")

        # 合法新写法放行
        for good in (
            "ts_pct_chg(adj_close, 1)",
            "ts_pct_chg(amount, 1)",
            "ts_pct_chg(circ_mv, 20)",
            "safe_div(sub(buy_value, sell_value), circ_mv)",
            "safe_div(turn, ts_mean(turn, 20))",
            "rel_diff(adj_close, adj_open)",
            "rel_diff(adj_open, ts_lag(adj_close, 1))",
            "bar_pos(adj_close, adj_high, adj_low)",
            "bar_pos(adj_close, ts_max(adj_high, 20), ts_min(adj_low, 20))",
            "intra_amt_ratio(pm, above_vwap)",
            "intra_amt_ratio(open30, small_amt_05)",
            "sub(intra_ret(all_day, big_amt_15), intra_ret(all_day, small_amt_05))",
            "ts_beta(ts_pct_chg(adj_close, 1), intra_pv_corr(all_day, big_amt_15), 20)",
        ):
            res = validate_formula(good, allow_min_k=True)
            self.assertTrue(res.ok, f"Expected ok for {good!r}, got {res.reason}")

        # 复杂度与非法语法
        deep = "cs_rank(neg(abs(safe_log1p(ts_mean(ts_delta(adj_close, 5), 10)))))"
        self.assertFalse(validate_formula(deep, max_depth=5, max_nodes=15).ok)
        self.assertFalse(validate_formula("ts_mean(adj_close, 17)").ok)
        self.assertFalse(validate_formula("signed_pow(adj_close, 3.0)").ok)
        self.assertFalse(validate_formula("ts_mean(adj_close, d=20)").ok)
        self.assertFalse(validate_formula("adj_close + volume").ok)

        # 双层同算子直接嵌套在 validate_formula 拦截
        for nested in (
            "ts_mean(ts_mean(adj_close, 5), 5)",
            "ts_ema(ts_ema(adj_close, 5), 10)",
            "ts_median(ts_median(adj_close, 5), 5)",
            "ts_lag(ts_lag(adj_close, 1), 3)",
        ):
            self.assertFalse(validate_formula(nested).ok, nested)
            self.assertIsNotNone(parse_dsl(nested))

    def test_dimensions_redundancy_and_jaccard_dedup(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        for bad in (
            "add(adj_close, volume)",
            "sub(adj_close, ts_pct_chg(adj_close, 1))",
            "add(adj_close, bar_pos(adj_close, adj_high, adj_low))",
            "cs_rank(cs_rank(adj_close))",
            "cs_rank(cs_zscore(adj_close))",
            "abs(abs(adj_close))",
            "neg(neg(adj_close))",
            "sub(adj_close, adj_close)",
            "safe_div(amount, amount)",
            "rel_diff(adj_close, adj_close)",
            "rel_diff(adj_close, amount)",
            "bar_pos(adj_close, adj_high, adj_high)",
            "bar_pos(adj_close, amount, adj_low)",
            "ts_corr(adj_close, adj_close, 20)",
            "ts_pct_chg(rel_diff(adj_close, adj_open), 10)",
            "ts_pct_chg(sub(buy_value, sell_value), 5)",
            "ts_pct_chg(ts_delta(amount, 5), 5)",
            "ts_pct_chg(neg(circ_mv), 5)",
            "add(safe_div(adj_close, volume), bar_pos(adj_close, adj_high, adj_low))",
            "cs_neutralize(adj_close, adj_close)",
            "ts_beta(adj_close, adj_close, 20)",
            "ts_lag(adj_close, 60)",
        ):
            self.assertFalse(validate_formula(bad, allow_min_k=True).ok, f"Expected failure for {bad!r}")

        # 骨架查重：窗口修改拦截，但 intra_* 不同 (sess, filt) 视为不同假说放行
        base = "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 20))"
        same_skel = "cs_rank(ts_mean(ts_pct_chg(adj_close, 5), 10))"
        r_dup = validate_formula(same_skel, existing_exprs=[base], max_similarity=0.75)
        self.assertFalse(r_dup.ok)
        self.assertGreaterEqual(r_dup.max_similarity, 0.99)

    def test_cs_scale_mismatch_guard(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        # 尺子淹没伪融合与 rank/zscore 混加混减必须被拦截
        for bad in (
            "neg(add(intra_ret_vol(all_day, big_amt_15), cs_rank(ts_std(amount, 20))))",
            "neg(add(intra_down_vol_ratio(am, big_amt_15), cs_rank(ts_std(amount, 20))))",
            "sub(cs_rank(adj_close), cs_zscore(volume))",
            "add(ts_mean(cs_rank(adj_close), 5), ts_std(adj_close, 5))",
            "add(abs(cs_rank(amount)), ts_std(amount, 20))",
            "add(neg(abs(cs_zscore(amount))), ts_std(amount, 20))",
        ):
            res = validate_formula(bad, allow_min_k=True)
            self.assertFalse(res.ok, f"Expected scale mismatch rejection for {bad!r}")
            self.assertIn("Scale mismatch", res.reason)

        # 同尺度与常偏移组合必须放行
        for good in (
            "add(cs_rank(amount), cs_rank(volume))",
            "sub(cs_rank(amount), 0.5)",
            "add(ts_mean(cs_rank(amount), 20), cs_rank(volume))",
            "add(cs_rank(ts_pct_chg(adj_close, 1)), ts_rank(volume, 20))",
            "add(ts_zscore(adj_close, 20), cs_zscore(volume))",
            "neg(abs(cs_zscore(ts_mean(safe_div(sub(buy_value, sell_value), circ_mv), 20))))",
            "add(neg(abs(cs_zscore(amount))), cs_zscore(volume))",
        ):
            res = validate_formula(good, allow_min_k=True)
            self.assertTrue(res.ok, f"Expected pass for {good!r}, got {res.reason}")

        intra_a = "neg(intra_ret(open30, all))"
        intra_b = "neg(intra_ret(close30, all))"
        self.assertTrue(validate_formula(intra_b, existing_exprs=[intra_a], allow_min_k=True, max_similarity=0.75).ok)

    def test_price_dimension_hygiene_and_bare_circ_mv_guard(self) -> None:
        from research.auto_factor.formula_miner import validate_formula

        for bad in (
            "neg(cs_rank(ts_decay_linear(mul(adj_low, turn), 40)))",
            "neg(ts_ema(signed_pow(mask_pos(cs_neutralize(intra_ret(am, small_amt_05), adj_high), rel_diff(adj_close, adj_low)), 0.5), 60))",
            "cs_rank(adj_close)",
            "ts_mean(adj_close, 20)",
            "neg(circ_mv)",
            "neg(cs_rank(ts_mean(circ_mv, 20)))",
        ):
            res = validate_formula(bad, allow_min_k=True)
            self.assertFalse(res.ok, f"Expected hygiene rejection for {bad!r}")

        for good in (
            "neg(cs_rank(ts_mean(safe_div(mul(adj_low, turn), adj_close), 20)))",
            "neg(cs_rank(ts_mean(safe_div(mul(adj_close, turn), ts_max(adj_high, 20)), 20)))",
            "ts_beta(rel_diff(adj_open, ts_lag(adj_close, 1)), ts_lag(safe_div(mul(amount, intra_amt_ratio(close30, all)), ts_mean(amount, 20)), 1), 20)",
            "ts_pct_chg(circ_mv, 20)",
            "safe_div(sub(buy_value, sell_value), circ_mv)",
            "ts_std(circ_mv, 20)",
        ):
            res = validate_formula(good, allow_min_k=True)
            self.assertTrue(res.ok, f"Expected hygiene pass for {good!r}, got {res.reason}")

    def test_v31_regressions_signed_pct_chg_log1p_price_and_turn_identity(self) -> None:
        from research.auto_factor.formula_miner import parse_dsl, validate_formula
        from research.auto_factor.formula_miner.pruner import format_dsl, simplify_ast

        # 1) 递归防穿零：阻止 simplify_ast 将 add(a, neg(b)) 变成 sub(a, b) 后往返崩溃
        for bad in (
            "ts_pct_chg(add(amount, neg(sell_value)), 5)",
            "ts_pct_chg(ts_mean(sub(buy_value, sell_value), 5), 5)",
            "ts_pct_chg(safe_log1p(sub(amount, sell_value)), 5)",
            # 2) safe_log1p(PRICE) 保留 PRICE 量纲，拦截绝对股价伪装
            "safe_log1p(adj_close)",
            "cs_rank(safe_log1p(adj_close))",
            "neg(safe_log1p(adj_close))",
            # 3) safe_div(amount, circ_mv) 与 turn/100 代数恒等
            "safe_div(amount, circ_mv)",
            "neg(cs_rank(ts_std(safe_div(amount, circ_mv), 20)))",
        ):
            res = validate_formula(bad, allow_min_k=True)
            self.assertFalse(res.ok, f"Expected rejection for {bad!r}")

        # 合法对照必须放行且 simplify_ast 后可重新 parse_dsl
        for good in (
            "ts_pct_chg(add(buy_value, sell_value), 5)",
            "safe_log1p(amount)",
            "safe_div(buy_value, circ_mv)",
            "safe_div(amount, ts_mean(circ_mv, 20))",
            "mask_pos(ts_pct_chg(adj_close, 1), rel_diff(adj_close, adj_open))",
            "mask_pos(sub(buy_value, sell_value), rel_diff(adj_close, adj_open))",
            "mask_pos(intra_pv_corr(all_day, all), intra_ret(close30, all))",
        ):
            res = validate_formula(good, allow_min_k=True)
            self.assertTrue(res.ok, f"Expected pass for {good!r}, got {res.reason}")
            simp = format_dsl(simplify_ast(parse_dsl(good, allow_min_k=True)))
            self.assertIsNotNone(parse_dsl(simp, allow_min_k=True), f"Round-trip failed for {good!r} -> {simp!r}")

        # 4) mask_pos 恒非负条件退化拦截
        for bad_mask in (
            "mask_pos(amount, ts_pct_chg(adj_close, 1))",
            "mask_pos(abs(rel_diff(adj_close, adj_open)), ts_pct_chg(adj_close, 1))",
            "mask_pos(cs_rank(volume), ts_pct_chg(adj_close, 1))",
            "mask_pos(intra_ret_vol(all_day, all), intra_ret(close30, all))",
        ):
            res = validate_formula(bad_mask, allow_min_k=True)
            self.assertFalse(res.ok, f"Expected mask_pos signed guard rejection for {bad_mask!r}")
            self.assertIn("mask_pos", res.reason)

        from research.auto_factor.formula_miner import format_dsl_prompt_reference

        ref_txt = format_dsl_prompt_reference(allow_min_k=True)
        self.assertIn("neg(abs(cs_zscore(", ref_txt)
        self.assertIn("always non-negative expressions as the condition", ref_txt)
        self.assertIn("INV_PRICE", ref_txt)

    def test_volume_amount_split_and_inv_price_hygiene(self) -> None:
        from research.auto_factor.formula_miner import validate_formula
        from research.auto_factor.formula_miner.dsl import Dimension

        self.assertFalse(hasattr(Dimension, "VOLUME_AMOUNT"))
        self.assertEqual(
            {Dimension.PRICE.value, Dimension.INV_PRICE.value, Dimension.VOLUME.value, Dimension.AMOUNT.value}
            <= {d.value for d in Dimension},
            True,
        )

        # 1) 异单位（股 vs 元）运算及 PRICE / INV_PRICE 截面或根节点输出必须拦截
        for bad in (
            "rel_diff(volume, buy_value)",
            "rel_diff(volume, amount)",
            "sub(buy_value, volume)",
            "add(volume, amount)",
            "bar_pos(volume, amount, sell_value)",
            "safe_div(volume, amount)",
            "safe_div(volume, buy_value)",
            "cs_rank(safe_div(volume, amount))",
            "cs_rank(safe_div(amount, volume))",
            "ts_median(safe_div(circ_mv, volume), 3)",
            "safe_log1p(safe_div(volume, amount))",
            "mul(safe_div(volume, amount), turn)",
            "ts_beta(volume, amount, 20)",
        ):
            res = validate_formula(bad, allow_min_k=True)
            self.assertFalse(res.ok, f"Expected rejection for {bad!r}")

        # 2) 同单位运算及归一化后的量纲推导必须放行
        for good in (
            "rel_diff(buy_value, sell_value)",
            "rel_diff(volume, ts_lag(volume, 1))",
            "ts_pct_chg(volume, 5)",
            "ts_pct_chg(buy_value, 5)",
            "safe_div(buy_value, circ_mv)",
            "safe_div(volume, ts_mean(volume, 20))",
            "cs_rank(ts_mean(safe_div(abs(ts_pct_chg(adj_close, 1)), amount), 20))",
            "ts_pct_chg(safe_div(amount, volume), 5)",
            "safe_div(mul(adj_close, volume), amount)",
        ):
            res = validate_formula(good, allow_min_k=True)
            self.assertTrue(res.ok, f"Expected pass for {good!r}, got {res.reason}")

        # 3) ts_std 允许二层（Vol-of-Vol），拦截三层及更高连续套娃
        res_2std = validate_formula("neg(ts_std(ts_std(intra_ret_vol(all_day, all), 20), 60))", allow_min_k=True)
        self.assertTrue(res_2std.ok, res_2std.reason)
        res_3std = validate_formula("neg(ts_std(ts_std(ts_std(intra_ret_vol(all_day, all), 20), 20), 20))", allow_min_k=True)
        self.assertFalse(res_3std.ok)
        self.assertIn("triple nesting", res_3std.reason)


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for compiler & lookahead tests")
class TestAutoFactorCompilerAndLookahead(unittest.TestCase):
    """Polars 双引擎编译、新增结构算子、扁平质控与防前视单测。"""

    def test_all_42_operators_compile_and_pass_lookahead(self) -> None:
        import numpy as np
        import polars as pl

        from research.auto_factor.common.lookahead_guard import build_synthetic_ohlcv_panel, check_no_lookahead
        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch

        test_formulas = {
            "f_add": "add(adj_close, adj_open)",
            "f_sub": "sub(adj_close, ts_mean(adj_close, 10))",
            "f_mul": "mul(ts_pct_chg(adj_close, 1), bar_pos(adj_close, adj_high, adj_low))",
            "f_div": "safe_div(sub(adj_close, ts_mean(adj_close, 20)), ts_std(adj_close, 20))",
            "f_neg": "neg(ts_pct_chg(adj_close, 1))",
            "f_abs": "abs(rel_diff(adj_close, adj_open))",
            "f_log1p": "safe_log1p(amount)",
            "f_pow_half": "signed_pow(ts_pct_chg(adj_close, 1), 0.5)",
            "f_pow_sq": "signed_pow(bar_pos(adj_close, adj_high, adj_low), 2.0)",
            "f_mask_pos": "mask_pos(ts_pct_chg(adj_close, 1), rel_diff(adj_close, adj_open))",
            "f_rel_diff": "rel_diff(adj_open, ts_lag(adj_close, 1))",
            "f_bar_pos": "bar_pos(adj_close, adj_high, adj_low)",
            "f_ts_mean": "ts_mean(adj_close, 10)",
            "f_ts_std": "ts_std(adj_close, 10)",
            "f_ts_sum": "ts_sum(amount, 5)",
            "f_ts_min": "ts_min(adj_low, 10)",
            "f_ts_max": "ts_max(adj_high, 10)",
            "f_ts_delta": "ts_delta(adj_close, 5)",
            "f_ts_pct_chg_1": "ts_pct_chg(adj_close, 1)",
            "f_ts_pct_chg_20": "ts_pct_chg(adj_close, 20)",
            "f_ts_lag": "ts_lag(intra_ret(close30, all), 1)",
            "f_ts_rank": "ts_rank(adj_close, 20)",
            "f_ts_zscore": "ts_zscore(amount, 20)",
            "f_ts_decay": "ts_decay_linear(adj_close, 5)",
            "f_ts_median": "ts_median(intra_ret_vol(all_day, all), 10)",
            "f_ts_slope": "ts_slope(safe_div(amount, ts_mean(amount, 20)), 10)",
            "f_ts_corr": "ts_corr(adj_close, volume, 20)",
            "f_ts_cov": "ts_cov(ts_pct_chg(adj_close, 1), intra_pv_corr(all_day, all), 20)",
            "f_ts_beta": "ts_beta(ts_pct_chg(adj_close, 1), intra_pv_corr(all_day, big_amt_15), 20)",
            "f_ts_skew": "ts_skew(ts_pct_chg(adj_close, 1), 20)",
            "f_ts_argmax": "ts_argmax(adj_high, 10)",
            "f_ts_argmin": "ts_argmin(adj_low, 10)",
            "f_ts_ema": "ts_ema(adj_close, 10)",
            "f_cs_rank": "cs_rank(ts_pct_chg(adj_close, 1))",
            "f_cs_zscore": "cs_zscore(intra_vwap_bias(all_day, all))",
            "f_cs_neutralize": "cs_neutralize(intra_ret(close30, all), intra_ret_vol(all_day, all))",
            "f_intra_ret": "intra_ret(open30, all)",
            "f_intra_amt_ratio": "intra_amt_ratio(open30, all)",
            "f_intra_ret_vol": "intra_ret_vol(pm, big_amt_15)",
            "f_intra_ret_skew": "intra_ret_skew(all_day, all)",
            "f_intra_down_vol": "intra_down_vol_ratio(all_day, all)",
            "f_intra_pv_corr": "intra_pv_corr(all_day, big_amt_15)",
            "f_intra_ppos": "intra_price_pos(all_day, all)",
            "f_intra_vwap": "intra_vwap_bias(close30, all)",
            "f_cross": "ts_mean(sub(intra_ret(all_day, big_amt_15), intra_ret(all_day, small_amt_05)), 10)",
            "f_ff_cap": "safe_div(sub(buy_value, sell_value), circ_mv)",
            "f_turn_ratio": "safe_div(turn, ts_mean(turn, 20))",
            "f_cmv_chg": "ts_pct_chg(circ_mv, 20)",
            "f_nested_ts_in_cs": "cs_rank(ts_zscore(amount, 20))",
            "f_nested_cs_in_ts": "ts_mean(cs_rank(ts_pct_chg(adj_close, 1)), 10)",
        }

        def _run(df: pl.DataFrame) -> pl.DataFrame:
            return compile_and_eval_batch(df, test_formulas, allow_min_k=True)

        report = check_no_lookahead(_run, list(test_formulas.keys()), include_min_k=True)
        self.assertTrue(report.ok, f"Lookahead failed: {report.failed_cols} -> {report.max_abs_diff_by_col}")

        panel, _ = build_synthetic_ohlcv_panel(include_min_k=True)
        out = _run(panel)
        for col in test_formulas:
            arr = out.get_column(col).to_numpy().astype(float)
            self.assertTrue(np.any(np.isfinite(arr)), f"Column {col} has no finite values")
            self.assertFalse(np.any(np.isinf(arr)), f"Column {col} contains inf")
        self.assertFalse(any(c.startswith("_dsl_tmp_") for c in out.columns))

    def test_numerical_spot_checks_and_flat_quality_diag(self) -> None:
        from datetime import date, timedelta
        import numpy as np
        import polars as pl

        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch, diagnose_factor_quality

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
                "ret1": "ts_pct_chg(adj_close, 1)",
                "intra_r": "rel_diff(adj_close, adj_open)",
                "overnight_r": "rel_diff(adj_open, ts_lag(adj_close, 1))",
                "clv_expr": "bar_pos(adj_close, adj_high, adj_low)",
            },
            allow_min_k=False,
        ).filter(pl.col("symbol") == "000001.SZ").sort("dt")

        self.assertIsNone(out.get_column("div_zero").to_list()[2])
        np.testing.assert_allclose(out.get_column("decay3").to_list()[2], 74.0 / 6.0, atol=1e-12)
        np.testing.assert_allclose(out.get_column("argmax3").to_list()[2], 1.0, atol=1e-12)
        np.testing.assert_allclose(out.get_column("argmax3").to_list()[3], 0.5, atol=1e-12)
        np.testing.assert_allclose(out.get_column("argmin3").to_list()[3], 1.0, atol=1e-12)
        np.testing.assert_allclose(out.get_column("cs_r").to_list()[-1], 0.5, atol=1e-12)
        # ret1[1] = (11 - 10)/10 = 0.1; intra_r[2] = (14 - 10)/10 = 0.4; overnight_r[2] = (10 - 11)/11
        np.testing.assert_allclose(out.get_column("ret1").to_list()[1], 0.1, atol=1e-12)
        np.testing.assert_allclose(out.get_column("intra_r").to_list()[2], 0.4, atol=1e-12)
        np.testing.assert_allclose(out.get_column("overnight_r").to_list()[2], -1.0 / 11.0, atol=1e-12)
        # clv_expr[2] = (2*14 - 15 - 10) / (15 - 10) = 3 / 5 = 0.6
        np.testing.assert_allclose(out.get_column("clv_expr").to_list()[2], 0.6, atol=1e-12)

        # 扁平输出硬检
        flat_df = df.with_columns(pl.lit(1.0).alias("flat_col"), pl.lit(True).alias("eligible_pool"))
        q_flat = diagnose_factor_quality(flat_df, "flat_col")
        self.assertTrue(q_flat["is_flat"])
        self.assertFalse(q_flat["ok"])

    def test_missing_intra_cache_raises_key_error(self) -> None:
        from research.auto_factor.common.lookahead_guard import build_synthetic_ohlcv_panel
        from research.auto_factor.formula_miner.compiler import compile_and_eval_batch

        base_daily, _ = build_synthetic_ohlcv_panel(n_stocks=6, n_days=30, include_min_k=False)
        formulas = {
            "f_a": "ts_mean(intra_ret(open30, all), 5)",
        }
        with self.assertRaises(KeyError):
            compile_and_eval_batch(base_daily, formulas, allow_min_k=True)


if __name__ == "__main__":
    unittest.main()
