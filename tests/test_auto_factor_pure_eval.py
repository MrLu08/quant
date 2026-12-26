"""Batch 2A 单元测试：v2 配置契约、PIT 申万一级对齐、PIT ST/流通市值还原、T+1 停牌拦截与 10 分组/8 周期纯净裸测。"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestAutoFactorPureEvalStdlib(unittest.TestCase):
    """纯标准库配置契约校验（跨平台通用）。"""

    def test_v3_unified_config_schema(self) -> None:
        cfg_path = REPO_ROOT / "research" / "configs" / "auto_factor_v3_unified.json"
        self.assertTrue(cfg_path.exists())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.assertLess(date.fromisoformat(cfg["window"]["is_end"]), date.fromisoformat(cfg["window"]["oos_start"]))
        self.assertEqual(cfg["universe"]["index_code"], "000852.XSHG")
        self.assertFalse(cfg["universe"]["exclude_st"])
        self.assertTrue(cfg["universe"]["use_pit_st"])
        self.assertTrue(cfg["universe"]["load_sw_l1"])
        self.assertTrue(cfg["universe"]["load_valuation_daily"])
        self.assertTrue(cfg["universe"]["load_fund_flow_daily"])
        self.assertTrue(cfg["universe"]["load_min_k"])
        self.assertNotIn("min_amt_ma20", cfg["universe"])
        self.assertNotIn("min_k_cache_mode", cfg["universe"])
        self.assertTrue(cfg["dsl"]["allow_min_k"])

        self.assertEqual(cfg["preprocess"]["industry_col"], "sw_l1_name")
        self.assertEqual(cfg["preprocess"]["size_col"], "log_circ_mv")

        self.assertEqual(cfg["pure_eval"]["n_quantiles"], 10)
        self.assertEqual(cfg["pure_eval"]["one_way_cost"], 0.0015)
        self.assertEqual(cfg["pure_eval"]["core_min_mono"], 0.50)
        self.assertEqual(cfg["pure_eval"]["core_min_long_ex"], 0.025)
        self.assertEqual(cfg["pure_eval"]["core_min_q10_minus_q5"], 0.0)
        self.assertFalse(cfg["pure_eval"]["core_require_net_long_pos"])
        self.assertTrue(cfg["pure_eval"]["core_require_worst_phase_pos"])
        self.assertEqual(cfg["pure_eval"]["min_pos_ric_years"], 0)
        self.assertEqual(cfg["pure_eval"]["corr_warn_threshold"], 0.70)
        self.assertEqual(cfg["pure_eval"]["decay_horizons"], [1, 2, 3, 4, 5, 10, 15, 20])
        self.assertEqual(cfg["pure_eval"]["half_life_max_lag"], 20)
        self.assertNotIn("max_pool_corr", cfg["pure_eval"])
        self.assertNotIn("satellite_max_corr", cfg["pure_eval"])
        self.assertEqual(cfg["dsl"]["max_depth"], 7)
        self.assertEqual(cfg["dsl"]["max_nodes"], 20)
        self.assertNotIn("eval_mode", cfg["engine"])
        self.assertNotIn("conversation_mode", cfg["engine"])
        self.assertGreaterEqual(cfg["engine"]["max_output_tokens"], 128000)
        self.assertEqual(cfg["engine"]["batch_size"], 15)
        self.assertGreaterEqual(cfg["llm"]["max_total_tokens_per_run"], 15000000)
        self.assertEqual(cfg["llm"]["max_calls_per_run"], 120)
        self.assertEqual(cfg["llm"]["timeout_s"], 600)
        self.assertTrue(cfg["gp_refine"]["enabled"])
        self.assertEqual(cfg["gp_refine"]["population_size"], 40)
        self.assertEqual(cfg["gp_refine"]["generations"], 6)
        self.assertEqual(cfg["gp_refine"]["max_evals"], 240)
        self.assertEqual(cfg["gp_refine"]["post_llm_rounds"], 2)
        self.assertEqual(cfg["gp_refine"]["param_mut_prob"], 0.20)
        self.assertEqual(cfg["gp_refine"]["sign_flip_prob"], 0.05)
        self.assertEqual(cfg["gp_refine"]["fitness_ic_weight"], 0.35)
        self.assertEqual(cfg["gp_refine"]["fitness_long_ex_weight"], 0.30)
        self.assertEqual(cfg["gp_refine"]["fitness_net_long_ex_weight"], 0.35)
        self.assertEqual(cfg["gp_refine"]["fitness_icir_weight"], 0.15)
        self.assertEqual(cfg["gp_refine"]["fitness_long_ex_cap"], 0.12)
        self.assertEqual(cfg["gp_refine"]["fitness_net_long_ex_cap"], 0.10)
        self.assertEqual(cfg["gp_refine"]["fitness_net_long_ex_floor"], -0.04)
        self.assertEqual(cfg["gp_refine"]["fitness_inversion_penalty"], 0.50)
        self.assertEqual(cfg["gp_refine"]["fitness_turnover_threshold"], 0.30)
        self.assertEqual(cfg["gp_refine"]["fitness_turnover_penalty"], 0.04)
        self.assertEqual(cfg["gp_refine"]["fitness_corr_threshold"], 0.55)
        self.assertEqual(cfg["gp_refine"]["fitness_corr_penalty"], 0.18)
        self.assertEqual(cfg["gp_refine"]["hof_max_corr"], 0.75)

    def test_pure_eval_v21_classify_gates(self) -> None:
        from research.auto_factor.common.pure_eval import _classify_pure_tier

        base_kw = dict(
            coverage_rate=0.95,
            o2o_ric=0.032,
            retention=0.88,
            long_ex_ann=0.045,
            net_long_ex_ann=0.025,
            worst_phase_o2o_ric=0.021,
            monotonicity=0.80,
            pos_ric_years=2,
            n_years=5,
            max_abs_corr=0.85,
            min_coverage=0.85,
            core_min_o2o_ric=0.020,
            core_min_mono=0.50,
            satellite_min_o2o_ric=0.012,
            min_retention=0.60,
            min_pos_ric_years=0,
            corr_warn_threshold=0.70,
        )
        # 高相关 & 仅 2/5 年为正不再淘汰，仍为 CORE 并保留 INFO_corr 标记
        tier_corr, flags_corr = _classify_pure_tier(**base_kw)
        self.assertEqual(tier_corr, "CORE")
        self.assertIn("INFO_corr>=0.70", flags_corr)

        # 扣费后净超额 <= 0 时（默认严格模式）降级 SATELLITE 并标记 G3_neg_net_long
        tier_net, flags_net = _classify_pure_tier(**{**base_kw, "net_long_ex_ann": -0.003})
        self.assertEqual(tier_net, "SATELLITE")
        self.assertIn("G3_neg_net_long", flags_net)

        # 关闭 core_require_net_long_pos 时只打 INFO_neg_net_long 标记，不降级 CORE
        tier_net_opt, flags_net_opt = _classify_pure_tier(
            **{**base_kw, "net_long_ex_ann": -0.003, "core_require_net_long_pos": False}
        )
        self.assertEqual(tier_net_opt, "CORE")
        self.assertIn("INFO_neg_net_long", flags_net_opt)
        self.assertNotIn("G3_neg_net_long", flags_net_opt)

        # TEDE 换手与 NetLEx 护栏校验
        from research.auto_factor.common.pure_eval import _tede_utility_ok, format_half_life

        orig_m = {"tier": "CORE", "o2o_rank_ic": 0.050, "long_excess_ann_ret": 0.040, "q_top_turnover": 0.30, "net_long_excess_ann_ret": -0.005}
        self.assertTrue(_tede_utility_ok(orig_m, {**orig_m, "q_top_turnover": 0.38, "net_long_excess_ann_ret": -0.010}))
        self.assertFalse(_tede_utility_ok(orig_m, {**orig_m, "q_top_turnover": 0.70, "net_long_excess_ann_ret": -0.010}))
        self.assertFalse(_tede_utility_ok(orig_m, {**orig_m, "q_top_turnover": 0.32, "net_long_excess_ann_ret": -0.030}))
        self.assertEqual(format_half_life(21, 20), ">20d")
        self.assertEqual(format_half_life(20, 20), "20d")
        self.assertEqual(format_half_life(None, 20), "-")

        # 最差相位 <= 0 时降级 SATELLITE 并标记 G3_neg_worst_phase
        tier_ph, flags_ph = _classify_pure_tier(**{**base_kw, "worst_phase_o2o_ric": -0.002})
        self.assertEqual(tier_ph, "SATELLITE")
        self.assertIn("G3_neg_worst_phase", flags_ph)

        # 低强度中等相关亦可入 SATELLITE（移除 satellite_max_corr 淘汰）
        tier_sat, _ = _classify_pure_tier(**{**base_kw, "o2o_ric": 0.015, "max_abs_corr": 0.65})
        self.assertEqual(tier_sat, "SATELLITE")

        # v2.2：高 IC 但 LongEx < 2.5% 时降级 SATELLITE 并标记 G3_long<2.5% / INFO_short_driven
        tier_low_long, flags_low_long = _classify_pure_tier(
            **{
                **base_kw,
                "o2o_ric": 0.0675,
                "long_ex_ann": 0.0157,
                "core_min_long_ex": 0.025,
                "core_min_q10_minus_q5": 0.0,
                "q10_minus_q5": -0.004,
                "top_half_spread": -0.031,
                "long_share": 0.06,
            }
        )
        self.assertEqual(tier_low_long, "SATELLITE")
        self.assertIn("G3_long<2.5%", flags_low_long)
        self.assertIn("G3_q10<q5", flags_low_long)
        self.assertIn("INFO_q10_inversion", flags_low_long)
        self.assertIn("INFO_short_driven", flags_low_long)

        # v2.2：compute_long_side_diagnostics 兼容旧轨迹（缺失 quantiles / decay_o2o）
        from research.auto_factor.common.trajectory import compute_long_side_diagnostics

        legacy_diag = compute_long_side_diagnostics({"o2o_rank_ic": 0.04, "long_excess_ann_ret": 0.05})
        self.assertIsNone(legacy_diag["o2o_rank_ic_1d"])
        self.assertIsNone(legacy_diag["q10_minus_q5"])
        self.assertIsNone(legacy_diag["top_half_spread"])
        self.assertIsNone(legacy_diag["long_share"])
        self.assertAlmostEqual(legacy_diag["long_quality_score"], 0.45 * 0.04 + 0.55 * 0.05, places=6)

        full_diag = compute_long_side_diagnostics(
            {
                "o2o_rank_ic": 0.05,
                "o2o_rank_icir": 3.55,
                "long_excess_ann_ret": 0.04,
                "short_excess_ann_ret": 0.16,
                "decay_o2o": {"1d": 0.03},
                "quantiles_ann_ret": {
                    "Q5": 0.10, "Q6": 0.12, "Q7": 0.13, "Q8": 0.14, "Q9": 0.15, "Q10": 0.11,
                },
            },
            holding_days=5,
        )
        self.assertAlmostEqual(full_diag["o2o_rank_ic_1d"], 0.03, places=6)
        self.assertAlmostEqual(full_diag["o2o_rank_icir_period"], 3.55 / (252.0 / 5.0) ** 0.5, places=6)
        self.assertAlmostEqual(full_diag["q10_minus_q5"], 0.01, places=6)
        self.assertAlmostEqual(full_diag["top_half_spread"], -0.025, places=6)
        self.assertAlmostEqual(full_diag["long_share"], 0.20, places=6)

        diag_3w = compute_long_side_diagnostics(
            {
                "o2o_rank_ic": 0.05,
                "long_excess_ann_ret": 0.06,
                "net_long_excess_ann_ret": 0.04,
            },
            ic_weight=0.35,
            long_ex_weight=0.30,
            net_long_ex_weight=0.35,
            long_ex_cap=0.12,
            net_long_ex_cap=0.10,
            net_long_ex_floor=-0.04,
            inversion_penalty=0.50,
        )
        self.assertAlmostEqual(
            diag_3w["long_quality_score"],
            0.35 * 0.05 + 0.30 * 0.06 + 0.35 * 0.04,
            places=6,
        )


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for pure_eval tests")
class TestAutoFactorPureEvalPolars(unittest.TestCase):
    """Polars PIT 清洗预处理与纯净裸测引擎单元测试。"""

    def test_pit_sw_l1_causal_and_no_duplication(self) -> None:
        import polars as pl

        from research.auto_factor.common.panel_loader import attach_pit_sw_l1

        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(10)]
        panel = pl.DataFrame(
            {
                "symbol": ["000001.SZ"] * 10 + ["600001.SH"] * 10,
                "dt": dates * 2,
            }
        )
        # 000001.SZ 在 2024-01-06 从“电子”切为“银行”；600001.SH 始终为“医药生物”
        sw_orig = pl.DataFrame(
            {
                "code": ["000001", "000001", "600001"],
                "start_dt": [date(2020, 1, 1), date(2024, 1, 6), date(2020, 1, 1)],
                "next_start_dt": [date(2024, 1, 6), date(2099, 12, 31), date(2099, 12, 31)],
                "sw_l1_name": ["电子", "银行", "医药生物"],
            }
        )
        sw_pert = pl.DataFrame(
            {
                "code": ["000001", "000001", "600001"],
                "start_dt": [date(2020, 1, 1), date(2024, 1, 6), date(2020, 1, 1)],
                "next_start_dt": [date(2024, 1, 6), date(2099, 12, 31), date(2099, 12, 31)],
                "sw_l1_name": ["电子", "计算机", "医药生物"],
            }
        )

        res_orig = attach_pit_sw_l1(panel, sw_orig)
        res_pert = attach_pit_sw_l1(panel, sw_pert)
        self.assertEqual(res_orig.height, panel.height)

        cutoff = date(2024, 1, 5)
        a = res_orig.filter(pl.col("dt") <= cutoff).sort(["symbol", "dt"]).get_column("sw_l1_name").to_list()
        b = res_pert.filter(pl.col("dt") <= cutoff).sort(["symbol", "dt"]).get_column("sw_l1_name").to_list()
        self.assertEqual(a, b)

        d5 = res_orig.filter((pl.col("dt") == date(2024, 1, 5)) & (pl.col("symbol") == "000001.SZ")).get_column("sw_l1_name").item()
        d6 = res_orig.filter((pl.col("dt") == date(2024, 1, 6)) & (pl.col("symbol") == "000001.SZ")).get_column("sw_l1_name").item()
        self.assertEqual(d5, "电子")
        self.assertEqual(d6, "银行")

    def test_valuation_daily_log_circ_mv_and_pit_st(self) -> None:
        import math
        import polars as pl

        from research.auto_factor.common.panel_loader import attach_valuation_daily

        panel = pl.DataFrame(
            {
                "symbol": ["000001.SZ", "000001.SZ"],
                "dt": [date(2024, 1, 2), date(2024, 1, 3)],
                "amount": [1_000_000.0, 2_000_000.0],
            }
        )
        # 仅 1 月 3 日被 PIT 标记为 ST，1 月 2 日正常，不得向前回溯误删 1 月 2 日
        val = pl.DataFrame(
            {
                "symbol": ["000001.SZ", "000001.SZ"],
                "dt": [date(2024, 1, 2), date(2024, 1, 3)],
                "pit_is_st": [0, 1],
                "pit_tradestatus": [1, 1],
                "turn": [1.0, 2.0],
            }
        )
        out = attach_valuation_daily(panel, val).sort("dt")
        self.assertEqual(out.height, 2)
        self.assertEqual(out.get_column("pit_not_st").to_list(), [True, False])
        expected_circ = 1_000_000.0 / (1.0 / 100.0)
        self.assertAlmostEqual(out.get_column("circ_mv")[0], expected_circ, places=4)
        self.assertAlmostEqual(out.get_column("log_circ_mv")[0], math.log(expected_circ), places=6)

    def test_t1_suspension_gap_blocked(self) -> None:
        import polars as pl

        from research.auto_factor.common.pure_eval import attach_strict_forward_returns

        # 全局有 5 个连续交易日 d0..d4；股票 B 在 d1(T+1) 停牌缺行，复牌在 d2
        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(5)]
        panel = pl.DataFrame(
            {
                "symbol": ["A"] * 5 + ["B", "B", "B", "B"],
                "dt": dates + [dates[0], dates[2], dates[3], dates[4]],
                "adj_open": [10.0, 10.0, 11.0, 12.0, 13.0] + [10.0, 20.0, 21.0, 22.0],
                "adj_close": [10.0, 10.5, 11.5, 12.5, 13.5] + [10.0, 20.5, 21.5, 22.5],
                "is_suspended": [False] * 9,
                "is_one_word": [False] * 9,
                "is_limit_up": [False] * 9,
            }
        )
        out = attach_strict_forward_returns(panel, horizons=[1], ret_mode="open_to_open")
        row_a_d0 = out.filter((pl.col("symbol") == "A") & (pl.col("dt") == dates[0]))
        row_b_d0 = out.filter((pl.col("symbol") == "B") & (pl.col("dt") == dates[0]))

        # A 在 d1 可买、d2 卖出：11.0 / 10.0 - 1 = 0.10
        self.assertTrue(row_a_d0.get_column("_o2o_t1_buyable").item())
        self.assertAlmostEqual(row_a_d0.get_column("_o2o_fwd_1d").item(), 0.10, places=6)

        # B 在 d1 停牌缺行：严禁跳到 d2 开盘价 20.0 买入！
        self.assertFalse(row_b_d0.get_column("_o2o_t1_buyable").item())
        self.assertIsNone(row_b_d0.get_column("_o2o_fwd_1d").item())

    def test_pure_eval_10_quantiles_and_8_horizons(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import (
            DEFAULT_DECAY_HORIZONS,
            attach_strict_forward_returns,
            evaluate_factor_pure,
            preprocess_in_pool,
        )

        rng = np.random.default_rng(7)
        n_stocks = 120
        n_days = 90
        dates = [date(2023, 1, 3) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备", "计算机", "基础化工"]

        syms: list[str] = []
        dts: list[date] = []
        sws: list[str] = []
        log_mvs: list[float] = []
        raw_alpha: list[float] = []
        adj_opens: list[float] = []
        adj_closes: list[float] = []

        # 为每只股票构造慢变正交信号 alpha，并让次日开盘起价格沿 alpha 持续走强
        base_mv = rng.normal(22.0, 0.8, size=n_stocks)
        for s_idx in range(n_stocks):
            sym = f"60{s_idx:04d}.SH"
            ind = industries[s_idx % len(industries)]
            px = 10.0
            a_state = float(rng.normal(0.0, 1.0))
            for d_idx, dt_val in enumerate(dates):
                a_state = 0.75 * a_state + 0.25 * float(rng.normal(0.0, 1.0))
                ret_next = 0.008 * a_state + float(rng.normal(0.0, 0.003))
                if d_idx > 0:
                    px = px * math.exp(prev_r)
                prev_r = ret_next
                syms.append(sym)
                dts.append(dt_val)
                sws.append(ind)
                log_mvs.append(float(base_mv[s_idx]))
                raw_alpha.append(a_state)
                adj_opens.append(px)
                adj_closes.append(px * 1.001)

        panel = pl.DataFrame(
            {
                "symbol": syms,
                "dt": dts,
                "sw_l1_name": sws,
                "log_circ_mv": log_mvs,
                "good_raw": raw_alpha,
                "bad_inv_raw": [-x for x in raw_alpha],
                "adj_open": adj_opens,
                "adj_close": adj_closes,
                "is_suspended": [False] * len(syms),
                "is_one_word": [False] * len(syms),
                "is_limit_up": [False] * len(syms),
                "eligible_pool": [True] * len(syms),
            }
        )
        panel = preprocess_in_pool(panel, "good_raw", out_col="good_clean")
        panel = preprocess_in_pool(panel, "bad_inv_raw", out_col="bad_inv_clean")
        panel = attach_strict_forward_returns(panel, DEFAULT_DECAY_HORIZONS, ret_mode="open_to_open")
        panel = attach_strict_forward_returns(panel, DEFAULT_DECAY_HORIZONS, ret_mode="close_to_close")

        res_good = evaluate_factor_pure(
            panel,
            "good_clean",
            holding_days=5,
            n_quantiles=10,
            decay_horizons=DEFAULT_DECAY_HORIZONS,
            start_date=dates[0],
            end_date=dates[-1],
        )
        self.assertEqual(res_good["tier"], "CORE", res_good)
        self.assertEqual(len(res_good["quantiles_ann_ret"]), 10)
        self.assertIn("15d", res_good["decay_o2o"])
        self.assertEqual(set(res_good["decay_o2o"].keys()), {"1d", "2d", "3d", "4d", "5d", "10d", "15d", "20d"})
        self.assertGreater(res_good["o2o_rank_ic"], 0.10)
        self.assertGreater(res_good["monotonicity"], 0.80)
        self.assertGreater(res_good["long_excess_ann_ret"], 0.0)
        self.assertGreater(res_good["net_long_excess_ann_ret"], 0.0)
        self.assertGreater(res_good["worst_phase_o2o_ric"], 0.0)
        self.assertIsNotNone(res_good["ic_persist_20_5"])
        self.assertIsNotNone(res_good["ic_half_life_d"])
        self.assertTrue(1 <= res_good["ic_half_life_d"] <= 21)
        self.assertIsInstance(res_good["yearly_net_long_ex"], dict)
        self.assertFalse(res_good["sign_inverted"])

        # 方向反转的因子绝不能被静默翻正
        res_inv = evaluate_factor_pure(
            panel,
            "bad_inv_clean",
            holding_days=5,
            n_quantiles=10,
            decay_horizons=DEFAULT_DECAY_HORIZONS,
            start_date=dates[0],
            end_date=dates[-1],
        )
        self.assertTrue(res_inv["sign_inverted"])
        self.assertLess(res_inv["o2o_rank_ic"], -0.10)
        self.assertNotIn(res_inv["tier"], ("CORE", "SATELLITE"))

    def test_marginal_ic_half_life_fast_vs_slow(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import (
            attach_strict_forward_returns,
            compute_marginal_ic_half_life,
        )

        rng = np.random.default_rng(19)
        n_stocks = 100
        n_days = 75
        dates = [date(2023, 3, 1) + timedelta(days=i) for i in range(n_days)]

        syms: list[str] = []
        dts: list[date] = []
        opens: list[float] = []
        closes: list[float] = []
        fast_vals: list[float] = []
        slow_vals: list[float] = []
        inv_vals: list[float] = []

        for s_idx in range(n_stocks):
            sym = f"30{s_idx:04d}.SZ"
            f_seq = rng.normal(0.0, 1.0, size=n_days)
            s_seq = np.zeros(n_days, dtype=float)
            st = float(rng.normal(0.0, 1.0))
            for i in range(n_days):
                st = 0.90 * st + 0.10 * float(rng.normal(0.0, 1.0))
                s_seq[i] = st

            px = 10.0
            for d_idx, dt_val in enumerate(dates):
                # 仅在 lag=1 (由 t 预测 t+1->t+2 开盘收益) 同时响应 fast(t) 与 slow(t)
                if d_idx >= 2:
                    r_open = 0.015 * f_seq[d_idx - 2] + 0.010 * s_seq[d_idx - 2] + float(rng.normal(0.0, 0.002))
                    px = px * math.exp(r_open)
                syms.append(sym)
                dts.append(dt_val)
                opens.append(px)
                closes.append(px * 1.001)
                fast_vals.append(float(f_seq[d_idx]))
                slow_vals.append(float(s_seq[d_idx]))
                inv_vals.append(float(-s_seq[d_idx]))

        panel = pl.DataFrame(
            {
                "symbol": syms,
                "dt": dts,
                "adj_open": opens,
                "adj_close": closes,
                "fast_sig": fast_vals,
                "slow_sig": slow_vals,
                "inv_sig": inv_vals,
                "is_suspended": [False] * len(syms),
                "is_one_word": [False] * len(syms),
                "is_limit_up": [False] * len(syms),
                "eligible_pool": [True] * len(syms),
            }
        )
        panel = attach_strict_forward_returns(panel, [1], ret_mode="open_to_open")
        hl_fast = compute_marginal_ic_half_life(panel, "fast_sig", max_lag=15)
        hl_slow = compute_marginal_ic_half_life(panel, "slow_sig", max_lag=15)
        hl_inv = compute_marginal_ic_half_life(panel, "inv_sig", max_lag=15)

        self.assertIsNotNone(hl_fast)
        self.assertIsNotNone(hl_slow)
        self.assertLess(hl_fast, hl_slow)
        self.assertEqual(hl_fast, 2)
        self.assertIsNone(hl_inv)

        # 未在观测窗口内衰减至一半时应返回 max_lag + 1（右截断）
        hl_censored = compute_marginal_ic_half_life(panel, "slow_sig", max_lag=1)
        self.assertEqual(hl_censored, 2)

    def test_evaluate_dsl_batch_pure_reads_core_require_net_long_pos(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import evaluate_dsl_batch_pure, prepare_pure_eval_panel

        rng = np.random.default_rng(11)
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
                new_r = 0.70 * state_r + 0.30 * float(rng.normal(0.0, 0.01))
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
                vols.append(float(100_000.0 + rng.uniform(0, 5_000.0)))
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
        base_cfg = {
            "window": {"start_date": dates[25].isoformat(), "is_end": dates[-1].isoformat()},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "dsl": {"allow_min_k": False},
            "pure_eval": {
                "holding_days": 5,
                "n_quantiles": 10,
                "one_way_cost": 0.05,
                "min_coverage": 0.80,
                "core_min_o2o_ric": 0.02,
                "core_min_mono": 0.50,
                "core_require_net_long_pos": False,
                "core_require_worst_phase_pos": True,
                "satellite_min_o2o_ric": 0.012,
                "min_retention": 0.50,
                "decay_horizons": [1, 5, 10],
                "min_cs_n": 30,
            },
        }
        prep_panel, ref_cols = prepare_pure_eval_panel(panel, base_cfg)
        res_opt, _ = evaluate_dsl_batch_pure(
            prep_panel,
            {"f_mom": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))"},
            ref_cols=ref_cols,
            cfg=base_cfg,
            enable_tede_pruning=False,
        )
        self.assertEqual(res_opt[0]["tier"], "CORE", res_opt[0])
        self.assertLess(res_opt[0]["net_long_excess_ann_ret"], 0.0)
        self.assertIn("INFO_neg_net_long", res_opt[0]["flags"])
        # v2.2 极简字段契约：仅新增 o2o_pearson_ic，不落盘派生多头诊断键
        self.assertIn("o2o_pearson_ic", res_opt[0])
        for derived_key in ("q10_minus_q5", "top_half_spread", "long_share", "o2o_rank_ic_1d", "long_quality_score"):
            self.assertNotIn(derived_key, res_opt[0])

        strict_cfg = {**base_cfg, "pure_eval": {**base_cfg["pure_eval"], "core_require_net_long_pos": True}}
        res_strict, _ = evaluate_dsl_batch_pure(
            prep_panel,
            {"f_mom": "cs_rank(ts_mean(ts_pct_chg(adj_close, 1), 5))"},
            ref_cols=ref_cols,
            cfg=strict_cfg,
            enable_tede_pruning=False,
        )
        self.assertEqual(res_strict[0]["tier"], "SATELLITE", res_strict[0])
        self.assertIn("G3_neg_net_long", res_strict[0]["flags"])

    def test_single_pass_polars_equivalence_with_suspension_gaps(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import (
            _compute_active_corrs_single_pass,
            attach_strict_forward_returns,
            compute_marginal_ic_half_life,
            compute_strict_ic_decay,
        )
        from research.factors.eval import compute_active_correlations

        rng = np.random.default_rng(31)
        n_stocks = 60
        n_days = 55
        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(n_days)]
        rows: list[dict[str, object]] = []
        for s_idx in range(n_stocks):
            sym = f"00{s_idx:04d}.SZ"
            sig = float(rng.normal(0.0, 1.0))
            px = 10.0
            for d_idx, dt_val in enumerate(dates):
                # 制造 3 只股票在中期停牌缺行，检验稠密网格 shift 与严格 join 的等价性
                if s_idx < 3 and d_idx in (15, 16, 22):
                    continue
                sig = 0.72 * sig + 0.28 * float(rng.normal(0.0, 1.0))
                if d_idx > 0:
                    px = px * math.exp(0.012 * sig + float(rng.normal(0.0, 0.004)))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt_val,
                        "adj_open": px,
                        "adj_close": px * 1.001,
                        "f_sig": sig,
                        "ref_a": sig * 0.8 + float(rng.normal(0.0, 0.3)),
                        "ref_b": -sig * 0.5 + float(rng.normal(0.0, 0.5)),
                        "is_suspended": False,
                        "is_one_word": False,
                        "is_limit_up": False,
                        "eligible_pool": True,
                    }
                )
        panel = attach_strict_forward_returns(pl.DataFrame(rows), [1, 3, 5, 10], ret_mode="open_to_open")
        decay = compute_strict_ic_decay(panel, "f_sig", [1, 3, 5, 10], min_cs_n=25)
        self.assertEqual(set(decay.keys()), {"1d", "3d", "5d", "10d"})
        self.assertGreater(decay["1d"], 0.15)

        # 显式对比单趟与逐列循环参考版 RankIC 及半衰期
        f_base = panel.filter(pl.col("f_sig").is_finite()).select(["symbol", "dt", "_td_idx", "f_sig"]).with_columns(
            pl.col("f_sig").rank("average").over("dt").alias("_f_rk")
        )
        r_ref = panel.filter(pl.col("_o2o_fwd_1d").is_finite()).select(
            ["symbol", pl.col("_td_idx").alias("_r_td_idx"), pl.col("_o2o_fwd_1d").alias("_r1d")]
        )
        ref_hl = 11
        ic1_ref = None
        for lag in range(1, 11):
            joined = f_base.with_columns((pl.col("_td_idx") + (lag - 1)).cast(pl.Int32).alias("_r_td_idx")).join(
                r_ref, on=["symbol", "_r_td_idx"], how="inner"
            )
            hs = (
                joined.with_columns(
                    pl.col("_r1d").rank("average").over("dt").alias("_r_rk"),
                    pl.len().over("dt").alias("_cs_n"),
                )
                .filter(pl.col("_cs_n") >= 25)
                .group_by("dt")
                .agg(pl.corr("_f_rk", "_r_rk", method="pearson").alias("ric"))
            )
            arr = hs.get_column("ric").to_numpy().astype(float)
            arr = arr[np.isfinite(arr)]
            mean_lag = float(np.mean(arr))
            if lag == 1:
                ic1_ref = mean_lag
            elif ic1_ref is not None and mean_lag <= 0.5 * ic1_ref:
                ref_hl = lag
                break

        fast_hl = compute_marginal_ic_half_life(panel, "f_sig", max_lag=10, min_cs_n=25)
        self.assertEqual(fast_hl, ref_hl)

        corrs_single = _compute_active_corrs_single_pass(
            panel,
            "f_sig",
            {"ref_a": "ref_a", "ref_b": "ref_b"},
            min_cs_n=25,
            top_k=2,
        )
        corrs_ref = compute_active_correlations(
            panel,
            "f_sig",
            {"ref_a": "ref_a", "ref_b": "ref_b"},
            min_cs_n=25,
            top_k=2,
            eligible_col="eligible_pool",
        )
        self.assertEqual(corrs_single, corrs_ref)

    def test_preprocess_in_pool_compact_equivalence(self) -> None:
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import preprocess_in_pool
        from research.factors.base import preprocess_factor

        rng = np.random.default_rng(77)
        n_stocks = 50
        n_days = 10
        dates = [date(2024, 5, 1) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备", "计算机"]
        rows: list[dict[str, object]] = []
        for s_idx in range(n_stocks):
            for d_idx, dt_val in enumerate(dates):
                val = float(rng.normal(0.0, 2.0))
                if s_idx == 0 and d_idx == 2:
                    val = float("nan")
                elif s_idx == 1 and d_idx == 3:
                    val = float("inf")
                rows.append(
                    {
                        "symbol": f"00{s_idx:04d}.SZ",
                        "dt": dt_val,
                        "sw_l1_name": industries[s_idx % len(industries)],
                        "log_circ_mv": float(22.0 + rng.normal(0.0, 0.8)),
                        "raw_f": val,
                        "eligible_pool": (s_idx % 3 != 0) and (d_idx >= 1),
                    }
                )
        panel = pl.DataFrame(rows)
        # 参考实现：全表 mask 为 null 后再走 preprocess_factor
        ref = preprocess_factor(
            panel.with_columns(
                pl.when(pl.col("eligible_pool")).then(pl.col("raw_f")).otherwise(None).alias("_mask")
            ),
            col="_mask",
            out_col="ref_clean",
            n_mad=5.0,
            industry_col="sw_l1_name",
            size_col="log_circ_mv",
            min_ind_count=3,
            date_col="dt",
        )
        got = preprocess_in_pool(
            panel,
            factor_col="raw_f",
            eligible_col="eligible_pool",
            out_col="got_clean",
            n_mad=5.0,
            industry_col="sw_l1_name",
            size_col="log_circ_mv",
            min_ind_count=3,
            date_col="dt",
        )
        self.assertEqual(got.height, panel.height)
        self.assertEqual(got.get_column("symbol").to_list(), panel.get_column("symbol").to_list())
        self.assertEqual(got.get_column("dt").to_list(), panel.get_column("dt").to_list())
        # 非合格行必须为 null
        non_elig_non_null = got.filter(~pl.col("eligible_pool") & pl.col("got_clean").is_not_null()).height
        self.assertEqual(non_elig_non_null, 0)
        # 逐行数值完全等价（atol=1e-12）
        a = got.get_column("got_clean").to_numpy().astype(float)
        b = ref.get_column("ref_clean").to_numpy().astype(float)
        mask_both = np.isfinite(a) | np.isfinite(b)
        np.testing.assert_allclose(a[mask_both], b[mask_both], atol=1e-12, rtol=1e-12, equal_nan=True)

    def test_fast_c2c_rank_ic_decay_both_and_precomputed_half_life(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import (
            _compute_all_phase_rank_ic,
            _compute_strict_ic_decay_both,
            attach_strict_forward_returns,
            compute_marginal_ic_half_life,
            compute_strict_ic_decay,
            precompute_marginal_lag_returns,
        )
        from research.factors.eval import PeriodSlice, evaluate_factor_cs

        rng = np.random.default_rng(43)
        n_stocks = 60
        n_days = 50
        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(n_days)]
        rows: list[dict[str, object]] = []
        for s_idx in range(n_stocks):
            sym = f"30{s_idx:04d}.SZ"
            sig = float(rng.normal(0.0, 1.0))
            px = 10.0
            for d_idx, dt_val in enumerate(dates):
                if s_idx < 4 and d_idx in (12, 13, 25):
                    continue
                sig = 0.78 * sig + 0.22 * float(rng.normal(0.0, 1.0))
                if d_idx > 0:
                    px = px * math.exp(0.010 * sig + float(rng.normal(0.0, 0.005)))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt_val,
                        "adj_open": px * 0.999,
                        "adj_close": px,
                        "f_sig": sig,
                        "f_sig2": sig * 0.6 + float(rng.normal(0.0, 0.4)),
                        "is_suspended": False,
                        "is_one_word": False,
                        "is_limit_up": False,
                        "eligible_pool": (d_idx >= 5) and (s_idx % 5 != 0),
                    }
                )
        panel = pl.DataFrame(rows)
        panel = attach_strict_forward_returns(panel, [1, 3, 5, 10], ret_mode="open_to_open")
        panel = attach_strict_forward_returns(panel, [1, 3, 5, 10], ret_mode="close_to_close")

        start_dt, end_dt = dates[5], dates[-1]
        ref_c2c = evaluate_factor_cs(
            panel,
            factor_col="f_sig",
            ret_col="_c2c_fwd_5d",
            date_col="dt",
            symbol_col="symbol",
            n_quantiles=10,
            tradable_only=True,
            eligible_col="eligible_pool",
            periods=[PeriodSlice("IS", start_dt, end_dt)],
            holding_days=5,
            ret_mode=None,
            min_cs_n=25,
            one_way_cost=0.0,
            top_n=None,
        )["IS"]["mean_rank_ic"]
        fast_c2c = _compute_all_phase_rank_ic(
            panel,
            factor_col="f_sig",
            ret_col="_c2c_fwd_5d",
            holding_days=5,
            eligible_col="eligible_pool",
            min_cs_n=25,
            start_date=start_dt,
            end_date=end_dt,
        )
        self.assertAlmostEqual(fast_c2c, float(ref_c2c), places=12)

        d_o2o_ref = compute_strict_ic_decay(
            panel, "f_sig", [1, 3, 5, 10], ret_prefix="_o2o_fwd_", eligible_col="eligible_pool", min_cs_n=25, start_date=start_dt, end_date=end_dt
        )
        d_c2c_ref = compute_strict_ic_decay(
            panel, "f_sig", [1, 3, 5, 10], ret_prefix="_c2c_fwd_", eligible_col="eligible_pool", min_cs_n=25, start_date=start_dt, end_date=end_dt
        )
        d_o2o_fast, d_c2c_fast = _compute_strict_ic_decay_both(
            panel, "f_sig", [1, 3, 5, 10], eligible_col="eligible_pool", min_cs_n=25, start_date=start_dt, end_date=end_dt
        )
        self.assertEqual(d_o2o_fast, d_o2o_ref)
        self.assertEqual(d_c2c_fast, d_c2c_ref)

        lag_df = precompute_marginal_lag_returns(
            panel,
            ret_1d_col="_o2o_fwd_1d",
            max_lag=10,
            eligible_col="eligible_pool",
            start_date=start_dt,
            end_date=end_dt,
        )
        self.assertIsNotNone(lag_df)
        for col in ("f_sig", "f_sig2"):
            hl_uncached = compute_marginal_ic_half_life(
                panel, col, max_lag=10, eligible_col="eligible_pool", min_cs_n=25, start_date=start_dt, end_date=end_dt
            )
            hl_cached = compute_marginal_ic_half_life(
                panel,
                col,
                max_lag=10,
                eligible_col="eligible_pool",
                min_cs_n=25,
                start_date=start_dt,
                end_date=end_dt,
                precomputed_lag_df=lag_df,
            )
            self.assertEqual(hl_cached, hl_uncached)

    def test_prune_to_pit_symbols_keeps_warmup_history(self) -> None:
        from unittest.mock import patch
        import polars as pl

        from research.auto_factor.common.panel_loader import load_is_panel

        dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(5)]
        # A 仅在末日入池但应保留全部预热历史；B 从未入池应被提前裁剪
        raw_panel = pl.DataFrame(
            {
                "symbol": ["000001.SZ"] * 5 + ["000002.SZ"] * 5,
                "dt": dates * 2,
                "adj_close": [10.0 + i for i in range(10)],
                "tradable": [True] * 10,
            }
        )
        mem_df = pl.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "effective_date": [dates[-1]],
            }
        )
        cfg = {
            "window": {"start_date": dates[2].isoformat(), "is_end": dates[-1].isoformat(), "warmup_days": 2},
            "universe": {"index_code": "000852.SH", "prune_to_pit_symbols": True},
        }
        with patch("research.auto_factor.common.panel_loader.QuantDataLoader") as mock_loader_cls, patch(
            "research.auto_factor.common.panel_loader.load_index_membership", return_value=mem_df
        ):
            mock_loader_cls.return_value.load_daily_panel.return_value = raw_panel
            out = load_is_panel(cfg, data_root="/tmp/unused")

        self.assertEqual(sorted(out.get_column("symbol").unique().to_list()), ["000001.SZ"])
        self.assertEqual(out.height, 5)

    def test_active_corrs_batched_equiv_and_pool_float32(self) -> None:
        import math
        import numpy as np
        import polars as pl

        from research.auto_factor.common.pure_eval import (
            _compute_active_corrs_single_pass,
            evaluate_dsl_batch_pure,
            prepare_pure_eval_panel,
        )

        rng = np.random.default_rng(7)
        n_stocks, n_days = 40, 60
        dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(n_days)]
        industries = ["电子", "银行", "医药生物", "机械设备"]
        syms, dts, sws, log_mvs, opens, highs, lows, closes, vols, amts, td_idxs = ([] for _ in range(11))
        base_mv = rng.normal(22.0, 0.7, size=n_stocks)
        for s_idx in range(n_stocks):
            px = 10.0
            state_r = float(rng.normal(0.0, 0.01))
            for d_idx, dt_val in enumerate(dates):
                r = 0.6 * state_r + 0.4 * float(rng.normal(0.0, 0.012))
                px = px * math.exp(r) if d_idx > 0 else px
                state_r = r
                syms.append(f"60{s_idx:04d}.SH")
                dts.append(dt_val)
                sws.append(industries[s_idx % len(industries)])
                log_mvs.append(float(base_mv[s_idx]))
                opens.append(px * 0.999)
                highs.append(px * 1.01)
                lows.append(px * 0.99)
                closes.append(px)
                v = float(max(1e4, 1e6 * math.exp(rng.normal(0.0, 0.25))))
                vols.append(v)
                amts.append(v * px)
                td_idxs.append(d_idx)

        panel = pl.DataFrame(
            {
                "symbol": syms,
                "dt": dts,
                "_td_idx": td_idxs,
                "sw_l1_name": sws,
                "log_circ_mv": log_mvs,
                "adj_open": opens,
                "adj_high": highs,
                "adj_low": lows,
                "adj_close": closes,
                "volume": vols,
                "amount": amts,
                "tradable": [True] * len(syms),
                "in_index": [True] * len(syms),
                "eligible_pool": [True] * len(syms),
            }
        )
        # 1) 分批 corr_batch_size=2 与整批 corr_batch_size=64 输出 100% 等价
        refs = {f"r{i}": f"ref_{i}" for i in range(6)}
        panel = panel.with_columns(
            pl.Series("cand", rng.normal(0.0, 1.0, size=panel.height)),
            *[pl.Series(f"ref_{i}", rng.normal(0.0, 1.0, size=panel.height)) for i in range(6)],
        )
        c_small = _compute_active_corrs_single_pass(panel, "cand", refs, top_k=6, min_cs_n=20, corr_batch_size=2)
        c_large = _compute_active_corrs_single_pass(panel, "cand", refs, top_k=6, min_cs_n=20, corr_batch_size=64)
        self.assertEqual(c_small, c_large)

        # 2) evaluate_dsl_batch_pure 保留进活跃池的 {fname}_clean 列 dtype 必须为 Float32
        cfg = {
            "window": {"start_date": dates[20].isoformat(), "is_end": dates[-1].isoformat(), "oos_start": "2026-01-01"},
            "preprocess": {"industry_col": "sw_l1_name", "size_col": "log_circ_mv", "n_mad": 5.0, "min_ind_count": 3},
            "pure_eval": {
                "holding_days": 5,
                "n_quantiles": 10,
                "min_coverage": 0.80,
                "core_min_o2o_ric": 0.01,
                "core_min_mono": 0.30,
                "core_min_long_ex": 0.0,
                "core_require_net_long_pos": False,
                "core_require_worst_phase_pos": False,
                "satellite_min_o2o_ric": 0.005,
                "min_retention": 0.30,
                "decay_horizons": [1, 5],
                "half_life_max_lag": 5,
                "min_cs_n": 20,
            },
        }
        prep_panel, ref_cols = prepare_pure_eval_panel(panel, cfg)
        results, out_panel = evaluate_dsl_batch_pure(
            prep_panel,
            {"f_mom": "ts_pct_chg(adj_close, 1)"},
            ref_cols=ref_cols,
            cfg=cfg,
            allow_min_k=False,
            keep_passed_cols=True,
            enable_tede_pruning=False,
        )
        self.assertTrue(results[0]["passed"], results[0])
        self.assertEqual(out_panel.schema["f_mom_clean"], pl.Float32)

        # 3) fail_reasons 不得混入纯遥测 INFO_* 标签（flags 中仍保留）
        fail_cfg = {
            **cfg,
            "pure_eval": {
                **cfg["pure_eval"],
                "core_min_o2o_ric": 0.99,
                "satellite_min_o2o_ric": 0.99,
                "core_require_net_long_pos": False,
                "core_require_worst_phase_pos": False,
                "corr_warn_threshold": 0.0,
            },
        }
        fail_res, _ = evaluate_dsl_batch_pure(
            prep_panel,
            {"f_fail_info": "ts_pct_chg(adj_close, 1)"},
            ref_cols=ref_cols,
            cfg=fail_cfg,
            allow_min_k=False,
            keep_passed_cols=False,
            enable_tede_pruning=False,
        )
        self.assertFalse(fail_res[0]["passed"])
        self.assertTrue(any(str(f).startswith("INFO_") for f in fail_res[0]["flags"]))
        self.assertFalse(any(str(f).startswith("INFO_") for f in fail_res[0]["fail_reasons"]), fail_res[0]["fail_reasons"])


if __name__ == "__main__":
    unittest.main()
