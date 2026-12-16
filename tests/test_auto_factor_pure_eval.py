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
    """纯标准库配置契约校验（无 Polars 环境亦可运行）。"""

    def test_v2_config_schema(self) -> None:
        cfg_path = REPO_ROOT / "research" / "configs" / "auto_factor_v2.json"
        self.assertTrue(cfg_path.exists())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.assertLess(date.fromisoformat(cfg["window"]["is_end"]), date.fromisoformat(cfg["window"]["oos_start"]))
        self.assertEqual(cfg["universe"]["index_code"], "000852.XSHG")
        self.assertFalse(cfg["universe"]["exclude_st"])
        self.assertTrue(cfg["universe"]["use_pit_st"])
        self.assertTrue(cfg["universe"]["load_sw_l1"])
        self.assertTrue(cfg["universe"]["load_valuation_daily"])

        self.assertEqual(cfg["preprocess"]["industry_col"], "sw_l1_name")
        self.assertEqual(cfg["preprocess"]["size_col"], "log_circ_mv")

        self.assertEqual(cfg["pure_eval"]["n_quantiles"], 10)
        self.assertEqual(cfg["pure_eval"]["one_way_cost"], 0.0015)
        self.assertEqual(cfg["pure_eval"]["core_min_mono"], 0.50)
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
        self.assertEqual(cfg["engine"]["conversation_mode"], "multi_turn")
        self.assertGreaterEqual(cfg["engine"]["max_output_tokens"], 128000)
        self.assertGreaterEqual(cfg["llm"]["max_total_tokens_per_run"], 5000000)
        self.assertTrue(cfg["gp_refine"]["enabled"])
        self.assertEqual(cfg["gp_refine"]["max_evals"], 160)
        self.assertEqual(cfg["gp_refine"]["post_llm_rounds"], 1)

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


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for pure_eval tests")
class TestAutoFactorPureEvalPolars(unittest.TestCase):
    """Polars PIT 清洗预处理与纯净裸测引擎单元测试。"""

    def test_pit_sw_l1_causal_and_no_duplication(self) -> None:
        import polars as pl

        from research.auto_factor.common.fast_eval import attach_pit_sw_l1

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

        from research.auto_factor.common.fast_eval import attach_valuation_daily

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
            {"f_mom": "cs_rank(ts_mean(ret_1d, 5))"},
            ref_cols=ref_cols,
            cfg=base_cfg,
            enable_tede_pruning=False,
        )
        self.assertEqual(res_opt[0]["tier"], "CORE", res_opt[0])
        self.assertLess(res_opt[0]["net_long_excess_ann_ret"], 0.0)
        self.assertIn("INFO_neg_net_long", res_opt[0]["flags"])

        strict_cfg = {**base_cfg, "pure_eval": {**base_cfg["pure_eval"], "core_require_net_long_pos": True}}
        res_strict, _ = evaluate_dsl_batch_pure(
            prep_panel,
            {"f_mom": "cs_rank(ts_mean(ret_1d, 5))"},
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


if __name__ == "__main__":
    unittest.main()
