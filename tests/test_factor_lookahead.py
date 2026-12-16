"""Lookahead Leakage Unit Test: 篡改 T+1 之后行情，验证截止 T 日的因子值与截面预处理严格不变。"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_synthetic_panel(n_stocks: int = 8, n_days: int = 80):
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(42)
    start = date(2024, 1, 2)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    industries = ["IND_A", "IND_A", "IND_A", "IND_B", "IND_B", "IND_B", "IND_C", "IND_C"]
    rows = []
    for si in range(n_stocks):
        sym = f"{600000 + si:06d}.SH"
        px = 10.0 + si * 1.3
        for di, dt in enumerate(dates):
            r = float(rng.normal(0.0005, 0.02))
            px = max(1.0, px * (1.0 + r))
            amt = float(1e8 * np.exp(rng.normal(0.0, 0.3)))
            rows.append(
                {
                    "symbol": sym,
                    "dt": dt,
                    "adj_close": px,
                    "ret_1d": r if di > 0 else None,
                    "amount": amt,
                    "intra_pv_corr": float(rng.uniform(-0.5, 0.5)),
                    "close30_amt_ratio": float(rng.uniform(0.05, 0.25)),
                    "industry_code": industries[si % len(industries)],
                    "log_amt_ma20": float(np.log(amt)),
                    "tradable": True,
                }
            )
    return pl.DataFrame(rows).sort(["symbol", "dt"]), dates


@unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for lookahead test")
class TestFactorLookahead(unittest.TestCase):
    def test_classic_pv_factors_and_preprocess_have_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors import compute_classic_pv_factors, preprocess_factor

        panel, dates = _build_synthetic_panel()
        cutoff_dt = dates[50]

        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 9.5).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("ret_1d") * -3.0 + 0.15).otherwise(pl.col("ret_1d")).alias("ret_1d"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("amount") * 25.0).otherwise(pl.col("amount")).alias("amount"),
            pl.when(pl.col("dt") > cutoff_dt).then(-pl.col("intra_pv_corr")).otherwise(pl.col("intra_pv_corr")).alias("intra_pv_corr"),
            pl.when(pl.col("dt") > cutoff_dt).then(0.99).otherwise(pl.col("close30_amt_ratio")).alias("close30_amt_ratio"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("log_amt_ma20") + 4.0).otherwise(pl.col("log_amt_ma20")).alias("log_amt_ma20"),
        )

        factor_cols = [
            "rev_20d",
            "vol_20d",
            "amt_ratio_20d",
            "intra_pv_corr_20d",
            "close30_ratio_20d",
        ]

        res_orig = compute_classic_pv_factors(panel)
        res_pert = compute_classic_pv_factors(perturbed)
        for col in factor_cols:
            res_orig = preprocess_factor(
                res_orig,
                col=col,
                out_col=f"{col}_clean",
                industry_col="industry_code",
                size_col="log_amt_ma20",
                min_ind_count=2,
            )
            res_pert = preprocess_factor(
                res_pert,
                col=col,
                out_col=f"{col}_clean",
                industry_col="industry_code",
                size_col="log_amt_ma20",
                min_ind_count=2,
            )

        orig_pre = res_orig.filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])
        pert_pre = res_pert.filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])

        for col in factor_cols + [f"{c}_clean" for c in factor_cols]:
            a = orig_pre.get_column(col).to_numpy().astype(float)
            b = pert_pre.get_column(col).to_numpy().astype(float)
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True, err_msg=f"Leakage in {col}")

    def test_apply_signal_ema_has_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors import apply_signal_ema, compute_classic_pv_factors, preprocess_factor

        panel, dates = _build_synthetic_panel()
        cutoff_dt = dates[50]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 7.0).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("amount") * 15.0).otherwise(pl.col("amount")).alias("amount"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("log_amt_ma20") + 3.0).otherwise(pl.col("log_amt_ma20")).alias("log_amt_ma20"),
        )

        orig = preprocess_factor(
            compute_classic_pv_factors(panel),
            col="rev_20d",
            out_col="rev_20d_clean",
            industry_col="industry_code",
            size_col="log_amt_ma20",
            min_ind_count=2,
        )
        pert = preprocess_factor(
            compute_classic_pv_factors(perturbed),
            col="rev_20d",
            out_col="rev_20d_clean",
            industry_col="industry_code",
            size_col="log_amt_ma20",
            min_ind_count=2,
        )
        orig_ema = apply_signal_ema(orig, col="rev_20d_clean", span=5, out_col="rev_ema5", re_zscore=True)
        pert_ema = apply_signal_ema(pert, col="rev_20d_clean", span=5, out_col="rev_ema5", re_zscore=True)

        a = orig_ema.filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"]).get_column("rev_ema5").to_numpy()
        b = pert_ema.filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"]).get_column("rev_ema5").to_numpy()
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True)

    def test_harness_catches_deliberate_future_leak(self) -> None:
        import numpy as np
        import polars as pl

        panel, dates = _build_synthetic_panel()
        cutoff_dt = dates[50]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 5.0).otherwise(pl.col("adj_close")).alias("adj_close")
        )

        def leaky_factor(df: pl.DataFrame) -> pl.DataFrame:
            return df.sort(["symbol", "dt"]).with_columns(
                (pl.col("adj_close").shift(-1).over("symbol") / pl.col("adj_close") - 1.0).alias("leaky")
            )

        a = leaky_factor(panel).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"]).get_column("leaky").to_numpy()
        b = leaky_factor(perturbed).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"]).get_column("leaky").to_numpy()
        self.assertFalse(np.allclose(a, b, equal_nan=True))

    def test_etf_and_sector_factors_have_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors import compute_etf_pv_factors, compute_etf_sector_factors

        rng = np.random.default_rng(7)
        start = date(2024, 1, 2)
        n_days = 290
        dates = [start + timedelta(days=i) for i in range(n_days)]
        rows = []
        for sym, in_p in (("159997.SZ", True), ("512800.SH", True), ("515220.SH", True), ("511010.SH", False)):
            px = 1.0
            for di, dt in enumerate(dates):
                r = float(rng.normal(0.0003, 0.015))
                px = max(0.2, px * (1.0 + r))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "adj_close": px,
                        "ret_1d": r if di > 0 else None,
                        "amt_ma20": float(1e8 * np.exp(rng.normal(0.0, 0.4))),
                        "sec_breadth_above_ma20": float(rng.uniform(0.1, 0.9)),
                        "sec_down_vol_ratio_aw": float(rng.uniform(0.2, 0.8)),
                        "sec_clv_aw": float(rng.uniform(-0.8, 0.8)),
                        "in_pool": in_p,
                    }
                )
        panel = pl.DataFrame(rows).sort(["symbol", "dt"])
        cutoff_dt = dates[260]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 8.0).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("ret_1d") * -4.0 + 0.1).otherwise(pl.col("ret_1d")).alias("ret_1d"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("amt_ma20") * 30.0).otherwise(pl.col("amt_ma20")).alias("amt_ma20"),
            pl.when(pl.col("dt") > cutoff_dt).then(0.0).otherwise(pl.col("sec_breadth_above_ma20")).alias("sec_breadth_above_ma20"),
            pl.when(pl.col("dt") > cutoff_dt).then(0.99).otherwise(pl.col("sec_down_vol_ratio_aw")).alias("sec_down_vol_ratio_aw"),
            pl.when(pl.col("dt") > cutoff_dt).then(-1.0).otherwise(pl.col("sec_clv_aw")).alias("sec_clv_aw"),
        )

        orig = compute_etf_sector_factors(compute_etf_pv_factors(panel)).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])
        pert = compute_etf_sector_factors(compute_etf_pv_factors(perturbed)).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])

        for col in (
            "etf_mom_continuity",
            "etf_trend_r2",
            "etf_crowd_amt",
            "sec_breadth_20d",
            "sec_down_vol_20d",
            "sec_intraday_clv_20d",
        ):
            a = orig.get_column(col).to_numpy().astype(float)
            b = pert.get_column(col).to_numpy().astype(float)
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True, err_msg=f"Leakage in {col}")

    def test_alpha_model_crowding_brake_has_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors.etf_pv import compute_etf_pv_factors, factor_sec_intraday_clv_20d
        from research.strategies.etf_rotation.alpha_model import (
            apply_asymmetric_crowding_brake,
            generate_alpha_scores,
        )

        rng = np.random.default_rng(19)
        start = date(2024, 1, 2)
        n_days = 160
        dates = [start + timedelta(days=i) for i in range(n_days)]
        rows = []
        for sym, in_p in (("159997.SZ", True), ("512800.SH", True), ("515220.SH", True), ("511010.SH", False)):
            px = 1.0
            for di, dt in enumerate(dates):
                r = float(rng.normal(0.0002, 0.018))
                px = max(0.2, px * (1.0 + r))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "adj_close": px,
                        "ret_1d": r if di > 0 else None,
                        "amt_ma20": float(1e8 * np.exp(rng.normal(0.0, 0.5))),
                        "sec_clv_aw": float(rng.uniform(-0.8, 0.8)),
                        "in_pool": in_p,
                    }
                )
        panel = pl.DataFrame(rows).sort(["symbol", "dt"])
        cutoff_dt = dates[125]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 6.0).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("ret_1d") * -5.0).otherwise(pl.col("ret_1d")).alias("ret_1d"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("amt_ma20") * 40.0).otherwise(pl.col("amt_ma20")).alias("amt_ma20"),
            pl.when(pl.col("dt") > cutoff_dt).then(-1.0).otherwise(pl.col("sec_clv_aw")).alias("sec_clv_aw"),
        )

        def _run_m2_causal(df_in: pl.DataFrame) -> pl.DataFrame:
            f_df = factor_sec_intraday_clv_20d(compute_etf_pv_factors(df_in))
            f_df, col_ts, _ = generate_alpha_scores(
                f_df,
                {
                    "method": "equal_weight_rank",
                    "factors": {"sec_intraday_clv_20d": 1.0},
                    "crowding_brake": {"enabled": True, "col": "crowd_amt_ts_pct", "threshold": 0.90, "max_penalty": 0.25},
                },
                out_prefix="ts",
            )
            f_df = apply_asymmetric_crowding_brake(
                f_df, signal_col="ts_raw", crowd_col="etf_crowd_amt", out_col="score_cs"
            ).with_columns(pl.col(str(col_ts)).alias("score_ts"))
            return f_df.filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])

        f_orig = _run_m2_causal(panel)
        f_pert = _run_m2_causal(perturbed)

        for col in ("score_ts", "score_cs"):
            np.testing.assert_allclose(
                f_orig.get_column(col).to_numpy().astype(float),
                f_pert.get_column(col).to_numpy().astype(float),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"Leakage in {col}",
            )

    def test_nonpv_pit_and_fundamental_factors_have_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.core.data_loader import build_pit_financial_snapshots
        from research.factors.etf_fundamental import compute_etf_fundamental_factors

        # 1. PIT financial snapshots must be immune to future announcements & retroactive if_adjusted=1 restatements
        cutoff_dt = date(2024, 8, 20)
        fin_orig = pl.DataFrame(
            {
                "symbol": ["600000.SH", "600000.SH", "600000.SH"],
                "date": ["2024-04-20", "2024-08-15", "2024-08-25"],
                "end_date": ["2024-03-31", "2024-06-30", "2024-06-30"],
                "if_adjusted": [0, 0, 1],
                "np_ttm": [100.0, 120.0, 130.0],
            }
        )
        fin_pert = pl.DataFrame(
            {
                "symbol": ["600000.SH", "600000.SH", "600000.SH", "600000.SH"],
                "date": ["2024-04-20", "2024-08-15", "2024-08-25", "2024-09-10"],
                "end_date": ["2024-03-31", "2024-06-30", "2024-03-31", "2024-06-30"],
                "if_adjusted": [0, 0, 1, 1],
                "np_ttm": [100.0, 120.0, 9999.0, 5555.0],
            }
        )
        s_orig = build_pit_financial_snapshots(fin_orig, "np_ttm").filter(pl.col("effective_dt") <= cutoff_dt)
        s_pert = build_pit_financial_snapshots(fin_pert, "np_ttm").filter(pl.col("effective_dt") <= cutoff_dt)
        self.assertEqual(s_orig.to_dicts(), s_pert.to_dicts())

        # 2. All 6 non-PV fundamental factors must be strictly unaffected up to cutoff_dt when T+1+ data is perturbed
        rng = np.random.default_rng(31)
        start = date(2024, 1, 2)
        n_days = 120
        dates = [start + timedelta(days=i) for i in range(n_days)]
        rows = []
        for sym, in_p in (("159997.SZ", True), ("512800.SH", True), ("515220.SH", True), ("511010.SH", False)):
            for dt in dates:
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "sec_ff_net_ratio": float(rng.normal(0.0, 0.05)),
                        "sec_bp_agg": float(rng.uniform(0.3, 1.5)),
                        "sec_ep_agg": float(rng.uniform(-0.05, 0.15)),
                        "sec_roe_ttm_agg": float(rng.uniform(-0.02, 0.25)),
                        "in_pool": in_p,
                    }
                )
        panel = pl.DataFrame(rows).sort(["symbol", "dt"])
        f_cut = dates[95]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > f_cut).then(pl.col("sec_ff_net_ratio") * -9.0).otherwise(pl.col("sec_ff_net_ratio")).alias("sec_ff_net_ratio"),
            pl.when(pl.col("dt") > f_cut).then(pl.col("sec_bp_agg") * 12.0).otherwise(pl.col("sec_bp_agg")).alias("sec_bp_agg"),
            pl.when(pl.col("dt") > f_cut).then(pl.col("sec_ep_agg") - 2.0).otherwise(pl.col("sec_ep_agg")).alias("sec_ep_agg"),
            pl.when(pl.col("dt") > f_cut).then(pl.col("sec_roe_ttm_agg") + 3.0).otherwise(pl.col("sec_roe_ttm_agg")).alias("sec_roe_ttm_agg"),
        )

        orig = compute_etf_fundamental_factors(panel).filter(pl.col("dt") <= f_cut).sort(["symbol", "dt"])
        pert = compute_etf_fundamental_factors(perturbed).filter(pl.col("dt") <= f_cut).sort(["symbol", "dt"])
        for col in (
            "sec_fund_flow_20d",
            "sec_fund_flow_accel",
            "sec_val_bp_pct",
            "sec_val_ep_pct",
            "sec_roe_ttm_level",
            "sec_roe_ttm_delta",
        ):
            np.testing.assert_allclose(
                orig.get_column(col).to_numpy().astype(float),
                pert.get_column(col).to_numpy().astype(float),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"Leakage in {col}",
            )

    def test_m2_pv_candidate_factors_have_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors import compute_etf_pv_factors, compute_etf_sector_factors

        rng = np.random.default_rng(77)
        start = date(2024, 1, 2)
        n_days = 100
        dates = [start + timedelta(days=i) for i in range(n_days)]
        rows = []
        for sym, in_p in (("159997.SZ", True), ("512800.SH", True), ("515220.SH", True), ("511010.SH", False)):
            prev_c = 1.0
            for di, dt in enumerate(dates):
                on_r = float(rng.normal(0.0, 0.005))
                id_r = float(rng.normal(0.0005, 0.015))
                o = max(0.2, prev_c * (1.0 + on_r))
                c = max(0.2, o * (1.0 + id_r))
                r1 = (c / prev_c - 1.0) if di > 0 else None
                amt = float(1e8 * np.exp(rng.normal(0.0, 0.4)))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "adj_open": o,
                        "adj_close": c,
                        "ret_1d": r1,
                        "amount": amt,
                        "amt_ma20": amt,
                        "sec_leader_spread": float(rng.normal(0.0, 0.01)),
                        "in_pool": in_p,
                    }
                )
                prev_c = c

        panel = pl.DataFrame(rows).sort(["symbol", "dt"])
        cutoff_dt = dates[75]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_open") * 5.0).otherwise(pl.col("adj_open")).alias("adj_open"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 7.0).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("ret_1d") * -4.0 + 0.1).otherwise(pl.col("ret_1d")).alias("ret_1d"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("amount") * 25.0).otherwise(pl.col("amount")).alias("amount"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("amt_ma20") * 25.0).otherwise(pl.col("amt_ma20")).alias("amt_ma20"),
            pl.when(pl.col("dt") > cutoff_dt).then(-0.2).otherwise(pl.col("sec_leader_spread")).alias("sec_leader_spread"),
        )

        orig = compute_etf_sector_factors(compute_etf_pv_factors(panel)).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])
        pert = compute_etf_sector_factors(compute_etf_pv_factors(perturbed)).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])

        for col in (
            "etf_intraday_vs_on_20d",
            "sec_leader_spread_20d",
            "etf_sharpe_20d",
            "etf_mom_60d_skip5",
            "etf_pv_corr_20d",
            "etf_up_vol_ratio_20d",
        ):
            np.testing.assert_allclose(
                orig.get_column(col).to_numpy().astype(float),
                pert.get_column(col).to_numpy().astype(float),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"Leakage in {col}",
            )

    def test_hierarchical_rank_alpha_has_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors.etf_fundamental import factor_sec_val_bp_pct
        from research.factors.etf_pv import compute_etf_pv_factors, factor_sec_intraday_clv_20d
        from research.strategies.etf_rotation.alpha_model import generate_alpha_scores

        rng = np.random.default_rng(101)
        start = date(2024, 1, 2)
        n_days = 110
        dates = [start + timedelta(days=i) for i in range(n_days)]
        rows = []
        for sym, in_p in (("159997.SZ", True), ("512800.SH", True), ("515220.SH", True), ("511010.SH", False)):
            px = 1.0
            for di, dt in enumerate(dates):
                r = float(rng.normal(0.0003, 0.015))
                px = max(0.2, px * (1.0 + r))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "adj_close": px,
                        "ret_1d": r if di > 0 else None,
                        "amt_ma20": float(1e8 * np.exp(rng.normal(0.0, 0.4))),
                        "sec_clv_aw": float(rng.uniform(-0.8, 0.8)),
                        "sec_bp_agg": float(rng.uniform(0.4, 1.4)),
                        "in_pool": in_p,
                    }
                )
        panel = pl.DataFrame(rows).sort(["symbol", "dt"])
        cutoff_dt = dates[85]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 6.0).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("ret_1d") * -4.0).otherwise(pl.col("ret_1d")).alias("ret_1d"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("amt_ma20") * 20.0).otherwise(pl.col("amt_ma20")).alias("amt_ma20"),
            pl.when(pl.col("dt") > cutoff_dt).then(-1.0).otherwise(pl.col("sec_clv_aw")).alias("sec_clv_aw"),
            pl.when(pl.col("dt") > cutoff_dt).then(10.0).otherwise(pl.col("sec_bp_agg")).alias("sec_bp_agg"),
        )

        def _run_hier(df_in: pl.DataFrame) -> pl.DataFrame:
            f_df = factor_sec_val_bp_pct(
                factor_sec_intraday_clv_20d(compute_etf_pv_factors(df_in))
            )
            f_df, sc_col, _ = generate_alpha_scores(
                f_df,
                {
                    "method": "hierarchical_rank",
                    "pillars": [
                        {"name": "pv", "weight": 0.5, "factors": {"sec_intraday_clv_20d": 1.0, "etf_sharpe_20d": 1.0}},
                        {"name": "val", "weight": 0.5, "factors": {"sec_val_bp_pct": 1.0}},
                    ],
                    "crowding_brake": {"enabled": True, "col": "crowd_amt_ts_pct", "threshold": 0.90, "max_penalty": 0.25},
                },
                out_prefix="h",
            )
            return f_df.filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"]).select(["symbol", "dt", str(sc_col)])

        orig = _run_hier(panel)
        pert = _run_hier(perturbed)
        col = orig.columns[-1]
        np.testing.assert_allclose(
            orig.get_column(col).to_numpy().astype(float),
            pert.get_column(col).to_numpy().astype(float),
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
            err_msg="Leakage in hierarchical_rank",
        )

    def test_cross_category_candidate_factors_have_zero_future_leakage(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors.etf_fundamental import compute_etf_fundamental_factors
        from research.factors.etf_pv import compute_etf_pv_factors

        rng = np.random.default_rng(2026)
        start = date(2024, 1, 2)
        n_days = 130
        dates = [start + timedelta(days=i) for i in range(n_days)]
        rows = []
        for sym, in_p in (("159997.SZ", True), ("512800.SH", True), ("515220.SH", True), ("511010.SH", False)):
            px = 1.0
            for di, dt in enumerate(dates):
                r = float(rng.normal(0.0002, 0.016))
                px = max(0.2, px * (1.0 + r))
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "adj_close": px,
                        "ret_1d": r if di > 0 else None,
                        "amt_ma20": float(1e8 * np.exp(rng.normal(0.0, 0.3))),
                        "sec_sp_agg": float(rng.uniform(0.2, 1.5)),
                        "sec_turn_agg": float(rng.uniform(0.005, 0.08)),
                        "in_pool": in_p,
                    }
                )
        panel = pl.DataFrame(rows).sort(["symbol", "dt"])
        cutoff_dt = dates[105]
        perturbed = panel.with_columns(
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("adj_close") * 9.0).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("ret_1d") * -6.0).otherwise(pl.col("ret_1d")).alias("ret_1d"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("sec_sp_agg") * 15.0).otherwise(pl.col("sec_sp_agg")).alias("sec_sp_agg"),
            pl.when(pl.col("dt") > cutoff_dt).then(pl.col("sec_turn_agg") * 20.0).otherwise(pl.col("sec_turn_agg")).alias("sec_turn_agg"),
        )

        orig = compute_etf_fundamental_factors(compute_etf_pv_factors(panel)).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])
        pert = compute_etf_fundamental_factors(compute_etf_pv_factors(perturbed)).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])

        for col in ("sec_val_sp_pct", "sec_turn_pct", "etf_low_vol_60d"):
            a = orig.get_column(col).to_numpy().astype(float)
            b = pert.get_column(col).to_numpy().astype(float)
            self.assertTrue(np.isfinite(a).sum() > 0, f"Expected finite values for {col} before cutoff")
            np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True, err_msg=f"Leakage in {col}")


if __name__ == "__main__":
    unittest.main()
