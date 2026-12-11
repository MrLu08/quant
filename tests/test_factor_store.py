"""Unit tests for research/factors/store.py, eval.py, and 4-layer research alignment."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.factors.store import (
    DEFAULT_EVALS_PATH,
    DEFAULT_FACTORS_PATH,
    FACTORS_DIR,
    _matches_search,
    append_eval,
    check_dataset_deps,
    format_factor_detail,
    format_factor_table,
    load_evals,
    load_factors,
    scan_registered_factors_ast,
    upsert_factor,
    validate_catalog,
)


class TestFactorStore(unittest.TestCase):
    def test_real_catalog_valid_and_contains_baseline_stock_factors(self) -> None:
        factors = load_factors(DEFAULT_FACTORS_PATH)
        evals = load_evals(DEFAULT_EVALS_PATH)
        self.assertGreaterEqual(len(factors), 5)
        self.assertGreaterEqual(len(evals), 5)

        errors = validate_catalog(DEFAULT_FACTORS_PATH, DEFAULT_EVALS_PATH)
        self.assertEqual(errors, [])

        status_map = {f["factor_id"]: f["status"] for f in factors}
        expected_baseline = {
            "rev_20d": "active",
            "amt_ratio_20d": "active",
            "vol_20d": "watch",
            "intra_pv_corr_20d": "rejected",
            "close30_ratio_20d": "rejected",
        }
        for fid, expected_status in expected_baseline.items():
            self.assertEqual(status_map.get(fid), expected_status)

        table = format_factor_table(factors, evals)
        self.assertIn("rev_20d", table)
        self.assertIn(f"Factor Store: {len(factors)} factors | {len(evals)} evals", table)

    def test_ast_bidirectional_alignment_across_factors_dir(self) -> None:
        ast_map = scan_registered_factors_ast(FACTORS_DIR)
        self.assertTrue(
            {"rev_20d", "vol_20d", "amt_ratio_20d", "intra_pv_corr_20d", "close30_ratio_20d"}.issubset(
                ast_map.keys()
            )
        )
        errors = validate_catalog(
            DEFAULT_FACTORS_PATH,
            DEFAULT_EVALS_PATH,
            registered_names=ast_map.keys(),
        )
        self.assertEqual(errors, [])

    def test_detail_and_search_helpers(self) -> None:
        factors = load_factors(DEFAULT_FACTORS_PATH)
        evals = load_evals(DEFAULT_EVALS_PATH)
        detail = format_factor_detail("rev_20d", factors, evals)
        self.assertIn("=== Factor Detail: rev_20d (v1) ===", detail)
        self.assertIn("Evaluation History", detail)
        self.assertIn("eval_20261205_phase1_v1_clean_rev_20d_v1", detail)

        with self.assertRaises(KeyError):
            format_factor_detail("nonexistent_factor_xyz", factors, evals)

        matched = [f["factor_id"] for f in factors if _matches_search(f, "反转")]
        self.assertIn("rev_20d", matched)

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for runtime import test")
    def test_runtime_imports_registry_and_entrypoints(self) -> None:
        import research.backtest  # noqa: F401
        import research.factors.classic_pv  # noqa: F401
        import research.factors.eval  # noqa: F401
        import research.strategies.stock_multifactor.run as run_mod
        from research.factors import FACTOR_REGISTRY

        factors = load_factors(DEFAULT_FACTORS_PATH)
        for f in factors:
            ep = f.get("entrypoint") or ""
            if ":" in ep:
                mod_name, fn_name = ep.split(":", 1)
                mod = importlib.import_module(mod_name)
                fn = getattr(mod, fn_name)
                self.assertTrue(callable(fn), f"entrypoint {ep} is not callable")

        errors = validate_catalog(
            DEFAULT_FACTORS_PATH,
            DEFAULT_EVALS_PATH,
            registered_names=FACTOR_REGISTRY.keys(),
        )
        self.assertEqual(errors, [])

        # Verify both legacy flat config and new sectioned config normalize cleanly
        legacy_cfg = json.loads((REPO_ROOT / "research" / "configs" / "phase1_v1_clean.json").read_text(encoding="utf-8"))
        sec_cfg = json.loads((REPO_ROOT / "research" / "configs" / "stock_eval_hs_a_30m.json").read_text(encoding="utf-8"))
        norm_legacy = run_mod._normalize_config(legacy_cfg)
        norm_sec = run_mod._normalize_config(sec_cfg)
        self.assertEqual(norm_legacy["holding_days_eval"], 5)
        self.assertEqual(norm_sec["universe_id"], "hs_a_no_st_listed60d_amt30m")
        self.assertEqual(norm_sec["decay_horizons"], [1, 3, 5, 10, 20])

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for eval metrics test")
    def test_eval_metrics_excess_decay_and_active_corr(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors import (
            PeriodSlice,
            compute_active_correlations,
            compute_ic_decay,
            evaluate_factor_cs,
        )

        rng = np.random.default_rng(7)
        n_stocks = 40
        n_days = 45
        start = date(2024, 1, 2)
        rows = []
        for si in range(n_stocks):
            sym = f"{600000 + si:06d}.SH"
            price = 10.0 + si * 0.1
            for di in range(n_days):
                dt = start + timedelta(days=di)
                sig = float(si - n_stocks / 2.0) / 10.0 + float(rng.normal(0, 0.2))
                noise_sig = float(rng.normal(0, 1.0))
                fwd1 = 0.002 * sig + float(rng.normal(0, 0.005))
                price = price * (1.0 + fwd1)
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "adj_close": price,
                        "sig": sig,
                        "sig_clone": sig * 0.9 + 0.1 * noise_sig,
                        "sig_ortho": noise_sig,
                        "fwd_ret_1d": fwd1,
                        "tradable": True,
                    }
                )
        df = pl.DataFrame(rows).sort(["symbol", "dt"])

        res = evaluate_factor_cs(
            df,
            factor_col="sig",
            ret_col="fwd_ret_1d",
            n_quantiles=5,
            periods=[PeriodSlice("ALL", None, None)],
            holding_days=1,
        )["ALL"]
        for key in (
            "long_excess_ann_ret",
            "long_excess_sharpe",
            "long_excess_max_dd",
            "short_excess_ann_ret",
            "factor_autocorr",
        ):
            self.assertIn(key, res)
        self.assertGreater(res["mean_rank_ic"], 0.1)
        self.assertGreater(res["long_excess_ann_ret"], 0.0)
        self.assertGreater(res["factor_autocorr"], 0.5)

        decay = compute_ic_decay(
            df,
            factor_col="sig",
            horizons=(1, 3, 5),
            periods=[PeriodSlice("ALL", None, None)],
        )["ALL"]
        self.assertEqual(set(decay.keys()), {"1d", "3d", "5d"})
        self.assertGreater(decay["1d"], 0.1)

        corrs = compute_active_correlations(
            df,
            factor_col="sig",
            reference_cols={"clone_ref": "sig_clone", "ortho_ref": "sig_ortho"},
            top_k=2,
        )
        self.assertEqual(corrs[0][0], "clone_ref")
        self.assertGreater(corrs[0][1], 0.8)

    @unittest.skipUnless(importlib.util.find_spec("polars") is not None, "polars required for phase1 eval test")
    def test_t1_buyable_all_phase_net_cost_topn_yearly_and_etf_mode(self) -> None:
        import numpy as np
        import polars as pl

        from research.factors import PeriodSlice, compute_ic_decay, evaluate_factor_cs

        rng = np.random.default_rng(123)
        n_stocks = 36
        # Span 2024 + 2025 across ~60 days to verify yearly split + 3-day all-phase tranching
        start = date(2024, 12, 1)
        n_days = 65
        dates = [start + timedelta(days=i) for i in range(n_days)]
        rows = []
        for si in range(n_stocks):
            sym = f"{600000 + si:06d}.SH"
            px = 10.0 + si * 0.2
            for di, dt in enumerate(dates):
                sig = float(si - n_stocks / 2.0) / 10.0 + float(rng.normal(0, 0.35))
                r = 0.0015 * sig + float(rng.normal(0, 0.008))
                open_px = max(1.0, px * (1.0 + float(rng.normal(0, 0.002))))
                px = max(1.0, px * (1.0 + r))
                # Inject a T+1 one-word limit-up on si=0, di=10 with extreme future jump on di=11..15
                is_one_word = bool(si == 0 and di == 11)
                is_limit_up = bool(si == 0 and di == 11)
                is_suspended = bool(si == 1 and di == 11)
                if si in (0, 1) and di == 14:
                    open_px = open_px * 3.0
                rows.append(
                    {
                        "symbol": sym,
                        "dt": dt,
                        "adj_open": open_px,
                        "adj_close": px,
                        "sig": sig if di % 17 != 0 or si < 32 else None,
                        "tradable": True,
                        "in_pool": True,
                        "is_suspended": is_suspended,
                        "is_one_word": is_one_word,
                        "is_limit_up": is_limit_up,
                    }
                )
        df = pl.DataFrame(rows).sort(["symbol", "dt"])

        # 1. All-phase h=3, open_to_open, top_n=10, cost=0 vs cost=0.002
        res0 = evaluate_factor_cs(
            df,
            factor_col="sig",
            ret_col=None,
            n_quantiles=5,
            periods=[PeriodSlice("ALL", None, None)],
            holding_days=3,
            ret_mode="open_to_open",
            one_way_cost=0.0,
            top_n=10,
        )["ALL"]
        res_cost = evaluate_factor_cs(
            df,
            factor_col="sig",
            ret_col=None,
            n_quantiles=5,
            periods=[PeriodSlice("ALL", None, None)],
            holding_days=3,
            ret_mode="open_to_open",
            one_way_cost=0.002,
            top_n=10,
        )["ALL"]

        self.assertEqual(res_cost["n_phases"], 3)
        self.assertLessEqual(res_cost["worst_phase_net_long_ex"], res_cost["net_long_excess_ann_ret"] + 1e-12)
        self.assertLessEqual(res_cost["net_long_excess_ann_ret"], res_cost["best_phase_net_long_ex"] + 1e-12)
        self.assertLess(res_cost["net_long_excess_ann_ret"], res0["long_excess_ann_ret"])
        self.assertLess(res_cost["top_n_net_excess_ann_ret"], res_cost["top_n_excess_ann_ret"])
        self.assertGreater(res_cost["coverage_rate"], 0.9)
        self.assertIn("2024", res_cost["yearly"])
        self.assertIn("2025", res_cost["yearly"])

        # 2. Verify T+1 one-word limit-up / suspended rows are excluded at T=dates[10]
        from research.factors.eval import _attach_forward_return

        attached = _attach_forward_return(df, holding_days=3, ret_mode="open_to_open")
        t10 = attached.filter((pl.col("dt") == dates[10]) & pl.col("symbol").is_in(["600000.SH", "600001.SH"]))
        self.assertEqual(t10.filter(pl.col("_t1_buyable")).height, 0)

        # 3. ETF-style parameterized call (in_pool, min_cs_n=10, n_quantiles=None, custom rebal_dates)
        rebal_subset = dates[::10]
        etf_res = evaluate_factor_cs(
            df.filter(pl.col("symbol") <= "600019.SH"),
            factor_col="sig",
            ret_col=None,
            n_quantiles=None,
            eligible_col="in_pool",
            min_cs_n=10,
            one_way_cost=0.0003,
            top_n=3,
            holding_days=10,
            ret_mode="open_to_open",
            rebal_dates=rebal_subset,
            periods=[PeriodSlice("ALL", None, None)],
        )["ALL"]
        self.assertEqual(etf_res["quantiles_ann_ret"], {})
        self.assertEqual(etf_res["n_phases"], 1)
        self.assertGreater(etf_res["top_n_turnover"], 0.0)

        # 4. Dual-mode compute_ic_decay
        d_o2o = compute_ic_decay(df, factor_col="sig", horizons=(1, 3, 5), ret_mode="open_to_open")["ALL"]
        d_c2c = compute_ic_decay(df, factor_col="sig", horizons=(1, 3, 5), ret_mode="close_to_close")["ALL"]
        self.assertEqual(set(d_o2o.keys()), {"1d", "3d", "5d"})
        self.assertEqual(set(d_c2c.keys()), {"1d", "3d", "5d"})
        self.assertGreater(d_c2c["1d"], 0.1)

    def test_upsert_append_foreign_key_and_dataset_deps_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f_path = root / "factors.jsonl"
            e_path = root / "factor_evals.jsonl"

            rec_v1 = {
                "factor_id": "demo_mom",
                "version": "v1",
                "name_cn": "示例动量",
                "asset_class": "cn_stock",
                "paradigm": "cross_section",
                "category": "momentum",
                "formula": "adj_close_t / adj_close_{t-20} - 1",
                "expected_sign": 1,
                "economic_logic": "趋势延续",
                "entrypoint": "research.factors.classic_pv:factor_rev_20d",
                "data_deps": ["raw/day_k", "raw/stock_adj_factor"],
                "freq": "daily",
                "status": "testing",
                "latest_eval_id": "eval_demo_1",
                "created_at": "2026-12-08",
                "updated_at": "2026-12-08",
            }
            upsert_factor(rec_v1, f_path)
            self.assertEqual(len(load_factors(f_path)), 1)

            rec_v1_updated = {**rec_v1, "status": "active", "updated_at": "2026-12-09"}
            upsert_factor(rec_v1_updated, f_path)
            loaded = load_factors(f_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["status"], "active")

            errs_missing_fk = validate_catalog(f_path, e_path)
            self.assertTrue(any("latest_eval_id" in e for e in errs_missing_fk))

            ev = {
                "eval_id": "eval_demo_1",
                "factor_id": "demo_mom",
                "factor_version": "v1",
                "experiment": "demo_exp",
                "run_at": "2026-12-08T17:00:00+08:00",
                "horizon": "fwd_ret_5d",
                "splits": {"ALL": {"mean_rank_ic": 0.03}},
                "verdict": "pass",
            }
            append_eval(ev, e_path)
            self.assertEqual(validate_catalog(f_path, e_path), [])
            with self.assertRaises(ValueError):
                append_eval(ev, e_path)

            cat_path = root / "dataset_catalog.json"
            cat_path.write_text(
                json.dumps(
                    {
                        "datasets": {
                            "raw/day_k": {"files": 37, "status": "ok", "max_date": "2026-12-04"},
                            "raw/stock_adj_factor": {"files": 6, "status": "stale", "max_date": "2026-10-30"},
                        }
                    }
                ),
                encoding="utf-8",
            )
            deps_ok_stale = check_dataset_deps(loaded, cat_path)
            info = deps_ok_stale[("demo_mom", "v1")]
            self.assertEqual(info["missing"], [])
            self.assertEqual(info["stale"], ["raw/stock_adj_factor"])
            self.assertEqual(info["effective_max_date"], "2026-10-30")

            upsert_factor(
                {**rec_v1_updated, "factor_id": "demo_missing", "data_deps": ["raw/nonexistent"], "latest_eval_id": None},
                f_path,
            )
            errs_dep = validate_catalog(f_path, e_path, dataset_catalog_path=cat_path)
            self.assertTrue(any("raw/nonexistent" in e for e in errs_dep))


if __name__ == "__main__":
    unittest.main()
