"""申万一级代表 ETF 轮动策略主入口（五模块可插拔架构 + AKQuant 免印花税撮合）。"""

from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

import research.factors.etf_fundamental  # noqa: F401
import research.factors.etf_pv  # noqa: F401
from research.backtest import prepare_target_weight_market_data, run_target_weight_backtest
from research.core import QuantDataLoader
from research.factors import FACTOR_REGISTRY
from research.factors.store import DEFAULT_FACTORS_PATH, load_factors
from research.strategies.etf_rotation.alpha_model import generate_alpha_scores
from research.strategies.etf_rotation.portfolio import (
    apply_risk_overlay,
    build_offensive_portfolio,
    compute_four_bucket_attribution,
    prepare_attribution_context,
    select_rebalance_dates,
)


_BT_WORKER_AQ_PD: Any = None


def _init_bt_worker(aq_pd: Any) -> None:
    global _BT_WORKER_AQ_PD
    _BT_WORKER_AQ_PD = aq_pd


def _run_bt_worker_task(task: dict[str, Any]) -> tuple[str, str, int, dict[str, Any]]:
    bt = run_target_weight_backtest(
        None,
        target_weights_by_date=task["tw"],
        initial_cash=task["initial_cash"],
        commission_rate=task["commission_rate"],
        stamp_tax_rate=task["stamp_tax_rate"],
        transfer_fee_rate=task["transfer_fee_rate"],
        min_commission=task["min_commission"],
        slippage_rate=task["slippage_rate"],
        volume_limit_pct=task["volume_limit_pct"],
        lot_size=task["lot_size"],
        t_plus_one=task["t_plus_one"],
        rebalance_tolerance=task["rebalance_tolerance"],
        is_end=task["is_end"],
        oos_start=task["oos_start"],
        export_report_path=task["export_path"],
        report_title=task["report_title"],
        include_daily_returns=True,
        precomputed_data=_BT_WORKER_AQ_PD,
    )
    return str(task["mode"]), str(task["sname"]), int(task["ph"]), bt


def _rss_mb() -> float:
    """获取当前进程峰值常驻内存（macOS 为 bytes，Linux 为 KiB）。"""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def _summarize_segment_phases(rows: list[dict[str, float]]) -> dict[str, float]:
    n = len(rows)
    ann = np.array([r["ann_ret"] for r in rows], dtype=float)
    shp = np.array([r["sharpe"] for r in rows], dtype=float)
    mdd = np.array([r["max_dd"] for r in rows], dtype=float)
    cal = np.array([r["calmar"] for r in rows], dtype=float)
    return {
        "n_phases": n,
        "ann_mean": float(np.mean(ann)),
        "ann_min": float(np.min(ann)),
        "ann_max": float(np.max(ann)),
        "ann_std": float(np.std(ann, ddof=1)) if n > 1 else 0.0,
        "sharpe_mean": float(np.mean(shp)),
        "sharpe_min": float(np.min(shp)),
        "max_dd_mean": float(np.mean(mdd)),
        "max_dd_worst": float(np.max(mdd)),
        "calmar_mean": float(np.mean(cal)),
    }


def _aggregate_attribution_phases(attr_list: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for sp in ("ALL", "IS", "OOS"):
        keys = ("real_arith_ann", "beta_ann", "timing_ann", "alpha_ann", "friction_ann", "sum_err_ann", "avg_eq_weight", "avg_def_weight")
        agg = {k: float(np.mean([a[sp][k] for a in attr_list])) for k in keys}
        agg["max_abs_daily_err"] = float(np.max([a[sp]["max_abs_daily_err"] for a in attr_list]))
        out[sp] = agg
    return out


_NONPV_DEPS = frozenset(
    {"raw/fund_flow_daily", "raw/valuation_daily", "raw/financial_indicator", "raw/financial_balance"}
)
_SIDE_COL_TO_FACTOR = {
    "crowd_amt_ts_pct": "etf_crowd_amt",
}


def _deep_merge_dict(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    """递归深合并两个配置字典（不修改原字典，保留未覆写的子字段）。"""
    out: dict[str, Any] = {
        k: (_deep_merge_dict(v, None) if isinstance(v, dict) else v)
        for k, v in base.items()
    }
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        elif isinstance(v, dict):
            out[k] = _deep_merge_dict(v, None)
        else:
            out[k] = v
    return out


def _resolve_required_factors(
    strategies_cfg: Sequence[dict[str, Any]],
    factors_path: Path | str = DEFAULT_FACTORS_PATH,
) -> tuple[list[str], bool, bool, bool]:
    """根据策略配置中引用的列名与 factors.jsonl 元信息，动态解析待算因子及底层数据依赖。"""
    meta_rows = load_factors(factors_path)
    meta_map = {str(r["factor_id"]): r for r in meta_rows if "factor_id" in r}

    raw_cols: list[str] = []
    for strat in strategies_cfg:
        alpha_cfg = strat.get("alpha") or {}
        raw_cols.extend(str(k) for k in (alpha_cfg.get("factors") or {}).keys())
        for pillar in alpha_cfg.get("pillars") or []:
            raw_cols.extend(str(k) for k in (pillar.get("factors") or {}).keys())
        brake_cfg = alpha_cfg.get("crowding_brake") or {}
        if bool(brake_cfg.get("enabled", False)) and brake_cfg.get("col"):
            raw_cols.append(str(brake_cfg["col"]))
        for ov in alpha_cfg.get("overlays") or []:
            if isinstance(ov, dict) and bool(ov.get("enabled", True)) and ov.get("col"):
                raw_cols.append(str(ov["col"]))

    target_factors: list[str] = []
    seen: set[str] = set()
    for col in raw_cols:
        fid = _SIDE_COL_TO_FACTOR.get(col, col)
        if fid not in seen:
            seen.add(fid)
            target_factors.append(fid)

    for fid in target_factors:
        if fid not in FACTOR_REGISTRY:
            meta = meta_map.get(fid)
            if meta and meta.get("entrypoint"):
                mod_name, _ = str(meta["entrypoint"]).split(":", 1)
                importlib.import_module(mod_name)
        if fid not in FACTOR_REGISTRY:
            raise KeyError(f"Referenced factor {fid!r} is not registered in FACTOR_REGISTRY")

    needs_sector_pv = False
    needs_min_k = False
    needs_nonpv = False
    for fid in target_factors:
        meta = meta_map.get(fid) or {}
        deps = set(meta.get("data_deps") or [])
        if deps & _NONPV_DEPS:
            needs_nonpv = True
        if "raw/min_k" in deps:
            needs_min_k = True
            needs_sector_pv = True
        elif "raw/stock_adj_factor" in deps or (
            ("raw/sw_clf_hist" in deps or meta.get("paradigm") == "bottom_up_sector") and not (deps & _NONPV_DEPS)
        ):
            needs_sector_pv = True

    return target_factors, needs_sector_pv, needs_min_k, needs_nonpv


def run_etf_framework_pipeline(cfg: dict[str, Any], output_dir: str | None = None) -> dict[str, Any]:
    """五模块可插拔 ETF 轮动流水线（M1 宇宙数据 → M2 Alpha → M3 进攻组合 → M4 风控 → M5 撮合归因）。"""
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    # M1: 资产宇宙与数据加载计划
    etf_to_sector: dict[str, str] = {str(k): str(v) for k, v in cfg["universe"].items()}
    sector_to_etf = {sec: sym for sym, sec in etf_to_sector.items()}
    pool_symbols = list(etf_to_sector.keys())

    risk_cfg: dict[str, Any] = cfg.get("risk") or {}
    strategies_cfg: list[dict[str, Any]] = list(cfg.get("strategies") or [])
    if not strategies_cfg:
        raise ValueError("framework_v1 requires non-empty strategies list")

    defense_symbols_set: set[str] = set()
    for r_src in [risk_cfg] + [s.get("risk") or {} for s in strategies_cfg]:
        dp_cfg = r_src.get("defense_pool") or {}
        if bool(dp_cfg.get("enabled", False)):
            defense_symbols_set.update(str(sym) for sym in (dp_cfg.get("weights") or {}).keys())
    defense_symbols = sorted(defense_symbols_set)
    all_symbols = sorted(set(pool_symbols + defense_symbols))

    target_factors, needs_sector_pv, needs_min_k, needs_nonpv = _resolve_required_factors(strategies_cfg)

    start_date = str(cfg["start_date"])
    end_date = str(cfg["end_date"])
    start_dt = date.fromisoformat(start_date)
    end_dt = date.fromisoformat(end_date)
    is_end = str(cfg["is_end"])
    oos_start = str(cfg["oos_start"])

    # [S1] 加载 ETF 日频后复权面板
    t0 = time.perf_counter()
    loader = QuantDataLoader()
    panel = loader.load_etf_daily_panel(
        symbols=all_symbols,
        start_date=start_date,
        end_date=end_date,
        warmup_days=int(cfg.get("warmup_days", 800)),
        min_listed_days=int(cfg.get("min_listed_days", 60)),
    ).with_columns(
        (pl.col("symbol").is_in(pool_symbols) & pl.col("tradable")).alias("in_pool")
    )
    timings["1_load_etf_s"] = round(time.perf_counter() - t0, 3)
    print(f"[S1] load_etf_panel: {timings['1_load_etf_s']:.3f}s | rows={panel.height:,} | rss={_rss_mb():.0f}MB", flush=True)

    # [S2] 按需加载 PIT 申万一级成分股日频/非量价特征
    t0 = time.perf_counter()
    if needs_sector_pv:
        sec_df = loader.load_sw_l1_bottom_up_daily(
            sector_to_etf=sector_to_etf,
            start_date=start_date,
            end_date=end_date,
            markets=("SH", "SZ"),
            warmup_days=int(cfg.get("sector_warmup_days", 90)),
            exclude_0930=True,
            include_intraday_min=needs_min_k,
        )
        panel = panel.join(sec_df, on=["symbol", "dt"], how="left")
        del sec_df
    if needs_nonpv:
        nonpv_df = loader.load_sw_l1_nonpv_daily(
            sector_to_etf=sector_to_etf,
            start_date=start_date,
            end_date=end_date,
            warmup_days=int(cfg.get("nonpv_warmup_days", 400)),
        )
        panel = panel.join(nonpv_df, on=["symbol", "dt"], how="left")
        del nonpv_df
    timings["2_load_sector_s"] = round(time.perf_counter() - t0, 3)
    print(
        f"[S2] load_sector_features: {timings['2_load_sector_s']:.3f}s | "
        f"sector_pv={needs_sector_pv} | nonpv={needs_nonpv} | rss={_rss_mb():.0f}MB",
        flush=True,
    )

    # [S3] M2 Alpha 因子按需计算、预热期波动率预计算与可插拔策略打分
    t0 = time.perf_counter()
    clean_ret_1d = pl.when(pl.col("ret_1d").is_finite()).then(pl.col("ret_1d").cast(pl.Float64)).otherwise(None)
    panel = panel.sort(["symbol", "dt"]).with_columns(
        pl.col("adj_close").shift(1).over("symbol").alias("prev_adj_close"),
        (clean_ret_1d.rolling_std(window_size=20, min_samples=15).over("symbol") * float(np.sqrt(252.0))).alias(
            "etf_vol_20d"
        ),
        (clean_ret_1d.rolling_std(window_size=60, min_samples=40).over("symbol") * float(np.sqrt(252.0))).alias(
            "etf_vol_60d"
        ),
    )
    for fname in target_factors:
        panel = FACTOR_REGISTRY[fname](panel, eligible_col="in_pool")

    port_cfg: dict[str, Any] = cfg.get("portfolio") or {}
    top_n = int(port_cfg.get("top_n", 5))
    raw_hold = port_cfg.get("hold_top_n", 8)
    hold_top_n: int | None = int(raw_hold) if raw_hold is not None else None
    weighting = str(port_cfg.get("weighting", "equal"))
    max_total_weight = float(risk_cfg.get("max_total_weight", 0.98))

    rebalance_modes = [str(m) for m in cfg.get("rebalance_modes", ["5d", "10d"])]
    sample_dates_df = panel.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= end_dt)).select(
        ["dt", "is_month_end"]
    ).unique()
    audit_mode = "5d" if "5d" in rebalance_modes else rebalance_modes[0]
    audit_dates = select_rebalance_dates(sample_dates_df, mode=audit_mode, phase=0)

    score_cols: dict[str, str | None] = {}
    crowding_audit: dict[str, dict[str, Any]] = {}
    for strat in strategies_cfg:
        sname = str(strat["name"])
        eff_port_cfg = _deep_merge_dict(port_cfg, strat.get("portfolio"))
        strat_top_n = int(eff_port_cfg.get("top_n", top_n))
        panel, s_col, audit = generate_alpha_scores(
            panel,
            strat.get("alpha"),
            out_prefix=f"strat_{sname}",
            rebal_dates_for_audit=audit_dates,
            top_n=strat_top_n,
            eligible_col="in_pool",
        )
        score_cols[sname] = s_col
        if audit is not None:
            crowding_audit[sname] = audit

    sample_panel = panel.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= end_dt)).sort(["symbol", "dt"])
    del panel

    attr_ctx = prepare_attribution_context(sample_panel)
    all_aq_pd = prepare_target_weight_market_data(sample_panel, active_list=all_symbols)
    timings["3_alpha_and_ctx_s"] = round(time.perf_counter() - t0, 3)
    print(
        f"[S3] alpha_and_context: {timings['3_alpha_and_ctx_s']:.3f}s | "
        f"sample_rows={sample_panel.height:,} | rss={_rss_mb():.0f}MB",
        flush=True,
    )

    # [S4] M3 + M4 + M5 并行 AKQuant 撮合与外部四笔归因
    t_bt_all = time.perf_counter()
    aq_cfg = cfg["akquant"]
    out_dir_path = Path(output_dir) if output_dir else None
    if out_dir_path is not None:
        out_dir_path.mkdir(parents=True, exist_ok=True)

    phase0_results: dict[str, dict[str, dict[str, Any]]] = {}
    phase_audit: dict[str, dict[str, dict[str, Any]]] = {}
    attribution_audit: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    mode_perf: dict[str, dict[str, Any]] = {}
    total_runs = 0
    workers = min(6, os.cpu_count() or 1)

    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_bt_worker,
        initargs=(all_aq_pd,),
    ) as executor:
        for mode in rebalance_modes:
            mode_clean = mode.strip().lower()
            if mode_clean == "month_end":
                step = 1
            elif mode_clean.endswith("d") and mode_clean[:-1].isdigit():
                step = int(mode_clean[:-1])
            else:
                raise ValueError(f"Unsupported rebalance mode: {mode!r}")

            t_mode = time.perf_counter()
            phase0_results[mode] = {}
            phase_audit[mode] = {}
            attribution_audit[mode] = {}

            tw_map: dict[tuple[str, int], dict[date, dict[str, float]]] = {}
            eff_def_map: dict[str, list[str]] = {}
            eff_max_w_map: dict[str, float] = {}
            tasks: list[dict[str, Any]] = []

            for strat in strategies_cfg:
                sname = str(strat["name"])
                s_col = score_cols[sname]
                title = str(strat.get("title", sname))
                eff_port_cfg = _deep_merge_dict(port_cfg, strat.get("portfolio"))
                strat_top_n = int(eff_port_cfg.get("top_n", top_n))
                raw_strat_hold = eff_port_cfg.get("hold_top_n", hold_top_n)
                strat_hold_top_n: int | None = int(raw_strat_hold) if raw_strat_hold is not None else None
                strat_weighting = str(eff_port_cfg.get("weighting", weighting))
                eff_risk_cfg = _deep_merge_dict(risk_cfg, strat.get("risk"))
                eff_max_w = float(eff_risk_cfg.get("max_total_weight", max_total_weight))
                eff_dp_cfg = eff_risk_cfg.get("defense_pool") or {}
                eff_def_syms = (
                    sorted(str(sym) for sym in (eff_dp_cfg.get("weights") or {}).keys())
                    if bool(eff_dp_cfg.get("enabled", False))
                    else []
                )
                eff_def_map[sname] = eff_def_syms
                eff_max_w_map[sname] = eff_max_w

                for ph in range(step):
                    r_dates = select_rebalance_dates(sample_panel, mode=mode, phase=ph)
                    off_tw = build_offensive_portfolio(
                        sample_panel,
                        rebal_dates=r_dates,
                        score_col=s_col,
                        top_n=strat_top_n,
                        hold_top_n=None if s_col is None else strat_hold_top_n,
                        weighting=strat_weighting,
                        eligible_col="in_pool",
                    )
                    tw = apply_risk_overlay(off_tw, panel=sample_panel, risk_cfg=eff_risk_cfg)
                    tw_map[(sname, ph)] = tw
                    export_path = (
                        str(out_dir_path / f"backtest_{mode}_{sname}.html")
                        if (out_dir_path is not None and ph == 0)
                        else None
                    )
                    tasks.append(
                        {
                            "mode": mode,
                            "sname": sname,
                            "ph": ph,
                            "tw": tw,
                            "initial_cash": float(aq_cfg.get("initial_cash", 1_000_000.0)),
                            "commission_rate": float(aq_cfg.get("commission_rate", 0.0001)),
                            "stamp_tax_rate": float(aq_cfg.get("stamp_tax_rate", 0.0)),
                            "transfer_fee_rate": float(aq_cfg.get("transfer_fee_rate", 0.0)),
                            "min_commission": float(aq_cfg.get("min_commission", 1.0)),
                            "slippage_rate": float(aq_cfg.get("slippage_rate", 0.0002)),
                            "volume_limit_pct": float(aq_cfg.get("volume_limit_pct", 0.25)),
                            "lot_size": int(aq_cfg.get("lot_size", 100)),
                            "t_plus_one": bool(aq_cfg.get("t_plus_one", True)),
                            "rebalance_tolerance": 0.0 if s_col is None else float(aq_cfg.get("rebalance_tolerance", 0.005)),
                            "is_end": is_end,
                            "oos_start": oos_start,
                            "export_path": export_path,
                            "report_title": f"{title} ({mode})",
                        }
                    )

            mode_runs = len(tasks)
            total_runs += mode_runs
            grouped: dict[str, dict[int, dict[str, Any]]] = {str(s["name"]): {} for s in strategies_cfg}
            for _, sname, ph, bt in executor.map(_run_bt_worker_task, tasks):
                grouped[sname][ph] = bt

            for strat in strategies_cfg:
                sname = str(strat["name"])
                seg_rows: dict[str, list[dict[str, float]]] = {"ALL": [], "IS": [], "OOS": []}
                attr_phases: list[dict[str, dict[str, float]]] = []
                total_rej = 0

                for ph in range(step):
                    bt = grouped[sname][ph]
                    daily_rets = bt.pop("daily_returns", {})
                    attr = compute_four_bucket_attribution(
                        sample_panel,
                        target_weights_by_date=tw_map[(sname, ph)],
                        akquant_daily_returns=daily_rets,
                        defense_symbols=eff_def_map[sname],
                        max_total_weight=eff_max_w_map[sname],
                        is_end=is_end,
                        oos_start=oos_start,
                        context=attr_ctx,
                    )
                    attr_phases.append(attr)
                    total_rej += int(bt.get("rejected_orders_count", 0))

                    if ph == 0:
                        phase0_results[mode][sname] = bt

                    for sp in ("ALL", "IS", "OOS"):
                        seg = bt["segments"].get(sp) or {}
                        ann_r = float(seg.get("ann_return", 0.0))
                        mdd = float(seg.get("max_dd_pct", 0.0)) / 100.0
                        seg_rows[sp].append(
                            {
                                "ann_ret": ann_r,
                                "sharpe": float(seg.get("sharpe", 0.0)),
                                "max_dd": mdd,
                                "calmar": (ann_r / mdd) if mdd > 1e-6 else 0.0,
                            }
                        )

                phase_audit[mode][sname] = {
                    "ALL": _summarize_segment_phases(seg_rows["ALL"]),
                    "IS": _summarize_segment_phases(seg_rows["IS"]),
                    "OOS": _summarize_segment_phases(seg_rows["OOS"]),
                    "total_rejected": total_rej,
                }
                attribution_audit[mode][sname] = _aggregate_attribution_phases(attr_phases)

            mode_el = round(time.perf_counter() - t_mode, 3)
            mode_perf[mode] = {
                "runs": mode_runs,
                "workers": workers,
                "elapsed_s": mode_el,
                "ms_per_run": round(mode_el * 1000.0 / max(mode_runs, 1), 2),
            }
            print(
                f"[S4] mode={mode:<9} ({mode_runs} AKQuant runs, workers={workers}): {mode_el:.3f}s "
                f"({mode_perf[mode]['ms_per_run']:.1f} ms/run wall) | rss={_rss_mb():.0f}MB",
                flush=True,
            )

    timings["4_akquant_and_attr_s"] = round(time.perf_counter() - t_bt_all, 3)
    timings["total_s"] = round(time.perf_counter() - t_all, 3)
    print(f"[S5] total_done: {timings['total_s']:.3f}s | total_runs={total_runs} | peak_rss={_rss_mb():.0f}MB", flush=True)

    return {
        "experiment": str(cfg["experiment"]),
        "mode": "framework_v1",
        "window": {"start": start_date, "end": end_date, "is_end": is_end, "oos_start": oos_start},
        "settings": {
            "top_n": top_n,
            "hold_top_n": hold_top_n,
            "weighting": weighting,
            "risk_mode": str(risk_cfg.get("mode", "passthrough")),
            "max_total_weight": max_total_weight,
            "defense_symbols": defense_symbols,
            "write_disk": out_dir_path is not None,
        },
        "panel_stats": {
            "rows": int(sample_panel.height),
            "symbols": int(sample_panel.select("symbol").n_unique()),
            "trading_days": int(sample_panel.select("dt").n_unique()),
        },
        "timings": timings,
        "mode_perf": mode_perf,
        "total_runs": total_runs,
        "peak_rss_mb": round(_rss_mb(), 1),
        "crowding_audit": crowding_audit,
        "phase0_results": phase0_results,
        "phase_audit": phase_audit,
        "attribution_audit": attribution_audit,
    }


def _print_framework_summary(res: dict[str, Any]) -> None:
    print(f"\n=== ETF 5-Module Framework ({res['experiment']}) ===")
    ps = res["panel_stats"]
    st = res["settings"]
    cash_buf_pct = (1.0 - float(st["max_total_weight"])) * 100.0
    print(
        f"Panel: {ps['rows']:,} rows | {ps['symbols']} ETFs | {ps['trading_days']} days | "
        f"RiskMode={st['risk_mode']} (max_w={st['max_total_weight']:.2f}, CashBuf={cash_buf_pct:.1f}%) | WriteDisk={st['write_disk']}"
    )
    print(f"Perf: total={res['timings']['total_s']:.3f}s | runs={res['total_runs']} | PeakRSS={res['peak_rss_mb']:.1f}MB | Stages={res['timings']}")
    print(f"ModePerf: {res['mode_perf']}")
    if res.get("crowding_audit"):
        print(f"CrowdingAudit: {res['crowding_audit']}")

    for mode in res["phase_audit"]:
        print(f"\n--- [IS 2021-2025 主裁决口径] {mode} 全相位对比 (Buy-{st['top_n']}/Hold-{st['hold_top_n']}, {st['weighting']}, Risk={st['risk_mode']}) ---")
        ihdr = (
            f"{'Strategy':<18} {'Ph':>2} {'IS_Ann':>8} {'WorstPh':>8} {'BestPh':>8} {'PhStd':>7} "
            f"{'ShpMean':>8} {'ShpMin':>7} {'MDDMean':>8} {'MDDWrst':>8} {'Calmar':>7} {'AvgEqW':>7} {'Rej':>4}"
        )
        print(ihdr)
        print("-" * len(ihdr))
        for sname, pa in res["phase_audit"][mode].items():
            a = pa["IS"]
            at = res["attribution_audit"][mode][sname]["IS"]
            print(
                f"{sname:<18} {a['n_phases']:>2d} {a['ann_mean']*100:>7.2f}% {a['ann_min']*100:>7.2f}% "
                f"{a['ann_max']*100:>7.2f}% {a['ann_std']*100:>6.2f}% {a['sharpe_mean']:>8.2f} {a['sharpe_min']:>7.2f} "
                f"{a['max_dd_mean']*100:>7.2f}% {a['max_dd_worst']*100:>7.2f}% {a['calmar_mean']:>7.2f} "
                f"{at['avg_eq_weight']*100:>6.1f}% {pa['total_rejected']:>4d}"
            )

        print(f"\n--- [IS 2021-2025 四笔归因账本 (全相位均值, 年化算术贡献)] {mode} ---")
        ahdr = (
            f"{'Strategy':<18} {'RealArith':>10} {'Beta':>8} {'Timing':>8} {'Alpha':>8} {'Friction':>9} "
            f"{'MaxAbsErr':>10} {'Ph0_CAGR':>9} {'Ph0_Trd':>8} {'Ph0_Comm':>9}"
        )
        print(ahdr)
        print("-" * len(ahdr))
        for sname, att in res["attribution_audit"][mode].items():
            s = att["IS"]
            bt0 = res["phase0_results"][mode][sname]
            is0 = bt0["segments"].get("IS") or {}
            print(
                f"{sname:<18} {s['real_arith_ann']*100:>9.2f}% {s['beta_ann']*100:>7.2f}% {s['timing_ann']*100:>7.2f}% "
                f"{s['alpha_ann']*100:>7.2f}% {s['friction_ann']*100:>8.2f}% {s['max_abs_daily_err']:>10.2e} "
                f"{is0.get('ann_return', 0.0)*100:>8.2f}% {bt0['trades_count']:>8d} {bt0['metrics']['total_commission']:>9.2f}"
            )

        print(f"\n--- [OOS 2026 开箱对照 (严禁反调参数)] {mode} 全相位均值 + 四笔归因 ---")
        ohdr = (
            f"{'Strategy':<18} {'OOS_Ann':>8} {'WorstPh':>8} {'ShpMean':>8} {'MDDMean':>8} "
            f"{'RealArith':>10} {'Beta':>8} {'Timing':>8} {'Alpha':>8} {'Friction':>9} {'AvgEqW':>7}"
        )
        print(ohdr)
        print("-" * len(ohdr))
        for sname, pa in res["phase_audit"][mode].items():
            o = pa["OOS"]
            s = res["attribution_audit"][mode][sname]["OOS"]
            print(
                f"{sname:<18} {o['ann_mean']*100:>7.2f}% {o['ann_min']*100:>7.2f}% {o['sharpe_mean']:>8.2f} "
                f"{o['max_dd_mean']*100:>7.2f}% {s['real_arith_ann']*100:>9.2f}% {s['beta_ann']*100:>7.2f}% "
                f"{s['timing_ann']*100:>7.2f}% {s['alpha_ann']*100:>7.2f}% {s['friction_ann']*100:>8.2f}% {s['avg_eq_weight']*100:>6.1f}%"
            )

    if "5d" in res["phase0_results"]:
        print("\n--- [5d Phase 0 分年度收益率] ---")
        yhdr = f"{'Strategy':<18} {'2021':>8} {'2022':>8} {'2023':>8} {'2024':>8} {'2025':>8} {'2026YTD':>8}"
        print(yhdr)
        print("-" * len(yhdr))
        for sname, bt in res["phase0_results"]["5d"].items():
            ar = bt.get("annual_returns", {})
            cols = [f"{ar.get(str(y), 0.0)*100:>7.2f}%" for y in range(2021, 2027)]
            print(f"{sname:<18} " + " ".join(cols))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SW-L1 ETF rotation pipeline.")
    parser.add_argument("--config", default="research/configs/etf_sw_l1_framework_v1.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--json-out", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    mode = cfg.get("mode")
    if mode != "framework_v1":
        raise ValueError(f"Unsupported run mode {mode!r}; expected 'framework_v1'")
    res = run_etf_framework_pipeline(cfg, output_dir=args.output_dir)
    _print_framework_summary(res)
    if args.json_out:
        print("\n=== JSON_RESULT_START ===")
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        print("=== JSON_RESULT_END ===")


if __name__ == "__main__":
    main()
