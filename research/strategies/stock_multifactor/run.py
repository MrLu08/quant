"""纯内存多因子与组合回测主脚本。

流程：
1. DuckDB 纯内存加载日频面板（缩放还原 + 后复权 + 沪深/ST/流动性过滤 + 防前视标记）
2. 按需（仅当目标/现役因子依赖 `raw/min_k` 时）DuckDB 流式聚合 min_k 日内特征
3. Polars 内存按注册表计算因子 -> MAD去极值 -> 行业/规模中性化 -> Z-Score -> 等权合成 score
4. 纯内存横截面因子快评（RankIC / 多头超额 / 空头贡献 / 换手 / 自相关 / IC衰减 / 现役相关性）
5. 可选 AKQuant 事件驱动组合精细回测（A股 T+1 / NextOpen 撮合 / Buffer / 费率滑点）
"""

from __future__ import annotations

import argparse
import importlib
import json
import resource
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from research.backtest import run_cross_section_backtest
from research.core import QuantDataLoader
from research.factors import (
    FACTOR_REGISTRY,
    PeriodSlice,
    combine_factors_equal_weight,
    compute_active_correlations,
    compute_ic_decay,
    evaluate_factor_cs,
    preprocess_factor,
)
from research.factors.store import DEFAULT_EVALS_PATH, DEFAULT_FACTORS_PATH, append_eval, load_factors


def _rss_mb() -> float:
    """获取当前进程峰值常驻内存（Linux ru_maxrss 为 KiB）。"""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _normalize_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """兼容旧版扁平配置（如 phase1_v1_clean.json）与新版五区块配置。"""
    window = raw_cfg.get("window") or {}
    universe = raw_cfg.get("universe") or {}
    preprocess = raw_cfg.get("preprocess") or {}
    eval_cfg = raw_cfg.get("eval") or {}

    markets = list(universe.get("markets") or raw_cfg.get("markets") or ["SH", "SZ"])
    exclude_st = bool(universe["exclude_st"] if "exclude_st" in universe else raw_cfg.get("exclude_st", False))
    min_listed_days = int(
        universe["min_listed_days"] if "min_listed_days" in universe else raw_cfg.get("min_listed_days", 60)
    )
    min_amt_ma20 = float(
        universe["min_amt_ma20"] if "min_amt_ma20" in universe else raw_cfg.get("min_amt_ma20", 0.0)
    )
    exclude_0930 = bool(
        universe["exclude_0930"] if "exclude_0930" in universe else raw_cfg.get("exclude_0930", True)
    )

    industry_col = (
        preprocess["industry_col"] if "industry_col" in preprocess else raw_cfg.get("industry_col", "sector_code")
    )
    size_col = preprocess["size_col"] if "size_col" in preprocess else raw_cfg.get("size_col", None)
    n_mad = float(preprocess.get("n_mad", raw_cfg.get("n_mad", 5.0)))
    min_ind_count = int(preprocess.get("min_ind_count", raw_cfg.get("min_ind_count", 5)))

    default_univ_id = (
        f"{'_'.join(m.lower() for m in markets)}"
        f"{'_no_st' if exclude_st else ''}"
        f"_listed{min_listed_days}d"
        f"_amt{int(min_amt_ma20 // 1_000_000)}m"
    )
    default_prep_id = f"mad{int(n_mad)}_{industry_col or 'noind'}_{size_col or 'nosize'}_zscore"

    n_quantiles_raw = eval_cfg["n_quantiles"] if "n_quantiles" in eval_cfg else raw_cfg.get("n_quantiles", 5)
    n_quantiles = int(n_quantiles_raw) if n_quantiles_raw is not None and int(n_quantiles_raw) >= 2 else None
    top_n_raw = eval_cfg["top_n"] if "top_n" in eval_cfg else raw_cfg.get("top_n", 50)
    top_n = int(top_n_raw) if top_n_raw is not None and int(top_n_raw) > 0 else None
    ret_mode = str(
        eval_cfg.get("ret_mode")
        or raw_cfg.get("ret_mode")
        or ("open_to_open" if "eval" in raw_cfg else "close_to_close")
    )
    one_way_cost = float(eval_cfg.get("one_way_cost", raw_cfg.get("one_way_cost", 0.0015)))

    return {
        "experiment": str(raw_cfg["experiment"]),
        "start_date": str(window.get("start_date") or raw_cfg["start_date"]),
        "end_date": str(window.get("end_date") or raw_cfg["end_date"]),
        "is_end": str(window.get("is_end") or raw_cfg["is_end"]),
        "oos_start": str(window.get("oos_start") or raw_cfg["oos_start"]),
        "warmup_days": int(window.get("warmup_days", raw_cfg.get("warmup_days", 90))),
        "universe_id": str(universe.get("id") or raw_cfg.get("universe_id") or default_univ_id),
        "markets": markets,
        "exclude_st": exclude_st,
        "min_listed_days": min_listed_days,
        "min_amt_ma20": min_amt_ma20,
        "exclude_0930": exclude_0930,
        "preprocess_id": str(preprocess.get("id") or raw_cfg.get("preprocess_id") or default_prep_id),
        "n_mad": n_mad,
        "industry_col": industry_col,
        "size_col": size_col,
        "min_ind_count": min_ind_count,
        "factors": list(raw_cfg["factors"]),
        "factor_directions": {str(k): float(v) for k, v in (raw_cfg.get("factor_directions") or {}).items()},
        "holding_days_eval": int(eval_cfg.get("holding_days", raw_cfg.get("holding_days_eval", 5))),
        "n_quantiles": n_quantiles,
        "ret_mode": ret_mode,
        "one_way_cost": one_way_cost,
        "top_n": top_n,
        "decay_horizons": [int(h) for h in (eval_cfg.get("decay_horizons") or raw_cfg.get("decay_horizons") or [1, 3, 5, 10, 20])],
        "load_min_k": raw_cfg.get("load_min_k"),
        "akquant": raw_cfg.get("akquant"),
    }


def _ordered_unique(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _resolve_factor_registry(
    needed_factors: Sequence[str],
    meta_map: dict[str, dict[str, Any]],
) -> None:
    """按因子台账 entrypoint 动态导入所需因子模块，确保 FACTOR_REGISTRY 就绪。"""
    import research.factors.classic_pv  # noqa: F401

    for fname in needed_factors:
        if fname in FACTOR_REGISTRY:
            continue
        meta = meta_map.get(fname)
        if meta and meta.get("entrypoint"):
            mod_name, _ = str(meta["entrypoint"]).split(":", 1)
            importlib.import_module(mod_name)
        if fname not in FACTOR_REGISTRY:
            raise KeyError(f"Factor {fname!r} is not registered in FACTOR_REGISTRY")


def _needs_min_k(
    needed_factors: Sequence[str],
    meta_map: dict[str, dict[str, Any]],
    override: bool | None,
) -> bool:
    if override is not None:
        return bool(override)
    for fname in needed_factors:
        meta = meta_map.get(fname)
        if meta is None:
            return True
        if "raw/min_k" in (meta.get("data_deps") or []):
            return True
    return False


def _format_decay_inline(decay_split: dict[str, float]) -> str:
    return " ".join(f"{k}:{v:.4f}" for k, v in decay_split.items())


def _round_eval_split(sm: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "n_periods",
        "n_phases",
        "coverage_rate",
        "mean_rank_ic",
        "rank_icir",
        "ls_ann_ret",
        "ls_sharpe",
        "ls_max_dd",
        "long_excess_ann_ret",
        "long_excess_sharpe",
        "long_excess_max_dd",
        "net_long_excess_ann_ret",
        "net_long_excess_sharpe",
        "net_long_excess_max_dd",
        "short_excess_ann_ret",
        "top_n_excess_ann_ret",
        "top_n_net_excess_ann_ret",
        "top_n_net_excess_sharpe",
        "top_n_turnover",
        "worst_phase_net_long_ex",
        "factor_autocorr",
        "monotonicity",
        "top_turnover",
    )
    out: dict[str, Any] = {}
    for k in keys:
        val = sm.get(k)
        if isinstance(val, int):
            out[k] = val
        elif isinstance(val, float):
            out[k] = round(val, 4)
    return out


def _derive_verdict(eval_splits: dict[str, dict[str, Any]]) -> str:
    oos = eval_splits.get("OOS") or {}
    oos_ric = float(oos.get("mean_rank_ic") or 0.0)
    oos_net_long_ex = float(oos.get("net_long_excess_ann_ret", oos.get("long_excess_ann_ret", 0.0)) or 0.0)
    if oos_ric >= 0.02 and oos_net_long_ex > 0.0:
        return "pass"
    if oos_ric >= 0.01:
        return "watch"
    return "fail"


def record_factor_evals(
    res: dict[str, Any],
    factors_path: Path | str = DEFAULT_FACTORS_PATH,
    evals_path: Path | str = DEFAULT_EVALS_PATH,
    report_path: str | None = None,
) -> list[str]:
    """将本次单因子诊断显式追加写入 factor_evals.jsonl，并输出建议状态。"""
    meta_rows = load_factors(factors_path)
    meta_map = {str(r["factor_id"]): r for r in meta_rows if "factor_id" in r}
    now = datetime.now().astimezone()
    run_at = now.isoformat(timespec="seconds")
    stamp = now.strftime("%Y%m%d_%H%M%S")
    exp = res["experiment"]
    cutoff = res["window"]["end"]
    em = res["eval_meta"]
    prefix = "o2o" if em["ret_mode"] == "open_to_open" else "c2c"
    horizon = f"{prefix}_{em['holding_days']}d"

    written_ids: list[str] = []
    for fname in res["eval_meta"]["target_factors"]:
        meta = meta_map.get(fname)
        if not meta:
            print(f"[record-eval] skip {fname}: not registered in {factors_path}", flush=True)
            continue
        col = f"{fname}_clean"
        splits_raw = res["factor_eval"][col]
        splits_compact = {sname: _round_eval_split(splits_raw[sname]) for sname in ("ALL", "IS", "OOS") if sname in splits_raw}
        verdict = _derive_verdict(splits_raw)
        ver = str(meta["version"])
        eval_id = f"eval_{stamp}_{exp}_{fname}_{ver}"
        decay_raw = res.get("ic_decay", {}).get(fname, {})
        decay_compact = {
            sname: {h: round(float(v), 4) for h, v in hmap.items()}
            for sname, hmap in decay_raw.items()
        }
        rec = {
            "eval_id": eval_id,
            "factor_id": fname,
            "factor_version": ver,
            "experiment": exp,
            "run_at": run_at,
            "data_cutoff": cutoff,
            "markets": res["eval_meta"]["markets"],
            "universe": res["eval_meta"]["universe_id"],
            "preprocess": res["eval_meta"]["preprocess_id"],
            "horizon": horizon,
            "direction_applied": res["eval_meta"]["directions"].get(fname, 1.0),
            "splits": splits_compact,
            "ic_decay": decay_compact,
            "corr_with_active_top3": res.get("active_corr", {}).get(fname, []),
            "verdict": verdict,
            "report_path": report_path,
            "notes": f"由 stock_multifactor.run --record-eval 自动写入 (eval_only={res['eval_meta']['eval_only']})",
        }
        append_eval(rec, evals_path)
        written_ids.append(eval_id)
        oos = splits_compact.get("OOS", {})
        print(
            f"[record-eval] appended {eval_id} | verdict={verdict} | "
            f"OOS_RIC={oos.get('mean_rank_ic', 0):.4f} LongEx={oos.get('long_excess_ann_ret', 0)*100:.2f}% | "
            f"当前 factors.jsonl status={meta.get('status')}（请人工审阅后决定是否更新）",
            flush=True,
        )
    return written_ids


def run_pipeline(
    cfg: dict[str, Any],
    export_report: str | None = None,
    export_review: str | None = None,
    factors_override: Sequence[str] | None = None,
    eval_only: bool = False,
    factors_path: Path | str = DEFAULT_FACTORS_PATH,
) -> dict[str, Any]:
    norm = _normalize_config(cfg)
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    target_factors = list(factors_override) if factors_override else list(norm["factors"])
    meta_rows = load_factors(factors_path)
    meta_map = {str(r["factor_id"]): r for r in meta_rows if "factor_id" in r}
    active_ref_factors = [
        str(r["factor_id"])
        for r in meta_rows
        if r.get("asset_class") == "cn_stock" and r.get("status") == "active" and "factor_id" in r
    ]
    needed_factors = _ordered_unique([*target_factors, *active_ref_factors])
    _resolve_factor_registry(needed_factors, meta_map)

    loader = QuantDataLoader()
    start_date: str = norm["start_date"]
    end_date: str = norm["end_date"]
    markets: tuple[str, ...] = tuple(norm["markets"])

    # 1. 加载日频面板
    t0 = time.perf_counter()
    daily_df = loader.load_daily_panel(
        start_date=start_date,
        end_date=end_date,
        markets=markets,
        min_listed_days=norm["min_listed_days"],
        warmup_days=norm["warmup_days"],
        exclude_st=norm["exclude_st"],
        min_amt_ma20=norm["min_amt_ma20"],
    )
    timings["1_load_daily_panel_s"] = round(time.perf_counter() - t0, 3)
    print(f"[S1] load_daily_panel: {timings['1_load_daily_panel_s']:.2f}s | rows={daily_df.height:,} | rss={_rss_mb():.0f}MB", flush=True)

    # 2. 按需流式聚合 min_k 分钟高频特征
    t0 = time.perf_counter()
    if _needs_min_k(needed_factors, meta_map, norm.get("load_min_k")):
        intra_df = loader.aggregate_intraday_features(
            start_date=start_date,
            end_date=end_date,
            markets=markets,
            exclude_0930=norm["exclude_0930"],
            warmup_days=norm["warmup_days"],
        )
        panel = daily_df.join(intra_df, on=["symbol", "dt"], how="left")
        del daily_df, intra_df
        panel = panel.with_columns(
            pl.when(pl.col("raw_vwap") > 0)
            .then(pl.col("close") / pl.col("raw_vwap") - 1.0)
            .otherwise(None)
            .alias("intra_vwap_bias")
        )
        timings["2_aggregate_min_k_s"] = round(time.perf_counter() - t0, 3)
        print(f"[S2] aggregate_min_k: {timings['2_aggregate_min_k_s']:.2f}s | rows={panel.height:,} | rss={_rss_mb():.0f}MB", flush=True)
    else:
        panel = daily_df
        del daily_df
        timings["2_aggregate_min_k_s"] = 0.0
        print("[S2] aggregate_min_k: skipped (no raw/min_k dependency)", flush=True)

    # 3. 按需计算纯内存因子 + 预处理 + 等权合成
    t0 = time.perf_counter()
    panel = panel.sort(["symbol", "dt"])
    for fname in needed_factors:
        panel = FACTOR_REGISTRY[fname](panel)

    start_dt = date.fromisoformat(start_date)
    end_dt = date.fromisoformat(end_date)
    panel = panel.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= end_dt))

    directions_map: dict[str, float] = {}
    for fname in needed_factors:
        if fname in norm["factor_directions"]:
            directions_map[fname] = norm["factor_directions"][fname]
        else:
            directions_map[fname] = float((meta_map.get(fname) or {}).get("expected_sign", 1.0))

    for fname in needed_factors:
        c_col = f"{fname}_clean"
        panel = preprocess_factor(
            panel,
            col=fname,
            out_col=c_col,
            n_mad=norm["n_mad"],
            industry_col=norm["industry_col"],
            size_col=norm["size_col"],
            min_ind_count=norm["min_ind_count"],
            date_col="dt",
        )
        d = directions_map[fname]
        if d != 1.0:
            panel = panel.with_columns((pl.col(c_col) * d).alias(c_col))

    target_clean_cols = [f"{f}_clean" for f in target_factors]
    panel = combine_factors_equal_weight(panel, factor_cols=target_clean_cols, out_col="score", date_col="dt")
    timings["3_factors_and_preprocess_s"] = round(time.perf_counter() - t0, 3)
    print(f"[S3] factors_and_preprocess: {timings['3_factors_and_preprocess_s']:.2f}s | rows={panel.height:,} | rss={_rss_mb():.0f}MB", flush=True)

    # 4. 因子快评（IS / OOS / ALL + IC衰减 + 现役相关性）
    t0 = time.perf_counter()
    is_end_dt = date.fromisoformat(norm["is_end"])
    oos_start_dt = date.fromisoformat(norm["oos_start"])
    periods = [
        PeriodSlice("ALL", start_dt, end_dt),
        PeriodSlice("IS", start_dt, is_end_dt),
        PeriodSlice("OOS", oos_start_dt, end_dt),
    ]
    holding_days = norm["holding_days_eval"]
    ret_mode = norm["ret_mode"]
    one_way_cost = norm["one_way_cost"]
    top_n = norm["top_n"]
    n_quantiles = norm["n_quantiles"]

    eval_targets = [*target_clean_cols]
    if len(target_factors) > 1 or not eval_only:
        eval_targets.append("score")

    factor_reports: dict[str, dict[str, Any]] = {}
    for col in eval_targets:
        factor_reports[col] = evaluate_factor_cs(
            panel,
            factor_col=col,
            ret_col=None,
            n_quantiles=n_quantiles,
            tradable_only=True,
            periods=periods,
            holding_days=holding_days,
            ret_mode=ret_mode,
            one_way_cost=one_way_cost,
            top_n=top_n,
        )

    ic_decay_reports: dict[str, dict[str, dict[str, float]]] = {}
    active_corr_reports: dict[str, list[list[Any]]] = {}
    for fname in target_factors:
        c_col = f"{fname}_clean"
        ic_decay_reports[fname] = compute_ic_decay(
            panel,
            factor_col=c_col,
            horizons=norm["decay_horizons"],
            tradable_only=True,
            periods=periods,
            ret_mode=ret_mode,
        )
        ref_cols = {ref: f"{ref}_clean" for ref in active_ref_factors if ref != fname}
        active_corr_reports[fname] = compute_active_correlations(
            panel,
            factor_col=c_col,
            reference_cols=ref_cols,
            tradable_only=True,
            top_k=3,
        )

    timings["4_factor_eval_s"] = round(time.perf_counter() - t0, 3)
    print(f"[S4] factor_eval ({len(eval_targets)} cols): {timings['4_factor_eval_s']:.2f}s | rss={_rss_mb():.0f}MB", flush=True)

    # 5. 可选 AKQuant 组合精细回测
    aq_cfg = norm.get("akquant")
    aq_report: dict[str, Any] | None = None
    if not eval_only and isinstance(aq_cfg, dict):
        t0 = time.perf_counter()
        aq_report = run_cross_section_backtest(
            panel,
            score_col="score",
            rebalance_freq=int(aq_cfg.get("rebalance_freq", 5)),
            top_n=int(aq_cfg.get("top_n", 50)),
            hold_top_n=int(aq_cfg["hold_top_n"]) if aq_cfg.get("hold_top_n") is not None else None,
            rebalance_tolerance=float(aq_cfg.get("rebalance_tolerance", 0.0)),
            initial_cash=float(aq_cfg.get("initial_cash", 1_000_000.0)),
            broker_profile=str(aq_cfg.get("broker_profile", "cn_stock_t1_low_fee")),
            is_end=norm["is_end"],
            oos_start=norm["oos_start"],
            export_report_path=export_report,
            export_review_path=export_review,
            report_title=str(
                aq_cfg.get("report_title", "多因子策略回测报告")
            ),
        )
        timings["5_akquant_backtest_s"] = round(time.perf_counter() - t0, 3)
        print(f"[S5] akquant_backtest: {timings['5_akquant_backtest_s']:.2f}s | rss={_rss_mb():.0f}MB", flush=True)
    else:
        timings["5_akquant_backtest_s"] = 0.0
        reason = "--eval-only" if eval_only else "no akquant config"
        print(f"[S5] akquant_backtest: skipped ({reason})", flush=True)

    timings["total_s"] = round(time.perf_counter() - t_all, 3)

    return {
        "experiment": norm["experiment"],
        "window": {"start": start_date, "end": end_date, "is_end": norm["is_end"], "oos_start": norm["oos_start"]},
        "eval_meta": {
            "universe_id": norm["universe_id"],
            "preprocess_id": norm["preprocess_id"],
            "markets": norm["markets"],
            "holding_days": holding_days,
            "ret_mode": ret_mode,
            "one_way_cost": one_way_cost,
            "top_n": top_n,
            "target_factors": target_factors,
            "directions": {f: directions_map[f] for f in target_factors},
            "eval_only": bool(eval_only or not isinstance(aq_cfg, dict)),
        },
        "panel_stats": {
            "rows": int(panel.height),
            "cols": int(panel.width),
            "n_days": int(panel.select("dt").n_unique()),
            "n_stocks": int(panel.select("symbol").n_unique()),
        },
        "timings": timings,
        "peak_rss_mb": round(_rss_mb(), 1),
        "factor_eval": factor_reports,
        "ic_decay": ic_decay_reports,
        "active_corr": active_corr_reports,
        "akquant": aq_report,
    }


def _print_summary(res: dict[str, Any]) -> None:
    em = res["eval_meta"]
    print(f"\n=== Factor Pipeline ({res['experiment']}) ===")
    print(
        f"Universe: {em['universe_id']} | Preprocess: {em['preprocess_id']} | "
        f"Holding: {em['holding_days']}d | Mode: {em['ret_mode']} | Cost: {em['one_way_cost']*100:.2f}% | TopN: {em['top_n']}"
    )
    ps = res["panel_stats"]
    print(f"Panel: {ps['rows']:,} rows x {ps['cols']} cols | {ps['n_days']} days | {ps['n_stocks']} stocks")
    print(f"Peak RSS: {res['peak_rss_mb']:.1f} MB | Timings(s): {res['timings']}")

    print(f"\n--- Factor Evaluation ({em['ret_mode']}, {em['holding_days']}d, All-Phase Mean) ---")
    header = (
        f"{'Factor':<20} {'Split':<5} {'RankIC':>7} {'ICIR':>7} {'LongEx':>8} {'NetLEx':>8} "
        f"{'TopNNet':>8} {'WorstPh':>8} {'ShortEx':>8} {'AutoC':>6} {'Turn':>6}"
    )
    print(header)
    print("-" * len(header))
    for fname, splits in res["factor_eval"].items():
        for sname in ("ALL", "IS", "OOS"):
            m = splits[sname]
            print(
                f"{fname:<20} {sname:<5} {m['mean_rank_ic']:>7.4f} {m['rank_icir']:>7.3f} "
                f"{m['long_excess_ann_ret']*100:>7.2f}% {m['net_long_excess_ann_ret']*100:>7.2f}% "
                f"{m['top_n_net_excess_ann_ret']*100:>7.2f}% {m['worst_phase_net_long_ex']*100:>7.2f}% "
                f"{m['short_excess_ann_ret']*100:>7.2f}% {m['factor_autocorr']:>6.3f} {m['top_turnover']*100:>5.1f}%"
            )

    if res.get("ic_decay"):
        print("\n--- IC Decay (RankIC by horizon) & Active Correlations ---")
        for fname in em["target_factors"]:
            decay = res["ic_decay"].get(fname, {})
            oos_decay = _format_decay_inline(decay.get("OOS") or decay.get("ALL") or {})
            all_decay = _format_decay_inline(decay.get("ALL") or {})
            corrs = res.get("active_corr", {}).get(fname, [])
            corr_str = ", ".join(f"{lbl}:{val:+.3f}" for lbl, val in corrs) if corrs else "(none)"
            print(f"{fname:<20} | ALL[{all_decay}] | OOS[{oos_decay}] | corr_active={corr_str}")

    aq_r = res.get("akquant")
    if not aq_r:
        return

    print("\n--- AKQuant Top-N Portfolio Backtest ---")
    print(
        f"Universe: {aq_r['full_universe_count']} -> Active: {aq_r['active_symbols_count']} | "
        f"Rebalances: {aq_r['rebalance_dates_count']} | Orders: {aq_r['orders_count']} | Trades: {aq_r['trades_count']}"
    )
    am = aq_r["metrics"]
    print(
        f"ALL: total={am['total_return_pct']:.2f}% | ann={am['annualized_return']*100:.2f}% | "
        f"sharpe={am['sharpe_ratio']:.2f} | maxDD={am['max_drawdown_pct']:.2f}% | "
        f"comm={am['total_commission']:.2f} | win={am['win_rate']:.1f}%"
    )
    for seg_name in ("IS", "OOS"):
        sm = aq_r["segments"].get(seg_name, {})
        if sm:
            print(
                f"{seg_name:<3}: days={sm['n_days']} | total={sm['total_return_pct']:.2f}% | "
                f"ann={sm['ann_return']*100:.2f}% | sharpe={sm['sharpe']:.2f} | maxDD={sm['max_dd_pct']:.2f}%"
            )
    if aq_r["top_reject_reasons"]:
        print(f"Top Reject Reasons: {aq_r['top_reject_reasons']}")
    exported = aq_r.get("exported_files") or {}
    if exported.get("report") or exported.get("review"):
        print(f"Exported HTML: {exported}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run in-memory multi-factor & AKQuant pipeline.")
    parser.add_argument(
        "--config",
        default="research/configs/phase1_v1_clean.json",
        help="Path to experiment JSON config.",
    )
    parser.add_argument(
        "--factors",
        default=None,
        help="Comma-separated factor IDs overriding config['factors'] (e.g. rev_20d,amt_ratio_20d).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run pure-memory factor diagnostics only and skip AKQuant portfolio backtest.",
    )
    parser.add_argument(
        "--record-eval",
        action="store_true",
        help="Explicitly append factor evaluation records to research/factors/factor_evals.jsonl.",
    )
    parser.add_argument(
        "--json-out",
        action="store_true",
        help="Print full JSON result to stdout (never writes factor files to disk).",
    )
    parser.add_argument(
        "--export-report",
        default=None,
        help="Optional path to export AKQuant HTML strategy report.",
    )
    parser.add_argument(
        "--export-review",
        default=None,
        help="Optional path to export AKQuant LWC trade review HTML (Top-5 active symbols).",
    )
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    override = [f.strip() for f in args.factors.split(",") if f.strip()] if args.factors else None
    res = run_pipeline(
        cfg,
        export_report=args.export_report,
        export_review=args.export_review,
        factors_override=override,
        eval_only=args.eval_only,
    )
    _print_summary(res)
    if args.record_eval:
        record_factor_evals(res, report_path=args.export_report)
    if args.json_out:
        print("\n=== JSON_RESULT_START ===")
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        print("=== JSON_RESULT_END ===")


if __name__ == "__main__":
    main()
