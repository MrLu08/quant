"""行业 ETF 因子多频率体检实验室（纯内存，复用共享 eval.py 统计内核）。

核心诊断维度：
1. 多频率实战对比（5d 周频 / 10d 双周频 / 20d / 自然月末，T+1 open_to_open，万3单边成本，全相位均值 & 最差相位）；
2. 双口径 IC 衰减（1/3/5/10/20d，open_to_open vs close_to_close 识别隔夜跳空与最佳调仓周期）；
3. 分年度稳定度（2021~2025 IS 严格主筛选 + 2026 OOS 开箱对照，检验 2022/2024 电风扇市韧性）；
4. 因子两两截面 Rank 相关性矩阵（识别 |corr| >= 0.65 共线因子对）。

默认零写盘；仅当显式传入 `--export-md` 或 `--record-eval` 时落盘。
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

import research.factors.etf_fundamental  # noqa: F401
import research.factors.etf_pv  # noqa: F401
from research.core import QuantDataLoader
from research.factors import (
    FACTOR_REGISTRY,
    PeriodSlice,
    apply_signal_ema,
    compute_active_correlations,
    compute_ic_decay,
    evaluate_factor_cs,
)
from research.factors.store import DEFAULT_EVALS_PATH, DEFAULT_FACTORS_PATH, append_eval, load_factors


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _ordered_unique(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _resolve_etf_registry(target_factors: Sequence[str], meta_map: dict[str, dict[str, Any]]) -> None:
    for fname in target_factors:
        if fname in FACTOR_REGISTRY:
            continue
        meta = meta_map.get(fname)
        if meta and meta.get("entrypoint"):
            mod_name, _ = str(meta["entrypoint"]).split(":", 1)
            importlib.import_module(mod_name)
        if fname not in FACTOR_REGISTRY:
            raise KeyError(f"Factor {fname!r} is not registered in FACTOR_REGISTRY")


_NONPV_DEPS = frozenset(
    {"raw/fund_flow_daily", "raw/valuation_daily", "raw/financial_indicator", "raw/financial_balance"}
)


def _needs_sector_bottom_up(target_factors: Sequence[str], meta_map: dict[str, dict[str, Any]]) -> tuple[bool, bool]:
    need_sector = False
    need_min_k = False
    for fname in target_factors:
        meta = meta_map.get(fname) or {}
        deps = set(meta.get("data_deps") or [])
        if "raw/min_k" in deps:
            need_min_k = True
            need_sector = True
        elif "raw/stock_adj_factor" in deps or (
            ("raw/sw_clf_hist" in deps or meta.get("paradigm") == "bottom_up_sector") and not (deps & _NONPV_DEPS)
        ):
            need_sector = True
    return need_sector, need_min_k


def _needs_sector_nonpv(target_factors: Sequence[str], meta_map: dict[str, dict[str, Any]]) -> bool:
    for fname in target_factors:
        deps = set((meta_map.get(fname) or {}).get("data_deps") or [])
        if deps & _NONPV_DEPS:
            return True
    return False


def _normalize_etf_eval_config(cfg: dict[str, Any]) -> dict[str, Any]:
    win = cfg["window"]
    univ = cfg["universe"]
    ev = cfg["eval"]
    etf_to_sector = {str(k): str(v) for k, v in univ["etf_to_sector"].items()}
    return {
        "experiment": str(cfg["experiment"]),
        "start_date": str(win["start_date"]),
        "end_date": str(win["end_date"]),
        "is_end": str(win["is_end"]),
        "oos_start": str(win["oos_start"]),
        "warmup_days": int(win.get("warmup_days", 800)),
        "sector_warmup_days": int(win.get("sector_warmup_days", 90)),
        "universe_id": str(univ.get("id", "sw_l1_24_rep_etfs")),
        "markets": list(univ.get("markets", ["SH", "SZ"])),
        "min_listed_days": int(univ.get("min_listed_days", 60)),
        "exclude_0930": bool(univ.get("exclude_0930", True)),
        "defense_symbol": str(univ.get("defense_symbol", "511010.SH")),
        "etf_to_sector": etf_to_sector,
        "factors": [str(f) for f in cfg["factors"]],
        "factor_directions": {str(k): float(v) for k, v in (cfg.get("factor_directions") or {}).items()},
        "eligible_col": str(ev.get("eligible_col", "in_pool")),
        "min_cs_n": int(ev.get("min_cs_n", 12)),
        "n_quantiles": int(ev["n_quantiles"]) if ev.get("n_quantiles") else None,
        "top_n": int(ev["top_n"]) if ev.get("top_n") else 5,
        "ret_mode": str(ev.get("ret_mode", "open_to_open")),
        "one_way_cost": float(ev.get("one_way_cost", 0.0003)),
        "compare_horizons": [int(h) for h in ev.get("compare_horizons", [5, 10, 20])],
        "include_month_end": bool(ev.get("include_month_end", True)),
        "decay_horizons": [int(h) for h in ev.get("decay_horizons", [1, 3, 5, 10, 20])],
    }


def _attach_month_end_o2o_return(sample_panel: pl.DataFrame) -> tuple[pl.DataFrame, list[date]]:
    """构造严格月末 T+1 开盘买、下一月末 T+1 开盘卖的实际月度收益面板。"""
    with_t1 = sample_panel.sort(["symbol", "dt"]).with_columns(
        pl.col("adj_open").shift(-1).over("symbol").alias("_t1_open")
    )
    me_df = (
        with_t1.filter(pl.col("is_month_end"))
        .sort(["symbol", "dt"])
        .with_columns(
            (
                pl.when((pl.col("_t1_open") > 0) & pl.col("_t1_open").shift(-1).over("symbol").is_finite())
                .then(pl.col("_t1_open").shift(-1).over("symbol") / pl.col("_t1_open") - 1.0)
                .otherwise(None)
            ).alias("_fwd_me_o2o_ret")
        )
    )
    me_dates = sorted(me_df.select("dt").unique().get_column("dt").to_list())
    return me_df, me_dates


def run_etf_factor_lab(
    cfg: dict[str, Any],
    factors_override: Sequence[str] | None = None,
    horizons_override: Sequence[int] | None = None,
    top_n_override: int | None = None,
    ema_spans: Sequence[int] = (),
    factors_path: Path | str = DEFAULT_FACTORS_PATH,
) -> dict[str, Any]:
    """执行 ETF 因子多频率纯内存体检，返回结构化诊断结果（默认零写盘）。"""
    norm = _normalize_etf_eval_config(cfg)
    target_factors = _ordered_unique(list(factors_override) if factors_override else norm["factors"])
    horizons = [int(h) for h in horizons_override] if horizons_override else norm["compare_horizons"]
    top_n = int(top_n_override) if top_n_override is not None else norm["top_n"]

    meta_rows = load_factors(factors_path)
    meta_map = {str(r["factor_id"]): r for r in meta_rows if "factor_id" in r}
    _resolve_etf_registry(target_factors, meta_map)

    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    loader = QuantDataLoader()

    etf_to_sector = norm["etf_to_sector"]
    sector_to_etf = {sec: sym for sym, sec in etf_to_sector.items()}
    pool_symbols = list(etf_to_sector.keys())
    all_symbols = sorted(set(pool_symbols + [norm["defense_symbol"]]))

    # 1. 加载 ETF 日频后复权面板
    t0 = time.perf_counter()
    panel = loader.load_etf_daily_panel(
        symbols=all_symbols,
        start_date=norm["start_date"],
        end_date=norm["end_date"],
        warmup_days=norm["warmup_days"],
        min_listed_days=norm["min_listed_days"],
    ).with_columns(
        (pl.col("symbol").is_in(pool_symbols) & pl.col("tradable")).alias(norm["eligible_col"])
    )
    timings["1_load_etf_s"] = round(time.perf_counter() - t0, 3)

    # 2. 按需加载 PIT 申万一级自下而上成分股日/分钟聚合特征
    t0 = time.perf_counter()
    need_sector, need_min_k = _needs_sector_bottom_up(target_factors, meta_map)
    if need_sector:
        sec_df = loader.load_sw_l1_bottom_up_daily(
            sector_to_etf=sector_to_etf,
            start_date=norm["start_date"],
            end_date=norm["end_date"],
            markets=tuple(norm["markets"]),
            warmup_days=norm["sector_warmup_days"],
            exclude_0930=norm["exclude_0930"],
            include_intraday_min=need_min_k,
        )
        panel = panel.join(sec_df, on=["symbol", "dt"], how="left")
        del sec_df
        timings["2_load_sector_s"] = round(time.perf_counter() - t0, 3)
    else:
        timings["2_load_sector_s"] = 0.0

    # 2b. 按需加载 PIT 申万一级非量价聚合特征（资金流 / 整体法估值 / PIT 财报）
    t0 = time.perf_counter()
    if _needs_sector_nonpv(target_factors, meta_map):
        nonpv_df = loader.load_sw_l1_nonpv_daily(
            sector_to_etf=sector_to_etf,
            start_date=norm["start_date"],
            end_date=norm["end_date"],
            markets=tuple(norm["markets"]),
            warmup_days=norm["sector_warmup_days"],
        )
        panel = panel.join(nonpv_df, on=["symbol", "dt"], how="left")
        del nonpv_df
        timings["2b_load_nonpv_s"] = round(time.perf_counter() - t0, 3)
    else:
        timings["2b_load_nonpv_s"] = 0.0

    # 3. 计算全部候选因子并构造已对齐方向的评估列
    t0 = time.perf_counter()
    panel = panel.sort(["symbol", "dt"])
    for fname in target_factors:
        panel = FACTOR_REGISTRY[fname](panel, eligible_col=norm["eligible_col"])

    start_dt = date.fromisoformat(norm["start_date"])
    end_dt = date.fromisoformat(norm["end_date"])
    sample_panel = panel.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= end_dt)).sort(["symbol", "dt"])
    del panel

    directions: dict[str, float] = {}
    eval_cols: dict[str, str] = {}
    for fname in target_factors:
        d = float(norm["factor_directions"].get(fname, (meta_map.get(fname) or {}).get("expected_sign", 1.0)))
        directions[fname] = d
        ecol = f"_eval_{fname}"
        eval_cols[fname] = ecol
        sample_panel = sample_panel.with_columns(
            (pl.col(fname) * d if d != 1.0 else pl.col(fname)).alias(ecol)
        )

    clean_ema = [int(s) for s in ema_spans if int(s) >= 2]
    ema_cols: dict[str, list[tuple[int, str]]] = {f: [] for f in target_factors}
    for fname in target_factors:
        for sp in clean_ema:
            c_ema = f"{eval_cols[fname]}_ema{sp}"
            sample_panel = apply_signal_ema(
                sample_panel,
                col=eval_cols[fname],
                span=sp,
                date_col="dt",
                symbol_col="symbol",
                out_col=c_ema,
                re_zscore=False,
            )
            ema_cols[fname].append((sp, c_ema))
    timings["3_compute_s"] = round(time.perf_counter() - t0, 3)

    # 4. 多频率评测（5d / 10d / 20d / 月末 + IC衰减 + 相关性矩阵）
    t0 = time.perf_counter()
    periods = [
        PeriodSlice("ALL", start_dt, end_dt),
        PeriodSlice("IS", start_dt, date.fromisoformat(norm["is_end"])),
        PeriodSlice("OOS", date.fromisoformat(norm["oos_start"]), end_dt),
    ]
    is_only_periods = [PeriodSlice("IS", start_dt, date.fromisoformat(norm["is_end"]))]

    elig = norm["eligible_col"]
    min_cs_n = norm["min_cs_n"]
    n_q = norm["n_quantiles"]
    cost = norm["one_way_cost"]
    primary_mode = norm["ret_mode"]
    contrast_mode = "close_to_close" if primary_mode == "open_to_open" else "open_to_open"

    me_df: pl.DataFrame | None = None
    me_dates: list[date] = []
    if norm["include_month_end"]:
        me_df, me_dates = _attach_month_end_o2o_return(sample_panel)

    horizon_evals: dict[str, dict[str, dict[str, Any]]] = {}
    contrast_evals: dict[str, dict[str, dict[str, Any]]] = {}
    decay_primary: dict[str, dict[str, dict[str, float]]] = {}
    decay_contrast: dict[str, dict[str, dict[str, float]]] = {}
    ema_evals: dict[str, dict[str, dict[str, Any]]] = {}

    for fname in target_factors:
        ecol = eval_cols[fname]
        horizon_evals[fname] = {}
        contrast_evals[fname] = {}
        for h in horizons:
            hk = f"{h}d"
            horizon_evals[fname][hk] = evaluate_factor_cs(
                sample_panel,
                factor_col=ecol,
                ret_col=None,
                n_quantiles=n_q,
                tradable_only=True,
                eligible_col=elig,
                min_cs_n=min_cs_n,
                periods=periods,
                holding_days=h,
                ret_mode=primary_mode,
                one_way_cost=cost,
                top_n=top_n,
            )
            contrast_evals[fname][hk] = evaluate_factor_cs(
                sample_panel,
                factor_col=ecol,
                ret_col=None,
                n_quantiles=n_q,
                tradable_only=True,
                eligible_col=elig,
                min_cs_n=min_cs_n,
                periods=periods,
                holding_days=h,
                ret_mode=contrast_mode,
                one_way_cost=cost,
                top_n=top_n,
            )
        if me_df is not None and me_dates:
            horizon_evals[fname]["MonthEnd"] = evaluate_factor_cs(
                me_df,
                factor_col=ecol,
                ret_col="_fwd_me_o2o_ret",
                ret_mode=None,
                n_quantiles=n_q,
                tradable_only=True,
                eligible_col=elig,
                min_cs_n=min_cs_n,
                periods=periods,
                holding_days=21,
                rebal_dates=me_dates,
                one_way_cost=cost,
                top_n=top_n,
            )

        decay_primary[fname] = compute_ic_decay(
            sample_panel,
            factor_col=ecol,
            horizons=norm["decay_horizons"],
            tradable_only=True,
            eligible_col=elig,
            min_cs_n=min_cs_n,
            periods=periods,
            ret_mode=primary_mode,
        )
        decay_contrast[fname] = compute_ic_decay(
            sample_panel,
            factor_col=ecol,
            horizons=norm["decay_horizons"],
            tradable_only=True,
            eligible_col=elig,
            min_cs_n=min_cs_n,
            periods=periods,
            ret_mode=contrast_mode,
        )

        if ema_cols[fname]:
            ema_evals[fname] = {}
            for sp, ec_name in ema_cols[fname]:
                ema_evals[fname][f"ema{sp}"] = {}
                for h in horizons:
                    ema_evals[fname][f"ema{sp}"][f"{h}d"] = evaluate_factor_cs(
                        sample_panel,
                        factor_col=ec_name,
                        ret_col=None,
                        n_quantiles=n_q,
                        tradable_only=True,
                        eligible_col=elig,
                        min_cs_n=min_cs_n,
                        periods=is_only_periods,
                        holding_days=h,
                        ret_mode=primary_mode,
                        one_way_cost=cost,
                        top_n=top_n,
                    )

    # 5. IS（2021~2025）横截面 Rank 两两相关性矩阵
    is_end_dt = date.fromisoformat(norm["is_end"])
    is_panel = sample_panel.filter(pl.col("dt") <= is_end_dt)
    corr_matrix: dict[str, dict[str, float]] = {f: {} for f in target_factors}
    ref_map = {f: eval_cols[f] for f in target_factors}
    for fname in target_factors:
        corr_matrix[fname][fname] = 1.0
        pairs = compute_active_correlations(
            is_panel,
            factor_col=eval_cols[fname],
            reference_cols=ref_map,
            tradable_only=True,
            eligible_col=elig,
            min_cs_n=min_cs_n,
            top_k=len(target_factors),
        )
        for other, val in pairs:
            corr_matrix[fname][other] = float(val)

    timings["4_eval_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(time.perf_counter() - t_all, 3)

    return {
        "experiment": norm["experiment"],
        "window": {
            "start": norm["start_date"],
            "end": norm["end_date"],
            "is_end": norm["is_end"],
            "oos_start": norm["oos_start"],
        },
        "eval_meta": {
            "universe_id": norm["universe_id"],
            "ret_mode": primary_mode,
            "contrast_mode": contrast_mode,
            "one_way_cost": cost,
            "top_n": top_n,
            "n_quantiles": n_q,
            "min_cs_n": min_cs_n,
            "horizons": [f"{h}d" for h in horizons] + (["MonthEnd"] if norm["include_month_end"] else []),
            "target_factors": target_factors,
            "directions": directions,
            "eval_only": True,
        },
        "panel_stats": {
            "rows": int(sample_panel.height),
            "symbols": int(sample_panel.select("symbol").n_unique()),
            "n_days": int(sample_panel.select("dt").n_unique()),
            "n_month_ends": len(me_dates),
        },
        "timings": timings,
        "peak_rss_mb": round(_rss_mb(), 1),
        "horizon_evals": horizon_evals,
        "contrast_evals": contrast_evals,
        "ic_decay": decay_primary,
        "contrast_ic_decay": decay_contrast,
        "corr_matrix": corr_matrix,
        "ema_evals": ema_evals,
    }


def _pct(val: float) -> str:
    return f"{val * 100:+.2f}%"


def _print_etf_lab_report(res: dict[str, Any]) -> None:
    em = res["eval_meta"]
    ps = res["panel_stats"]
    print(f"\n=== ETF Factor Lab ({res['experiment']}) ===")
    print(
        f"Universe: {em['universe_id']} | Mode: {em['ret_mode']} (vs {em['contrast_mode']}) | "
        f"Cost: {em['one_way_cost']*100:.2f}% | TopN: {em['top_n']} | Q: {em['n_quantiles']}"
    )
    print(
        f"Window: {res['window']['start']}~{res['window']['end']} (IS<={res['window']['is_end']}, OOS>={res['window']['oos_start']}) | "
        f"Panel: {ps['rows']:,} rows, {ps['n_days']} days, {ps['n_month_ends']} month-ends"
    )
    print(f"Timings(s): {res['timings']} | Peak RSS: {res['peak_rss_mb']:.1f}MB")

    # Table 1A: IS Multi-Frequency Comparison
    print("\n--- [Table 1A] 样本内 IS (2021~2025) 多频率实战对比 (open_to_open, 全相位均值) ---")
    h1 = (
        f"{'Factor':<21} {'Freq':<9} {'Dir':>3} {'Cov':>6} {'RankIC':>8} {'ICIR':>7} "
        f"{'Top5Net':>9} {'WorstPh5':>9} {'Q4Net':>8} {'AutoC':>6} {'Turn5':>6} {'c2c_RIC':>8}"
    )
    print(h1)
    print("-" * len(h1))
    for fname in em["target_factors"]:
        d_str = "+1" if em["directions"][fname] >= 0 else "-1"
        for hk in em["horizons"]:
            m = res["horizon_evals"][fname][hk]["IS"]
            cm = (res["contrast_evals"].get(fname) or {}).get(hk, {}).get("IS")
            c_ric = f"{cm['mean_rank_ic']:>+8.4f}" if cm else f"{'N/A':>8}"
            print(
                f"{fname:<21} {hk:<9} {d_str:>3} {m['coverage_rate']*100:>5.1f}% "
                f"{m['mean_rank_ic']:>+8.4f} {m['rank_icir']:>+7.3f} "
                f"{_pct(m['top_n_net_excess_ann_ret']):>9} {_pct(m['worst_phase_top_n_net_ex']):>9} "
                f"{_pct(m['net_long_excess_ann_ret']):>8} {m['factor_autocorr']:>6.3f} "
                f"{m['top_n_turnover']*100:>5.1f}% {c_ric}"
            )

    # Table 1B: OOS Holdout Inspection (2026)
    print("\n--- [Table 1B] 样本外 OOS (2026) 开箱对照 (严禁反调参数) ---")
    print(h1)
    print("-" * len(h1))
    for fname in em["target_factors"]:
        d_str = "+1" if em["directions"][fname] >= 0 else "-1"
        for hk in em["horizons"]:
            m = res["horizon_evals"][fname][hk]["OOS"]
            cm = (res["contrast_evals"].get(fname) or {}).get(hk, {}).get("OOS")
            c_ric = f"{cm['mean_rank_ic']:>+8.4f}" if cm else f"{'N/A':>8}"
            print(
                f"{fname:<21} {hk:<9} {d_str:>3} {m['coverage_rate']*100:>5.1f}% "
                f"{m['mean_rank_ic']:>+8.4f} {m['rank_icir']:>+7.3f} "
                f"{_pct(m['top_n_net_excess_ann_ret']):>9} {_pct(m['worst_phase_top_n_net_ex']):>9} "
                f"{_pct(m['net_long_excess_ann_ret']):>8} {m['factor_autocorr']:>6.3f} "
                f"{m['top_n_turnover']*100:>5.1f}% {c_ric}"
            )

    # Table 2: Dual-Mode IC Decay
    print("\n--- [Table 2] 双口径 RankIC 衰减曲线 (IS 2021~2025 vs OOS 2026) ---")
    for fname in em["target_factors"]:
        is_o2o = " ".join(f"{k}:{v:+.4f}" for k, v in (res["ic_decay"][fname].get("IS") or {}).items())
        is_c2c = " ".join(f"{k}:{v:+.4f}" for k, v in (res["contrast_ic_decay"][fname].get("IS") or {}).items())
        oos_o2o = " ".join(f"{k}:{v:+.4f}" for k, v in (res["ic_decay"][fname].get("OOS") or {}).items())
        print(f"  {fname:<21} | IS  o2o=[{is_o2o}] | c2c=[{is_c2c}]")
        print(f"  {'':<21} | OOS o2o=[{oos_o2o}]")

    # Table 3: Year-by-Year Breakdown (5d, 10d & 20d)
    ref_horizons = [hk for hk in ("5d", "10d", "20d") if hk in em["horizons"]] or em["horizons"][:1]
    print(f"\n--- [Table 3] 分年度稳健性拆解 (检验 2022/2024 电风扇市, 口径={','.join(ref_horizons)}) ---")
    for hk in ref_horizons:
        print(f"  [{hk} 全相位均值]")
        for fname in em["target_factors"]:
            yearly = res["horizon_evals"][fname][hk]["ALL"].get("yearly") or {}
            cells = [
                f"{yr}:{ym['mean_rank_ic']:+.3f}({ym['top_n_net_excess_ann_ret']*100:+.1f}%)"
                for yr, ym in sorted(yearly.items())
            ]
            print(f"    {fname:<21} | " + " | ".join(cells))

    # Table 4: Pairwise Correlation Matrix (IS)
    print("\n--- [Table 4] IS (2021~2025) 因子截面 Rank 相关矩阵 (|corr| >= 0.65 标 * 提示共线) ---")
    fnames = em["target_factors"]
    short_names = [f[:12] for f in fnames]
    chdr = f"{'Factor':<21} " + " ".join(f"{s:>12}" for s in short_names)
    print(chdr)
    print("-" * len(chdr))
    high_pairs: list[tuple[str, str, float]] = []
    for i, f1 in enumerate(fnames):
        vals = []
        for j, f2 in enumerate(fnames):
            c = float(res["corr_matrix"][f1].get(f2, 0.0))
            mark = "*" if i != j and abs(c) >= 0.65 else " "
            vals.append(f"{c:>+11.3f}{mark}")
            if i < j and abs(c) >= 0.65:
                high_pairs.append((f1, f2, c))
        print(f"{f1:<21} " + " ".join(vals))
    if high_pairs:
        print("  [Collinearity Alert]: " + "; ".join(f"{a} <-> {b} ({c:+.3f})" for a, b, c in high_pairs))
    else:
        print("  [Collinearity Alert]: 无 |corr| >= 0.65 高共线因子对")

    if res.get("ema_evals"):
        print("\n--- [Optional] EMA 时序平滑对照 (IS) ---")
        for fname, emap in res["ema_evals"].items():
            for tag, hmap in emap.items():
                cells = [
                    f"{hk}:RIC={hm['IS']['mean_rank_ic']:+.4f}/Top5Net={_pct(hm['IS']['top_n_net_excess_ann_ret'])}/Turn={hm['IS']['top_n_turnover']*100:.1f}%"
                    for hk, hm in hmap.items()
                ]
                print(f"  {fname:<21} ({tag}) | " + " | ".join(cells))


def _render_markdown(res: dict[str, Any]) -> str:
    em = res["eval_meta"]
    lines = [
        f"# ETF 因子多频率体检报告（`{res['experiment']}`）",
        "",
        f"- **标的池**：`{em['universe_id']}` | **口径**：`{em['ret_mode']}` | **单边成本**：`{em['one_way_cost']*100:.2f}%` | **Top-N**：`{em['top_n']}`",
        f"- **区间**：`{res['window']['start']} ~ {res['window']['end']}`（IS 截止 `{res['window']['is_end']}`，OOS 起始 `{res['window']['oos_start']}`）",
        "",
        "## 1. IS (2021~2025) 多频率实战表现",
        "",
        "| 因子 | 周期 | 方向 | 覆盖率 | RankIC | ICIR | Top5 扣费净超额 | 最差相位净超额 | 换手率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fname in em["target_factors"]:
        d_str = "+1" if em["directions"][fname] >= 0 else "-1"
        for hk in em["horizons"]:
            m = res["horizon_evals"][fname][hk]["IS"]
            lines.append(
                f"| `{fname}` | `{hk}` | {d_str} | {m['coverage_rate']*100:.1f}% | "
                f"{m['mean_rank_ic']:+.4f} | {m['rank_icir']:+.3f} | "
                f"{_pct(m['top_n_net_excess_ann_ret'])} | {_pct(m['worst_phase_top_n_net_ex'])} | "
                f"{m['top_n_turnover']*100:.1f}% |"
            )
    return "\n".join(lines) + "\n"


def _record_primary_evals(
    res: dict[str, Any],
    horizon_key: str,
    factors_path: Path | str = DEFAULT_FACTORS_PATH,
    evals_path: Path | str = DEFAULT_EVALS_PATH,
    report_path: str | None = None,
) -> None:
    meta_rows = load_factors(factors_path)
    meta_map = {str(r["factor_id"]): r for r in meta_rows if "factor_id" in r}
    now = datetime.now().astimezone()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    run_at = now.isoformat(timespec="seconds")
    em = res["eval_meta"]
    prefix = "o2o" if em["ret_mode"] == "open_to_open" else "c2c"
    for fname in em["target_factors"]:
        splits = res["horizon_evals"][fname][horizon_key]
        is_m = splits["IS"]
        oos_m = splits["OOS"]
        verdict = "pass" if is_m["mean_rank_ic"] >= 0.02 and is_m["top_n_net_excess_ann_ret"] > 0 else (
            "watch" if is_m["mean_rank_ic"] >= 0.005 else "fail"
        )
        corrs = sorted(
            ((k, round(v, 4)) for k, v in res["corr_matrix"][fname].items() if k != fname),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:3]
        rec = {
            "eval_id": f"eval_{stamp}_{res['experiment']}_{horizon_key}_{fname}",
            "factor_id": fname,
            "factor_version": (meta_map.get(fname) or {}).get("version", "v1"),
            "experiment": res["experiment"],
            "run_at": run_at,
            "data_cutoff": res["window"]["end"],
            "markets": ["SH", "SZ"],
            "universe": em["universe_id"],
            "preprocess": (meta_map.get(fname) or {}).get("preprocess_profile", "pool_centered_rank"),
            "horizon": f"{prefix}_{horizon_key}",
            "direction_applied": int(em["directions"][fname]),
            "splits": {
                sp: {
                    "n_periods": int(splits[sp]["n_periods"]),
                    "mean_rank_ic": round(float(splits[sp]["mean_rank_ic"]), 4),
                    "rank_icir": round(float(splits[sp]["rank_icir"]), 3),
                    "top_n_net_excess_ann_ret": round(float(splits[sp]["top_n_net_excess_ann_ret"]), 4),
                    "worst_phase_top_n_net_ex": round(float(splits[sp]["worst_phase_top_n_net_ex"]), 4),
                    "top_n_turnover": round(float(splits[sp]["top_n_turnover"]), 4),
                }
                for sp in ("ALL", "IS", "OOS")
            },
            "corr_with_active_top3": [[k, v] for k, v in corrs],
            "verdict": verdict,
            "report_path": report_path,
            "notes": f"etf factor_lab {horizon_key} o2o; IS RankIC={is_m['mean_rank_ic']:+.4f}, OOS RankIC={oos_m['mean_rank_ic']:+.4f}",
        }
        append_eval(rec, evals_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="ETF Factor Lab (multi-horizon, in-memory).")
    parser.add_argument("--config", default="research/configs/etf_eval_sw_l1_24.json")
    parser.add_argument("--factors", default=None, help="Comma-separated factor IDs overriding config.")
    parser.add_argument("--horizons", default=None, help="Comma-separated holding days (e.g. 5,10,20).")
    parser.add_argument("--top-n", type=int, default=None, help="Override Top-N ETF count.")
    parser.add_argument("--ema", default=None, help="Comma-separated causal EMA spans (e.g. 3,5).")
    parser.add_argument("--export-md", default=None, help="Optional Markdown report path.")
    parser.add_argument("--record-eval", action="store_true", help="Explicitly append eval records to factor_evals.jsonl.")
    parser.add_argument("--record-horizon", default="10d", help="Horizon key to record when --record-eval is set.")
    parser.add_argument("--json-out", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    f_over = [x.strip() for x in args.factors.split(",") if x.strip()] if args.factors else None
    h_over = [int(x.strip()) for x in args.horizons.split(",") if x.strip()] if args.horizons else None
    ema_spans = [int(x.strip()) for x in args.ema.split(",") if x.strip()] if args.ema else []

    res = run_etf_factor_lab(
        cfg,
        factors_override=f_over,
        horizons_override=h_over,
        top_n_override=args.top_n,
        ema_spans=ema_spans,
    )
    _print_etf_lab_report(res)

    if args.export_md:
        out_p = Path(args.export_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_render_markdown(res), encoding="utf-8")
        print(f"\n[export-md] saved: {out_p}")

    if args.record_eval:
        _record_primary_evals(res, horizon_key=args.record_horizon, report_path=args.export_md)
        print(f"[record-eval] appended horizon={args.record_horizon} records to {DEFAULT_EVALS_PATH}")

    if args.json_out:
        print("\n=== JSON_RESULT_START ===")
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        print("=== JSON_RESULT_END ===")


if __name__ == "__main__":
    main()
