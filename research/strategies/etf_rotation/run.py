"""申万一级代表 ETF 轮动策略主入口（纯内存因子计算 + AKQuant 免印花税撮合）。"""

from __future__ import annotations

import argparse
import json
import resource
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from research.backtest import run_target_weight_backtest
from research.core import QuantDataLoader
from research.factors.etf_pv import (
    apply_crowding_penalty,
    compute_etf_pv_factors,
    cs_centered_rank,
    factor_sec_intraday_clv_20d,
)


def _rss_mb() -> float:
    """获取当前进程峰值常驻内存（Linux ru_maxrss 为 KiB）。"""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def evaluate_monthly_etf_factor(
    me_df: pl.DataFrame,
    factor_col: str,
    ret_col: str = "fwd_ret_1m",
    top_n: int = 5,
    is_end: str | None = None,
    oos_start: str | None = None,
) -> dict[str, dict[str, Any]]:
    """对申万行业 ETF 月末截面执行纯因子检验（ALL / IS / OOS 及 21-24 / 25-26 参照分段）。"""
    valid = me_df.filter(
        pl.col("in_pool") & pl.col(factor_col).is_finite() & pl.col(ret_col).is_finite()
    ).sort(["dt", "symbol"])

    dates_list = sorted(valid.select("dt").unique().get_column("dt").to_list())
    daily_rows: list[dict[str, Any]] = []
    prev_top: set[str] | None = None

    for dt_val in dates_list:
        sub = valid.filter(pl.col("dt") == dt_val)
        if sub.height < max(6, top_n * 2):
            continue
        f_arr = sub.get_column(factor_col).to_numpy()
        r_arr = sub.get_column(ret_col).to_numpy()
        syms = sub.get_column("symbol").to_list()

        ic = float(np.corrcoef(f_arr, r_arr)[0, 1]) if np.std(f_arr) > 1e-12 and np.std(r_arr) > 1e-12 else 0.0
        ric = float(spearmanr(f_arr, r_arr).statistic)
        if not np.isfinite(ric):
            ric = 0.0

        order = np.argsort(-f_arr)
        top_idx = order[:top_n]
        bot_idx = order[-top_n:]
        top_ret = float(np.mean(r_arr[top_idx]))
        bot_ret = float(np.mean(r_arr[bot_idx]))
        top_set = {syms[i] for i in top_idx}
        turn = 1.0 - len(top_set & prev_top) / top_n if prev_top is not None else np.nan
        prev_top = top_set

        daily_rows.append(
            {
                "dt": dt_val,
                "n_cs": sub.height,
                "ic": ic,
                "rank_ic": ric,
                "ls_ret": top_ret - bot_ret,
                "top_ret": top_ret,
                "turnover": turn,
            }
        )

    is_end_dt = date.fromisoformat(is_end) if is_end else None
    oos_start_dt = date.fromisoformat(oos_start) if oos_start else None

    splits = {
        "ALL": daily_rows,
        "IS": [r for r in daily_rows if is_end_dt is None or r["dt"] <= is_end_dt],
        "OOS": [r for r in daily_rows if oos_start_dt is None or r["dt"] >= oos_start_dt],
        "IS_21_24": [r for r in daily_rows if r["dt"] <= date(2024, 12, 31)],
        "OOS_25_26": [r for r in daily_rows if r["dt"] >= date(2025, 1, 1)],
    }

    out: dict[str, dict[str, Any]] = {}
    for name, rows in splits.items():
        if not rows:
            out[name] = {
                "n_periods": 0,
                "avg_cs_n": 0.0,
                "mean_ic": 0.0,
                "icir": 0.0,
                "mean_rank_ic": 0.0,
                "rank_icir": 0.0,
                "rank_ic_pos_rate": 0.0,
                "ls_ann_ret": 0.0,
                "ls_sharpe": 0.0,
                "top_ann_ret": 0.0,
                "top_turnover": 0.0,
            }
            continue
        ics = np.array([r["ic"] for r in rows], dtype=float)
        rics = np.array([r["rank_ic"] for r in rows], dtype=float)
        ls = np.array([r["ls_ret"] for r in rows], dtype=float)
        top_r = np.array([r["top_ret"] for r in rows], dtype=float)
        turns = np.array([r["turnover"] for r in rows if np.isfinite(r["turnover"])], dtype=float)

        n = len(rows)
        sd_ic = float(np.std(ics, ddof=1)) if n > 1 else 0.0
        sd_ric = float(np.std(rics, ddof=1)) if n > 1 else 0.0
        sd_ls = float(np.std(ls, ddof=1)) if n > 1 else 0.0

        ls_nav = float(np.prod(1.0 + ls))
        top_nav = float(np.prod(1.0 + top_r))
        out[name] = {
            "n_periods": int(n),
            "avg_cs_n": round(float(np.mean([r["n_cs"] for r in rows])), 2),
            "mean_ic": round(float(np.mean(ics)), 4),
            "icir": round(float(np.mean(ics) / sd_ic * np.sqrt(12.0)) if sd_ic > 1e-12 else 0.0, 3),
            "mean_rank_ic": round(float(np.mean(rics)), 4),
            "rank_icir": round(float(np.mean(rics) / sd_ric * np.sqrt(12.0)) if sd_ric > 1e-12 else 0.0, 3),
            "rank_ic_pos_rate": round(float(np.mean(rics > 0)), 4),
            "ls_ann_ret": round(float(ls_nav ** (12.0 / n) - 1.0) if ls_nav > 0 else -1.0, 4),
            "ls_sharpe": round(float(np.mean(ls) / sd_ls * np.sqrt(12.0)) if sd_ls > 1e-12 else 0.0, 3),
            "top_ann_ret": round(float(top_nav ** (12.0 / n) - 1.0) if top_nav > 0 else -1.0, 4),
            "top_turnover": round(float(np.mean(turns)) if len(turns) else 0.0, 4),
        }
    return out


def build_target_weights(
    panel: pl.DataFrame,
    rebal_dates: list[date],
    score_col: str | None,
    top_n: int,
    hold_top_n: int | None = None,
    max_total_weight: float = 0.99,
    defense_symbol: str | None = None,
    abs_mom_col: str = "ret_60d",
) -> dict[date, dict[str, float]]:
    """根据调仓日截面打分生成目标权重字典（支持现金缓冲、Buy-N/Hold-M 缓冲带及国债防御）。"""
    rebal_set = set(rebal_dates)
    sub_all = panel.filter(pl.col("dt").is_in(list(rebal_set)))
    weights_by_date: dict[date, dict[str, float]] = {}
    prev_held_pool: list[str] = []

    for dt_val in sorted(rebal_dates):
        day_df = sub_all.filter(pl.col("dt") == dt_val)
        def_ok = (
            defense_symbol is not None
            and day_df.filter((pl.col("symbol") == defense_symbol) & pl.col("tradable")).height > 0
        )
        pool_df = day_df.filter(pl.col("in_pool"))
        if score_col is None:
            syms = pool_df.sort("symbol").get_column("symbol").to_list()
            if syms:
                w = float(max_total_weight) / len(syms)
                weights_by_date[dt_val] = {s: w for s in syms}
            continue

        scored = pool_df.filter(pl.col(score_col).is_finite()).sort(
            [score_col, "symbol"], descending=[True, False]
        )
        if scored.height == 0:
            continue

        ranked_syms = scored.get_column("symbol").to_list()
        target_k = min(int(top_n), len(ranked_syms))
        if hold_top_n is not None and int(hold_top_n) > int(top_n) and prev_held_pool:
            hold_zone = set(ranked_syms[: int(hold_top_n)])
            rank_idx = {s: i for i, s in enumerate(ranked_syms)}
            kept = sorted([s for s in prev_held_pool if s in hold_zone], key=lambda s: rank_idx[s])[:target_k]
            kept_set = set(kept)
            need = target_k - len(kept)
            fill = [s for s in ranked_syms if s not in kept_set][:need]
            picked_syms = kept + fill
        else:
            picked_syms = ranked_syms[:target_k]

        abs_map = {
            str(r["symbol"]): r[abs_mom_col]
            for r in scored.filter(pl.col("symbol").is_in(picked_syms))
            .select(["symbol", abs_mom_col])
            .iter_rows(named=True)
        }

        slot_w = float(max_total_weight) / len(picked_syms)
        w_map: dict[str, float] = {}
        next_held_pool: list[str] = []
        for sym in picked_syms:
            abs_m = abs_map.get(sym)
            if defense_symbol and def_ok and (abs_m is None or not np.isfinite(abs_m) or abs_m < 0.0):
                w_map[defense_symbol] = w_map.get(defense_symbol, 0.0) + slot_w
            else:
                w_map[sym] = w_map.get(sym, 0.0) + slot_w
                next_held_pool.append(sym)
        prev_held_pool = next_held_pool
        weights_by_date[dt_val] = w_map

    return weights_by_date


def audit_crowding_triggers(
    me_df: pl.DataFrame,
    top_n: int = 5,
) -> dict[str, Any]:
    """统计拥挤度扣分在月末截面的真实触发频次与对 Top-N 入选名单的影响。"""
    eligible = me_df.filter(pl.col("in_pool") & pl.col("score_v1_penalized").is_finite())
    dates_list = sorted(eligible.select("dt").unique().get_column("dt").to_list())
    dist: dict[str, int] = {}
    penalized_months = 0
    top_changed_months = 0
    changed_dates: list[str] = []

    for dt_val in dates_list:
        sub = eligible.filter(pl.col("dt") == dt_val)
        k = int(sub.filter(pl.col("crowd_penalty") > 0).height)
        dist[str(k)] = dist.get(str(k), 0) + 1
        if k > 0:
            penalized_months += 1
        top_before = set(
            sub.sort(["etf_mom_continuity", "symbol"], descending=[True, False])
            .head(top_n)
            .get_column("symbol")
            .to_list()
        )
        top_after = set(
            sub.sort(["score_v1_penalized", "symbol"], descending=[True, False])
            .head(top_n)
            .get_column("symbol")
            .to_list()
        )
        if top_before != top_after:
            top_changed_months += 1
            changed_dates.append(dt_val.isoformat())

    return {
        "total_month_ends": len(dates_list),
        "penalized_months": penalized_months,
        "penalized_per_month_dist": dist,
        "top_n_changed_months": top_changed_months,
        "top_n_changed_dates": changed_dates,
    }


def extract_worked_example(
    panel: pl.DataFrame,
    me_dates: list[date],
    industry_map: dict[str, str],
) -> dict[str, Any]:
    """抽取一个真实的月末截面快照，直观展示 Z-Score / 中心化秩 / 自身历史分位拥挤度扣分。"""
    eligible = panel.filter(pl.col("dt").is_in(me_dates) & pl.col("in_pool") & pl.col("score_v1_penalized").is_finite())
    pen_dates = sorted(
        eligible.filter(pl.col("crowd_penalty") > 0).select("dt").unique().get_column("dt").to_list()
    )
    chosen_dt = pen_dates[-1] if pen_dates else sorted(me_dates)[-1]
    snap = eligible.filter(pl.col("dt") == chosen_dt).sort(["etf_mom_continuity", "symbol"], descending=[True, False])

    rows_before = snap.with_row_index("rank_before", offset=1)
    rows_after = rows_before.sort(["score_v1_penalized", "symbol"], descending=[True, False]).with_row_index(
        "rank_after", offset=1
    )

    records: list[dict[str, Any]] = []
    for r in rows_after.sort("rank_before").iter_rows(named=True):
        records.append(
            {
                "symbol": r["symbol"],
                "industry": industry_map.get(r["symbol"], ""),
                "mom_trend_252": round(float(r["mom_trend_252"]), 4),
                "mom_max_ret_60": round(float(r["mom_max_ret_60"]), 4),
                "mom_z_trend": round(float(r["mom_z_trend"]), 3),
                "mom_z_neg_jump": round(float(r["mom_z_neg_jump"]), 3),
                "etf_mom_continuity": round(float(r["etf_mom_continuity"]), 4),
                "crowd_amt_ts_pct": round(float(r["crowd_amt_ts_pct"]), 4) if r["crowd_amt_ts_pct"] is not None else None,
                "etf_crowd_amt": round(float(r["etf_crowd_amt"]), 4) if r["etf_crowd_amt"] is not None else None,
                "crowd_penalty": round(float(r["crowd_penalty"]), 4),
                "score_v1_penalized": round(float(r["score_v1_penalized"]), 4),
                "rank_before": int(r["rank_before"]),
                "rank_after": int(r["rank_after"]),
            }
        )
    return {
        "date": chosen_dt.isoformat(),
        "n_eligible": len(records),
        "n_penalized": sum(1 for x in records if x["crowd_penalty"] > 0),
        "rows": records,
    }


def run_etf_pipeline(cfg: dict[str, Any], output_dir: str | None = None) -> dict[str, Any]:
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    industry_map: dict[str, str] = {str(k): str(v) for k, v in cfg["universe"].items()}
    pool_symbols = list(industry_map.keys())
    defense_symbol: str = str(cfg["defense_symbol"])
    all_symbols = sorted(set(pool_symbols + [defense_symbol]))

    start_date = str(cfg["start_date"])
    end_date = str(cfg["end_date"])
    start_dt = date.fromisoformat(start_date)
    end_dt = date.fromisoformat(end_date)

    # 1. 加载 ETF 后复权日频面板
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
    timings["1_load_etf_panel_s"] = round(time.perf_counter() - t0, 3)
    print(f"[S1] load_etf_panel: {timings['1_load_etf_panel_s']:.3f}s | rows={panel.height:,} | rss={_rss_mb():.0f}MB", flush=True)

    # 2. 计算 3 个 ETF 量价/拥挤度因子 + 自身历史分位拥挤度扣分
    t0 = time.perf_counter()
    crowding_col = str(cfg.get("crowding_col", "crowd_amt_ts_pct"))
    panel = compute_etf_pv_factors(panel, eligible_col="in_pool")
    panel = apply_crowding_penalty(
        panel,
        signal_col="etf_mom_continuity",
        crowd_col=crowding_col,
        out_col="score_v1_penalized",
        threshold=float(cfg.get("crowding_threshold", 0.90)),
        max_penalty=float(cfg.get("crowding_max_penalty", 0.25)),
    )
    timings["2_compute_factors_s"] = round(time.perf_counter() - t0, 3)
    print(f"[S2] compute_factors: {timings['2_compute_factors_s']:.3f}s | crowd_col={crowding_col} | rss={_rss_mb():.0f}MB", flush=True)

    sample_panel = panel.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= end_dt))
    me_df = (
        sample_panel.filter(pl.col("is_month_end"))
        .sort(["symbol", "dt"])
        .with_columns(
            (pl.col("adj_close").shift(-1).over("symbol") / pl.col("adj_close") - 1.0).alias("fwd_ret_1m")
        )
    )
    me_dates = sorted(me_df.select("dt").unique().get_column("dt").to_list())
    all_sample_dates = sorted(sample_panel.select("dt").unique().get_column("dt").to_list())

    # 3. 月度纯因子有效性快评 & 拥挤度触发审计
    t0 = time.perf_counter()
    top_n = int(cfg.get("top_n", 5))
    hold_top_n = int(cfg.get("hold_top_n", 8))
    max_total_weight = float(cfg.get("max_total_weight", 0.99))

    factor_evals: dict[str, dict[str, Any]] = {}
    for col in ("etf_mom_continuity", "etf_trend_r2", "crowd_amt_ts_pct", "etf_crowd_amt", "score_v1_penalized"):
        factor_evals[col] = evaluate_monthly_etf_factor(
            me_df,
            factor_col=col,
            ret_col="fwd_ret_1m",
            top_n=top_n,
            is_end=str(cfg["is_end"]),
            oos_start=str(cfg["oos_start"]),
        )
    crowding_audit = audit_crowding_triggers(me_df, top_n=top_n)
    timings["3_factor_eval_s"] = round(time.perf_counter() - t0, 3)
    print(f"[S3] factor_eval: {timings['3_factor_eval_s']:.3f}s | me_dates={len(me_dates)} | rss={_rss_mb():.0f}MB", flush=True)

    # 4. 运行 6 组 AKQuant ETF 免印花税组合回测（统一留 1% 现金缓冲）
    t0 = time.perf_counter()
    aq_cfg = cfg["akquant"]
    out_dir_path = Path(output_dir) if output_dir else None

    strategy_specs = [
        ("Benchmark_EW24", None, None, None, None, "24个申万一级代表ETF月度等权基准"),
        ("V1_mom_cont", "etf_mom_continuity", None, None, None, "V1 动量延续性 Top-5 月度轮动"),
        (
            "V1_crowd_ts",
            "score_v1_penalized",
            None,
            None,
            str(out_dir_path / "backtest_v1.html") if out_dir_path else None,
            "V1+自身历史分位拥挤度扣分(0.90) Top-5",
        ),
        ("V1_buf5_8", "score_v1_penalized", hold_top_n, None, None, f"V1+换手缓冲带(Buy-{top_n}/Hold-{hold_top_n})"),
        (
            "V2_def_bond",
            "score_v1_penalized",
            None,
            defense_symbol,
            str(out_dir_path / "backtest_v2_def.html") if out_dir_path else None,
            "V2 动量延续性+拥挤度+国债防御(60日负收益切换)",
        ),
        ("V1_trend_r2", "etf_trend_r2", None, None, None, "对照：60日对数斜率×R2 Top-5 月度轮动"),
    ]

    backtests: dict[str, dict[str, Any]] = {}
    for s_name, s_col, h_top_n, def_sym, html_path, title in strategy_specs:
        tw = build_target_weights(
            sample_panel,
            rebal_dates=me_dates,
            score_col=s_col,
            top_n=top_n,
            hold_top_n=h_top_n,
            max_total_weight=max_total_weight,
            defense_symbol=def_sym,
            abs_mom_col="ret_60d",
        )
        backtests[s_name] = run_target_weight_backtest(
            sample_panel,
            target_weights_by_date=tw,
            initial_cash=float(aq_cfg.get("initial_cash", 1_000_000.0)),
            commission_rate=float(aq_cfg.get("commission_rate", 0.0001)),
            stamp_tax_rate=float(aq_cfg.get("stamp_tax_rate", 0.0)),
            transfer_fee_rate=float(aq_cfg.get("transfer_fee_rate", 0.0)),
            min_commission=float(aq_cfg.get("min_commission", 1.0)),
            slippage_rate=float(aq_cfg.get("slippage_rate", 0.0002)),
            volume_limit_pct=float(aq_cfg.get("volume_limit_pct", 0.25)),
            lot_size=int(aq_cfg.get("lot_size", 100)),
            t_plus_one=bool(aq_cfg.get("t_plus_one", True)),
            rebalance_tolerance=0.0 if s_col is None else float(aq_cfg.get("rebalance_tolerance", 0.005)),
            is_end=str(cfg["is_end"]),
            oos_start=str(cfg["oos_start"]),
            export_report_path=html_path,
            report_title=title,
        )

    timings["4_akquant_backtests_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(time.perf_counter() - t_all, 3)
    print(f"[S4] akquant_backtests (6 runs): {timings['4_akquant_backtests_s']:.3f}s | total={timings['total_s']:.3f}s | rss={_rss_mb():.0f}MB", flush=True)

    worked_example = extract_worked_example(sample_panel, me_dates, industry_map)

    return {
        "experiment": cfg["experiment"],
        "window": {"start": start_date, "end": end_date, "is_end": cfg["is_end"], "oos_start": cfg["oos_start"]},
        "settings": {"top_n": top_n, "hold_top_n": hold_top_n, "max_total_weight": max_total_weight, "crowding_col": crowding_col},
        "panel_stats": {
            "rows": int(sample_panel.height),
            "symbols": int(sample_panel.select("symbol").n_unique()),
            "trading_days": int(len(all_sample_dates)),
            "month_ends": int(len(me_dates)),
            "month_end_dates": [d.isoformat() for d in me_dates],
        },
        "timings": timings,
        "peak_rss_mb": round(_rss_mb(), 1),
        "crowding_audit": crowding_audit,
        "factor_evals": factor_evals,
        "backtests": backtests,
        "worked_example": worked_example,
    }


def _print_summary(res: dict[str, Any]) -> None:
    print(f"\n=== ETF Rotation ({res['experiment']}) ===")
    ps = res["panel_stats"]
    print(f"Panel: {ps['rows']:,} rows | {ps['symbols']} ETFs | {ps['trading_days']} days | {ps['month_ends']} month-ends")
    print(f"Settings: {res['settings']} | CrowdingAudit: {res['crowding_audit']}")
    print(f"Peak RSS: {res['peak_rss_mb']:.1f} MB | Timings(s): {res['timings']}")

    print("\n--- Monthly Factor Evaluation (fwd_ret_1m, IS=21-25, OOS=26) ---")
    hdr = f"{'Factor':<20} {'Split':<9} {'N':>3} {'RankIC':>8} {'ICIR':>7} {'Pos%':>7} {'LS_Ann':>8} {'LS_Shp':>7} {'Top_Ann':>8} {'Turn':>6}"
    print(hdr)
    print("-" * len(hdr))
    for fname, splits in res["factor_evals"].items():
        for sname in ("ALL", "IS", "OOS", "IS_21_24", "OOS_25_26"):
            m = splits[sname]
            print(
                f"{fname:<20} {sname:<9} {m['n_periods']:>3} {m['mean_rank_ic']:>8.4f} {m['rank_icir']:>7.3f} "
                f"{m['rank_ic_pos_rate']*100:>6.1f}% {m['ls_ann_ret']*100:>7.2f}% {m['ls_sharpe']:>7.2f} "
                f"{m['top_ann_ret']*100:>7.2f}% {m['top_turnover']*100:>5.1f}%"
            )

    print("\n--- AKQuant ETF Backtests (NextOpen, StampTax=0, CashBuffer=1%) ---")
    bhdr = f"{'Strategy':<16} {'TotRet':>8} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8} {'IS21-25':>8} {'OOS26':>8} {'Trades':>7} {'Comm':>8} {'Rej':>4}"
    print(bhdr)
    print("-" * len(bhdr))
    for sname, bt in res["backtests"].items():
        m = bt["metrics"]
        is_m = bt["segments"].get("IS") or {}
        oos_m = bt["segments"].get("OOS") or {}
        rej_cnt = int(bt.get("rejected_orders_count", 0))
        print(
            f"{sname:<16} {m['total_return_pct']:>7.2f}% {m['annualized_return']*100:>7.2f}% {m['sharpe_ratio']:>7.2f} "
            f"{m['max_drawdown_pct']:>7.2f}% {is_m.get('ann_return', 0.0)*100:>7.2f}% {oos_m.get('ann_return', 0.0)*100:>7.2f}% "
            f"{bt['trades_count']:>7d} {m['total_commission']:>8.2f} {rej_cnt:>4d}"
        )

    print("\n--- Year-by-Year Annual Returns ---")
    yhdr = f"{'Strategy':<16} {'2021':>8} {'2022':>8} {'2023':>8} {'2024':>8} {'2025':>8} {'2026YTD':>8}"
    print(yhdr)
    print("-" * len(yhdr))
    for sname, bt in res["backtests"].items():
        ar = bt.get("annual_returns", {})
        cols = [f"{ar.get(str(y), 0.0)*100:>7.2f}%" for y in range(2021, 2027)]
        print(f"{sname:<16} " + " ".join(cols))


def select_rebalance_dates(
    sample_panel: pl.DataFrame,
    mode: str,
    phase: int = 0,
) -> list[date]:
    """按调仓频率 (`10d`/`5d`/`month_end`) 与起点相位生成调仓交易日列表。"""
    m = str(mode).strip().lower()
    if m == "month_end":
        if int(phase) != 0:
            raise ValueError(f"month_end mode only supports phase=0, got {phase}")
        return sorted(sample_panel.filter(pl.col("is_month_end")).select("dt").unique().get_column("dt").to_list())
    if m.endswith("d") and m[:-1].isdigit():
        step = int(m[:-1])
        ph = int(phase)
        if step < 1:
            raise ValueError(f"Invalid step in rebalance mode {mode!r}")
        if ph < 0 or ph >= step:
            raise ValueError(f"phase must be in [0, {step - 1}], got {phase}")
        all_dates = sorted(sample_panel.select("dt").unique().get_column("dt").to_list())
        return all_dates[ph::step]
    raise ValueError(f"Unsupported rebalance mode: {mode!r}")


def build_equal_weight_rank_score(
    panel: pl.DataFrame,
    factor_directions: dict[str, float],
    out_col: str,
    eligible_col: str = "in_pool",
) -> pl.DataFrame:
    """将多个不同量纲/方向因子统一转为候选池内中心化秩 (-0.5, +0.5)，再等权合并并重排。"""
    if not factor_directions:
        raise ValueError("factor_directions must not be empty")
    work = panel.sort(["symbol", "dt"])
    tmp_cols: list[str] = []
    rank_cols: list[str] = []
    for idx, (fcol, sign) in enumerate(factor_directions.items()):
        s_col = f"_ew_s_{out_col}_{idx}"
        r_col = f"_ew_r_{out_col}_{idx}"
        work = work.with_columns((pl.col(fcol) * float(sign)).alias(s_col))
        work = cs_centered_rank(work, col=s_col, out_col=r_col, eligible_col=eligible_col)
        tmp_cols.extend([s_col, r_col])
        rank_cols.append(r_col)

    raw_avg = f"_ew_avg_{out_col}"
    all_ok = pl.all_horizontal([pl.col(c).is_finite() for c in rank_cols])
    mean_expr = pl.sum_horizontal([pl.col(c) for c in rank_cols]) / float(len(rank_cols))
    work = work.with_columns(pl.when(all_ok).then(mean_expr).otherwise(None).alias(raw_avg))
    tmp_cols.append(raw_avg)
    work = cs_centered_rank(work, col=raw_avg, out_col=out_col, eligible_col=eligible_col)
    return work.drop(tmp_cols)


def _run_bt_once(
    sample_panel: pl.DataFrame,
    rebal_dates: list[date],
    score_col: str | None,
    top_n: int,
    hold_top_n: int | None,
    max_total_weight: float,
    defense_symbol: str | None,
    aq_cfg: dict[str, Any],
    is_end: str,
    oos_start: str,
    export_html_path: str | None = None,
    report_title: str = "ETF Rotation",
) -> dict[str, Any]:
    tw = build_target_weights(
        sample_panel,
        rebal_dates=rebal_dates,
        score_col=score_col,
        top_n=top_n,
        hold_top_n=hold_top_n,
        max_total_weight=max_total_weight,
        defense_symbol=defense_symbol,
        abs_mom_col="ret_60d",
    )
    return run_target_weight_backtest(
        sample_panel,
        target_weights_by_date=tw,
        initial_cash=float(aq_cfg.get("initial_cash", 1_000_000.0)),
        commission_rate=float(aq_cfg.get("commission_rate", 0.0001)),
        stamp_tax_rate=float(aq_cfg.get("stamp_tax_rate", 0.0)),
        transfer_fee_rate=float(aq_cfg.get("transfer_fee_rate", 0.0)),
        min_commission=float(aq_cfg.get("min_commission", 1.0)),
        slippage_rate=float(aq_cfg.get("slippage_rate", 0.0002)),
        volume_limit_pct=float(aq_cfg.get("volume_limit_pct", 0.25)),
        lot_size=int(aq_cfg.get("lot_size", 100)),
        t_plus_one=bool(aq_cfg.get("t_plus_one", True)),
        rebalance_tolerance=0.0 if score_col is None else float(aq_cfg.get("rebalance_tolerance", 0.005)),
        is_end=is_end,
        oos_start=oos_start,
        export_report_path=export_html_path,
        report_title=report_title,
    )


def run_etf_v2_pipeline(cfg: dict[str, Any], output_dir: str | None = None) -> dict[str, Any]:
    """V2 多因子 ETF 轮动全真回测：对照 10d(双周) / 5d(周频) / MonthEnd，并做全相位抗运气审计。"""
    timings: dict[str, float] = {}
    t_all = time.perf_counter()

    etf_to_sector: dict[str, str] = {str(k): str(v) for k, v in cfg["universe"].items()}
    sector_to_etf = {sec: sym for sym, sec in etf_to_sector.items()}
    pool_symbols = list(etf_to_sector.keys())
    defense_symbol = str(cfg["defense_symbol"])
    all_symbols = sorted(set(pool_symbols + [defense_symbol]))

    start_date = str(cfg["start_date"])
    end_date = str(cfg["end_date"])
    start_dt = date.fromisoformat(start_date)
    end_dt = date.fromisoformat(end_date)
    is_end = str(cfg["is_end"])
    oos_start = str(cfg["oos_start"])

    # 1. 加载 ETF 日频后复权面板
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

    # 2. 按需加载 PIT 申万一级成分股日频聚合特征（跳过 min_k）
    t0 = time.perf_counter()
    sec_df = loader.load_sw_l1_bottom_up_daily(
        sector_to_etf=sector_to_etf,
        start_date=start_date,
        end_date=end_date,
        markets=("SH", "SZ"),
        warmup_days=int(cfg.get("sector_warmup_days", 90)),
        exclude_0930=True,
        include_intraday_min=False,
    )
    panel = panel.join(sec_df, on=["symbol", "dt"], how="left")
    del sec_df
    timings["2_load_sector_daily_s"] = round(time.perf_counter() - t0, 3)

    # 3. 计算有效单因子并构建等权中心化秩合成打分
    t0 = time.perf_counter()
    panel = compute_etf_pv_factors(panel, eligible_col="in_pool")
    panel = factor_sec_intraday_clv_20d(panel, eligible_col="in_pool")
    panel = build_equal_weight_rank_score(panel, {"etf_crowd_amt": -1.0}, "score_crowd")
    panel = build_equal_weight_rank_score(panel, {"sec_intraday_clv_20d": 1.0}, "score_clv")
    panel = build_equal_weight_rank_score(
        panel,
        {"etf_crowd_amt": -1.0, "sec_intraday_clv_20d": 1.0},
        "score_combo_2f",
    )
    panel = build_equal_weight_rank_score(
        panel,
        {"etf_crowd_amt": -1.0, "sec_intraday_clv_20d": 1.0, "etf_mom_continuity": 1.0},
        "score_combo_3f",
    )
    sample_panel = panel.filter((pl.col("dt") >= start_dt) & (pl.col("dt") <= end_dt)).sort(["symbol", "dt"])
    del panel
    timings["3_compute_scores_s"] = round(time.perf_counter() - t0, 3)

    # 4. 多频率 AKQuant 全真组合回测（Buy-5/Hold-8 + 1% 现金缓冲）
    t0 = time.perf_counter()
    top_n = int(cfg.get("top_n", 5))
    hold_top_n = int(cfg.get("hold_top_n", 8))
    max_total_weight = float(cfg.get("max_total_weight", 0.99))
    aq_cfg = cfg["akquant"]
    out_dir_path = Path(output_dir) if output_dir else None
    if out_dir_path is not None:
        out_dir_path.mkdir(parents=True, exist_ok=True)
    rebalance_modes = [str(m) for m in cfg.get("rebalance_modes", ["10d", "5d", "month_end"])]
    phase_audit_modes = [str(m) for m in cfg.get("phase_audit_modes", ["10d", "5d"])]

    results_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in rebalance_modes:
        r_dates = select_rebalance_dates(sample_panel, mode=mode, phase=0)
        export_mode = mode in phase_audit_modes and out_dir_path is not None
        specs = [
            ("Benchmark_EW24", None, None, None, None, f"基准：24行业ETF等权 ({mode})"),
            ("S1_crowd_only", "score_crowd", hold_top_n, None, None, f"单因子：低拥挤度 ({mode}, Buy-5/Hold-8)"),
            ("S2_clv_only", "score_clv", hold_top_n, None, None, f"单因子：成分股日内承接CLV ({mode}, Buy-5/Hold-8)"),
            (
                "S3_combo_2f",
                "score_combo_2f",
                hold_top_n,
                None,
                str(out_dir_path / f"backtest_{mode}_combo2f.html") if export_mode else None,
                f"双维合成：低拥挤+日内承接CLV ({mode}, Buy-5/Hold-8)",
            ),
            ("S4_combo_3f", "score_combo_3f", hold_top_n, None, None, f"三维合成：低拥挤+CLV+动量延续 ({mode}, Buy-5/Hold-8)"),
            (
                "S5_combo_2f_def",
                "score_combo_2f",
                hold_top_n,
                defense_symbol,
                str(out_dir_path / f"backtest_{mode}_combo2f_def.html") if export_mode else None,
                f"双维合成+国债防御 ({mode}, Buy-5/Hold-8, 511010)",
            ),
            ("S6_combo_3f_def", "score_combo_3f", hold_top_n, defense_symbol, None, f"三维合成+国债防御 ({mode}, Buy-5/Hold-8, 511010)"),
        ]
        mode_res: dict[str, dict[str, Any]] = {}
        for s_name, s_col, h_top, d_sym, html_p, title in specs:
            mode_res[s_name] = _run_bt_once(
                sample_panel=sample_panel,
                rebal_dates=r_dates,
                score_col=s_col,
                top_n=top_n,
                hold_top_n=h_top,
                max_total_weight=max_total_weight,
                defense_symbol=d_sym,
                aq_cfg=aq_cfg,
                is_end=is_end,
                oos_start=oos_start,
                export_html_path=html_p,
                report_title=title,
            )
        results_by_mode[mode] = mode_res

    # 5. 全相位抗运气审计（遍历 10d 的 0..9 与 5d 的 0..4 全部起跑相位）
    phase_audit: dict[str, dict[str, dict[str, Any]]] = {}
    audit_strats = [
        ("S3_combo_2f", "score_combo_2f", None),
        ("S5_combo_2f_def", "score_combo_2f", defense_symbol),
    ]
    for mode in phase_audit_modes:
        if not (mode.endswith("d") and mode[:-1].isdigit()):
            continue
        step = int(mode[:-1])
        phase_audit[mode] = {}
        for s_name, s_col, d_sym in audit_strats:
            ph_rows: list[dict[str, float]] = []
            total_rej = 0
            for ph in range(step):
                p_dates = select_rebalance_dates(sample_panel, mode=mode, phase=ph)
                bt = _run_bt_once(
                    sample_panel=sample_panel,
                    rebal_dates=p_dates,
                    score_col=s_col,
                    top_n=top_n,
                    hold_top_n=hold_top_n,
                    max_total_weight=max_total_weight,
                    defense_symbol=d_sym,
                    aq_cfg=aq_cfg,
                    is_end=is_end,
                    oos_start=oos_start,
                    export_html_path=None,
                    report_title=f"{s_name}_{mode}_ph{ph}",
                )
                m = bt["metrics"]
                is_m = bt["segments"].get("IS") or {}
                oos_m = bt["segments"].get("OOS") or {}
                total_rej += int(bt.get("rejected_orders_count", 0))
                ph_rows.append(
                    {
                        "ann_ret": float(m["annualized_return"]),
                        "sharpe": float(m["sharpe_ratio"]),
                        "max_dd": float(m["max_drawdown_pct"]) / 100.0,
                        "is_ann": float(is_m.get("ann_return", 0.0)),
                        "oos_ann": float(oos_m.get("ann_return", 0.0)),
                    }
                )
            ann_arr = np.array([r["ann_ret"] for r in ph_rows])
            shp_arr = np.array([r["sharpe"] for r in ph_rows])
            mdd_arr = np.array([r["max_dd"] for r in ph_rows])
            is_arr = np.array([r["is_ann"] for r in ph_rows])
            oos_arr = np.array([r["oos_ann"] for r in ph_rows])
            phase_audit[mode][s_name] = {
                "n_phases": step,
                "ann_mean": float(np.mean(ann_arr)),
                "ann_min": float(np.min(ann_arr)),
                "ann_max": float(np.max(ann_arr)),
                "ann_std": float(np.std(ann_arr, ddof=1)) if step > 1 else 0.0,
                "sharpe_mean": float(np.mean(shp_arr)),
                "sharpe_min": float(np.min(shp_arr)),
                "max_dd_mean": float(np.mean(mdd_arr)),
                "max_dd_worst": float(np.max(mdd_arr)),
                "is_ann_mean": float(np.mean(is_arr)),
                "oos_ann_mean": float(np.mean(oos_arr)),
                "total_rejected": total_rej,
            }

    timings["4_akquant_v2_s"] = round(time.perf_counter() - t0, 3)
    timings["total_s"] = round(time.perf_counter() - t_all, 3)

    return {
        "experiment": str(cfg["experiment"]),
        "window": {"start": start_date, "end": end_date, "is_end": is_end, "oos_start": oos_start},
        "settings": {"top_n": top_n, "hold_top_n": hold_top_n, "max_total_weight": max_total_weight, "defense_symbol": defense_symbol},
        "panel_stats": {
            "rows": int(sample_panel.height),
            "symbols": int(sample_panel.select("symbol").n_unique()),
            "trading_days": int(sample_panel.select("dt").n_unique()),
            "month_ends": int(sample_panel.filter(pl.col("is_month_end")).select("dt").n_unique()),
        },
        "timings": timings,
        "peak_rss_mb": round(_rss_mb(), 1),
        "results_by_mode": results_by_mode,
        "phase_audit": phase_audit,
    }


def _print_v2_summary(res: dict[str, Any]) -> None:
    print(f"\n=== ETF V2 Multi-Factor Backtests ({res['experiment']}) ===")
    ps = res["panel_stats"]
    print(f"Panel: {ps['rows']:,} rows | {ps['symbols']} ETFs | {ps['trading_days']} days | {ps['month_ends']} month-ends")
    print(f"Settings: {res['settings']} | Peak RSS: {res['peak_rss_mb']:.1f}MB | Timings(s): {res['timings']}")

    bhdr = f"{'Strategy':<17} {'TotRet':>8} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>8} {'IS21-25':>8} {'OOS26':>8} {'Trades':>7} {'Comm':>8} {'Rej':>4}"
    for mode, mode_res in res["results_by_mode"].items():
        print(f"\n--- Rebalance Mode: {mode} (Phase 0 | Buy-5/Hold-8 | CashBuf=1%) ---")
        print(bhdr)
        print("-" * len(bhdr))
        for sname, bt in mode_res.items():
            m = bt["metrics"]
            is_m = bt["segments"].get("IS") or {}
            oos_m = bt["segments"].get("OOS") or {}
            rej_cnt = int(bt.get("rejected_orders_count", 0))
            print(
                f"{sname:<17} {m['total_return_pct']:>7.2f}% {m['annualized_return']*100:>7.2f}% {m['sharpe_ratio']:>7.2f} "
                f"{m['max_drawdown_pct']:>7.2f}% {is_m.get('ann_return', 0.0)*100:>7.2f}% {oos_m.get('ann_return', 0.0)*100:>7.2f}% "
                f"{bt['trades_count']:>7d} {m['total_commission']:>8.2f} {rej_cnt:>4d}"
            )

    yhdr = f"{'Strategy':<17} {'2021':>8} {'2022':>8} {'2023':>8} {'2024':>8} {'2025':>8} {'2026YTD':>8}"
    for mode in ("10d", "5d"):
        if mode not in res["results_by_mode"]:
            continue
        print(f"\n--- Year-by-Year Annual Returns ({mode}) ---")
        print(yhdr)
        print("-" * len(yhdr))
        for sname, bt in res["results_by_mode"][mode].items():
            ar = bt.get("annual_returns", {})
            cols = [f"{ar.get(str(y), 0.0)*100:>7.2f}%" for y in range(2021, 2027)]
            print(f"{sname:<17} " + " ".join(cols))

    if res.get("phase_audit"):
        print("\n--- All-Phase Anti-Timing-Luck Audit (Full AKQuant) ---")
        phdr = f"{'Mode':<6} {'Strategy':<17} {'Phases':>6} {'AnnMean':>8} {'WorstPh':>8} {'BestPh':>8} {'PhStd':>7} {'ShpMean':>8} {'ShpMin':>7} {'MDDMean':>8} {'ISMean':>8} {'OOSMean':>8} {'Rej':>4}"
        print(phdr)
        print("-" * len(phdr))
        for mode, sdict in res["phase_audit"].items():
            for sname, a in sdict.items():
                print(
                    f"{mode:<6} {sname:<17} {a['n_phases']:>6d} {a['ann_mean']*100:>7.2f}% {a['ann_min']*100:>7.2f}% "
                    f"{a['ann_max']*100:>7.2f}% {a['ann_std']*100:>6.2f}% {a['sharpe_mean']:>8.2f} {a['sharpe_min']:>7.2f} "
                    f"{a['max_dd_mean']*100:>7.2f}% {a['is_ann_mean']*100:>7.2f}% {a['oos_ann_mean']*100:>7.2f}% {a['total_rejected']:>4d}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SW-L1 ETF rotation pipeline.")
    parser.add_argument("--config", default="research/configs/etf_sw_l1_v1.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--json-out", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if cfg.get("mode") == "v2_multifactor":
        res = run_etf_v2_pipeline(cfg, output_dir=args.output_dir)
        _print_v2_summary(res)
    else:
        res = run_etf_pipeline(cfg, output_dir=args.output_dir or "outputs/etf_sw_l1_v1")
        _print_summary(res)
    if args.json_out:
        print("\n=== JSON_RESULT_START ===")
        print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
        print("=== JSON_RESULT_END ===")


if __name__ == "__main__":
    main()
