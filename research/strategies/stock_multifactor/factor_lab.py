"""股票横截面因子六关体检实验室（纯内存，支持全参数化与零写盘快筛）。

六关体系（Gate 1 ~ Gate 6）：
- Gate 1 数据合规：样本覆盖率 >= 85%（防前视注入由 tests/test_factor_lookahead.py 守卫）
- Gate 2 T+1 实战口径：主裁判 open_to_open（剔 T+1 停牌/一字涨停）vs 对照 close_to_close 留存率
- Gate 3 多头与扣费净超额：拆解 LongEx / ShortEx，按真实单边换手扣费算 NetLEx 与 Top-N 净超额
- Gate 4 稳健与抗运气：2021~2026 分年度拆解 + 全相位均值/最差相位（消 Timing Luck）
- Gate 5 衰减与平滑：双口径 1/3/5/10/20d IC 衰减 + 可选 `--ema` 时序平滑降换手对照
- Gate 6 去重与裁决：与现役 active 因子截面 Rank 相关 Top-3 + 参考评级（PASS / WATCH / FAIL）
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import polars as pl

from research.core import QuantDataLoader
from research.factors import (
    FACTOR_REGISTRY,
    PeriodSlice,
    apply_signal_ema,
    compute_active_correlations,
    compute_ic_decay,
    evaluate_factor_cs,
    preprocess_factor,
)
from research.factors.store import DEFAULT_EVALS_PATH, DEFAULT_FACTORS_PATH, load_factors
from research.strategies.stock_multifactor.run import (
    _needs_min_k,
    _normalize_config,
    _ordered_unique,
    _resolve_factor_registry,
    record_factor_evals,
)


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _audit_six_gates(
    primary_eval: dict[str, dict[str, Any]],
    contrast_eval: dict[str, dict[str, Any]],
    active_corrs: list[list[Any]],
) -> dict[str, Any]:
    """根据 Gate 1~6 输出参考审计结果（人工复核最终拍板，非黑盒）。"""
    all_m = primary_eval.get("ALL") or {}
    oos_m = primary_eval.get("OOS") or {}
    con_oos = contrast_eval.get("OOS") or {}

    cov_all = float(all_m.get("coverage_rate") or 0.0)
    cov_oos = float(oos_m.get("coverage_rate") or 0.0)
    g1_ok = cov_all >= 0.85 and cov_oos >= 0.85

    oos_ric = float(oos_m.get("mean_rank_ic") or 0.0)
    con_ric = float(con_oos.get("mean_rank_ic") or 0.0)
    retention = (oos_ric / con_ric) if con_ric > 0.005 else 1.0
    g2_ok = oos_ric >= 0.02 and retention >= 0.60

    oos_long_ex = float(oos_m.get("long_excess_ann_ret") or 0.0)
    oos_net_ex = float(oos_m.get("net_long_excess_ann_ret") or 0.0)
    g3_ok = oos_long_ex > 0.0 and oos_net_ex > 0.0

    yearly = all_m.get("yearly") or {}
    n_years = len(yearly)
    pos_ric_years = sum(1 for ym in yearly.values() if float(ym.get("mean_rank_ic") or 0.0) > 0.0)
    pos_net_years = sum(1 for ym in yearly.values() if float(ym.get("net_long_excess_ann_ret") or 0.0) > 0.0)
    req_years = math.ceil(2.0 * n_years / 3.0) if n_years else 0
    worst_ph = float(oos_m.get("worst_phase_net_long_ex") or 0.0)
    g4_ok = n_years > 0 and pos_ric_years >= req_years and worst_ph > -0.05

    max_abs_corr = max((abs(float(item[1])) for item in active_corrs), default=0.0)
    g6_ok = max_abs_corr < 0.70

    if g1_ok and g2_ok and g3_ok and g4_ok and g6_ok:
        verdict = "PASS"
    elif g1_ok and oos_ric >= 0.01 and (oos_long_ex > 0.0 or float(all_m.get("long_excess_ann_ret") or 0.0) > 0.0):
        verdict = "WATCH"
    else:
        verdict = "FAIL"

    reasons: list[str] = []
    if not g1_ok:
        reasons.append(f"G1覆盖不足({cov_all:.1%}/{cov_oos:.1%})")
    if not g2_ok:
        reasons.append(f"G2实战RIC/留存弱(OOS={oos_ric:.4f}, 留存={retention:.0%})")
    if not g3_ok:
        reasons.append(f"G3多头/扣费净超额未达正(Long={oos_long_ex*100:.2f}%, Net={oos_net_ex*100:.2f}%)")
    if not g4_ok:
        reasons.append(f"G4年度/最差相位偏弱({pos_ric_years}/{n_years}年正RIC, 最差={worst_ph*100:.2f}%)")
    if not g6_ok:
        reasons.append(f"G6与现役因子共线(|corr|={max_abs_corr:.3f})")

    return {
        "verdict": verdict,
        "g1_coverage": g1_ok,
        "g2_t1_realism": g2_ok,
        "g3_net_long": g3_ok,
        "g4_stability": g4_ok,
        "g6_orthogonal": g6_ok,
        "retention": retention,
        "pos_ric_years": pos_ric_years,
        "pos_net_years": pos_net_years,
        "n_years": n_years,
        "max_abs_corr": max_abs_corr,
        "reasons": reasons or ["全部硬门槛通过"],
    }


def run_factor_lab(
    cfg: dict[str, Any],
    factors_override: Sequence[str] | None = None,
    top_n_override: int | None = None,
    holding_days_override: int | None = None,
    n_quantiles_override: int | None = None,
    has_quantiles_override: bool = False,
    ret_mode_override: str | None = None,
    cost_override: float | None = None,
    ema_spans: Sequence[int] = (),
    factors_path: Path | str = DEFAULT_FACTORS_PATH,
) -> dict[str, Any]:
    """运行纯内存六关因子体检，返回结构化诊断结果（默认零写盘）。"""
    norm = _normalize_config(cfg)
    if top_n_override is not None:
        norm["top_n"] = int(top_n_override) if int(top_n_override) > 0 else None
    if holding_days_override is not None:
        norm["holding_days_eval"] = int(holding_days_override)
    if has_quantiles_override:
        norm["n_quantiles"] = int(n_quantiles_override) if n_quantiles_override and int(n_quantiles_override) >= 2 else None
    if ret_mode_override is not None:
        norm["ret_mode"] = ret_mode_override
    if cost_override is not None:
        norm["one_way_cost"] = float(cost_override)

    primary_mode = norm["ret_mode"]
    contrast_mode = "close_to_close" if primary_mode == "open_to_open" else "open_to_open"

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

    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    loader = QuantDataLoader()

    # 1. 加载日频面板
    t0 = time.perf_counter()
    daily_df = loader.load_daily_panel(
        start_date=norm["start_date"],
        end_date=norm["end_date"],
        markets=tuple(norm["markets"]),
        min_listed_days=norm["min_listed_days"],
        warmup_days=norm["warmup_days"],
        exclude_st=norm["exclude_st"],
        min_amt_ma20=norm["min_amt_ma20"],
    )
    timings["1_load_daily_s"] = round(time.perf_counter() - t0, 3)

    # 2. 按需流式聚合 min_k
    t0 = time.perf_counter()
    if _needs_min_k(needed_factors, meta_map, norm.get("load_min_k")):
        intra_df = loader.aggregate_intraday_features(
            start_date=norm["start_date"],
            end_date=norm["end_date"],
            markets=tuple(norm["markets"]),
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
        timings["2_min_k_s"] = round(time.perf_counter() - t0, 3)
    else:
        panel = daily_df
        del daily_df
        timings["2_min_k_s"] = 0.0

    # 3. 算子计算与横截面预处理（含可选 EMA 平滑变体）
    t0 = time.perf_counter()
    panel = panel.sort(["symbol", "dt"])
    for fname in needed_factors:
        panel = FACTOR_REGISTRY[fname](panel)

    start_dt = date.fromisoformat(norm["start_date"])
    end_dt = date.fromisoformat(norm["end_date"])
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

    clean_ema_spans = [int(s) for s in ema_spans if int(s) >= 2]
    ema_variants: dict[str, list[tuple[int, str]]] = {f: [] for f in target_factors}
    for fname in target_factors:
        c_col = f"{fname}_clean"
        for sp in clean_ema_spans:
            ecol = f"{c_col}_ema{sp}"
            panel = apply_signal_ema(panel, col=c_col, span=sp, date_col="dt", symbol_col="symbol", out_col=ecol, re_zscore=True)
            ema_variants[fname].append((sp, ecol))
    timings["3_compute_s"] = round(time.perf_counter() - t0, 3)

    # 4. 六关体检（主口径 + 对照口径 + IC 衰减 + 现役相关性 + EMA 平滑对照）
    t0 = time.perf_counter()
    periods = [
        PeriodSlice("ALL", start_dt, end_dt),
        PeriodSlice("IS", start_dt, date.fromisoformat(norm["is_end"])),
        PeriodSlice("OOS", date.fromisoformat(norm["oos_start"]), end_dt),
    ]
    h_days = norm["holding_days_eval"]
    n_q = norm["n_quantiles"]
    top_n = norm["top_n"]
    cost = norm["one_way_cost"]

    primary_eval: dict[str, dict[str, Any]] = {}
    contrast_eval: dict[str, dict[str, Any]] = {}
    decay_primary: dict[str, dict[str, dict[str, float]]] = {}
    decay_contrast: dict[str, dict[str, dict[str, float]]] = {}
    active_corr: dict[str, list[list[Any]]] = {}
    audits: dict[str, dict[str, Any]] = {}
    ema_eval: dict[str, dict[str, dict[str, Any]]] = {}

    for fname in target_factors:
        c_col = f"{fname}_clean"
        primary_eval[c_col] = evaluate_factor_cs(
            panel,
            factor_col=c_col,
            ret_col=None,
            n_quantiles=n_q,
            tradable_only=True,
            periods=periods,
            holding_days=h_days,
            ret_mode=primary_mode,
            one_way_cost=cost,
            top_n=top_n,
        )
        contrast_eval[c_col] = evaluate_factor_cs(
            panel,
            factor_col=c_col,
            ret_col=None,
            n_quantiles=n_q,
            tradable_only=True,
            periods=periods,
            holding_days=h_days,
            ret_mode=contrast_mode,
            one_way_cost=cost,
            top_n=top_n,
        )
        decay_primary[fname] = compute_ic_decay(
            panel,
            factor_col=c_col,
            horizons=norm["decay_horizons"],
            tradable_only=True,
            periods=periods,
            ret_mode=primary_mode,
        )
        decay_contrast[fname] = compute_ic_decay(
            panel,
            factor_col=c_col,
            horizons=norm["decay_horizons"],
            tradable_only=True,
            periods=periods,
            ret_mode=contrast_mode,
        )
        ref_cols = {ref: f"{ref}_clean" for ref in active_ref_factors if ref != fname}
        active_corr[fname] = compute_active_correlations(
            panel,
            factor_col=c_col,
            reference_cols=ref_cols,
            tradable_only=True,
            top_k=3,
        )
        audits[fname] = _audit_six_gates(primary_eval[c_col], contrast_eval[c_col], active_corr[fname])

        if ema_variants[fname]:
            ema_eval[fname] = {}
            for sp, ecol in ema_variants[fname]:
                ema_eval[fname][f"ema{sp}"] = evaluate_factor_cs(
                    panel,
                    factor_col=ecol,
                    ret_col=None,
                    n_quantiles=n_q,
                    tradable_only=True,
                    periods=periods,
                    holding_days=h_days,
                    ret_mode=primary_mode,
                    one_way_cost=cost,
                    top_n=top_n,
                )

    timings["4_lab_eval_s"] = round(time.perf_counter() - t0, 3)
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
            "preprocess_id": norm["preprocess_id"],
            "markets": norm["markets"],
            "holding_days": h_days,
            "n_quantiles": n_q,
            "top_n": top_n,
            "ret_mode": primary_mode,
            "contrast_mode": contrast_mode,
            "one_way_cost": cost,
            "target_factors": target_factors,
            "directions": {f: directions_map[f] for f in target_factors},
            "eval_only": True,
        },
        "panel_stats": {
            "rows": int(panel.height),
            "n_days": int(panel.select("dt").n_unique()),
            "n_stocks": int(panel.select("symbol").n_unique()),
        },
        "timings": timings,
        "peak_rss_mb": round(_rss_mb(), 1),
        "factor_eval": primary_eval,
        "contrast_eval": contrast_eval,
        "ic_decay": decay_primary,
        "contrast_ic_decay": decay_contrast,
        "active_corr": active_corr,
        "audits": audits,
        "ema_eval": ema_eval,
    }


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _print_lab_report(res: dict[str, Any]) -> None:
    em = res["eval_meta"]
    ps = res["panel_stats"]
    print(f"\n=== Factor Lab · 六关体检 ({res['experiment']}) ===")
    print(
        f"Universe: {em['universe_id']} | Preprocess: {em['preprocess_id']} | "
        f"Mode: {em['ret_mode']} (vs {em['contrast_mode']}) | Holding: {em['holding_days']}d | "
        f"Cost: {em['one_way_cost']*100:.2f}% | TopN: {em['top_n']} | Q: {em['n_quantiles']}"
    )
    print(
        f"Panel: {ps['rows']:,} rows | {ps['n_days']} days | {ps['n_stocks']} stocks | "
        f"Time: {res['timings']['total_s']:.2f}s | Peak RSS: {res['peak_rss_mb']:.1f}MB"
    )

    print(f"\n--- [Gates 1-3] 主口径 ({em['ret_mode']}, {em['holding_days']}d 全相位均值) ---")
    h1 = (
        f"{'Factor':<18} {'Split':<5} {'Cov':>6} {'RankIC':>7} {'ICIR':>6} {'LongEx':>8} "
        f"{'NetLEx':>8} {'NetShp':>7} {'TopNNet':>8} {'ShortEx':>8} {'AutoC':>6} {'Turn':>6}"
    )
    print(h1)
    print("-" * len(h1))
    for fname in em["target_factors"]:
        splits = res["factor_eval"][f"{fname}_clean"]
        for sname in ("ALL", "IS", "OOS"):
            m = splits[sname]
            print(
                f"{fname:<18} {sname:<5} {m['coverage_rate']*100:>5.1f}% {m['mean_rank_ic']:>7.4f} {m['rank_icir']:>6.3f} "
                f"{_fmt_pct(m['long_excess_ann_ret']):>8} {_fmt_pct(m['net_long_excess_ann_ret']):>8} "
                f"{m['net_long_excess_sharpe']:>7.2f} {_fmt_pct(m['top_n_net_excess_ann_ret']):>8} "
                f"{_fmt_pct(m['short_excess_ann_ret']):>8} {m['factor_autocorr']:>6.3f} {m['top_turnover']*100:>5.1f}%"
            )

    print("\n--- [Gate 2 & 4] 双口径对照与全相位离散度 (OOS) ---")
    h2 = f"{'Factor':<18} {'Pri_RIC':>8} {'Con_RIC':>8} {'Retain':>7} {'MeanNet':>8} {'WorstPh':>8} {'BestPh':>8} {'PhStd':>7}"
    print(h2)
    print("-" * len(h2))
    for fname in em["target_factors"]:
        pm = res["factor_eval"][f"{fname}_clean"]["OOS"]
        cm = res["contrast_eval"][f"{fname}_clean"]["OOS"]
        au = res["audits"][fname]
        print(
            f"{fname:<18} {pm['mean_rank_ic']:>8.4f} {cm['mean_rank_ic']:>8.4f} {au['retention']*100:>6.1f}% "
            f"{_fmt_pct(pm['net_long_excess_ann_ret']):>8} {_fmt_pct(pm['worst_phase_net_long_ex']):>8} "
            f"{_fmt_pct(pm['best_phase_net_long_ex']):>8} {pm['phase_net_long_ex_std']*100:>6.2f}%"
        )

    print("\n--- [Gate 4] 分年度稳定度 (主口径全相位均值) ---")
    for fname in em["target_factors"]:
        yearly = res["factor_eval"][f"{fname}_clean"]["ALL"].get("yearly") or {}
        cells = [
            f"{yr}:RIC={ym['mean_rank_ic']:+.3f}/Net={ym['net_long_excess_ann_ret']*100:+.1f}%"
            for yr, ym in sorted(yearly.items())
        ]
        print(f"  {fname:<18} | " + " | ".join(cells))

    print("\n--- [Gate 5] 双口径 IC 衰减 (OOS) & EMA 平滑对照 ---")
    for fname in em["target_factors"]:
        o2o_d = " ".join(f"{k}:{v:.4f}" for k, v in (res["ic_decay"][fname].get("OOS") or {}).items())
        c2c_d = " ".join(f"{k}:{v:.4f}" for k, v in (res["contrast_ic_decay"][fname].get("OOS") or {}).items())
        print(f"  {fname:<18} | {em['ret_mode']}: [{o2o_d}]")
        print(f"  {'':<18} | {em['contrast_mode']}: [{c2c_d}]")
        ema_map = res["ema_eval"].get(fname) or {}
        if ema_map:
            base_oos = res["factor_eval"][f"{fname}_clean"]["OOS"]
            print(
                f"    └─ 平滑对照(OOS) | raw: RIC={base_oos['mean_rank_ic']:.4f} "
                f"Net={_fmt_pct(base_oos['net_long_excess_ann_ret'])} "
                f"TopNNet={_fmt_pct(base_oos['top_n_net_excess_ann_ret'])} "
                f"AutoC={base_oos['factor_autocorr']:.3f} Turn={base_oos['top_turnover']*100:.1f}%"
            )
            for tag, esp in ema_map.items():
                eo = esp["OOS"]
                print(
                    f"                       {tag}: RIC={eo['mean_rank_ic']:.4f} "
                    f"Net={_fmt_pct(eo['net_long_excess_ann_ret'])} "
                    f"TopNNet={_fmt_pct(eo['top_n_net_excess_ann_ret'])} "
                    f"AutoC={eo['factor_autocorr']:.3f} Turn={eo['top_turnover']*100:.1f}%"
                )

    print("\n--- [Gate 6] 现役相关性与综合参考裁决 ---")
    for fname in em["target_factors"]:
        corrs = res["active_corr"].get(fname) or []
        corr_str = ", ".join(f"{lbl}:{val:+.3f}" for lbl, val in corrs) if corrs else "(none)"
        au = res["audits"][fname]
        print(f"  {fname:<18} -> [{au['verdict']}] | corr_active=[{corr_str}] | {'; '.join(au['reasons'])}")


def _render_markdown_report(res: dict[str, Any]) -> str:
    em = res["eval_meta"]
    lines = [
        f"# 六关因子体检报告（`{res['experiment']}`）",
        "",
        f"- **标的池**：`{em['universe_id']}` | **预处理**：`{em['preprocess_id']}`",
        f"- **主裁判口径**：`{em['ret_mode']}`（对照 `{em['contrast_mode']}`）| **持有期**：`{em['holding_days']}d` | **单边成本**：`{em['one_way_cost']*100:.2f}%` | **Top-N**：`{em['top_n']}`",
        f"- **样本区间**：`{res['window']['start']} ~ {res['window']['end']}`（IS 截止 `{res['window']['is_end']}`，OOS 起始 `{res['window']['oos_start']}`）",
        "",
        "## 1. Gates 1–4 & 6 综合摘要（OOS）",
        "",
        "| 因子 | 参考裁决 | 覆盖率 | OOS RankIC | 对照留存 | 毛多头超额 | 扣费净超额 | Top-N 净超额 | 最差相位 | 换手率 | 现役相关性 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for fname in em["target_factors"]:
        pm = res["factor_eval"][f"{fname}_clean"]["OOS"]
        au = res["audits"][fname]
        corrs = res["active_corr"].get(fname) or []
        corr_str = ", ".join(f"{l}:{v:+.3f}" for l, v in corrs) if corrs else "-"
        lines.append(
            f"| `{fname}` | **{au['verdict']}** | {pm['coverage_rate']*100:.1f}% | {pm['mean_rank_ic']:.4f} | "
            f"{au['retention']*100:.1f}% | {_fmt_pct(pm['long_excess_ann_ret'])} | {_fmt_pct(pm['net_long_excess_ann_ret'])} | "
            f"{_fmt_pct(pm['top_n_net_excess_ann_ret'])} | {_fmt_pct(pm['worst_phase_net_long_ex'])} | "
            f"{pm['top_turnover']*100:.1f}% | {corr_str} |"
        )
    lines.extend(["", "## 2. 分年度稳定度与 IC 衰减", ""])
    for fname in em["target_factors"]:
        yearly = res["factor_eval"][f"{fname}_clean"]["ALL"].get("yearly") or {}
        yr_str = " | ".join(
            f"`{yr}`: RIC `{ym['mean_rank_ic']:+.3f}`, Net `{ym['net_long_excess_ann_ret']*100:+.1f}%`"
            for yr, ym in sorted(yearly.items())
        )
        o2o_d = " ".join(f"{k}:{v:.4f}" for k, v in (res["ic_decay"][fname].get("OOS") or {}).items())
        lines.append(f"- **`{fname}`**：{yr_str}")
        lines.append(f"  - OOS `{em['ret_mode']}` 衰减：`{o2o_d}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="6-Gate Stock Factor Lab (in-memory).")
    parser.add_argument("--config", default="research/configs/stock_eval_hs_a_30m.json", help="Experiment JSON config.")
    parser.add_argument("--factors", default=None, help="Comma-separated factor IDs overriding config.")
    parser.add_argument("--top-n", type=int, default=None, help="Override Top-N portfolio slice (e.g. 50, 100).")
    parser.add_argument("--holding-days", type=int, default=None, help="Override holding period in trading days.")
    parser.add_argument("--quantiles", type=int, default=None, help="Override quantile count (0 disables quantiles).")
    parser.add_argument(
        "--ret-mode",
        choices=("open_to_open", "close_to_close"),
        default=None,
        help="Primary return evaluation mode.",
    )
    parser.add_argument("--cost", type=float, default=None, help="Override one-way transaction cost (e.g. 0.0015).")
    parser.add_argument("--ema", default=None, help="Comma-separated causal EMA spans to compare (e.g. 3,5).")
    parser.add_argument("--export-md", default=None, help="Optional path to save Markdown factor report.")
    parser.add_argument("--record-eval", action="store_true", help="Explicitly append primary eval to factor_evals.jsonl.")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    override = [f.strip() for f in args.factors.split(",") if f.strip()] if args.factors else None
    ema_spans = [int(x.strip()) for x in args.ema.split(",") if x.strip()] if args.ema else []

    res = run_factor_lab(
        cfg,
        factors_override=override,
        top_n_override=args.top_n,
        holding_days_override=args.holding_days,
        n_quantiles_override=args.quantiles,
        has_quantiles_override=(args.quantiles is not None),
        ret_mode_override=args.ret_mode,
        cost_override=args.cost,
        ema_spans=ema_spans,
    )
    _print_lab_report(res)

    if args.export_md:
        out_p = Path(args.export_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_render_markdown_report(res), encoding="utf-8")
        print(f"\n[export-md] saved: {out_p}")

    if args.record_eval:
        record_factor_evals(res, evals_path=DEFAULT_EVALS_PATH, report_path=args.export_md)


if __name__ == "__main__":
    main()
