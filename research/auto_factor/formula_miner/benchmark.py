"""AutoFactor v3.1 同预算公平消融与统一裁判模块（纯 Polars，绝不触碰 2026+ OOS）。

核心规则：
1. 统一尺子重审：不论各路探索内部采用何种过滤口径，最终全部在同一份 PIT 中证 1000 IS 面板上按 `pure_eval` v2.2 A1 重考；
2. 贪心相关聚类去重（`Unique CORE @ |corr|<0.70`）：防止随机搜索或 LLM 靠高相关克隆变体刷高因子总数；
3. 5 大家族覆盖 + 纯 IS 朴素等权合成：检验独立精英池的多样性与组合边际增益（严格锁死 IS）；
4. 双维成本对照：同步呈现总量指标与每 100 次评估归一化产出率。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from research.auto_factor.common.llm_client import DEFAULT_SECRETS_PATH, LLMClient, resolve_llm_config, summarize_usage
from research.auto_factor.common.trajectory import (
    atomic_write_text,
    compute_long_side_diagnostics,
    format_half_life,
    load_records,
)
from research.auto_factor.common.pure_eval import (
    compute_pairwise_rank_corr_matrix,
    extract_pure_eval_kwargs,
)
from research.auto_factor.formula_miner.ast_guard import (
    extract_intra_calls,
    extract_required_fields,
    parse_dsl,
)
from research.auto_factor.formula_miner.pruner import ECONOMIC_FAMILIES, classify_factor_family

if TYPE_CHECKING:
    import polars as pl


@dataclass(frozen=True)
class ArmSpec:
    """单个消融分支的输入契约（轨迹记录 + 评估预算与成本统计）。"""

    arm_id: str
    label: str
    records: tuple[dict[str, Any], ...]
    total_evals: int
    llm_calls: int = 0
    llm_tokens: int = 0
    elapsed_s: float = 0.0


def _default_data_root() -> str:
    return os.environ.get("QUANT_DATA_ROOT", "data/raw")


def _count_non_empty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())


def load_arm_spec_from_dir(
    arm_id: str,
    label: str,
    run_dir: Path | str,
    *,
    total_evals: int | None = None,
    elapsed_s: float | None = None,
) -> ArmSpec:
    """从实验输出目录读取轨迹与用量台账，构造标准 `ArmSpec`。"""
    rdir = Path(run_dir)
    records = load_records(rdir)
    usage = summarize_usage(rdir / "llm_calls.jsonl")

    if total_evals is None:
        gp_refine_hist = rdir / "gp_refine" / "gp_history.jsonl"
        arm1_hist = rdir / "gp_history.jsonl"
        if gp_refine_hist.exists():
            non_gp_evals = sum(
                1
                for r in records
                if str(r.get("source") or "") != "gp_refine" and r.get("ast_ok", True)
            )
            resolved_evals = non_gp_evals + _count_non_empty_lines(gp_refine_hist)
        elif arm1_hist.exists():
            resolved_evals = _count_non_empty_lines(arm1_hist)
        else:
            resolved_evals = sum(1 for r in records if r.get("ast_ok", True))
    else:
        resolved_evals = int(total_evals)

    if elapsed_s is not None:
        resolved_elapsed = float(elapsed_s)
    else:
        meta_path = rdir / "run_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            resolved_elapsed = float(meta.get("elapsed_s") or 0.0)
        else:
            resolved_elapsed = float(usage.get("total_latency_s") or 0.0)
    return ArmSpec(
        arm_id=arm_id,
        label=label,
        records=tuple(records),
        total_evals=resolved_evals,
        llm_calls=int(usage.get("total_calls") or 0),
        llm_tokens=int(usage.get("total_tokens") or 0),
        elapsed_s=resolved_elapsed,
    )


def greedy_corr_dedup(
    ranked_names: Sequence[str],
    corr_matrix: Mapping[tuple[str, str], float],
    *,
    threshold: float = 0.70,
) -> tuple[list[str], dict[str, list[str]]]:
    """按 O2O RankIC 降序做贪心相关性聚类，返回 `(独立代表列表, 簇头->簇成员列表)`。"""
    selected: list[str] = []
    clusters: dict[str, list[str]] = {}
    thr = float(threshold)

    for name in ranked_names:
        matched_head: str | None = None
        for head in selected:
            rho = corr_matrix.get((name, head), corr_matrix.get((head, name), 0.0))
            if abs(float(rho)) >= thr:
                matched_head = head
                break
        if matched_head is None:
            selected.append(name)
            clusters[name] = [name]
        else:
            clusters[matched_head].append(name)
    return selected, clusters


def evaluate_equal_weight_composite(
    panel: "pl.DataFrame",
    clean_cols: Sequence[str],
    cfg: Mapping[str, Any],
    *,
    eligible_col: str = "_eligible_is",
    composite_col: str = "_bench_composite",
) -> dict[str, Any]:
    """仅在严格 IS 样本窗内对独立 CORE 精英做等权 Z-Score 合成并走 `pure_eval` v2.2 A1 体检。"""
    import polars as pl

    from research.auto_factor.common.pure_eval import evaluate_factor_pure, preprocess_in_pool

    valid_cols = [c for c in clean_cols if c in panel.columns]
    if not valid_cols:
        return {}

    win = cfg.get("window") or {}
    prep = cfg.get("preprocess") or {}
    pe = cfg.get("pure_eval") or {}

    start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else None
    is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else None
    actual_max = panel.get_column("dt").max()
    if is_end_dt is not None and actual_max is not None and actual_max > is_end_dt:
        raise AssertionError(f"OOS leaked into benchmark panel: max_dt={actual_max} > is_end={is_end_dt}")

    raw_col = f"{composite_col}_raw"
    clean_out = f"{composite_col}_clean"
    ind_raw = prep.get("industry_col")
    size_raw = prep.get("size_col")
    ind_col = str(ind_raw) if ind_raw and str(ind_raw) in panel.columns else None
    size_col = str(size_raw) if size_raw and str(size_raw) in panel.columns else None

    work = panel.with_columns(pl.mean_horizontal([pl.col(c) for c in valid_cols]).alias(raw_col))
    work = preprocess_in_pool(
        work,
        factor_col=raw_col,
        eligible_col=eligible_col,
        out_col=clean_out,
        n_mad=float(prep.get("n_mad", 5.0)),
        industry_col=ind_col,
        size_col=size_col,
        min_ind_count=int(prep.get("min_ind_count", 5)),
        date_col="dt",
    )
    pe_kw = extract_pure_eval_kwargs(cfg)
    res = evaluate_factor_pure(
        work,
        factor_col=clean_out,
        eligible_col=eligible_col,
        ref_cols=None,
        start_date=start_dt,
        end_date=is_end_dt,
        **pe_kw,
    )
    res["n_components"] = len(valid_cols)
    return res


def audit_arm_on_shared_panel(
    panel: "pl.DataFrame",
    arm: ArmSpec,
    cfg: Mapping[str, Any],
    *,
    corr_threshold: float = 0.70,
    composite_top_k: int = 10,
    ref_cols: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """在同一份 IS 面板与 `pure_eval` v2.2 A1 裁判下审计单个分支（含聚类去重与等权合成）。"""
    from research.auto_factor.common.pure_eval import (
        evaluate_factor_pure,
        precompute_marginal_lag_returns,
        prepare_pure_eval_panel,
        preprocess_in_pool,
    )
    from research.auto_factor.formula_miner.compiler import compile_and_eval_batch

    win = cfg.get("window") or {}
    prep = cfg.get("preprocess") or {}
    pe = cfg.get("pure_eval") or {}
    dsl_cfg = cfg.get("dsl") or {}
    allow_min_k = bool(dsl_cfg.get("allow_min_k", False))

    start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else None
    is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else None
    pe_kw = extract_pure_eval_kwargs(cfg)
    h = int(pe_kw["holding_days"])
    min_cs_n = int(pe_kw["min_cs_n"])
    hl_max_lag = int(pe_kw["half_life_max_lag"])

    work = panel
    used_refs = dict(ref_cols or {})
    if "_eligible_is" not in work.columns or f"_o2o_fwd_{h}d" not in work.columns or ref_cols is None:
        work, prep_refs = prepare_pure_eval_panel(work, cfg)
        if ref_cols is None:
            used_refs = prep_refs

    elig_col = "_eligible_is" if "_eligible_is" in work.columns else "eligible_pool"
    ind_raw = prep.get("industry_col")
    size_raw = prep.get("size_col")
    ind_col = str(ind_raw) if ind_raw and str(ind_raw) in work.columns else None
    size_col = str(size_raw) if size_raw and str(size_raw) in work.columns else None
    n_mad = float(prep.get("n_mad", 5.0))
    min_ind = int(prep.get("min_ind_count", 5))

    # 提取宣称通过的去重表达式，送入同一把 v2.2 A1 尺子重考
    claimed_records: list[dict[str, Any]] = []
    seen_expr: set[str] = set()
    for rec in arm.records:
        if not rec.get("passed"):
            continue
        expr = str(rec.get("expr") or "").strip()
        if not expr or expr in seen_expr:
            continue
        try:
            parse_dsl(expr, allow_min_k=allow_min_k)
        except ValueError:
            continue
        seen_expr.add(expr)
        claimed_records.append(dict(rec))

    import polars as pl

    evaluated_rows: list[dict[str, Any]] = []
    core_clean_map: dict[str, str] = {}
    core_elig_df: pl.DataFrame | None = None
    elig_mask: pl.Expr | None = None

    if claimed_records:
        elig_mask = pl.col(elig_col) if elig_col in work.columns else pl.lit(True)
        if start_dt is not None:
            elig_mask = elig_mask & (pl.col("dt") >= start_dt)
        if is_end_dt is not None:
            elig_mask = elig_mask & (pl.col("dt") <= is_end_dt)
        core_elig_df = work.filter(elig_mask).select(["symbol", "dt"])

        lag_df = precompute_marginal_lag_returns(
            work,
            ret_1d_col="_o2o_fwd_1d",
            max_lag=hl_max_lag,
            eligible_col=elig_col,
            date_col="dt",
            symbol_col="symbol",
            start_date=start_dt,
            end_date=is_end_dt,
        )
        try:
            for idx, rec in enumerate(claimed_records):
                raw_col = f"_bm_{idx:03d}"
                clean_col = f"_bm_{idx:03d}_clean"
                expr = str(rec["expr"])
                fname = str(rec.get("factor_name") or raw_col)
                work = compile_and_eval_batch(work, {raw_col: expr}, allow_min_k=allow_min_k, assume_sorted=True)
                work = preprocess_in_pool(
                    work,
                    factor_col=raw_col,
                    eligible_col=elig_col,
                    out_col=clean_col,
                    n_mad=n_mad,
                    industry_col=ind_col,
                    size_col=size_col,
                    min_ind_count=min_ind,
                    date_col="dt",
                )
                work = work.drop(raw_col)

                res = evaluate_factor_pure(
                    work,
                    factor_col=clean_col,
                    eligible_col=elig_col,
                    ref_cols=used_refs,
                    start_date=start_dt,
                    end_date=is_end_dt,
                    precomputed_lag_df=lag_df,
                    **pe_kw,
                )
                node = parse_dsl(expr, allow_min_k=allow_min_k)
                fam = str((rec.get("metrics") or {}).get("family") or "").strip() or classify_factor_family(
                    node, allow_min_k=allow_min_k
                )
                row = {
                    "factor_name": fname,
                    "expr": expr,
                    "source": str(rec.get("source") or "-"),
                    "round_id": int(rec.get("round_id") or 0),
                    "family": fam,
                    "ast_depth": node.depth,
                    "ast_size": node.size,
                    **res,
                }
                evaluated_rows.append(row)
                if res["tier"] == "CORE" and core_elig_df is not None and elig_mask is not None:
                    elig_series = work.filter(elig_mask).get_column(clean_col)
                    core_elig_df = core_elig_df.with_columns(elig_series.alias(clean_col))
                    core_clean_map[fname] = clean_col
                work = work.drop(clean_col)
        finally:
            del lag_df
            gc.collect()

    gp_cfg_dict = cfg.get("gp_refine") or {}
    core_rows = sorted(
        [r for r in evaluated_rows if r["tier"] == "CORE"],
        key=lambda r: float(
            compute_long_side_diagnostics(
                r,
                holding_days=h,
                ic_weight=float(gp_cfg_dict.get("fitness_ic_weight", 0.45)),
                long_ex_weight=float(gp_cfg_dict.get("fitness_long_ex_weight", 0.55)),
                net_long_ex_weight=float(gp_cfg_dict.get("fitness_net_long_ex_weight", 0.0)),
                long_ex_cap=float(gp_cfg_dict.get("fitness_long_ex_cap", 0.12)),
                net_long_ex_cap=float(gp_cfg_dict.get("fitness_net_long_ex_cap", 0.10)),
                net_long_ex_floor=float(gp_cfg_dict.get("fitness_net_long_ex_floor", -0.04)),
                inversion_penalty=float(gp_cfg_dict.get("fitness_inversion_penalty", 0.50)),
            )["long_quality_score"]
            or 0.0
        ),
        reverse=True,
    )
    sat_rows = [r for r in evaluated_rows if r["tier"] == "SATELLITE"]

    # 仅在紧凑的 _eligible_is 子表上用分日掩码 BLAS 矩阵乘计算 CORE 两两相关性
    col_to_name = {col: name for name, col in core_clean_map.items()}
    corr_raw = (
        compute_pairwise_rank_corr_matrix(
            core_elig_df,
            list(core_clean_map.values()),
            eligible_col="__none__",
            date_col="dt",
            min_cs_n=min_cs_n,
        )
        if core_elig_df is not None and core_clean_map
        else {}
    )
    corr_by_name: dict[tuple[str, str], float] = {}
    for (c1, c2), rho in corr_raw.items():
        if c1 in col_to_name and c2 in col_to_name:
            corr_by_name[(col_to_name[c1], col_to_name[c2])] = rho

    core_names_ranked = [r["factor_name"] for r in core_rows]
    unique_names, clusters = greedy_corr_dedup(core_names_ranked, corr_by_name, threshold=corr_threshold)
    core_by_name = {r["factor_name"]: r for r in core_rows}
    unique_core_rows = [
        {**core_by_name[name], "cluster_size": len(clusters.get(name, [name]))}
        for name in unique_names
    ]

    # 对 Top-K 独立 CORE 做纯 IS 等权 Z-Score 合成（仅临时挂接 <= composite_top_k 列）
    top_k_cols = [core_clean_map[name] for name in unique_names[: int(composite_top_k)] if name in core_clean_map]
    composite_metrics: dict[str, Any] = {}
    if top_k_cols and core_elig_df is not None:
        comp_join = core_elig_df.select(["symbol", "dt", *top_k_cols])
        comp_work = work.join(comp_join, on=["symbol", "dt"], how="left")
        composite_metrics = evaluate_equal_weight_composite(comp_work, top_k_cols, cfg, eligible_col=elig_col)
        del comp_work, comp_join

    del core_elig_df
    gc.collect()

    claimed_n = len(claimed_records)
    survived_n = len(core_rows) + len(sat_rows)
    fp_rate = (1.0 - survived_n / float(claimed_n)) if claimed_n > 0 else 0.0

    fam_core = Counter(r["family"] for r in core_rows)
    fam_unique = Counter(r["family"] for r in unique_core_rows)
    top5 = unique_core_rows[:5]

    def _avg(rows: Sequence[Mapping[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else 0.0

    sign_inv_count = sum(
        1
        for r in evaluated_rows
        if r.get("sign_inverted")
    )

    return {
        "arm_id": arm.arm_id,
        "label": arm.label,
        "total_evals": int(arm.total_evals),
        "llm_calls": int(arm.llm_calls),
        "llm_tokens": int(arm.llm_tokens),
        "elapsed_s": round(float(arm.elapsed_s), 2),
        "claimed_passed": claimed_n,
        "core_count": len(core_rows),
        "satellite_count": len(sat_rows),
        "sign_inverted_in_claimed": sign_inv_count,
        "false_positive_rate": round(fp_rate, 4),
        "unique_core_count": len(unique_core_rows),
        "unique_core_per_100_evals": round(len(unique_core_rows) / max(1, int(arm.total_evals)) * 100.0, 2),
        "families_covered": sum(1 for fam in ECONOMIC_FAMILIES if fam_unique.get(fam, 0) > 0),
        "family_counts_core": {fam: fam_core.get(fam, 0) for fam in ECONOMIC_FAMILIES},
        "family_counts_unique_core": {fam: fam_unique.get(fam, 0) for fam in ECONOMIC_FAMILIES},
        "top5_mean_o2o_ric": round(_avg(top5, "o2o_rank_ic"), 4),
        "top5_mean_icir": round(_avg(top5, "o2o_rank_icir"), 3),
        "top5_mean_long_ex": round(_avg(top5, "long_excess_ann_ret"), 4),
        "top5_mean_net_lex": round(_avg(top5, "net_long_excess_ann_ret"), 4),
        "avg_unique_core_nodes": round(_avg(unique_core_rows, "ast_size"), 2),
        "composite": composite_metrics,
        "unique_core_rows": unique_core_rows,
        "all_audited_rows": evaluated_rows,
    }


def render_ablation_report_md(
    arm_audits: Sequence[Mapping[str, Any]],
    *,
    cfg: Mapping[str, Any],
    corr_threshold: float = 0.70,
    composite_top_k: int = 10,
) -> str:
    """将多路消融审计结果渲染为结构化 Markdown 对比报告（严格 IS 窗口）。"""
    win = cfg.get("window") or {}
    pe = cfg.get("pure_eval") or {}
    hl_max = int(pe.get("half_life_max_lag", 20))
    h_days = int(pe.get("holding_days", 5))
    min_lex_str = f"+{float(pe.get('core_min_long_ex', 0.0))*100:.1f}%"

    lines = [
        "# AutoFactor v3.1 同尺子公平消融报告（`pure_eval` v2.2）",
        "",
        f"- **统一 IS 窗口**：`{win.get('start_date')} ~ {win.get('is_end')}`（`2026+ OOS` 物理隔离未加载）",
        f"- **统一裁判口径**：`pure_eval` v2.2（PIT 中证 1000 + 31 申万一级 + `log_circ_mv` FWL OLS → T+1 `open_to_open` {h_days}d 全相位 10 分组；`CORE` 要求 `LongEx >= {min_lex_str}` 且 `Q10 >= Q5`）",
        f"- **防克隆去重**：按多头综合质量分 `long_quality_score` 降序做贪心相关性聚类（`abs(corr) < {corr_threshold:.2f}`），仅聚类代表计入 `Unique CORE`",
        "",
        "## 一、三路总览对比（总量 + 单位评估效率）",
        "",
        "| 分支 | 总评估 | 宣称通过 | v2.2 CORE | v2.2 SAT | 假阳性率 | Unique CORE | 每百次独立CORE | 家族覆盖 | LLM Token | 耗时(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arm_audits:
        lines.append(
            f"| **{a['label']}** | {a['total_evals']} | {a['claimed_passed']} | **{a['core_count']}** | "
            f"{a['satellite_count']} | {a['false_positive_rate']*100:.1f}% | **{a['unique_core_count']}** | "
            f"{a['unique_core_per_100_evals']:.2f} | {a['families_covered']}/5 | {a['llm_tokens']:,} | {a['elapsed_s']:.1f} |"
        )

    lines.extend(
        [
            "",
            f"## 二、精英均值（Top-5 Unique CORE）与纯 IS 等权合成（Top-{int(composite_top_k)}）",
            "",
            "| 分支 | Top5 O2O | Top5 ICIR | Top5 LongEx | Top5 NetLEx | 均节点 | 合成成分数 | 合成 O2O | 合成 ICIR | 合成 LongEx | 合成 NetLEx | 合成换手 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in arm_audits:
        comp = a.get("composite") or {}
        c_n = int(comp.get("n_components") or 0)
        c_ric = f"{float(comp.get('o2o_rank_ic') or 0.0):+.4f}" if c_n else "-"
        c_icir = f"{float(comp.get('o2o_rank_icir') or 0.0):.2f}" if c_n else "-"
        c_lex = f"{float(comp.get('long_excess_ann_ret') or 0.0)*100:+.2f}%" if c_n else "-"
        c_nlex = f"{float(comp.get('net_long_excess_ann_ret') or 0.0)*100:+.2f}%" if c_n else "-"
        c_turn = f"{float(comp.get('q_top_turnover') or 0.0)*100:.1f}%" if c_n else "-"
        lines.append(
            f"| **{a['label']}** | {a['top5_mean_o2o_ric']:+.4f} | {a['top5_mean_icir']:.2f} | "
            f"{a['top5_mean_long_ex']*100:+.2f}% | {a['top5_mean_net_lex']*100:+.2f}% | "
            f"{a['avg_unique_core_nodes']:.1f} | {c_n} | {c_ric} | {c_icir} | {c_lex} | {c_nlex} | {c_turn} |"
        )

    lines.extend(["", "## 三、5 大家族独立 CORE 覆盖矩阵", ""])
    fam_hdr = " | ".join(f"`{f}`" for f in ECONOMIC_FAMILIES)
    fam_sep = " | ".join("---:" for _ in ECONOMIC_FAMILIES)
    lines.append(f"| 分支 | {fam_hdr} |")
    lines.append(f"|---|{fam_sep}|")
    for a in arm_audits:
        fmap = a.get("family_counts_unique_core") or {}
        vals = " | ".join(str(int(fmap.get(f, 0))) for f in ECONOMIC_FAMILIES)
        lines.append(f"| **{a['label']}** | {vals} |")

    lines.extend(["", "## 四、各路独立 CORE 明细清单", ""])
    for a in arm_audits:
        lines.append(f"### {a['label']}（`Unique CORE={a['unique_core_count']}`）")
        lines.append("")
        urows = a.get("unique_core_rows") or []
        if not urows:
            lines.append("- （无通过因子）")
            lines.append("")
            continue
        lines.append(
            "| 因子名 | 来源 | 家族 | DSL 公式 | 5d(1d) RIC | Pearson | 年化(单期) ICIR | LongEx | NetLEx | ShortEx | TopSpr | 最差相位 | 半衰期 | 簇内数 |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for r in urows:
            rd = compute_long_side_diagnostics(r, holding_days=h_days)
            hl = r.get("ic_half_life_d")
            hl_str = format_half_life(hl, hl_max)
            r1d_str = f"({rd['o2o_rank_ic_1d']:+.4f})" if rd["o2o_rank_ic_1d"] is not None else "(-)"
            p_str = f"{float(r['o2o_pearson_ic']):+.4f}" if r.get("o2o_pearson_ic") is not None else "-"
            sex_str = (
                f"{float(r['short_excess_ann_ret'])*100:+.2f}%"
                if r.get("short_excess_ann_ret") is not None
                else "-"
            )
            tspr_str = f"{rd['top_half_spread']*100:+.2f}%" if rd["top_half_spread"] is not None else "-"
            lines.append(
                f"| `{r['factor_name']}` | `{r.get('source', '-')}` | `{r['family']}` | `{r['expr']}` | "
                f"{float(r['o2o_rank_ic']):+.4f}{r1d_str} | {p_str} | "
                f"{float(r['o2o_rank_icir']):.2f} ({rd['o2o_rank_icir_period']:.3f}) | "
                f"{float(r['long_excess_ann_ret'])*100:+.2f}% | {float(r['net_long_excess_ann_ret'])*100:+.2f}% | "
                f"{sex_str} | {tspr_str} | "
                f"{float(r['worst_phase_o2o_ric']):+.4f} | `{hl_str}` | {int(r.get('cluster_size', 1))} |"
            )
        lines.append("")
    return "\n".join(lines)


def prepare_arm3_resume_dir(src_seed_r4_dir: Path | str, dst_arm3_dir: Path | str) -> Path:
    """非破坏性复制 `seed_r4` 基线产物到独立目录，供 Arm 3 续跑 GP + A1 而不污染原目录。"""
    src = Path(src_seed_r4_dir)
    dst = Path(dst_arm3_dir)
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "trajectory.jsonl").exists():
        return dst
    for fname in ("trajectory.jsonl", "config_snapshot.json", "llm_calls.jsonl"):
        sfile = src / fname
        if sfile.exists():
            shutil.copy2(sfile, dst / fname)
    return dst


def run_random_gp_arm(
    panel: "pl.DataFrame",
    cfg: Mapping[str, Any],
    *,
    run_dir: Path | str,
    max_evals: int = 240,
    population_size: int = 40,
    generations: int = 6,
    hof_size: int = 20,
    seed: int = 42,
    ref_cols: Mapping[str, str] | None = None,
) -> ArmSpec:
    """运行 Arm 1（纯随机 DSL-GP 演化 + `pure_eval` v2.2 终审），并落盘标准 `trajectory.jsonl`。"""
    from research.auto_factor.common.trajectory import append_record, build_trajectory_record, save_config_snapshot
    from research.auto_factor.formula_miner.gp import GPConfig, PureEvalGPFitness, run_gp_evolution

    rdir = Path(run_dir)
    save_config_snapshot(rdir, cfg)
    pe_cfg = cfg.get("pure_eval") or {}

    gp_cfg = GPConfig.from_cfg(
        cfg,
        population_size=population_size,
        generations=generations,
        max_evals=max_evals,
        hof_size=hof_size,
        seed=seed,
    )
    evaluator = PureEvalGPFitness(panel, cfg, gp_cfg, ref_cols=ref_cols)
    t0 = time.perf_counter()
    gp_res = run_gp_evolution(
        gp_cfg,
        evaluator,
        pure_eval_cfg=pe_cfg,
        run_dir=rdir,
        certify=True,
    )
    elapsed_s = time.perf_counter() - t0
    atomic_write_text(
        rdir / "run_meta.json",
        json.dumps(
            {
                "run_id": "arm1_random_gp",
                "elapsed_s": round(elapsed_s, 2),
                "total_evals": int(gp_res.total_new_evals),
                "generations_run": int(gp_res.generations_run),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    traj_path = rdir / "trajectory.jsonl"
    if not traj_path.exists():
        for idx, res in enumerate(gp_res.certified_results, start=1):
            fam_slug = re.sub(r"[^a-z0-9]+", "_", str(res.get("family") or "gp").lower()).strip("_") or "gp"
            fname = f"rgp_{idx:02d}_{fam_slug}"[:36].rstrip("_")
            metrics = {k: v for k, v in res.items() if k not in ("factor_name", "expr", "passed", "fail_reasons")}
            append_record(
                rdir,
                build_trajectory_record(
                    run_id="arm1_random_gp",
                    round_id=1,
                    factor_name=fname,
                    expr=str(res["expr"]),
                    source="random_gp",
                    ast_ok=True,
                    passed=bool(res.get("passed")),
                    fail_reasons=list(res.get("fail_reasons") or ()),
                    metrics=metrics,
                    economic_logic="Random DSL-GP cold start",
                ),
            )
    records = load_records(rdir)
    return ArmSpec(
        arm_id="arm1_random_gp",
        label="Arm 1 · RandomGP",
        records=tuple(records),
        total_evals=int(gp_res.total_new_evals),
        llm_calls=0,
        llm_tokens=0,
        elapsed_s=round(elapsed_s, 2),
    )


def audit_single_run(
    cfg: Mapping[str, Any],
    run_dir: Path | str,
    *,
    out_dir: Path | str | None = None,
    panel: Any = None,
    data_root: str | Path | None = None,
    ref_cols: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """对单次挖掘运行执行严格 IS 独立簇去重与 4 组等权合成审计，落盘 `cluster_audit.{json,md}`。"""
    import polars as pl

    from research.auto_factor.common.panel_loader import load_is_panel
    from research.auto_factor.common.pure_eval import (
        evaluate_factor_pure,
        precompute_marginal_lag_returns,
        prepare_pure_eval_panel,
        preprocess_in_pool,
    )
    from research.auto_factor.formula_miner.compiler import compile_and_eval_batch

    t_start = time.perf_counter()
    rdir = Path(run_dir)
    odir = Path(out_dir) if out_dir is not None else (rdir / "is_cluster_audit")
    odir.mkdir(parents=True, exist_ok=True)
    run_id = rdir.name

    win = cfg.get("window") or {}
    prep = cfg.get("preprocess") or {}
    pe = cfg.get("pure_eval") or {}
    dsl_cfg = cfg.get("dsl") or {}
    gp_cfg = cfg.get("gp_refine") or {}

    allow_min_k = bool(dsl_cfg.get("allow_min_k", False))
    start_dt = date.fromisoformat(str(win["start_date"])) if win.get("start_date") else None
    is_end_dt = date.fromisoformat(str(win["is_end"])) if win.get("is_end") else None
    pe_kw = extract_pure_eval_kwargs(cfg)
    h = int(pe_kw["holding_days"])
    hl_max_lag = int(pe_kw["half_life_max_lag"])
    min_cs_n = int(pe_kw["min_cs_n"])

    resolved_data_root = data_root if data_root is not None else _default_data_root()
    if panel is None:
        raw_panel = load_is_panel(cfg, data_root=resolved_data_root)
        actual_max = raw_panel.get_column("dt").max()
        if is_end_dt is not None and actual_max is not None and actual_max > is_end_dt:
            raise AssertionError(f"OOS leaked into audit panel: max_dt={actual_max} > is_end={is_end_dt}")
        work, used_refs = prepare_pure_eval_panel(raw_panel, cfg)
        del raw_panel
        gc.collect()
    else:
        work = panel
        actual_max = work.get_column("dt").max()
        if is_end_dt is not None and actual_max is not None and actual_max > is_end_dt:
            raise AssertionError(f"OOS leaked into audit panel: max_dt={actual_max} > is_end={is_end_dt}")
        used_refs = dict(ref_cols or {})
        if "_eligible_is" not in work.columns or f"_o2o_fwd_{h}d" not in work.columns or ref_cols is None:
            work, prep_refs = prepare_pure_eval_panel(work, cfg)
            if ref_cols is None:
                used_refs = prep_refs

    elig_col = "_eligible_is" if "_eligible_is" in work.columns else "eligible_pool"
    ind_raw = prep.get("industry_col")
    size_raw = prep.get("size_col")
    ind_col = str(ind_raw) if ind_raw and str(ind_raw) in work.columns else None
    size_col = str(size_raw) if size_raw and str(size_raw) in work.columns else None
    n_mad = float(prep.get("n_mad", 5.0))
    min_ind = int(prep.get("min_ind_count", 5))

    elig_mask = pl.col(elig_col).fill_null(False) if elig_col in work.columns else pl.lit(True)
    if start_dt is not None:
        elig_mask = elig_mask & (pl.col("dt") >= start_dt)
    if is_end_dt is not None:
        elig_mask = elig_mask & (pl.col("dt") <= is_end_dt)
    core_elig_df = work.filter(elig_mask).select(["symbol", "dt"])

    passed_recs = [r for r in load_records(rdir) if r.get("passed")]

    def _freq_bucket(expr: str) -> str:
        node = parse_dsl(expr, allow_min_k=allow_min_k)
        hi = bool(extract_intra_calls(node))
        hd = bool(extract_required_fields(node))
        if hi and hd:
            return "cross_freq"
        if hi:
            return "pure_intra"
        return "pure_daily"

    evaluated: list[dict[str, Any]] = []
    core_clean_map: dict[str, str] = {}

    if passed_recs:
        lag_df = precompute_marginal_lag_returns(
            work,
            ret_1d_col="_o2o_fwd_1d",
            max_lag=hl_max_lag,
            eligible_col=elig_col,
            date_col="dt",
            symbol_col="symbol",
            start_date=start_dt,
            end_date=is_end_dt,
        )
        try:
            for idx, rec in enumerate(passed_recs):
                fname = str(rec.get("factor_name") or f"_au_{idx:03d}")
                expr = str(rec["expr"])
                raw_col = f"_au_{idx:03d}"
                clean_col = f"_au_{idx:03d}_clean"
                work = compile_and_eval_batch(work, {raw_col: expr}, allow_min_k=allow_min_k, assume_sorted=True)
                work = preprocess_in_pool(
                    work,
                    factor_col=raw_col,
                    eligible_col=elig_col,
                    out_col=clean_col,
                    n_mad=n_mad,
                    industry_col=ind_col,
                    size_col=size_col,
                    min_ind_count=min_ind,
                    date_col="dt",
                )
                work = work.drop(raw_col)
                res = evaluate_factor_pure(
                    work,
                    factor_col=clean_col,
                    eligible_col=elig_col,
                    ref_cols=used_refs,
                    start_date=start_dt,
                    end_date=is_end_dt,
                    precomputed_lag_df=lag_df,
                    **pe_kw,
                )
                node = parse_dsl(expr, allow_min_k=allow_min_k)
                diag = compute_long_side_diagnostics(
                    res,
                    holding_days=h,
                    ic_weight=float(gp_cfg.get("fitness_ic_weight", 0.45)),
                    long_ex_weight=float(gp_cfg.get("fitness_long_ex_weight", 0.55)),
                    net_long_ex_weight=float(gp_cfg.get("fitness_net_long_ex_weight", 0.0)),
                    long_ex_cap=float(gp_cfg.get("fitness_long_ex_cap", 0.12)),
                    net_long_ex_cap=float(gp_cfg.get("fitness_net_long_ex_cap", 0.10)),
                    net_long_ex_floor=float(gp_cfg.get("fitness_net_long_ex_floor", -0.04)),
                    inversion_penalty=float(gp_cfg.get("fitness_inversion_penalty", 0.50)),
                )
                fam = str((rec.get("metrics") or {}).get("family") or "").strip() or classify_factor_family(
                    node, allow_min_k=allow_min_k
                )
                row = {
                    "factor_name": fname,
                    "expr": expr,
                    "source": str(rec.get("source") or "-"),
                    "round_id": int(rec.get("round_id") or 0),
                    "family": fam,
                    "freq_bucket": _freq_bucket(expr),
                    "ast_depth": node.depth,
                    "ast_size": node.size,
                    "long_quality_score": round(float(diag["long_quality_score"] or 0.0), 6),
                    "q10_minus_q5": diag["q10_minus_q5"],
                    "top_half_spread": diag["top_half_spread"],
                    **res,
                }
                evaluated.append(row)
                if res["tier"] == "CORE":
                    elig_series = work.filter(elig_mask).get_column(clean_col).cast(pl.Float32)
                    core_elig_df = core_elig_df.with_columns(elig_series.alias(clean_col))
                    core_clean_map[fname] = clean_col
                work = work.drop(clean_col)
        finally:
            del lag_df
            gc.collect()

    core_rows_lqs = sorted(
        [r for r in evaluated if r["tier"] == "CORE"],
        key=lambda r: float(r["long_quality_score"]),
        reverse=True,
    )
    core_rows_ric = sorted(
        [r for r in evaluated if r["tier"] == "CORE"],
        key=lambda r: float(r.get("o2o_rank_ic") or 0.0),
        reverse=True,
    )
    sat_rows = [r for r in evaluated if r["tier"] == "SATELLITE"]
    core_by_name = {r["factor_name"]: r for r in core_rows_lqs}

    col_to_name = {c: n for n, c in core_clean_map.items()}
    corr_raw = (
        compute_pairwise_rank_corr_matrix(
            core_elig_df,
            list(core_clean_map.values()),
            eligible_col="__none__",
            date_col="dt",
            min_cs_n=min_cs_n,
        )
        if core_clean_map
        else {}
    )
    corr_by_name: dict[tuple[str, str], float] = {}
    for (c1, c2), rho in corr_raw.items():
        if c1 in col_to_name and c2 in col_to_name:
            corr_by_name[(col_to_name[c1], col_to_name[c2])] = float(rho)

    def _build_cluster_report(ranked_rows: Sequence[Mapping[str, Any]], thr: float) -> tuple[list[str], list[dict[str, Any]]]:
        names = [str(r["factor_name"]) for r in ranked_rows]
        heads, clusters = greedy_corr_dedup(names, corr_by_name, threshold=thr)
        detail: list[dict[str, Any]] = []
        for head in heads:
            members = clusters[head]
            mem_info = []
            for m in members:
                rho = 1.0 if m == head else float(corr_by_name.get((head, m), corr_by_name.get((m, head), 0.0)))
                mem_info.append(
                    {
                        "factor_name": m,
                        "source": core_by_name[m]["source"],
                        "rho_with_head": round(rho, 4),
                        "o2o_rank_ic": core_by_name[m]["o2o_rank_ic"],
                        "net_long_excess_ann_ret": core_by_name[m].get("net_long_excess_ann_ret"),
                    }
                )
            detail.append({**core_by_name[head], "cluster_size": len(members), "members": mem_info})
        return heads, detail

    heads_70_lqs, det_70_lqs = _build_cluster_report(core_rows_lqs, 0.70)
    heads_60_lqs, det_60_lqs = _build_cluster_report(core_rows_lqs, 0.60)
    heads_70_ric, _ = _build_cluster_report(core_rows_ric, 0.70)
    heads_60_ric, _ = _build_cluster_report(core_rows_ric, 0.60)
    heads_70_posnet = [n for n in heads_70_lqs if float(core_by_name[n].get("net_long_excess_ann_ret") or 0.0) > 0.0]

    def _run_comp(label: str, names: list[str]) -> dict[str, Any]:
        cols = [core_clean_map[n] for n in names if n in core_clean_map]
        if not cols:
            return {"label": label, "component_names": [], "n_components": 0}
        comp_join = core_elig_df.select(["symbol", "dt", *cols])
        comp_work = work.join(comp_join, on=["symbol", "dt"], how="left")
        comp_res = evaluate_equal_weight_composite(comp_work, cols, cfg, eligible_col=elig_col)
        comp_res["label"] = label
        comp_res["component_names"] = names
        del comp_work, comp_join
        gc.collect()
        return comp_res

    composites = [
        _run_comp("C1_all_unique_070", heads_70_lqs),
        _run_comp("C2_top5_unique_070", heads_70_lqs[:5]),
        _run_comp("C3_pos_net_unique_070", heads_70_posnet),
        _run_comp("C4_all_unique_060", heads_60_lqs),
    ]

    del core_elig_df
    gc.collect()

    rev_sats = [
        {
            k: r.get(k)
            for k in (
                "factor_name",
                "source",
                "expr",
                "o2o_rank_ic",
                "o2o_rank_icir",
                "long_excess_ann_ret",
                "net_long_excess_ann_ret",
                "monotonicity",
                "worst_phase_o2o_ric",
                "q_top_turnover",
                "flags",
            )
        }
        for r in sat_rows
        if r["family"] == "reversal_trend"
    ]
    head_mat_rows = [
        (
            a,
            [1.0 if a == b else round(float(corr_by_name.get((a, b), corr_by_name.get((b, a), 0.0))), 3) for b in heads_70_lqs],
        )
        for a in heads_70_lqs
    ]

    payload = {
        "run_id": run_id,
        "window": {
            "start_date": str(start_dt) if start_dt else None,
            "is_end": str(is_end_dt) if is_end_dt else None,
            "actual_max_dt": str(actual_max) if actual_max else None,
        },
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "summary_counts": {
            "audited_passed": len(evaluated),
            "core_count": len(core_rows_lqs),
            "satellite_count": len(sat_rows),
            "unique_core_070_lqs": len(heads_70_lqs),
            "unique_core_060_lqs": len(heads_60_lqs),
            "unique_core_070_ric": len(heads_70_ric),
            "unique_core_060_ric": len(heads_60_ric),
            "unique_core_070_posnet": len(heads_70_posnet),
            "src_counts_070": dict(Counter(core_by_name[n]["source"] for n in heads_70_lqs)),
            "fam_counts_070": dict(Counter(core_by_name[n]["family"] for n in heads_70_lqs)),
            "freq_counts_070": dict(Counter(core_by_name[n]["freq_bucket"] for n in heads_70_lqs)),
            "src_counts_060": dict(Counter(core_by_name[n]["source"] for n in heads_60_lqs)),
            "fam_counts_060": dict(Counter(core_by_name[n]["family"] for n in heads_60_lqs)),
            "freq_counts_060": dict(Counter(core_by_name[n]["freq_bucket"] for n in heads_60_lqs)),
        },
        "clusters_070_lqs": det_70_lqs,
        "clusters_060_lqs": det_60_lqs,
        "clusters_070_ric_heads": heads_70_ric,
        "clusters_060_ric_heads": heads_60_ric,
        "head_corr_matrix_070": {"heads": heads_70_lqs, "rows": head_mat_rows},
        "composites": composites,
        "reversal_satellites": rev_sats,
    }

    summary_json_path = odir / "cluster_audit.json"
    atomic_write_text(summary_json_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    def _fmt_pct(v: Any) -> str:
        return f"{float(v)*100:+.2f}%" if v is not None else "-"

    md = [
        f"# `{run_id}` 严格 IS 独立簇去重与等权合成体检报告",
        "",
        f"- **IS 窗口**：`{start_dt} ~ {is_end_dt}`（实测 `max_dt={actual_max}`，`2026+ OOS` 物理隔离）",
        f"- **审计耗时**：`{payload['elapsed_s']:.1f}s`",
        f"- **基础规模**：重审 `passed={len(evaluated)}` → **`CORE={len(core_rows_lqs)}`**, **`SATELLITE={len(sat_rows)}`**",
        f"- **独立簇对比（按 `long_quality_score` 降序）**：`|corr|<0.70` → **`{len(heads_70_lqs)}` 个**（其中 `NetLEx>0` 有 **`{len(heads_70_posnet)}` 个**）；`|corr|<0.60` → **`{len(heads_60_lqs)}` 个**",
        f"- **排序敏感度（按 `o2o_rank_ic` 降序）**：`|corr|<0.70` → **`{len(heads_70_ric)}` 个**；`|corr|<0.60` → **`{len(heads_60_ric)}` 个**",
        f"- **来源拆解 (`<0.70`)**：`{payload['summary_counts']['src_counts_070']}` | **频段**：`{payload['summary_counts']['freq_counts_070']}` | **家族**：`{payload['summary_counts']['fam_counts_070']}`",
        "",
        "## 一、4 组纯 IS 等权 Z-Score 合成体检",
        "",
        "| 组合 | 成分数 | O2O RIC | ICIR | 毛多头 LongEx | 净多头 NetLEx | 空头超额 | 单调性 | Q10 换手 | 最差相位 | 半衰期 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in composites:
        if not c.get("n_components"):
            md.append(f"| `{c['label']}` | 0 | - | - | - | - | - | - | - | - | - |")
            continue
        md.append(
            f"| **{c['label']}** | {c['n_components']} | {float(c['o2o_rank_ic']):+.4f} | "
            f"{float(c['o2o_rank_icir']):.2f} | {_fmt_pct(c['long_excess_ann_ret'])} | "
            f"**{_fmt_pct(c['net_long_excess_ann_ret'])}** | {_fmt_pct(c.get('short_excess_ann_ret'))} | "
            f"{float(c['monotonicity']):+.3f} | {float(c['q_top_turnover'])*100:.1f}% | "
            f"{float(c['worst_phase_o2o_ric']):+.4f} | `{format_half_life(c.get('ic_half_life_d'), hl_max_lag)}` |"
        )

    md.extend(["", "### 合成组合 Q1~Q10 年化收益 & 分年度 RankIC", ""])
    for c in composites:
        if not c.get("n_components"):
            continue
        qm = c.get("quantiles_ann_ret") or {}
        q_str = ", ".join(f"Q{i}:{float(qm[f'Q{i}'])*100:+.1f}%" for i in range(1, 11) if f"Q{i}" in qm)
        yr = c.get("yearly_rank_ic") or {}
        y_str = ", ".join(f"{k}:{float(v):+.4f}" for k, v in sorted(yr.items()))
        md.append(f"- **`{c['label']}`** ({', '.join(c['component_names'])})")
        md.append(f"  - Q1~Q10: `{q_str}`")
        md.append(f"  - 分年 O2O RIC: `{y_str}`")

    md.extend(["", "## 二、主口径 `Unique CORE @ |corr| < 0.70` 独立簇明细", ""])
    md.append("| # | 簇头因子 | 来源 | 家族 | 频段 | 公式 | O2O RIC | ICIR | LongEx | NetLEx | 单调性 | 换手 | 最差相位 | 半衰期 | 簇内数 |")
    md.append("|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for i, r in enumerate(det_70_lqs, start=1):
        md.append(
            f"| {i} | `{r['factor_name']}` | `{r['source']}` | `{r['family']}` | `{r['freq_bucket']}` | `{r['expr']}` | "
            f"{float(r['o2o_rank_ic']):+.4f} | {float(r['o2o_rank_icir']):.2f} | {_fmt_pct(r['long_excess_ann_ret'])} | "
            f"{_fmt_pct(r.get('net_long_excess_ann_ret'))} | {float(r['monotonicity']):+.3f} | "
            f"{float(r['q_top_turnover'])*100:.1f}% | {float(r['worst_phase_o2o_ric']):+.4f} | "
            f"`{format_half_life(r.get('ic_half_life_d'), hl_max_lag)}` | **{r['cluster_size']}** |"
        )

    md.extend(["", "### 各簇吸纳成员明细（`|corr| >= 0.70`）", ""])
    for r in det_70_lqs:
        if r["cluster_size"] <= 1:
            md.append(f"- **`{r['factor_name']}`**（独立单因子，无高相关克隆）")
        else:
            others = [m for m in r["members"] if m["factor_name"] != r["factor_name"]]
            o_txt = ", ".join(f"`{m['factor_name']}`({m['rho_with_head']:+.3f})" for m in others[:10])
            more = f" ... 等共 {len(others)} 个" if len(others) > 10 else ""
            md.append(f"- **`{r['factor_name']}`**（簇内 {r['cluster_size']} 个）吸纳：{o_txt}{more}")

    md.extend(["", "## 三、独立簇代表成对相关矩阵（`|corr| < 0.70`）", ""])
    short_names = [f"H{i+1}" for i in range(len(heads_70_lqs))]
    md.append("| 编号 | 因子名 | " + " | ".join(short_names) + " |")
    md.append("|---|---|" + "|".join(["---:"] * len(short_names)) + "|")
    for i, (hname, vals) in enumerate(head_mat_rows):
        md.append(f"| {short_names[i]} | `{hname}` | " + " | ".join(f"{v:+.2f}" for v in vals) + " |")

    md.extend(["", "## 四、严格正交口径 `Unique CORE @ |corr| < 0.60` 独立簇清单", ""])
    for i, r in enumerate(det_60_lqs, start=1):
        md.append(
            f"{i}. `{r['factor_name']}` (`{r['source']}` / `{r['family']}` / `{r['freq_bucket']}`, 簇内 `{r['cluster_size']}`) — "
            f"O2O `{r['o2o_rank_ic']:+.4f}`, LongEx `{_fmt_pct(r['long_excess_ann_ret'])}`, NetLEx `{_fmt_pct(r.get('net_long_excess_ann_ret'))}`"
        )

    if rev_sats:
        md.extend(["", "## 五、附录：`reversal_trend` 家族（未进 CORE 的 SATELLITE 诊断）", ""])
        for rs in rev_sats:
            md.append(
                f"- `{rs['factor_name']}` (`{rs['source']}`): `{rs['expr']}` | O2O `{rs['o2o_rank_ic']:+.4f}`, "
                f"LongEx `{_fmt_pct(rs['long_excess_ann_ret'])}`, NetLEx `{_fmt_pct(rs.get('net_long_excess_ann_ret'))}`, "
                f"Mono `{rs['monotonicity']:+.3f}`, flags=`{rs['flags']}`"
            )

    report_path = odir / "cluster_audit.md"
    atomic_write_text(report_path, "\n".join(md) + "\n")
    return {
        "report_path": str(report_path),
        "summary_json_path": str(summary_json_path),
        "payload": payload,
    }


def run_ablation_benchmark(
    cfg: Mapping[str, Any],
    arms: Sequence[ArmSpec],
    *,
    bench_dir: Path | str,
    panel: Any = None,
    data_root: str | Path | None = None,
    corr_threshold: float = 0.70,
    composite_top_k: int = 10,
) -> dict[str, Any]:
    """在共享 IS 面板上执行统一审计、落盘 `ablation_report.md` 与 `ablation_summary.json`。"""
    from research.auto_factor.common.panel_loader import load_is_panel
    from research.auto_factor.common.pure_eval import prepare_pure_eval_panel

    resolved_data_root = data_root if data_root is not None else _default_data_root()
    work_panel = panel if panel is not None else load_is_panel(cfg, data_root=resolved_data_root)
    work_panel, ref_cols = prepare_pure_eval_panel(work_panel, cfg)

    audits = [
        audit_arm_on_shared_panel(
            work_panel,
            arm,
            cfg,
            corr_threshold=corr_threshold,
            composite_top_k=composite_top_k,
            ref_cols=ref_cols,
        )
        for arm in arms
    ]

    bdir = Path(bench_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    report_md = render_ablation_report_md(
        audits,
        cfg=cfg,
        corr_threshold=corr_threshold,
        composite_top_k=composite_top_k,
    )
    report_path = bdir / "ablation_report.md"
    atomic_write_text(report_path, report_md)

    compact = {
        "corr_threshold": corr_threshold,
        "composite_top_k": composite_top_k,
        "arms": [{k: v for k, v in a.items() if k != "all_audited_rows"} for a in audits],
    }
    summary_json_path = bdir / "ablation_summary.json"
    atomic_write_text(summary_json_path, json.dumps(compact, ensure_ascii=False, indent=2) + "\n")
    return {
        "report_path": str(report_path),
        "summary_json_path": str(summary_json_path),
        "audits": audits,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AutoFactor v3.1 Ablation Benchmark & Single-Run IS Cluster Audit")
    parser.add_argument("--config", default="research/configs/auto_factor_v3_unified.json")
    parser.add_argument("--bench-id", default="bench_v3_r1")
    parser.add_argument("--out-root", default="outputs/auto_factor")
    parser.add_argument("--data-root", default=_default_data_root())
    parser.add_argument("--secrets", default=str(DEFAULT_SECRETS_PATH))
    parser.add_argument("--audit-run", default=None, help="Run ID or path for single-run strict IS cluster & composite audit.")
    parser.add_argument("--audit-out-dir", default=None, help="Optional output dir for --audit-run (defaults to <run_dir>/is_cluster_audit).")
    parser.add_argument("--arm1-dir", default=None, help="Existing RandomGP output dir.")
    parser.add_argument("--arm2-dir", default=None, help="Optional Arm 2 NaiveLLM v1 dir.")
    parser.add_argument("--arm3-dir", default=None, help="Existing Arm 3 output dir.")
    parser.add_argument("--run-arm1", action="store_true", help="Run Arm 1 RandomGP inside bench_dir/arm1_random_gp.")
    parser.add_argument("--arm1-evals", type=int, default=None, help="Override Arm 1 RandomGP max_evals (default reads cfg.gp_refine).")
    parser.add_argument("--run-arm3-fresh", action="store_true", help="Run fresh Arm 3 (Seed + LLM + GP + A1) into bench_dir/arm3_v2_seed_gp_a1.")
    parser.add_argument("--seed-cards", default=None, help="Optional distilled seed cards path for --run-arm3-fresh.")
    parser.add_argument("--run-arm3-from", default=None, help="Copy seed_r4 dir and run GP + A1 into bench_dir/arm3_v2_seed_gp_a1.")
    parser.add_argument("--gp-max-evals", type=int, default=None, help="Override GP max_evals (default reads cfg.gp_refine).")
    parser.add_argument("--post-llm-rounds", type=int, default=None, help="Override post-GP LLM rounds (default reads cfg.gp_refine).")
    parser.add_argument("--corr-threshold", type=float, default=0.70)
    parser.add_argument("--composite-top-k", type=int, default=10)
    args = parser.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.audit_run:
        candidate = Path(args.audit_run)
        target_dir = candidate if candidate.exists() else (Path(args.out_root) / args.audit_run)
        audit_res = audit_single_run(
            cfg,
            target_dir,
            out_dir=args.audit_out_dir,
            data_root=args.data_root,
        )
        print(
            json.dumps(
                {
                    "run_id": audit_res["payload"]["run_id"],
                    "report_path": audit_res["report_path"],
                    "summary_json_path": audit_res["summary_json_path"],
                    "summary_counts": audit_res["payload"]["summary_counts"],
                },
                ensure_ascii=False,
            )
        )
        return 0

    gp_refine_cfg = cfg.get("gp_refine") or {}
    resolved_arm1_evals = int(args.arm1_evals if args.arm1_evals is not None else gp_refine_cfg.get("max_evals", 240))
    resolved_gp_evals = int(args.gp_max_evals if args.gp_max_evals is not None else gp_refine_cfg.get("max_evals", 240))
    resolved_post_rounds = int(args.post_llm_rounds if args.post_llm_rounds is not None else gp_refine_cfg.get("post_llm_rounds", 2))
    bench_dir = Path(args.out_root) / args.bench_id
    bench_dir.mkdir(parents=True, exist_ok=True)

    from research.auto_factor.common.panel_loader import load_is_panel
    from research.auto_factor.common.pure_eval import prepare_pure_eval_panel

    panel = load_is_panel(cfg, data_root=args.data_root)
    panel, ref_cols = prepare_pure_eval_panel(panel, cfg)

    arms: list[ArmSpec] = []
    if args.run_arm1:
        arms.append(
            run_random_gp_arm(
                panel,
                cfg,
                run_dir=bench_dir / "arm1_random_gp",
                max_evals=resolved_arm1_evals,
                population_size=int(gp_refine_cfg.get("population_size", 40)),
                generations=int(gp_refine_cfg.get("generations", 6)),
                hof_size=int(gp_refine_cfg.get("hof_size", 20)),
                seed=int(gp_refine_cfg.get("seed", 42)),
                ref_cols=ref_cols,
            )
        )
        gc.collect()
    elif args.arm1_dir:
        arms.append(load_arm_spec_from_dir("arm1_random_gp", "Arm 1 · RandomGP", args.arm1_dir))

    if args.arm2_dir and Path(args.arm2_dir).exists():
        arms.append(load_arm_spec_from_dir("arm2_naive_v1", "Arm 2 · NaiveLLM v1", args.arm2_dir))

    if args.run_arm3_fresh:
        from research.auto_factor.formula_miner.engine import run_mining_loop
        from research.auto_factor.formula_miner.pdf_distill import load_seed_cards

        dsl_cfg = cfg.get("dsl") or {}
        loaded_seeds = (
            load_seed_cards(
                args.seed_cards,
                validate=True,
                allow_min_k=bool(dsl_cfg.get("allow_min_k", False)),
                max_depth=int(dsl_cfg.get("max_depth", 7)),
                max_nodes=int(dsl_cfg.get("max_nodes", 20)),
                max_similarity=float(dsl_cfg.get("max_similarity", 0.75)),
            )
            if args.seed_cards and Path(args.seed_cards).exists()
            else None
        )
        arm3_dir = bench_dir / "arm3_v2_seed_gp_a1"
        llm_cfg = resolve_llm_config(cfg.get("llm") or {}, secrets_path=args.secrets)
        client = LLMClient(llm_cfg, run_id=f"{args.bench_id}_arm3", log_path=arm3_dir / "llm_calls.jsonl")
        t0 = time.perf_counter()
        run_mining_loop(
            cfg,
            run_id=f"{args.bench_id}_arm3",
            run_dir=arm3_dir,
            llm_client=client,
            panel=panel,
            data_root=args.data_root,
            seed_cards=loaded_seeds,
            enable_gp_refine=True,
            gp_max_evals=resolved_gp_evals,
            post_llm_rounds=resolved_post_rounds,
        )
        arm3_elapsed = time.perf_counter() - t0
        arms.append(
            load_arm_spec_from_dir(
                "arm3_v2_seed_gp_a1",
                "Arm 3 · AutoFactor v2+Seed+GP+A1",
                arm3_dir,
                elapsed_s=arm3_elapsed,
            )
        )
        gc.collect()
    elif args.run_arm3_from:
        from research.auto_factor.formula_miner.engine import run_mining_loop

        arm3_dir = prepare_arm3_resume_dir(args.run_arm3_from, bench_dir / "arm3_v2_seed_gp_a1")
        llm_cfg = resolve_llm_config(cfg.get("llm") or {}, secrets_path=args.secrets)
        client = LLMClient(llm_cfg, run_id=f"{args.bench_id}_arm3", log_path=arm3_dir / "llm_calls.jsonl")
        t0 = time.perf_counter()
        run_mining_loop(
            cfg,
            run_id=f"{args.bench_id}_arm3",
            run_dir=arm3_dir,
            llm_client=client,
            panel=panel,
            enable_gp_refine=True,
            gp_max_evals=resolved_gp_evals,
            post_llm_rounds=resolved_post_rounds,
        )
        arm3_elapsed = time.perf_counter() - t0
        arms.append(
            load_arm_spec_from_dir(
                "arm3_v2_seed_gp_a1",
                "Arm 3 · AutoFactor v2+Seed+GP+A1",
                arm3_dir,
                elapsed_s=arm3_elapsed,
            )
        )
        gc.collect()
    elif args.arm3_dir:
        arms.append(
            load_arm_spec_from_dir("arm3_v2_seed_gp_a1", "Arm 3 · AutoFactor v2+Seed+GP+A1", args.arm3_dir)
        )

    if not arms:
        raise ValueError("No benchmark arms configured or found.")

    res = run_ablation_benchmark(
        cfg,
        arms,
        bench_dir=bench_dir,
        panel=panel,
        data_root=args.data_root,
        corr_threshold=args.corr_threshold,
        composite_top_k=args.composite_top_k,
    )
    print(json.dumps({"report_path": res["report_path"], "n_arms": len(res["audits"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
