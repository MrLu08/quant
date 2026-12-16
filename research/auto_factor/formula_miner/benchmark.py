"""Batch 2C-2 三路同预算公平消融与统一裁判模块（纯 Polars，绝不触碰 2026+ OOS）。

核心规则：
1. 统一尺子重审：不论各路探索内部采用何种过滤口径，最终全部在同一份 PIT 中证 1000 IS 面板上按 `pure_eval` v2.1 重考；
2. 贪心相关聚类去重（`Unique CORE @ |corr|<0.70`）：防止随机搜索或 LLM 靠高相关克隆变体刷高因子总数；
3. 5 大家族覆盖 + 纯 IS 朴素等权合成：检验独立精英池的多样性与组合边际增益（严格锁死 IS）；
4. 双维成本对照：同步呈现总量指标与每 100 次评估归一化产出率。
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

from research.auto_factor.common.llm_client import DEFAULT_SECRETS_PATH, LLMClient, resolve_llm_config, summarize_usage
from research.auto_factor.common.trajectory import atomic_write_text, load_records
from research.auto_factor.formula_miner.ast_guard import parse_dsl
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
        gp_hist = rdir / "gp_refine" / "gp_history.jsonl"
        if gp_hist.exists():
            non_gp_cnt = sum(1 for r in records if str(r.get("source") or "") != "gp_refine")
            resolved_evals = non_gp_cnt + _count_non_empty_lines(gp_hist)
        else:
            resolved_evals = len(records)
    else:
        resolved_evals = int(total_evals)

    resolved_elapsed = (
        float(elapsed_s)
        if elapsed_s is not None
        else float(usage.get("total_latency_s") or 0.0)
    )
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


def compute_pairwise_rank_corr_matrix(
    panel: "pl.DataFrame",
    clean_cols: Sequence[str],
    *,
    eligible_col: str = "eligible_pool",
    date_col: str = "dt",
    min_cs_n: int = 30,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[tuple[str, str], float]:
    """纯 Polars 批量计算候选因子列之间的双中性横截面 Rank 相关系数对称字典。"""
    import numpy as np
    import polars as pl

    cols = [c for c in dict.fromkeys(clean_cols) if c in panel.columns]
    out: dict[tuple[str, str], float] = {(c, c): 1.0 for c in cols}
    if len(cols) < 2:
        return out

    base = panel
    if eligible_col in base.columns:
        base = base.filter(pl.col(eligible_col))
    if start_date is not None:
        base = base.filter(pl.col(date_col) >= start_date)
    if end_date is not None:
        base = base.filter(pl.col(date_col) <= end_date)
    if base.is_empty():
        return out

    rank_exprs = [
        pl.when(pl.col(col).is_finite())
        .then(pl.col(col))
        .otherwise(None)
        .rank("average")
        .over(date_col)
        .alias(f"_rk_{idx}")
        for idx, col in enumerate(cols)
    ]
    ranked = base.select([date_col, *cols]).with_columns(rank_exprs)

    pairs: list[tuple[int, int, str]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((i, j, f"_p_{i}_{j}"))

    batch_size = 120
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        agg_exprs = [
            pl.when((pl.col(f"_rk_{i}").is_not_null() & pl.col(f"_rk_{j}").is_not_null()).sum() >= int(min_cs_n))
            .then(pl.corr(f"_rk_{i}", f"_rk_{j}", method="pearson"))
            .otherwise(None)
            .alias(alias)
            for i, j, alias in chunk
        ]
        daily = ranked.group_by(date_col).agg(agg_exprs)
        for i, j, alias in chunk:
            arr = daily.get_column(alias).to_numpy().astype(float) if daily.height else np.array([], dtype=float)
            arr = arr[np.isfinite(arr)]
            rho = round(float(np.mean(arr)) if len(arr) else 0.0, 4)
            ci, cj = cols[i], cols[j]
            out[(ci, cj)] = rho
            out[(cj, ci)] = rho
    return out


def evaluate_equal_weight_composite(
    panel: "pl.DataFrame",
    clean_cols: Sequence[str],
    cfg: Mapping[str, Any],
    *,
    eligible_col: str = "_eligible_is",
    composite_col: str = "_bench_composite",
) -> dict[str, Any]:
    """仅在严格 IS 样本窗内对独立 CORE 精英做等权 Z-Score 合成并走 `pure_eval` v2.1 体检。"""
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
    res = evaluate_factor_pure(
        work,
        factor_col=clean_out,
        eligible_col=eligible_col,
        holding_days=int(pe.get("holding_days", 5)),
        n_quantiles=int(pe.get("n_quantiles", 10)),
        decay_horizons=tuple(int(x) for x in (pe.get("decay_horizons") or (1, 2, 3, 4, 5, 10, 15, 20))),
        ref_cols=None,
        one_way_cost=float(pe.get("one_way_cost", 0.0015)),
        min_coverage=float(pe.get("min_coverage", 0.85)),
        core_min_o2o_ric=float(pe.get("core_min_o2o_ric", 0.020)),
        core_min_mono=float(pe.get("core_min_mono", 0.50)),
        satellite_min_o2o_ric=float(pe.get("satellite_min_o2o_ric", 0.012)),
        corr_warn_threshold=pe.get("corr_warn_threshold", 0.70),
        min_retention=float(pe.get("min_retention", 0.60)),
        min_pos_ric_years=int(pe.get("min_pos_ric_years", 0)),
        half_life_max_lag=int(pe.get("half_life_max_lag", 20)),
        core_require_net_long_pos=bool(pe.get("core_require_net_long_pos", True)),
        core_require_worst_phase_pos=bool(pe.get("core_require_worst_phase_pos", True)),
        start_date=start_dt,
        end_date=is_end_dt,
        min_cs_n=int(pe.get("min_cs_n", 30)),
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
    """在同一份 IS 面板与 `pure_eval` v2.1 裁判下审计单个分支（含聚类去重与等权合成）。"""
    from research.auto_factor.common.pure_eval import (
        evaluate_factor_pure,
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
    h = int(pe.get("holding_days", 5))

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
    min_cs_n = int(pe.get("min_cs_n", 30))

    # 提取宣称通过的去重表达式，送入同一把 v2.1 尺子重考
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

    formulas = {f"_bm_{idx:03d}": str(rec["expr"]) for idx, rec in enumerate(claimed_records)}
    evaluated_rows: list[dict[str, Any]] = []
    core_clean_map: dict[str, str] = {}
    temp_cols: list[str] = []

    if formulas:
        work = compile_and_eval_batch(work, formulas, allow_min_k=allow_min_k)
        for idx, rec in enumerate(claimed_records):
            raw_col = f"_bm_{idx:03d}"
            clean_col = f"_bm_{idx:03d}_clean"
            expr = str(rec["expr"])
            fname = str(rec.get("factor_name") or raw_col)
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
                holding_days=h,
                n_quantiles=int(pe.get("n_quantiles", 10)),
                decay_horizons=tuple(int(x) for x in (pe.get("decay_horizons") or (1, 2, 3, 4, 5, 10, 15, 20))),
                ref_cols=used_refs,
                one_way_cost=float(pe.get("one_way_cost", 0.0015)),
                min_coverage=float(pe.get("min_coverage", 0.85)),
                core_min_o2o_ric=float(pe.get("core_min_o2o_ric", 0.020)),
                core_min_mono=float(pe.get("core_min_mono", 0.50)),
                satellite_min_o2o_ric=float(pe.get("satellite_min_o2o_ric", 0.012)),
                corr_warn_threshold=pe.get("corr_warn_threshold", 0.70),
                min_retention=float(pe.get("min_retention", 0.60)),
                min_pos_ric_years=int(pe.get("min_pos_ric_years", 0)),
                half_life_max_lag=int(pe.get("half_life_max_lag", 20)),
                core_require_net_long_pos=bool(pe.get("core_require_net_long_pos", True)),
                core_require_worst_phase_pos=bool(pe.get("core_require_worst_phase_pos", True)),
                start_date=start_dt,
                end_date=is_end_dt,
                min_cs_n=min_cs_n,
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
            if res["tier"] == "CORE":
                core_clean_map[fname] = clean_col
                temp_cols.append(clean_col)
            else:
                work = work.drop(clean_col)

    core_rows = sorted(
        [r for r in evaluated_rows if r["tier"] == "CORE"],
        key=lambda r: float(r.get("o2o_rank_ic") or 0.0),
        reverse=True,
    )
    sat_rows = [r for r in evaluated_rows if r["tier"] == "SATELLITE"]

    # 仅在 CORE 间计算对称相关性矩阵，防止单因子刷屏
    col_to_name = {col: name for name, col in core_clean_map.items()}
    corr_raw = compute_pairwise_rank_corr_matrix(
        work,
        list(core_clean_map.values()),
        eligible_col=elig_col,
        date_col="dt",
        min_cs_n=min_cs_n,
        start_date=start_dt,
        end_date=is_end_dt,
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

    # 对 Top-K 独立 CORE 做纯 IS 等权 Z-Score 合成
    top_k_cols = [core_clean_map[name] for name in unique_names[: int(composite_top_k)] if name in core_clean_map]
    composite_metrics = (
        evaluate_equal_weight_composite(work, top_k_cols, cfg, eligible_col=elig_col)
        if top_k_cols
        else {}
    )

    if temp_cols:
        work = work.drop([c for c in temp_cols if c in work.columns])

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

    lines = [
        "# AutoFactor Batch 2C-2 三路同尺子公平消融报告",
        "",
        f"- **统一 IS 窗口**：`{win.get('start_date')} ~ {win.get('is_end')}`（`2026+ OOS` 物理隔离未加载）",
        f"- **统一裁判口径**：`pure_eval` v2.1（PIT 中证 1000 + 31 申万一级 + `log_circ_mv` FWL OLS → T+1 `open_to_open` 5d 全相位 10 分组）",
        f"- **防克隆去重**：按 O2O RankIC 降序做贪心相关性聚类（`|corr| < {corr_threshold:.2f}`），仅聚类代表计入 `Unique CORE`",
        "",
        "## 一、三路总览对比（总量 + 单位评估效率）",
        "",
        "| 分支 | 总评估 | 宣称通过 | v2.1 CORE | v2.1 SAT | 假阳性率 | Unique CORE | 每百次独立CORE | 家族覆盖 | LLM Token | 耗时(s) |",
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
            "| 因子名 | 来源 | 家族 | DSL 公式 | O2O RIC | ICIR | LongEx | NetLEx | 最差相位 | 半衰期 | 簇内数 |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|---:|")
        for r in urows:
            hl = r.get("ic_half_life_d")
            hl_str = "-" if hl is None else (f">{hl_max}d" if int(hl) > hl_max else f"{int(hl)}d")
            lines.append(
                f"| `{r['factor_name']}` | `{r.get('source', '-')}` | `{r['family']}` | `{r['expr']}` | "
                f"{float(r['o2o_rank_ic']):+.4f} | {float(r['o2o_rank_icir']):.2f} | "
                f"{float(r['long_excess_ann_ret'])*100:+.2f}% | {float(r['net_long_excess_ann_ret'])*100:+.2f}% | "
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
    max_evals: int = 160,
    population_size: int = 32,
    generations: int = 5,
    hof_size: int = 20,
    seed: int = 42,
    ref_cols: Mapping[str, str] | None = None,
) -> ArmSpec:
    """运行 Arm 1（纯随机 DSL-GP 演化 + `pure_eval` v2.1 终审），并落盘标准 `trajectory.jsonl`。"""
    from research.auto_factor.common.trajectory import append_record, build_trajectory_record, save_config_snapshot
    from research.auto_factor.formula_miner.gp import GPConfig, PureEvalGPFitness, run_gp_evolution

    rdir = Path(run_dir)
    save_config_snapshot(rdir, cfg)
    dsl_cfg = cfg.get("dsl") or {}
    pe_cfg = cfg.get("pure_eval") or {}

    gp_cfg = GPConfig(
        population_size=int(population_size),
        generations=int(generations),
        max_evals=int(max_evals),
        max_depth=int(dsl_cfg.get("max_depth", 7)),
        max_nodes=int(dsl_cfg.get("max_nodes", 20)),
        max_similarity=float(dsl_cfg.get("max_similarity", 0.75)),
        allow_min_k=bool(dsl_cfg.get("allow_min_k", False)),
        hof_size=int(hof_size),
        seed=int(seed),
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

    work_panel = panel if panel is not None else load_is_panel(cfg, data_root=data_root)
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
    parser = argparse.ArgumentParser(description="AutoFactor Batch 2C-2 Three-Way Ablation Benchmark")
    parser.add_argument("--config", default="research/configs/auto_factor_v2.json")
    parser.add_argument("--bench-id", default="bench_2c2_r1")
    parser.add_argument("--out-root", default="outputs/auto_factor")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--secrets", default=str(DEFAULT_SECRETS_PATH))
    parser.add_argument("--arm1-dir", default=None, help="Existing RandomGP output dir.")
    parser.add_argument("--arm2-dir", default="outputs/auto_factor/bench_arm2_naive_v1_r5", help="Arm 2 NaiveLLM v1 dir.")
    parser.add_argument("--arm3-dir", default=None, help="Existing Arm 3 output dir.")
    parser.add_argument("--run-arm1", action="store_true", help="Run Arm 1 RandomGP inside bench_dir/arm1_random_gp.")
    parser.add_argument("--arm1-evals", type=int, default=160)
    parser.add_argument("--run-arm3-from", default=None, help="Copy seed_r4 dir and run GP + A1 into bench_dir/arm3_v2_seed_gp_a1.")
    parser.add_argument("--gp-max-evals", type=int, default=54)
    parser.add_argument("--post-llm-rounds", type=int, default=1)
    parser.add_argument("--corr-threshold", type=float, default=0.70)
    parser.add_argument("--composite-top-k", type=int, default=10)
    args = parser.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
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
                max_evals=args.arm1_evals,
                ref_cols=ref_cols,
            )
        )
    elif args.arm1_dir:
        arms.append(load_arm_spec_from_dir("arm1_random_gp", "Arm 1 · RandomGP", args.arm1_dir))

    if args.arm2_dir and Path(args.arm2_dir).exists():
        arms.append(load_arm_spec_from_dir("arm2_naive_v1", "Arm 2 · NaiveLLM v1", args.arm2_dir))

    if args.run_arm3_from:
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
            gp_max_evals=args.gp_max_evals,
            post_llm_rounds=args.post_llm_rounds,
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
