"""实验轨迹账本与断点续跑管理（只写 outputs/auto_factor/<run_id>/，绝不污染正式台账）。

纯标准库实现，跨平台通用。
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ResumeState:
    last_round: int
    tested_exprs: tuple[str, ...]
    accepted_records: tuple[dict[str, Any], ...]
    failed_records: tuple[dict[str, Any], ...]
    seed_round_done: bool = False
    tested_seed_exprs: tuple[str, ...] = ()
    gp_refine_done: bool = False


def atomic_write_text(path: Path | str, text: str) -> None:
    """原子写入文本文件（临时文件 + fsync + replace），避免中断写出半截文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tf:
            tmp_path = tf.name
            tf.write(text)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _snapshot_min_k_signature(cfg: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    """提取配置快照中的 `(load_min_k, dsl_allow_min_k, load_fund_flow_daily)` 签名以防续跑漂移。"""
    univ = cfg.get("universe") or {}
    dsl = cfg.get("dsl") or {}
    load_mk = bool(univ.get("load_min_k", False))
    dsl_mk = bool(dsl.get("allow_min_k", False))
    load_ff = bool(univ.get("load_fund_flow_daily", False))
    return load_mk, dsl_mk, load_ff


def save_config_snapshot(run_dir: Path | str, cfg: Mapping[str, Any]) -> Path:
    """保存或校验本轮实验的配置快照，防止断点续跑时口径漂移。"""
    rdir = Path(run_dir)
    snap_path = rdir / "config_snapshot.json"
    if snap_path.exists():
        old = json.loads(snap_path.read_text(encoding="utf-8"))
        old_end = (old.get("window") or {}).get("is_end")
        new_end = (cfg.get("window") or {}).get("is_end")
        old_univ = (old.get("universe") or {}).get("index_code") or (old.get("universe") or {}).get("id")
        new_univ = (cfg.get("universe") or {}).get("index_code") or (cfg.get("universe") or {}).get("id")
        old_mk = _snapshot_min_k_signature(old)
        new_mk = _snapshot_min_k_signature(cfg)
        if old_end != new_end or old_univ != new_univ or old_mk != new_mk:
            raise ValueError(
                f"Resume config mismatch in {snap_path}: "
                f"(is_end={old_end}, universe={old_univ}, min_k={old_mk}) != "
                f"(is_end={new_end}, universe={new_univ}, min_k={new_mk})"
            )
        return snap_path

    atomic_write_text(snap_path, json.dumps(dict(cfg), ensure_ascii=False, indent=2) + "\n")
    return snap_path


def build_trajectory_record(
    *,
    run_id: str,
    round_id: int,
    factor_name: str,
    expr: str,
    source: str,
    ast_ok: bool,
    passed: bool,
    fail_reasons: Sequence[str] = (),
    metrics: Mapping[str, Any] | None = None,
    economic_logic: str = "",
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "round_id": int(round_id),
        "factor_name": factor_name,
        "expr": expr,
        "source": source,
        "ast_ok": bool(ast_ok),
        "passed": bool(passed),
        "fail_reasons": list(fail_reasons),
        "metrics": dict(metrics or {}),
        "economic_logic": economic_logic,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }


def append_record(run_dir: Path | str, record: Mapping[str, Any]) -> Path:
    """追加一条因子测试轨迹到 trajectory.jsonl。"""
    p = Path(run_dir) / "trajectory.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")
    return p


def load_records(run_dir: Path | str) -> list[dict[str, Any]]:
    """读取 trajectory.jsonl 全部历史记录。"""
    p = Path(run_dir) / "trajectory.jsonl"
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def get_resume_state(run_dir: Path | str) -> ResumeState:
    """汇总当前实验进度以支持断点续跑。"""
    records = load_records(run_dir)
    if not records:
        return ResumeState(last_round=0, tested_exprs=(), accepted_records=(), failed_records=())

    last_round = max(int(r.get("round_id") or 0) for r in records)
    seen: set[str] = set()
    tested: list[str] = []
    accepted: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    seen_seed: set[str] = set()
    tested_seed: list[str] = []
    seed_round_done = False
    gp_refine_done = (Path(run_dir) / "gp_refine" / "gp_summary.md").exists()
    for rec in records:
        expr = str(rec.get("expr") or "").strip()
        orig_expr = str((rec.get("metrics") or {}).get("tede_pruned_from") or "").strip()
        rid_raw = rec.get("round_id")
        src = str(rec.get("source") or "")
        if src == "gp_refine":
            gp_refine_done = True
        is_seed = (rid_raw is not None and int(rid_raw) == 0) or (src == "pdf_seed")
        if is_seed:
            seed_round_done = True
            for s_expr in (expr, orig_expr):
                if s_expr and s_expr not in seen_seed:
                    seen_seed.add(s_expr)
                    tested_seed.append(s_expr)
        for t_expr in (expr, orig_expr):
            if t_expr and t_expr not in seen:
                seen.add(t_expr)
                tested.append(t_expr)
        if rec.get("passed"):
            accepted.append(rec)
        else:
            failed.append(rec)

    return ResumeState(
        last_round=last_round,
        tested_exprs=tuple(tested),
        accepted_records=tuple(accepted),
        failed_records=tuple(failed),
        seed_round_done=seed_round_done,
        tested_seed_exprs=tuple(tested_seed),
        gp_refine_done=gp_refine_done,
    )


def _format_underused_hints(accepted_records: Sequence[Mapping[str, Any]]) -> list[str]:
    """扫描已通过池，输出冷门原始字段与高价值结构算子的轻量软提示（绝不强逼刷覆盖率）。"""
    from research.auto_factor.formula_miner.ast_guard import extract_required_fields, parse_dsl
    from research.auto_factor.formula_miner.dsl import FIELD_SPECS

    curated_ops: tuple[str, ...] = (
        "ts_slope",
        "ts_beta",
        "ts_corr",
        "ts_ema",
        "ts_delta",
        "ts_rank",
        "ts_zscore",
        "ts_median",
        "cs_neutralize",
        "mask_pos",
        "rel_diff",
        "bar_pos",
        "safe_log1p",
        "signed_pow",
    )
    from collections import Counter

    used_fields: set[str] = set()
    op_doc_counts: Counter[str] = Counter()

    def _collect_ops(cur: Any, seen: set[str]) -> None:
        if cur.kind == "op":
            seen.add(cur.name)
        for ch in cur.args:
            _collect_ops(ch, seen)

    n_valid = 0
    for r in accepted_records:
        expr_str = str(r.get("expr") or "").strip()
        if not expr_str:
            continue
        try:
            node = parse_dsl(expr_str, allow_min_k=True)
        except ValueError:
            continue
        n_valid += 1
        used_fields.update(extract_required_fields(node))
        seen_ops: set[str] = set()
        _collect_ops(node, seen_ops)
        for op_name in seen_ops:
            op_doc_counts[op_name] += 1

    hints: list[str] = []
    under_fields = [f for f in FIELD_SPECS.keys() if f not in used_fields]
    if under_fields:
        suffix = " (use circ_mv only as denominator/interaction)" if "circ_mv" in under_fields else ""
        hints.append(f"- Under-used raw fields (consider exploring): {', '.join(under_fields)}{suffix}")
    under_ops = [op for op in curated_ops if op_doc_counts[op] == 0]
    if len(under_ops) < 4:
        under_ops.extend(op for op in curated_ops if op_doc_counts[op] == 1)
    under_ops = under_ops[:8]
    if under_ops:
        hints.append(f"- Under-used structural ops (optional diversity ideas): {', '.join(under_ops)}")
    if n_valid >= 10 and op_doc_counts["ts_std"] / float(n_valid) > 0.45:
        hints.append(
            f"- Operator diversity hint: 'ts_std' appears in {op_doc_counts['ts_std']}/{n_valid} accepted formulas; "
            "explore alternative aggregations (ts_ema, ts_decay_linear, ts_corr, ts_beta, bar_pos, mask_pos)."
        )
    return hints


def _format_family_coverage_and_inverted_lines(
    records: Sequence[Mapping[str, Any]],
    *,
    show_freq_mix: bool = False,
) -> list[str]:
    """统计累计通过池的 5 大家族覆盖、可选频段分布与按 |O2O| 排序的高潜方向反转线索。"""
    from collections import Counter

    from research.auto_factor.formula_miner.ast_guard import (
        extract_intra_calls,
        extract_required_fields,
        parse_dsl,
    )
    from research.auto_factor.formula_miner.pruner import (
        ECONOMIC_FAMILIES,
        classify_factor_family,
        is_sign_inverted_record,
    )

    accepted = [r for r in records if r.get("passed")]
    fam_counts: Counter[str] = Counter({fam: 0 for fam in ECONOMIC_FAMILIES})
    for r in accepted:
        m = r.get("metrics") or {}
        fam = str(m.get("family") or "").strip()
        if not fam:
            try:
                fam = classify_factor_family(str(r.get("expr") or ""))
            except ValueError:
                fam = "other"
        if fam in fam_counts:
            fam_counts[fam] += 1

    empty_fams = [fam for fam, cnt in fam_counts.items() if cnt == 0]
    scarce_fams = [fam for fam, cnt in fam_counts.items() if cnt == 1]
    cov_str = ", ".join(f"{fam}:{cnt}" for fam, cnt in fam_counts.items())
    lines = [
        "\n### Economic Family Coverage (Accepted Pool)",
        f"- Counts: {cov_str}",
    ]
    if empty_fams:
        lines.append(f"- Under-explored / EMPTY families (prioritize exploring these!): {', '.join(empty_fams)}")
    if scarce_fams:
        lines.append(f"- Scarce families (count=1, reinforce diversity!): {', '.join(scarce_fams)}")
    if len(accepted) >= 10:
        dom_fam, dom_cnt = fam_counts.most_common(1)[0]
        if dom_cnt / float(len(accepted)) > 0.45:
            lines.append(
                f"- Concentration hint: '{dom_fam}' accounts for {dom_cnt}/{len(accepted)} of accepted pool; "
                "shift exploration toward under-represented families."
            )

    if show_freq_mix:
        n_daily = 0
        n_intra = 0
        n_cross = 0
        for r in accepted:
            expr_str = str(r.get("expr") or "").strip()
            if not expr_str:
                continue
            try:
                node = parse_dsl(expr_str, allow_min_k=True)
            except ValueError:
                continue
            has_intra = bool(extract_intra_calls(node))
            has_daily = bool(extract_required_fields(node))
            if has_intra and has_daily:
                n_cross += 1
            elif has_intra:
                n_intra += 1
            elif has_daily:
                n_daily += 1
        lines.append(
            f"- Frequency Mix (Accepted Pool): pure_daily={n_daily}, pure_intra={n_intra}, cross_freq={n_cross}"
        )
        if accepted and ((n_intra + n_cross) < n_daily or n_cross == 0):
            lines.append(
                "- Min-K balance hint: prioritize `intra_*(sess, filt)` and cross-frequency (daily x intra_*) "
                "interactions instead of falling back to pure daily formulas."
            )
        elif len(accepted) >= 8 and n_cross / float(len(accepted)) < 0.15:
            lines.append(
                f"- Cross-frequency hint: cross_freq share is low ({n_cross}/{len(accepted)}); "
                "consider combining intra_* with daily fields (buy_value/sell_value/turn/adj_*) via "
                "ts_corr, ts_beta, cs_neutralize, or mask_pos."
            )

    if records:
        lines.extend(_format_underused_hints(accepted))

    failed_all = [r for r in records if not r.get("passed")]
    inverted_by_expr: dict[str, Mapping[str, Any]] = {}
    for r in failed_all:
        if not is_sign_inverted_record(r):
            continue
        raw_ic = float((r.get("metrics") or {}).get("o2o_rank_ic") or 0.0)
        if abs(raw_ic) < 0.012:
            continue
        ex = str(r.get("expr") or "").strip()
        if not ex:
            continue
        prev = inverted_by_expr.get(ex)
        prev_abs = abs(float((prev.get("metrics") or {}).get("o2o_rank_ic") or 0.0)) if prev else -1.0
        if abs(raw_ic) > prev_abs:
            inverted_by_expr[ex] = r

    inverted_leads = sorted(
        inverted_by_expr.values(),
        key=lambda r: abs(float((r.get("metrics") or {}).get("o2o_rank_ic") or 0.0)),
        reverse=True,
    )[:5]
    if inverted_leads:
        lines.append("\n### Sign-Inverted Leads (Fix Direction!)")
        for r in inverted_leads:
            m = r.get("metrics") or {}
            raw_ic = float(m.get("o2o_rank_ic") or 0.0)
            fam = str(m.get("family") or "").strip()
            if not fam:
                try:
                    fam = classify_factor_family(str(r.get("expr") or ""))
                except ValueError:
                    fam = "-"
            lines.append(
                f"- `{r.get('expr')}` [fam={fam}] got raw O2O={raw_ic:+.4f} "
                "(flipped signal is strong! Remove or add neg(...) to capture positive LongEx)."
            )
    return lines


def compute_long_side_diagnostics(
    metrics: Mapping[str, Any],
    *,
    holding_days: int = 5,
    ic_weight: float = 0.45,
    long_ex_weight: float = 0.55,
    net_long_ex_weight: float = 0.0,
    long_ex_cap: float = 0.12,
    net_long_ex_cap: float = 0.10,
    net_long_ex_floor: float = -0.04,
    inversion_penalty: float = 0.50,
) -> dict[str, float | None]:
    """纯标准库实时计算多头尾部质量与防视觉误导诊断指标（不污染持久化 schema）。"""
    o2o_ric_raw = metrics.get("o2o_rank_ic")
    o2o_ric = float(o2o_ric_raw if o2o_ric_raw is not None else (metrics.get("mean_rank_ic") or 0.0))

    o2o_ricir_raw = metrics.get("o2o_rank_icir")
    o2o_ricir_ann = float(o2o_ricir_raw if o2o_ricir_raw is not None else (metrics.get("rank_icir") or 0.0))
    o2o_rank_icir_period = o2o_ricir_ann / math.sqrt(252.0 / float(max(1, int(holding_days))))

    decay_o2o = metrics.get("decay_o2o") or {}
    o2o_rank_ic_1d = float(decay_o2o["1d"]) if "1d" in decay_o2o and decay_o2o["1d"] is not None else None

    qm = metrics.get("quantiles_ann_ret") or {}
    q5 = float(qm["Q5"]) if qm.get("Q5") is not None else None
    q10 = float(qm["Q10"]) if qm.get("Q10") is not None else None
    q6_9_vals = [float(qm[f"Q{i}"]) for i in (6, 7, 8, 9) if qm.get(f"Q{i}") is not None]
    q6_9_mean = (sum(q6_9_vals) / len(q6_9_vals)) if len(q6_9_vals) == 4 else None
    q10_minus_q5 = (q10 - q5) if (q10 is not None and q5 is not None) else None
    top_half_spread = (q10 - q6_9_mean) if (q10 is not None and q6_9_mean is not None) else None

    long_ex = float(metrics.get("long_excess_ann_ret") or 0.0)
    short_ex = float(metrics["short_excess_ann_ret"]) if metrics.get("short_excess_ann_ret") is not None else None
    long_share = (
        (long_ex / (long_ex + short_ex))
        if (short_ex is not None and (long_ex + short_ex) > 1e-6)
        else None
    )

    inv_q69 = max(0.0, -top_half_spread) if top_half_spread is not None else 0.0
    inv_q5 = max(0.0, -q10_minus_q5) if q10_minus_q5 is not None else 0.0
    long_ex_capped = min(max(long_ex, 0.0), float(long_ex_cap))
    net_term = 0.0
    if float(net_long_ex_weight) > 0.0:
        net_long_ex = (
            float(metrics["net_long_excess_ann_ret"])
            if metrics.get("net_long_excess_ann_ret") is not None
            else long_ex
        )
        net_ex_clipped = min(
            max(net_long_ex, float(net_long_ex_floor)),
            float(net_long_ex_cap),
        )
        net_term = float(net_long_ex_weight) * net_ex_clipped
    long_quality_score = (
        float(ic_weight) * o2o_ric
        + float(long_ex_weight) * long_ex_capped
        + net_term
        - float(inversion_penalty) * (inv_q69 + inv_q5)
    )

    return {
        "o2o_rank_ic_1d": o2o_rank_ic_1d,
        "o2o_rank_icir_period": o2o_rank_icir_period,
        "q5_ann_ret": q5,
        "q6_9_mean_ann_ret": q6_9_mean,
        "q10_ann_ret": q10,
        "q10_minus_q5": q10_minus_q5,
        "top_half_spread": top_half_spread,
        "long_share": long_share,
        "long_quality_score": long_quality_score,
    }


def _format_long_side_extra_parts(
    m: Mapping[str, Any],
    *,
    holding_days: int = 5,
    half_life_max_lag: int = 20,
) -> list[str]:
    """按需生成纯多头质量与诊断警告字符串列表，供 LLM 反馈表复用。"""
    diag = compute_long_side_diagnostics(m, holding_days=holding_days)
    extra_parts: list[str] = []
    if diag["o2o_rank_ic_1d"] is not None:
        extra_parts.append(f"1dRIC={diag['o2o_rank_ic_1d']:+.4f}")
    if m.get("short_excess_ann_ret") is not None:
        extra_parts.append(f"ShortEx={float(m['short_excess_ann_ret']) * 100.0:+.2f}%")
    if diag["q10_minus_q5"] is not None:
        extra_parts.append(f"Q10-Q5={diag['q10_minus_q5'] * 100.0:+.2f}%")
    if diag["top_half_spread"] is not None:
        extra_parts.append(f"TopSpr={diag['top_half_spread'] * 100.0:+.2f}%")
    if m.get("net_long_excess_ann_ret") is not None:
        extra_parts.append(f"NetLEx={float(m['net_long_excess_ann_ret']) * 100.0:+.2f}%")
    if m.get("worst_phase_o2o_ric") is not None:
        extra_parts.append(f"MinPh={float(m['worst_phase_o2o_ric']):+.4f}")
    if m.get("ic_persist_20_5") is not None:
        extra_parts.append(f"P20/5={float(m['ic_persist_20_5']):.2f}x")
    if m.get("ic_half_life_d") is not None:
        extra_parts.append(f"HL={format_half_life(m['ic_half_life_d'], half_life_max_lag)}")
    warn_tags = [str(f) for f in (m.get("flags") or ()) if str(f) in ("INFO_short_driven", "INFO_q10_inversion")]
    if warn_tags:
        extra_parts.append(f"WARN={','.join(warn_tags)}")
    return extra_parts


def format_half_life(val: Any, max_lag: int = 20) -> str:
    """格式化边际 IC 半衰期；超过观测窗口上限时渲染为 `>Nd`。"""
    if val is None:
        return "-"
    iv = int(val)
    return f">{int(max_lag)}d" if iv > int(max_lag) else f"{iv}d"


def _format_corr_str(m: Mapping[str, Any]) -> str:
    """格式化最大绝对相关性，并在存在 `active_corrs` 时附带最相关参考因子名。"""
    corr = float(m.get("max_abs_active_corr") or m.get("max_abs_pool_corr") or 0.0)
    active_corrs = m.get("active_corrs") or ()
    ref = ""
    if isinstance(active_corrs, Sequence) and not isinstance(active_corrs, (str, bytes)) and active_corrs:
        top = active_corrs[0]
        if isinstance(top, Sequence) and not isinstance(top, (str, bytes)) and len(top) >= 1:
            ref = str(top[0]).strip()
    return f"{corr:.3f}({ref})" if ref else f"{corr:.3f}"


def format_feedback_context_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    max_accepted: int = 8,
    max_failed: int = 8,
    half_life_max_lag: int = 20,
    holding_days: int = 5,
    show_freq_mix: bool = False,
    ic_weight: float = 0.45,
    long_ex_weight: float = 0.55,
    net_long_ex_weight: float = 0.0,
    long_ex_cap: float = 0.12,
    net_long_ex_cap: float = 0.10,
    net_long_ex_floor: float = -0.04,
    inversion_penalty: float = 0.50,
) -> str:
    """为纯净评测闭环生成分级池、纯多头质量排序、经济家族覆盖与方向纠错结构化反馈。"""
    accepted = [r for r in records if r.get("passed")]
    tier_rank = {"CORE": 0, "SATELLITE": 1, "WATCH": 2, "FAIL": 3}
    accepted_sorted = sorted(
        accepted,
        key=lambda r: (
            tier_rank.get(str((r.get("metrics") or {}).get("tier") or "WATCH"), 9),
            -float(
                compute_long_side_diagnostics(
                    r.get("metrics") or {},
                    holding_days=holding_days,
                    ic_weight=ic_weight,
                    long_ex_weight=long_ex_weight,
                    net_long_ex_weight=net_long_ex_weight,
                    long_ex_cap=long_ex_cap,
                    net_long_ex_cap=net_long_ex_cap,
                    net_long_ex_floor=net_long_ex_floor,
                    inversion_penalty=inversion_penalty,
                )["long_quality_score"]
                or 0.0
            ),
        ),
    )[:max_accepted]

    lines = ["### Accepted Pool (IS Pure Eval v3: 31 SW L1 + log_circ_mv Neutralized, O2O T+1 Long-Only)"]
    if not accepted_sorted:
        lines.append("- (none yet)")
    else:
        for r in accepted_sorted:
            m = r.get("metrics") or {}
            tier = m.get("tier") or "PASS"
            seed_tag = "[SEED]" if str(r.get("source") or "") == "pdf_seed" else ""
            fam = m.get("family") or "-"
            o2o = float(m.get("o2o_rank_ic") or m.get("mean_rank_ic") or 0.0)
            icir = float(m.get("o2o_rank_icir") or m.get("rank_icir") or 0.0)
            lex = float(m.get("long_excess_ann_ret") or 0.0) * 100.0
            mono = float(m.get("monotonicity") or 0.0)
            turn = float(m.get("q_top_turnover") or 0.0) * 100.0
            besth = m.get("best_horizon_o2o") or "-"
            corr_str = _format_corr_str(m)
            extra_parts = _format_long_side_extra_parts(
                m, holding_days=holding_days, half_life_max_lag=half_life_max_lag
            )
            extra_txt = (", " + ", ".join(extra_parts)) if extra_parts else ""
            lines.append(
                f"- [{tier}]{seed_tag} `{r.get('factor_name')}` = `{r.get('expr')}` | fam={fam}, "
                f"O2O={o2o:+.4f}, ICIR={icir:.2f}, LongEx={lex:+.2f}%, Mono={mono:.3f}, "
                f"Turn={turn:.1f}%, Peak={besth}, MaxCorr={corr_str}{extra_txt}"
            )

    lines.extend(_format_family_coverage_and_inverted_lines(records, show_freq_mix=show_freq_mix))

    failed_all = [r for r in records if not r.get("passed")]
    recent_fails = failed_all[-max_failed:]
    lines.append("\n### Recent Failures & Pitfalls (Do NOT repeat)")
    if not recent_fails:
        lines.append("- (none)")
    else:
        for r in recent_fails:
            reasons = "; ".join(str(x) for x in (r.get("fail_reasons") or ["unknown"]))
            lines.append(f"- `{r.get('expr')}` -> FAIL: {reasons}")

    return "\n".join(lines)


def format_round_delta_feedback(
    round_records: Sequence[Mapping[str, Any]],
    cumulative_records: Sequence[Mapping[str, Any]],
    *,
    round_id: int,
    half_life_max_lag: int = 20,
    holding_days: int = 5,
    show_freq_mix: bool = False,
) -> str:
    """为追加式多轮实验记录本生成单轮增量实测成绩单（仅依赖 <= round_id 历史以锁定前缀）。"""
    lines = [f"### Round {int(round_id)} IS Evaluation Report"]
    if not round_records:
        lines.append("- (no candidates evaluated)")
    else:
        for r in round_records:
            m = r.get("metrics") or {}
            fname = str(r.get("factor_name") or "-")
            expr = str(r.get("expr") or "-")
            if r.get("passed"):
                tier = m.get("tier") or "PASS"
                fam = m.get("family") or "-"
                o2o = float(m.get("o2o_rank_ic") or m.get("mean_rank_ic") or 0.0)
                icir = float(m.get("o2o_rank_icir") or m.get("rank_icir") or 0.0)
                lex = float(m.get("long_excess_ann_ret") or 0.0) * 100.0
                mono = float(m.get("monotonicity") or 0.0)
                turn = float(m.get("q_top_turnover") or 0.0) * 100.0
                corr_str = _format_corr_str(m)
                tede_src = str(m.get("tede_pruned_from") or "").strip()
                tede_note = f" (TEDE pruned from `{tede_src}`)" if tede_src else ""
                extra_parts = _format_long_side_extra_parts(
                    m, holding_days=holding_days, half_life_max_lag=half_life_max_lag
                )
                extra_txt = (", " + ", ".join(extra_parts)) if extra_parts else ""
                lines.append(
                    f"- PASS [{tier}] `{fname}` = `{expr}` | fam={fam}, "
                    f"O2O={o2o:+.4f}, ICIR={icir:.2f}, LongEx={lex:+.2f}%, "
                    f"Mono={mono:.3f}, Turn={turn:.1f}%, MaxCorr={corr_str}{extra_txt}{tede_note}"
                )
            else:
                reasons = "; ".join(str(x) for x in (r.get("fail_reasons") or ["unknown"]))
                raw_ic = m.get("o2o_rank_ic") if m.get("o2o_rank_ic") is not None else m.get("mean_rank_ic")
                ic_note = f"raw_o2o={float(raw_ic):+.4f}; " if raw_ic is not None else ""
                lines.append(f"- FAIL `{fname}` = `{expr}` -> {ic_note}{reasons}")

    lines.extend(_format_family_coverage_and_inverted_lines(cumulative_records, show_freq_mix=show_freq_mix))
    return "\n".join(lines)


def format_gp_discoveries_for_prompt(
    gp_records: Sequence[Mapping[str, Any]],
    *,
    max_items: int = 8,
    half_life_max_lag: int = 20,
    holding_days: int = 5,
    ic_weight: float = 0.45,
    long_ex_weight: float = 0.55,
    net_long_ex_weight: float = 0.0,
    long_ex_cap: float = 0.12,
    net_long_ex_cap: float = 0.10,
    net_long_ex_floor: float = -0.04,
    inversion_penalty: float = 0.50,
) -> str:
    """将 GP Warm-Start 精炼经 `pure_eval` v3 终审后的发现格式化，供后置 LLM 轮次解释与深挖。"""
    if not gp_records:
        return ""
    passed = [r for r in gp_records if r.get("passed")]
    tier_rank = {"CORE": 0, "SATELLITE": 1, "WATCH": 2, "FAIL": 3}
    passed_sorted = sorted(
        passed,
        key=lambda r: (
            tier_rank.get(str((r.get("metrics") or {}).get("tier") or "WATCH"), 9),
            -float(
                compute_long_side_diagnostics(
                    r.get("metrics") or {},
                    holding_days=holding_days,
                    ic_weight=ic_weight,
                    long_ex_weight=long_ex_weight,
                    net_long_ex_weight=net_long_ex_weight,
                    long_ex_cap=long_ex_cap,
                    net_long_ex_cap=net_long_ex_cap,
                    net_long_ex_floor=net_long_ex_floor,
                    inversion_penalty=inversion_penalty,
                )["long_quality_score"]
                or 0.0
            ),
        ),
    )[: int(max_items)]

    lines = ["### GP Warm-Start Refinement Discoveries (Certified by Pure Eval v3)"]
    if not passed_sorted:
        lines.append("- (no newly certified GP elites; explore novel cross-family interactions directly)")
    else:
        for r in passed_sorted:
            m = r.get("metrics") or {}
            tier = m.get("tier") or "PASS"
            fam = m.get("family") or "-"
            o2o = float(m.get("o2o_rank_ic") or 0.0)
            icir = float(m.get("o2o_rank_icir") or 0.0)
            lex = float(m.get("long_excess_ann_ret") or 0.0) * 100.0
            mono = float(m.get("monotonicity") or 0.0)
            turn = float(m.get("q_top_turnover") or 0.0) * 100.0
            corr_str = _format_corr_str(m)
            extra_parts = _format_long_side_extra_parts(
                m, holding_days=holding_days, half_life_max_lag=half_life_max_lag
            )
            extra_txt = (", " + ", ".join(extra_parts)) if extra_parts else ""
            lines.append(
                f"- [{tier}][GP] `{r.get('factor_name')}` = `{r.get('expr')}` | fam={fam}, "
                f"O2O={o2o:+.4f}, ICIR={icir:.2f}, LongEx={lex:+.2f}%, "
                f"Mono={mono:.3f}, Turn={turn:.1f}%, MaxCorr={corr_str}{extra_txt}"
            )
    return "\n".join(lines)
