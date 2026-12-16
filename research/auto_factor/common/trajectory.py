"""实验轨迹账本与断点续跑管理（只写 outputs/auto_factor/<run_id>/，绝不污染正式台账）。

纯标准库实现，轻量跨平台通用。
"""

from __future__ import annotations

import json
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


_atomic_write_text = atomic_write_text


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
        if old_end != new_end or old_univ != new_univ:
            raise ValueError(
                f"Resume config mismatch in {snap_path}: "
                f"(is_end={old_end}, universe={old_univ}) != (is_end={new_end}, universe={new_univ})"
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


def format_feedback_context(
    records: Sequence[Mapping[str, Any]],
    *,
    max_accepted: int = 8,
    max_failed: int = 8,
) -> str:
    """提炼简洁的已通过因子与近期失败死因，供下一轮大模型定向改进。"""
    accepted = [r for r in records if r.get("passed")]
    accepted_sorted = sorted(
        accepted,
        key=lambda r: abs(float((r.get("metrics") or {}).get("mean_rank_ic") or 0.0)),
        reverse=True,
    )[:max_accepted]

    failed = [r for r in records if not r.get("passed")][-max_failed:]

    lines = ["### Accepted Pool (IS)"]
    if not accepted_sorted:
        lines.append("- (none yet)")
    else:
        for r in accepted_sorted:
            m = r.get("metrics") or {}
            lines.append(
                f"- `{r.get('factor_name')}` = `{r.get('expr')}` | "
                f"RankIC={float(m.get('mean_rank_ic') or 0.0):.4f}, "
                f"ICIR={float(m.get('rank_icir') or 0.0):.2f}, "
                f"LS={float(m.get('ls_ann_ret') or 0.0)*100:.1f}%"
            )

    lines.append("\n### Recent Failures & Pitfalls")
    if not failed:
        lines.append("- (none)")
    else:
        for r in failed:
            reasons = "; ".join(str(x) for x in (r.get("fail_reasons") or ["unknown"]))
            lines.append(f"- `{r.get('expr')}` -> FAIL: {reasons}")

    return "\n".join(lines)


def _format_family_coverage_and_inverted_lines(
    records: Sequence[Mapping[str, Any]],
) -> list[str]:
    """统计累计通过池的 5 大家族覆盖与按 |O2O| 排序的高潜方向反转线索。"""
    from collections import Counter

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


def _fmt_half_life(val: Any, max_lag: int = 20) -> str:
    iv = int(val)
    return f">{int(max_lag)}d" if iv > int(max_lag) else f"{iv}d"


def format_feedback_context_v2(
    records: Sequence[Mapping[str, Any]],
    *,
    max_accepted: int = 8,
    max_failed: int = 8,
    half_life_max_lag: int = 20,
) -> str:
    """为 Batch 2B 纯净评测闭环生成分级池、经济家族覆盖与方向纠错结构化反馈。"""
    accepted = [r for r in records if r.get("passed")]
    tier_rank = {"CORE": 0, "SATELLITE": 1, "WATCH": 2, "FAIL": 3}
    accepted_sorted = sorted(
        accepted,
        key=lambda r: (
            tier_rank.get(str((r.get("metrics") or {}).get("tier") or "WATCH"), 9),
            -float((r.get("metrics") or {}).get("o2o_rank_ic") or (r.get("metrics") or {}).get("mean_rank_ic") or 0.0),
        ),
    )[:max_accepted]

    lines = ["### Accepted Pool (IS Pure Eval: 31 SW L1 + log_circ_mv Neutralized, O2O T+1)"]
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
            corr = float(m.get("max_abs_active_corr") or m.get("max_abs_pool_corr") or 0.0)
            extra_parts: list[str] = []
            if m.get("net_long_excess_ann_ret") is not None:
                extra_parts.append(f"NetLEx={float(m['net_long_excess_ann_ret']) * 100.0:+.2f}%")
            if m.get("worst_phase_o2o_ric") is not None:
                extra_parts.append(f"MinPh={float(m['worst_phase_o2o_ric']):+.4f}")
            if m.get("ic_persist_20_5") is not None:
                extra_parts.append(f"P20/5={float(m['ic_persist_20_5']):.2f}x")
            if m.get("ic_half_life_d") is not None:
                extra_parts.append(f"HL={_fmt_half_life(m['ic_half_life_d'], half_life_max_lag)}")
            extra_txt = (", " + ", ".join(extra_parts)) if extra_parts else ""
            lines.append(
                f"- [{tier}]{seed_tag} `{r.get('factor_name')}` = `{r.get('expr')}` | fam={fam}, "
                f"O2O={o2o:+.4f}, ICIR={icir:.2f}, LongEx={lex:+.2f}%, Mono={mono:.3f}, "
                f"Turn={turn:.1f}%, Peak={besth}, MaxCorr={corr:.3f}{extra_txt}"
            )

    lines.extend(_format_family_coverage_and_inverted_lines(records))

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
    eval_mode: str = "pure_v2",
    half_life_max_lag: int = 20,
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
                if eval_mode == "pure_v2":
                    tier = m.get("tier") or "PASS"
                    fam = m.get("family") or "-"
                    o2o = float(m.get("o2o_rank_ic") or m.get("mean_rank_ic") or 0.0)
                    icir = float(m.get("o2o_rank_icir") or m.get("rank_icir") or 0.0)
                    lex = float(m.get("long_excess_ann_ret") or 0.0) * 100.0
                    mono = float(m.get("monotonicity") or 0.0)
                    corr = float(m.get("max_abs_active_corr") or m.get("max_abs_pool_corr") or 0.0)
                    tede_src = str(m.get("tede_pruned_from") or "").strip()
                    tede_note = f" (TEDE pruned from `{tede_src}`)" if tede_src else ""
                    extra_parts = []
                    if m.get("net_long_excess_ann_ret") is not None:
                        extra_parts.append(f"NetLEx={float(m['net_long_excess_ann_ret']) * 100.0:+.2f}%")
                    if m.get("worst_phase_o2o_ric") is not None:
                        extra_parts.append(f"MinPh={float(m['worst_phase_o2o_ric']):+.4f}")
                    if m.get("ic_persist_20_5") is not None:
                        extra_parts.append(f"P20/5={float(m['ic_persist_20_5']):.2f}x")
                    if m.get("ic_half_life_d") is not None:
                        extra_parts.append(f"HL={_fmt_half_life(m['ic_half_life_d'], half_life_max_lag)}")
                    extra_txt = (", " + ", ".join(extra_parts)) if extra_parts else ""
                    lines.append(
                        f"- PASS [{tier}] `{fname}` = `{expr}` | fam={fam}, "
                        f"O2O={o2o:+.4f}, ICIR={icir:.2f}, LongEx={lex:+.2f}%, "
                        f"Mono={mono:.3f}, MaxCorr={corr:.3f}{extra_txt}{tede_note}"
                    )
                else:
                    ric = float(m.get("mean_rank_ic") or 0.0)
                    icir = float(m.get("rank_icir") or 0.0)
                    ls = float(m.get("ls_ann_ret") or 0.0) * 100.0
                    lines.append(
                        f"- PASS `{fname}` = `{expr}` | RankIC={ric:+.4f}, ICIR={icir:.2f}, LS={ls:+.1f}%"
                    )
            else:
                reasons = "; ".join(str(x) for x in (r.get("fail_reasons") or ["unknown"]))
                raw_ic = m.get("o2o_rank_ic") if m.get("o2o_rank_ic") is not None else m.get("mean_rank_ic")
                ic_note = f"raw_o2o={float(raw_ic):+.4f}; " if raw_ic is not None else ""
                lines.append(f"- FAIL `{fname}` = `{expr}` -> {ic_note}{reasons}")

    if eval_mode == "pure_v2":
        lines.extend(_format_family_coverage_and_inverted_lines(cumulative_records))
    return "\n".join(lines)


def format_gp_discoveries_for_prompt(
    gp_records: Sequence[Mapping[str, Any]],
    *,
    max_items: int = 8,
    half_life_max_lag: int = 20,
) -> str:
    """将 GP Warm-Start 精炼经 `pure_eval` v2.1 终审后的发现格式化，供后置 LLM 轮次解释与深挖。"""
    if not gp_records:
        return ""
    passed = [r for r in gp_records if r.get("passed")]
    tier_rank = {"CORE": 0, "SATELLITE": 1, "WATCH": 2, "FAIL": 3}
    passed_sorted = sorted(
        passed,
        key=lambda r: (
            tier_rank.get(str((r.get("metrics") or {}).get("tier") or "WATCH"), 9),
            -float((r.get("metrics") or {}).get("o2o_rank_ic") or 0.0),
        ),
    )[: int(max_items)]

    lines = ["### GP Warm-Start Refinement Discoveries (Certified by Pure Eval v2.1)"]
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
            corr = float(m.get("max_abs_active_corr") or 0.0)
            extra_parts: list[str] = []
            if m.get("net_long_excess_ann_ret") is not None:
                extra_parts.append(f"NetLEx={float(m['net_long_excess_ann_ret']) * 100.0:+.2f}%")
            if m.get("worst_phase_o2o_ric") is not None:
                extra_parts.append(f"MinPh={float(m['worst_phase_o2o_ric']):+.4f}")
            if m.get("ic_persist_20_5") is not None:
                extra_parts.append(f"P20/5={float(m['ic_persist_20_5']):.2f}x")
            if m.get("ic_half_life_d") is not None:
                extra_parts.append(f"HL={_fmt_half_life(m['ic_half_life_d'], half_life_max_lag)}")
            extra_txt = (", " + ", ".join(extra_parts)) if extra_parts else ""
            lines.append(
                f"- [{tier}][GP] `{r.get('factor_name')}` = `{r.get('expr')}` | fam={fam}, "
                f"O2O={o2o:+.4f}, ICIR={icir:.2f}, LongEx={lex:+.2f}%, "
                f"Mono={mono:.3f}, MaxCorr={corr:.3f}{extra_txt}"
            )
    return "\n".join(lines)
