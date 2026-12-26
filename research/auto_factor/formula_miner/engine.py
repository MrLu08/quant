"""自动化因子挖掘闭环调度器（v3 统一框架：Seed → multi_turn LLM → GP → Post-LLM）。

串行串联：研报种子 Round 0 直测 -> 多轮 LLM 提案 -> AST 四道静态拦截与语义去重
-> 中证 1000 IS 纯净评测（`pure_eval`）-> 自研 GP 热启动精炼 -> 后置 LLM 接力
-> 轨迹断点续跑与 `run_meta.json` 遥测 -> 产出可读 summary.md（绝不触碰正式 factors.jsonl 与 2026 OOS）。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from research.auto_factor.common.llm_client import (
    DEFAULT_SECRETS_PATH,
    BudgetExceededError,
    LLMClient,
    resolve_llm_config,
    summarize_usage,
)
from research.auto_factor.common.trajectory import (
    append_record,
    atomic_write_text,
    build_trajectory_record,
    format_half_life,
    get_resume_state,
    load_records,
    save_config_snapshot,
)
from research.auto_factor.formula_miner.ast_guard import validate_formula
from research.auto_factor.formula_miner.dsl import format_dsl_prompt_reference


def _build_system_prompt(
    *,
    universe_label: str = "CSI 1000 (000852.XSHG)",
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    core_require_net_long_pos: bool = False,
    core_require_worst_phase_pos: bool = True,
    core_min_long_ex: float = 0.0,
    core_min_q10_minus_q5: float | None = None,
) -> str:
    """构造固定不变的系统提示词，锁死前缀以支持长程多轮 KV 缓存。"""
    dsl_ref = format_dsl_prompt_reference(
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    long_req = (
        f"LongEx >= +{float(core_min_long_ex) * 100.0:.1f}%"
        if float(core_min_long_ex) > 0.0
        else "LongEx > 0"
    )
    core_reqs: list[str] = [long_req, "O2O RankIC >= 0.020", "clean 10-quantile monotonicity (>= 0.50)"]
    if core_min_q10_minus_q5 is not None:
        core_reqs.append("Q10 >= Q5 (no severe top-quantile inversion)")
    if core_require_worst_phase_pos:
        core_reqs.append("worst-phase O2O RankIC > 0 across all 5 phases")
    if core_require_net_long_pos:
        core_reqs.append("POSITIVE post-cost net long excess (NetLEx > 0 after 0.15% one-way cost)")
    telem_note = (
        ""
        if core_require_net_long_pos
        else " Post-cost NetLEx (0.15% one-way cost) and turnover are tracked as quality telemetry (prefer lower turnover when IC is similar)."
    )
    min_k_note = (
        "- Intraday reduction operators `intra_*(sess, filt)` are ENABLED: actively explore bare `intra_*`, "
        "smoothed `ts_*(intra_*, d)`, spreads `sub(intra_*(...), intra_*(...))`, and cross-frequency "
        "interactions between `intra_*` and daily raw fields (OHLCVA, turn, circ_mv, buy_value, sell_value).\n"
        if allow_min_k
        else ""
    )
    pure_rules = (
        "\nEvaluation rules (strictly no silent sign-flipping):\n"
        "- Neutralized against 31 Shenwan L1 industries + true log(circ_mv), evaluated T+1 open_to_open.\n"
        "- `circ_mv` is already neutralized via `log_circ_mv` OLS — never output bare `circ_mv`/`neg(circ_mv)`; use it for scaling (`safe_div(..., circ_mv)`) or interactions, and actively leverage active order-flow (`buy_value`, `sell_value`) and `turn` (`safe_div(amount, circ_mv)` equals `turn / 100.0`, so use `turn` directly).\n"
        f"- CORE requires {', '.join(core_reqs)}.{telem_note} "
        "China A-shares are long-only: prioritize genuine Q10 long excess alpha over pure Q1 short-crash filters (high-IC but low-LongEx/short-driven factors demote to SATELLITE).\n"
        f"{min_k_note}"
        "- Aim for genuinely diverse economic hypotheses rather than minor tweaks.\n"
        "- Avoid `turn` hitchhiking: do NOT simply multiply unrelated ideas by `turn` to boost IC (this concentrates risk into the crowded low-turnover H1 cluster); prioritize genuinely orthogonal signals.\n"
        "- For inverted-U / bimodal signals (e.g. `buy_value`/`sell_value` imbalance where both extreme tails underperform), test symmetric middle-preference transforms like `neg(abs(cs_zscore(...)))`.\n"
        "- Explore under-sampled intraday sessions (especially `pm` slices) and slower low-turnover `reversal_trend` structures (e.g. `ts_mean`/`ts_ema`/`ts_decay_linear` over 20-60d).\n"
        "- Choose the economically correct sign intentionally — do NOT blindly wrap every formula in neg(...).\n"
    )
    return (
        "You are a quantitative researcher designing daily cross-sectional alpha factors "
        f"for China A-shares ({universe_label}).\n"
        "You MUST strictly use ONLY the allowed fields, operators, windows, and powers below.\n"
        f"{pure_rules}\n"
        f"{dsl_ref}\n"
        "Output ONLY a valid JSON array (no markdown outside JSON, no prose; keep `logic` <= 12 words) of objects:\n"
        '[{"name": "short_snake_name", "logic": "brief economic hypothesis", "expr": "DSL_FORMULA"}]'
    )


def _build_round1_user_prompt(
    round_id: int,
    batch_size: int,
    *,
    feedback_context: str = "",
    seed_context: str = "",
    max_depth: int = 7,
    max_nodes: int = 20,
) -> str:
    has_feedback = bool(feedback_context.strip())
    has_seed_ctx = bool(seed_context.strip())
    combined_ctx = "\n\n".join(part for part in (feedback_context.strip(), seed_context.strip()) if part)

    if not has_feedback and not has_seed_ctx:
        return (
            f"Round {round_id}: Propose {batch_size} diverse candidate alpha formulas covering all 5 distinct families: "
            "reversal_trend, volatility_tail, liquidity_volume, volume_price, and intraday_overnight.\n"
            f"Keep expressions clean (depth <= {int(max_depth)}, nodes <= {int(max_nodes)}) "
            "and ensure compatible dimensions in add/sub."
        )
    seed_guidance = (
        "- Refine, fix, or combine the distilled research-report seeds below "
        "(flipping any Sign-Inverted Leads and improving DSL approximations where noted).\n"
        if has_seed_ctx
        else ""
    )
    return (
        f"Round {round_id}: Based on the structured IS feedback below, propose {batch_size} candidate formulas:\n"
        "- ~50% Exploit: refine top CORE/SATELLITE ideas OR fix any Sign-Inverted Leads by flipping/removing neg().\n"
        f"{seed_guidance}"
        "- ~50% Explore: fill EMPTY/under-explored economic families with novel interactions.\n"
        "- Strictly avoid repeating any semantic duplicate or changing only lookback windows on existing accepted/failed formulas.\n\n"
        f"{combined_ctx}\n\n"
        f"Return ONLY a JSON array of {batch_size} items."
    )


def build_multiturn_messages(
    round_id: int,
    batch_size: int,
    *,
    all_records: Sequence[Mapping[str, Any]],
    seed_cards: Sequence[Mapping[str, Any]] | None = None,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_feedback_accepted: int = 16,
    max_feedback_failed: int = 12,
    universe_label: str = "CSI 1000 (000852.XSHG)",
    core_require_net_long_pos: bool = False,
    core_require_worst_phase_pos: bool = True,
    core_min_long_ex: float = 0.0,
    core_min_q10_minus_q5: float | None = None,
    half_life_max_lag: int = 20,
    holding_days: int = 5,
    ic_weight: float = 0.45,
    long_ex_weight: float = 0.55,
    net_long_ex_weight: float = 0.0,
    long_ex_cap: float = 0.12,
    net_long_ex_cap: float = 0.10,
    net_long_ex_floor: float = -0.04,
    inversion_penalty: float = 0.50,
) -> list[dict[str, str]]:
    """从纯内存/trajectory.jsonl 确定性重建严格只增不改前缀的多轮实验记录本对话。"""
    from research.auto_factor.common.trajectory import (
        format_feedback_context_v2,
        format_gp_discoveries_for_prompt,
        format_round_delta_feedback,
    )
    from research.auto_factor.formula_miner.pdf_distill import format_seed_context_for_prompt

    sys_msg = _build_system_prompt(
        universe_label=universe_label,
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
        core_require_net_long_pos=core_require_net_long_pos,
        core_require_worst_phase_pos=core_require_worst_phase_pos,
        core_min_long_ex=core_min_long_ex,
        core_min_q10_minus_q5=core_min_q10_minus_q5,
    )
    show_freq_mix = bool(allow_min_k)
    r0_records = [r for r in all_records if int(r.get("round_id") or 0) == 0]
    fb_r0 = (
        format_feedback_context_v2(
            r0_records,
            max_accepted=max_feedback_accepted,
            max_failed=max_feedback_failed,
            half_life_max_lag=half_life_max_lag,
            holding_days=holding_days,
            show_freq_mix=show_freq_mix,
            ic_weight=ic_weight,
            long_ex_weight=long_ex_weight,
            net_long_ex_weight=net_long_ex_weight,
            long_ex_cap=long_ex_cap,
            net_long_ex_cap=net_long_ex_cap,
            net_long_ex_floor=net_long_ex_floor,
            inversion_penalty=inversion_penalty,
        )
        if r0_records
        else ""
    )
    seed_r0 = (
        format_seed_context_for_prompt(seed_cards, tested_records=r0_records, max_cards=min(8, max_feedback_accepted))
        if seed_cards
        else ""
    )
    u1_msg = _build_round1_user_prompt(
        1,
        batch_size,
        feedback_context=fb_r0,
        seed_context=seed_r0,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": u1_msg},
    ]

    for prev_r in range(1, int(round_id)):
        r_all = [r for r in all_records if int(r.get("round_id") or 0) == prev_r]
        if not r_all:
            continue
        llm_r_recs = [r for r in r_all if str(r.get("source") or "") != "gp_refine"]
        gp_r_recs = [r for r in r_all if str(r.get("source") or "") == "gp_refine"]

        if llm_r_recs:
            assistant_items = [
                {
                    "name": str(rec.get("factor_name") or ""),
                    "logic": str(rec.get("economic_logic") or ""),
                    "expr": str((rec.get("metrics") or {}).get("tede_pruned_from") or rec.get("expr") or ""),
                }
                for rec in llm_r_recs
            ]
            messages.append({"role": "assistant", "content": json.dumps(assistant_items, ensure_ascii=False)})

        cum_recs = [r for r in all_records if int(r.get("round_id") or 0) <= prev_r]
        delta_ctx = format_round_delta_feedback(
            llm_r_recs,
            cum_recs,
            round_id=prev_r,
            half_life_max_lag=half_life_max_lag,
            holding_days=holding_days,
            show_freq_mix=show_freq_mix,
        )
        gp_ctx = (
            format_gp_discoveries_for_prompt(
                gp_r_recs,
                half_life_max_lag=half_life_max_lag,
                holding_days=holding_days,
                ic_weight=ic_weight,
                long_ex_weight=long_ex_weight,
                net_long_ex_weight=net_long_ex_weight,
                long_ex_cap=long_ex_cap,
                net_long_ex_cap=net_long_ex_cap,
                net_long_ex_floor=net_long_ex_floor,
                inversion_penalty=inversion_penalty,
            )
            if gp_r_recs
            else ""
        )
        combined_ctx = f"{delta_ctx}\n\n{gp_ctx}" if gp_ctx else delta_ctx
        next_r = prev_r + 1
        gp_guidance = (
            "- Interpret and refine the top GP Warm-Start structural hybrids above (simplify or generalize economically).\n"
            if gp_ctx
            else ""
        )
        next_user = (
            f"Round {next_r}: Review the Round {prev_r} IS results above and cumulative family balance, "
            f"then propose {batch_size} new or improved candidate formulas:\n"
            f"{gp_guidance}"
            "- ~50% Exploit: iterate on promising ideas OR fix any Sign-Inverted Leads by flipping/removing neg().\n"
            "- ~50% Explore: fill EMPTY/scarce families or test genuinely distinct market hypotheses.\n"
            "- Strictly avoid repeating any semantic duplicate or changing only lookback windows on prior attempts.\n\n"
            f"{combined_ctx}\n\n"
            f"Return ONLY a JSON array of {batch_size} items."
        )
        messages.append({"role": "user", "content": next_user})

    return messages


def _normalize_seed_candidates(seed_cards: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """将研报种子卡片标准化为带唯一安全列名的 Round 0 待测候选列表。"""
    out: list[dict[str, str]] = []
    for idx, card in enumerate(seed_cards, start=1):
        expr = str(card.get("expr") or "").strip()
        if not expr:
            continue
        raw_id = str(card.get("seed_id") or card.get("name") or f"seed_{idx:02d}").strip().lower()
        slug = re.sub(r"[^a-z0-9]+", "_", raw_id).strip("_") or f"card_{idx:02d}"
        safe_name = f"seed_{idx:02d}_{slug}"[:36].rstrip("_")
        hyp = str(card.get("hypothesis") or card.get("logic") or "").strip()
        src = str(card.get("report_source") or "").strip()
        logic = f"[{src}] {hyp}".strip() if src else hyp
        out.append({"factor_name": safe_name, "expr": expr, "logic": logic})
    return out


def parse_candidate_list(raw_obj: Any, round_id: int) -> list[dict[str, str]]:
    """将大模型返回的 JSON 标准化为带唯一安全列名的候选列表。"""
    items: Any = raw_obj
    if isinstance(raw_obj, Mapping):
        for key in ("factors", "candidates", "items", "formulas"):
            if isinstance(raw_obj.get(key), Sequence) and not isinstance(raw_obj.get(key), (str, bytes)):
                items = raw_obj[key]
                break
        else:
            items = [raw_obj] if "expr" in raw_obj else []

    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []

    out: list[dict[str, str]] = []
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, Mapping):
            continue
        expr = str(item.get("expr") or "").strip()
        if not expr:
            continue
        raw_name = str(item.get("name") or f"cand_{idx}").strip().lower()
        slug = re.sub(r"[^a-z0-9]+", "_", raw_name).strip("_")
        slug = re.sub(r"^(?:af_r\d+_\d+_)+", "", slug).strip("_") or f"cand_{idx}"
        prefix = f"af_r{int(round_id)}_{idx:02d}_"
        safe_name = f"{prefix}{slug}"[:36].rstrip("_")
        logic = str(item.get("logic") or item.get("economic_logic") or "").strip()
        out.append({"factor_name": safe_name, "expr": expr, "logic": logic})
    return out


def render_summary_md(
    run_id: str,
    cfg: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    usage_summary: Mapping[str, Any],
    *,
    stopped_by_budget: bool = False,
) -> str:
    """生成一页纸可读实验总结（仅反映 IS 结果，不涉及 OOS，v3 纯净统一口径）。"""
    win = cfg.get("window") or {}
    univ = cfg.get("universe") or {}
    total = len(records)
    ast_ok_cnt = sum(1 for r in records if r.get("ast_ok"))
    passed_recs = [r for r in records if r.get("passed")]
    tier_order = {"CORE": 0, "SATELLITE": 1, "WATCH": 2, "FAIL": 3}
    passed_sorted = sorted(
        passed_recs,
        key=lambda r: (
            tier_order.get(str((r.get("metrics") or {}).get("tier") or "WATCH"), 9),
            -float((r.get("metrics") or {}).get("o2o_rank_ic") or 0.0),
        ),
    )
    core_cnt = sum(1 for r in passed_recs if (r.get("metrics") or {}).get("tier") == "CORE")
    sat_cnt = sum(1 for r in passed_recs if (r.get("metrics") or {}).get("tier") == "SATELLITE")
    tede_cnt = sum(1 for r in records if (r.get("metrics") or {}).get("tede_pruned_from"))
    funnel_line = (
        f"- **产出漏斗**：共生成 `{total}` 个候选 → AST/语义去重通过 `{ast_ok_cnt}`（`{(ast_ok_cnt / total):.1%}`）"
        f"→ 纯净 4 步通过 **`{len(passed_recs)}`**（`CORE={core_cnt}`, `SATELLITE={sat_cnt}` | `{(len(passed_recs) / total):.1%}`）"
        f"| TEDE 精简成功 `{tede_cnt}` 个"
        if total
        else "- **产出漏斗**：暂无候选记录"
    )
    title = f"# AutoFactor v3 统一因子挖掘报告（`{run_id}`）"

    seed_total = sum(1 for r in records if r.get("source") == "pdf_seed")
    gp_total = sum(1 for r in records if r.get("source") == "gp_refine")
    source_lines: list[str] = []
    if seed_total > 0 or gp_total > 0:
        parts: list[str] = []
        if seed_total > 0:
            seed_passed = sum(1 for r in records if r.get("source") == "pdf_seed" and r.get("passed"))
            parts.append(f"研报种子直测 `{seed_passed}/{seed_total}` 通过")
        llm_recs = [r for r in records if r.get("source") not in ("pdf_seed", "gp_refine")]
        llm_passed = sum(1 for r in llm_recs if r.get("passed"))
        parts.append(f"LLM 探索 `{llm_passed}/{len(llm_recs)}` 通过")
        if gp_total > 0:
            gp_passed = sum(1 for r in records if r.get("source") == "gp_refine" and r.get("passed"))
            parts.append(f"GP 精炼 `{gp_passed}/{gp_total}` 通过")
        source_lines.append("- **来源拆解**：" + " | ".join(parts))

    p_tok_sum = int(usage_summary.get("prompt_tokens", 0) or 0)
    cached_sum = int(usage_summary.get("cached_tokens", 0) or 0)
    reason_sum = int(usage_summary.get("reasoning_tokens", 0) or 0)
    cache_rate_txt = f"（缓存命中 `{cached_sum:,}` / `{(cached_sum / p_tok_sum):.1%}`）" if p_tok_sum > 0 else ""
    reason_txt = f" | 思考 `{reason_sum:,}`" if reason_sum > 0 else ""

    lines = [
        title,
        "",
        f"- **实验配置**：`{cfg.get('experiment', '-')}` | 标的池：`{univ.get('id', '-')}`（`{univ.get('index_code', '-')}`）",
        f"- **IS 样本窗**：`{win.get('start_date')} ~ {win.get('is_end')}`（`OOS >= {win.get('oos_start')}` 已物理隔离未加载）",
        f"- **预算状态**：{'⚠️ 触及预算上限提前安全停止' if stopped_by_budget else '正常完成预定轮次'}",
        funnel_line,
        *source_lines,
        f"- **LLM 用量**：调用 `{usage_summary.get('total_calls', 0)}` 次（成功 `{usage_summary.get('ok_calls', 0)}`）| "
        f"总 Token `{usage_summary.get('total_tokens', 0):,}`{reason_txt}{cache_rate_txt} | 总耗时 `{usage_summary.get('total_latency_s', 0.0):.2f} s`",
        "",
        "## 一、IS 通过因子清单",
        "",
    ]

    if not passed_sorted:
        lines.append("> 本轮暂无通过 IS 阈值的因子。")
    else:
        lines.extend(
            [
                "| 评级 | 来源 | 因子名 | 家族 | DSL 公式 | O2O RIC | ICIR | 毛多头 LongEx | 净多头 NetLEx | 最差相位 | 单调性(10组) | Q10 换手 | 衰减(20/5 · HL) | 最大相关 |",
                "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
            ]
        )
        hl_max_lag = int((cfg.get("pure_eval") or {}).get("half_life_max_lag", 20))
        for r in passed_sorted:
            m = r.get("metrics") or {}
            src = str(r.get("source") or "")
            src_lbl = "Seed" if src == "pdf_seed" else ("GP" if src == "gp_refine" else "LLM")
            r_tag = f"R{int(r.get('round_id') or 0)}/{src_lbl}"
            net_ex_val = m.get("net_long_excess_ann_ret")
            net_ex_str = f"{float(net_ex_val) * 100:+.2f}%" if net_ex_val is not None else "-"
            min_ph_val = m.get("worst_phase_o2o_ric")
            min_ph_str = f"{float(min_ph_val):+.4f}" if min_ph_val is not None else "-"
            p20_5 = m.get("ic_persist_20_5")
            hl_d = m.get("ic_half_life_d")
            p_part = f"{float(p20_5):.2f}x" if p20_5 is not None else "-"
            hl_part = format_half_life(hl_d, hl_max_lag)
            decay_str = f"{p_part} / {hl_part}" if (p20_5 is not None or hl_d is not None) else str(m.get("best_horizon_o2o", "-"))
            lines.append(
                f"| **{m.get('tier', '-')}** | `{r_tag}` | `{r.get('factor_name')}` | `{m.get('family', '-')}` | `{r.get('expr')}` | "
                f"{float(m.get('o2o_rank_ic') or 0.0):+.4f} | "
                f"{float(m.get('o2o_rank_icir') or 0.0):.2f} | "
                f"{float(m.get('long_excess_ann_ret') or 0.0) * 100:+.2f}% | "
                f"{net_ex_str} | "
                f"{min_ph_str} | "
                f"{float(m.get('monotonicity') or 0.0):+.3f} | "
                f"{float(m.get('q_top_turnover') or 0.0) * 100:.1f}% | "
                f"`{decay_str}` | "
                f"{float(m.get('max_abs_active_corr') or 0.0):.3f} |"
            )

    fail_counts: Counter[str] = Counter()
    for r in records:
        if r.get("passed"):
            continue
        if not r.get("ast_ok"):
            raw_r = str((r.get("fail_reasons") or ["ast_error"])[0])
            if raw_r.startswith("Semantic:"):
                tag = raw_r.split(" of ", 1)[0]
                fail_counts[tag[:48]] += 1
            else:
                reason = raw_r.split(":", 1)[0]
                fail_counts[f"AST:{reason[:40]}"] += 1
        else:
            for fr in r.get("fail_reasons") or ["eval_fail"]:
                tag = str(fr).split("(", 1)[0]
                fail_counts[f"IS:{tag}"] += 1

    lines.extend(["", "## 二、主要淘汰原因分布", ""])
    if not fail_counts:
        lines.append("- 无失败记录")
    else:
        for reason, cnt in fail_counts.most_common(12):
            lines.append(f"- `{reason}`：`{cnt}` 次")
    lines.append("")
    return "\n".join(lines)


def run_mining_loop(
    cfg: Mapping[str, Any],
    *,
    run_id: str,
    run_dir: Path | str,
    llm_client: LLMClient,
    panel: Any = None,
    rounds: int | None = None,
    batch_size: int | None = None,
    data_root: str | Path | None = None,
    seed_cards: Sequence[Mapping[str, Any]] | None = None,
    enable_gp_refine: bool | None = None,
    gp_max_evals: int | None = None,
    post_llm_rounds: int | None = None,
) -> dict[str, Any]:
    """执行多轮自动化因子挖掘（v3 统一单轨：Round 0 研报种子 → multi_turn LLM → GP 精炼 → 后置 LLM）。"""
    from research.auto_factor.common.panel_loader import load_is_panel
    from research.auto_factor.common.pure_eval import (
        evaluate_dsl_batch_pure,
        prepare_pure_eval_panel,
        preprocess_in_pool,
    )
    from research.auto_factor.formula_miner.compiler import compile_and_eval_batch
    from research.auto_factor.formula_miner.pruner import check_semantic_duplicate, is_sign_inverted_record

    rdir = Path(run_dir)
    save_config_snapshot(rdir, cfg)
    t_loop_start = time.perf_counter()
    prev_record_count = len(load_records(rdir))
    gp_run_elapsed = 0.0
    state = get_resume_state(rdir)

    dsl_cfg = cfg.get("dsl") or {}
    eng_cfg = cfg.get("engine") or {}
    univ_cfg = cfg.get("universe") or {}
    prep_cfg = cfg.get("preprocess") or {}
    pe_cfg = cfg.get("pure_eval") or {}
    gp_cfg = cfg.get("gp_refine") or {}

    enable_tede = bool(eng_cfg.get("enable_tede_pruning", True))
    core_req_net = bool(pe_cfg.get("core_require_net_long_pos", True))
    core_req_wp = bool(pe_cfg.get("core_require_worst_phase_pos", True))
    core_min_long_ex = float(pe_cfg.get("core_min_long_ex", 0.0))
    core_min_q10_q5 = (
        float(pe_cfg["core_min_q10_minus_q5"]) if pe_cfg.get("core_min_q10_minus_q5") is not None else None
    )
    holding_days_cfg = int(pe_cfg.get("holding_days", 5))
    hl_max_lag = int(pe_cfg.get("half_life_max_lag", 20))
    gp_enabled = bool(gp_cfg.get("enabled", False)) if enable_gp_refine is None else bool(enable_gp_refine)
    post_rounds = (
        int(post_llm_rounds if post_llm_rounds is not None else gp_cfg.get("post_llm_rounds", 0))
        if gp_enabled
        else 0
    )

    def _collect_ast_refs(records: Sequence[Mapping[str, Any]]) -> list[str]:
        refs: list[str] = []
        seen_ref: set[str] = set()
        for r in records:
            if not r.get("passed") and is_sign_inverted_record(r):
                continue
            for cand_ex in (r.get("expr"), (r.get("metrics") or {}).get("tede_pruned_from")):
                ex_str = str(cand_ex or "").strip()
                if ex_str and ex_str not in seen_ref:
                    seen_ref.add(ex_str)
                    refs.append(ex_str)
        return refs

    allow_min_k = bool(dsl_cfg.get("allow_min_k", False))
    max_depth = int(dsl_cfg.get("max_depth", 7))
    max_nodes = int(dsl_cfg.get("max_nodes", 20))
    max_similarity = float(dsl_cfg.get("max_similarity", 0.75))

    target_rounds = int(rounds if rounds is not None else eng_cfg.get("rounds", 3))
    per_round_n = int(batch_size if batch_size is not None else eng_cfg.get("batch_size", 10))
    temperature = float(eng_cfg.get("temperature", 0.4))
    max_out_tokens = int(eng_cfg.get("max_output_tokens", 65536))
    max_fb_acc = int(eng_cfg.get("max_feedback_accepted", 6))
    max_fb_fail = int(eng_cfg.get("max_feedback_failed", 6))

    resolved_data_root = data_root if data_root is not None else os.environ.get("QUANT_DATA_ROOT", "data/raw")
    work_panel = panel if panel is not None else load_is_panel(cfg, data_root=resolved_data_root)
    work_panel, ref_cols = prepare_pure_eval_panel(work_panel, cfg)

    tested_exprs = list(state.tested_exprs)
    active_pool_cols: list[str] = []

    def _mount_clean_pool_cols(panel_df: Any, formulas: Mapping[str, str]) -> Any:
        """编译、池内双中性预处理并转为 Float32 挂载至本批活跃相关池。"""
        if not formulas:
            return panel_df
        import polars as pl

        elig_col = "_eligible_is" if "_eligible_is" in panel_df.columns else "eligible_pool"
        ind_raw = prep_cfg.get("industry_col")
        size_raw = prep_cfg.get("size_col")
        ind_col = str(ind_raw) if ind_raw and str(ind_raw) in panel_df.columns else None
        size_col = str(size_raw) if size_raw and str(size_raw) in panel_df.columns else None
        n_mad = float(prep_cfg.get("n_mad", 5.0))
        min_ind = int(prep_cfg.get("min_ind_count", 5))
        cur = panel_df
        for fname, expr in formulas.items():
            clean_col = f"{fname}_clean"
            cur = compile_and_eval_batch(cur, {fname: expr}, allow_min_k=allow_min_k, assume_sorted=True)
            cur = preprocess_in_pool(
                cur,
                factor_col=fname,
                eligible_col=elig_col,
                out_col=clean_col,
                n_mad=n_mad,
                industry_col=ind_col,
                size_col=size_col,
                min_ind_count=min_ind,
                date_col="dt",
            ).drop(fname)
            cur = cur.with_columns(pl.col(clean_col).cast(pl.Float32))
        return cur

    if state.accepted_records:
        prev_formulas = {
            str(r["factor_name"]): str(r["expr"])
            for r in state.accepted_records
            if r.get("factor_name") and r.get("expr")
        }
        if prev_formulas:
            work_panel = _mount_clean_pool_cols(work_panel, prev_formulas)
            active_pool_cols.extend(prev_formulas.keys())

    stopped_by_budget = False
    rounds_completed = state.last_round
    universe_label = f"{univ_cfg.get('id', 'csi1000_pit')} ({univ_cfg.get('index_code', '000852.XSHG')})"

    if seed_cards and not state.seed_round_done:
        seed_candidates = _normalize_seed_candidates(seed_cards)
        all_records = load_records(rdir)
        tested_set = set(tested_exprs)
        ast_refs = _collect_ast_refs(all_records)
        sem_history = list(all_records)

        valid_seed_formulas: dict[str, str] = {}
        valid_seed_meta: dict[str, str] = {}
        for cand in seed_candidates:
            fname = cand["factor_name"]
            expr = cand["expr"]
            if expr in tested_set:
                continue
            guard = validate_formula(
                expr,
                existing_exprs=ast_refs,
                allow_min_k=allow_min_k,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_similarity=max_similarity,
            )
            tested_exprs.append(expr)
            tested_set.add(expr)
            if not guard.ok:
                rec = build_trajectory_record(
                    run_id=run_id,
                    round_id=0,
                    factor_name=fname,
                    expr=expr,
                    source="pdf_seed",
                    ast_ok=False,
                    passed=False,
                    fail_reasons=[guard.reason],
                    economic_logic=cand["logic"],
                )
                append_record(rdir, rec)
                sem_history.append(rec)
                continue

            sem_res = check_semantic_duplicate(expr, sem_history, allow_min_k=allow_min_k)
            if sem_res.is_dup:
                rec = build_trajectory_record(
                    run_id=run_id,
                    round_id=0,
                    factor_name=fname,
                    expr=expr,
                    source="pdf_seed",
                    ast_ok=False,
                    passed=False,
                    fail_reasons=[f"Semantic:{sem_res.reason}"],
                    economic_logic=cand["logic"],
                )
                append_record(rdir, rec)
                sem_history.append(rec)
                continue
            sem_history.append({"expr": expr, "passed": True, "fail_reasons": []})
            ast_refs.append(expr)

            valid_seed_formulas[fname] = expr
            valid_seed_meta[fname] = cand["logic"]

        if valid_seed_formulas:
            seed_eval_results, work_panel = evaluate_dsl_batch_pure(
                work_panel,
                valid_seed_formulas,
                pool_cols=active_pool_cols,
                ref_cols=ref_cols,
                existing_records=[r for r in all_records if r.get("passed")],
                cfg=cfg,
                allow_min_k=allow_min_k,
                keep_passed_cols=True,
                enable_tede_pruning=enable_tede,
            )

            for res in seed_eval_results:
                fname = str(res["factor_name"])
                expr = str(res["expr"])
                passed = bool(res.get("passed"))
                fail_reasons = list(res.get("fail_reasons") or ())
                metrics = {k: v for k, v in res.items() if k not in ("factor_name", "expr", "passed", "fail_reasons")}
                append_record(
                    rdir,
                    build_trajectory_record(
                        run_id=run_id,
                        round_id=0,
                        factor_name=fname,
                        expr=expr,
                        source="pdf_seed",
                        ast_ok=True,
                        passed=passed,
                        fail_reasons=fail_reasons,
                        metrics=metrics,
                        economic_logic=valid_seed_meta.get(fname, ""),
                    ),
                )
                if passed and fname not in active_pool_cols:
                    active_pool_cols.append(fname)

    def _run_llm_round(round_id: int) -> bool:
        """执行单轮 LLM 候选生成、静态拦截与评测，触及预算返回 False。"""
        nonlocal stopped_by_budget, rounds_completed, work_panel
        all_records = load_records(rdir)
        messages = build_multiturn_messages(
            round_id,
            per_round_n,
            all_records=all_records,
            seed_cards=seed_cards,
            allow_min_k=allow_min_k,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_feedback_accepted=max_fb_acc,
            max_feedback_failed=max_fb_fail,
            universe_label=universe_label,
            core_require_net_long_pos=core_req_net,
            core_require_worst_phase_pos=core_req_wp,
            core_min_long_ex=core_min_long_ex,
            core_min_q10_minus_q5=core_min_q10_q5,
            half_life_max_lag=hl_max_lag,
            holding_days=holding_days_cfg,
            ic_weight=float(gp_cfg.get("fitness_ic_weight", 0.45)),
            long_ex_weight=float(gp_cfg.get("fitness_long_ex_weight", 0.55)),
            net_long_ex_weight=float(gp_cfg.get("fitness_net_long_ex_weight", 0.0)),
            long_ex_cap=float(gp_cfg.get("fitness_long_ex_cap", 0.12)),
            net_long_ex_cap=float(gp_cfg.get("fitness_net_long_ex_cap", 0.10)),
            net_long_ex_floor=float(gp_cfg.get("fitness_net_long_ex_floor", -0.04)),
            inversion_penalty=float(gp_cfg.get("fitness_inversion_penalty", 0.50)),
        )

        try:
            raw_obj, _ = llm_client.chat_json(
                messages,
                temperature=temperature,
                max_tokens=max_out_tokens,
                round_id=round_id,
                stage=f"round_{round_id}",
            )
        except BudgetExceededError:
            stopped_by_budget = True
            return False

        candidates = parse_candidate_list(raw_obj, round_id=round_id)
        valid_formulas: dict[str, str] = {}
        valid_meta: dict[str, str] = {}
        ast_refs = _collect_ast_refs(all_records)
        sem_history = list(all_records)

        for cand in candidates:
            fname = cand["factor_name"]
            expr = cand["expr"]
            guard = validate_formula(
                expr,
                existing_exprs=ast_refs,
                allow_min_k=allow_min_k,
                max_depth=max_depth,
                max_nodes=max_nodes,
                max_similarity=max_similarity,
            )
            tested_exprs.append(expr)
            if not guard.ok:
                rec = build_trajectory_record(
                    run_id=run_id,
                    round_id=round_id,
                    factor_name=fname,
                    expr=expr,
                    source="llm",
                    ast_ok=False,
                    passed=False,
                    fail_reasons=[guard.reason],
                    economic_logic=cand["logic"],
                )
                append_record(rdir, rec)
                sem_history.append(rec)
                continue

            sem_res = check_semantic_duplicate(expr, sem_history, allow_min_k=allow_min_k)
            if sem_res.is_dup:
                rec = build_trajectory_record(
                    run_id=run_id,
                    round_id=round_id,
                    factor_name=fname,
                    expr=expr,
                    source="llm",
                    ast_ok=False,
                    passed=False,
                    fail_reasons=[f"Semantic:{sem_res.reason}"],
                    economic_logic=cand["logic"],
                )
                append_record(rdir, rec)
                sem_history.append(rec)
                continue
            sem_history.append({"expr": expr, "passed": True, "fail_reasons": []})
            ast_refs.append(expr)

            valid_formulas[fname] = expr
            valid_meta[fname] = cand["logic"]

        if valid_formulas:
            eval_results, work_panel = evaluate_dsl_batch_pure(
                work_panel,
                valid_formulas,
                pool_cols=active_pool_cols,
                ref_cols=ref_cols,
                existing_records=[r for r in all_records if r.get("passed")],
                cfg=cfg,
                allow_min_k=allow_min_k,
                keep_passed_cols=True,
                enable_tede_pruning=enable_tede,
            )

            for res in eval_results:
                fname = str(res["factor_name"])
                expr = str(res["expr"])
                passed = bool(res.get("passed"))
                fail_reasons = list(res.get("fail_reasons") or ())
                metrics = {k: v for k, v in res.items() if k not in ("factor_name", "expr", "passed", "fail_reasons")}
                append_record(
                    rdir,
                    build_trajectory_record(
                        run_id=run_id,
                        round_id=round_id,
                        factor_name=fname,
                        expr=expr,
                        source="llm",
                        ast_ok=True,
                        passed=passed,
                        fail_reasons=fail_reasons,
                        metrics=metrics,
                        economic_logic=valid_meta.get(fname, ""),
                    ),
                )
                if passed and fname not in active_pool_cols:
                    active_pool_cols.append(fname)

        rounds_completed = round_id
        return True

    # 1) 主 LLM 探索轮次（1..target_rounds）
    for round_id in range(state.last_round + 1, target_rounds + 1):
        if not _run_llm_round(round_id):
            break

    # 2) 中段：GP Warm-Start 精炼与 `pure_eval` 终审
    if gp_enabled and not state.gp_refine_done and rounds_completed >= target_rounds and not stopped_by_budget:
        from research.auto_factor.formula_miner.gp import GPConfig, PureEvalGPFitness, run_gp_evolution

        gp_config = GPConfig.from_cfg(cfg, max_evals=gp_max_evals)
        all_records_pre_gp = load_records(rdir)
        warm_recs = [r for r in all_records_pre_gp if r.get("passed")]
        evaluator = PureEvalGPFitness(
            work_panel,
            cfg,
            gp_config,
            ref_cols=ref_cols,
            warm_start_records=warm_recs,
        )
        t_gp_start = time.perf_counter()
        gp_res = run_gp_evolution(
            gp_config,
            evaluator,
            warm_start_records=warm_recs,
            existing_records=all_records_pre_gp,
            pool_cols=active_pool_cols,
            pure_eval_cfg=pe_cfg,
            run_dir=rdir / "gp_refine",
            certify=True,
        )
        gp_run_elapsed = time.perf_counter() - t_gp_start
        passed_gp_formulas: dict[str, str] = {}
        for idx, res in enumerate(gp_res.certified_results, start=1):
            fam_slug = re.sub(r"[^a-z0-9]+", "_", str(res.get("family") or "gp").lower()).strip("_") or "gp"
            fname = f"gp_r{target_rounds}_{idx:02d}_{fam_slug}"[:36].rstrip("_")
            expr = str(res["expr"])
            passed = bool(res.get("passed"))
            fail_reasons = list(res.get("fail_reasons") or ())
            metrics = {k: v for k, v in res.items() if k not in ("factor_name", "expr", "passed", "fail_reasons")}
            append_record(
                rdir,
                build_trajectory_record(
                    run_id=run_id,
                    round_id=target_rounds,
                    factor_name=fname,
                    expr=expr,
                    source="gp_refine",
                    ast_ok=True,
                    passed=passed,
                    fail_reasons=fail_reasons,
                    metrics=metrics,
                    economic_logic="GP Warm-Start structural refinement",
                ),
            )
            if passed and fname not in active_pool_cols:
                passed_gp_formulas[fname] = expr

        del evaluator, gp_res
        gc.collect()
        if passed_gp_formulas:
            work_panel = _mount_clean_pool_cols(work_panel, passed_gp_formulas)
            active_pool_cols.extend(passed_gp_formulas.keys())

    # 3) 架构 A1 终段：后置 LLM 接力轮次（解释并深挖 GP 新发现）
    if gp_enabled and post_rounds > 0 and not stopped_by_budget:
        post_start = max(state.last_round, target_rounds) + 1
        post_end = target_rounds + post_rounds
        for round_id in range(post_start, post_end + 1):
            if not _run_llm_round(round_id):
                break

    final_records = load_records(rdir)
    usage = summarize_usage(rdir / "llm_calls.jsonl")
    meta_path = rdir / "run_meta.json"
    prev_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    prev_elapsed = float(prev_meta.get("elapsed_s") or 0.0)
    prev_gp_elapsed = float(prev_meta.get("gp_elapsed_s") or 0.0)
    did_new_work = (not meta_path.exists()) or (len(final_records) > prev_record_count)
    run_elapsed = (time.perf_counter() - t_loop_start) if did_new_work else 0.0
    total_elapsed = prev_elapsed + run_elapsed
    total_gp_elapsed = prev_gp_elapsed + (gp_run_elapsed if did_new_work else 0.0)
    ast_ok_records = sum(1 for r in final_records if r.get("ast_ok", True))
    atomic_write_text(
        meta_path,
        json.dumps(
            {
                "run_id": run_id,
                "elapsed_s": round(total_elapsed, 2),
                "gp_elapsed_s": round(total_gp_elapsed, 2),
                "rounds_completed": rounds_completed,
                "total_records": len(final_records),
                "ast_ok_records": ast_ok_records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )

    summary_md = render_summary_md(
        run_id,
        cfg,
        final_records,
        usage,
        stopped_by_budget=stopped_by_budget,
    )
    summary_path = rdir / "summary.md"
    atomic_write_text(summary_path, summary_md)

    return {
        "run_id": run_id,
        "rounds_completed": rounds_completed,
        "stopped_by_budget": stopped_by_budget,
        "total_records": len(final_records),
        "accepted_count": sum(1 for r in final_records if r.get("passed")),
        "summary_path": str(summary_path),
        "usage": usage,
    }


def main() -> None:
    from research.auto_factor.formula_miner.pdf_distill import load_seed_cards

    parser = argparse.ArgumentParser(description="AutoFactor v3.1 Unified Mining Engine")
    parser.add_argument("--config", default="research/configs/auto_factor_v3_unified.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--out-root", default="outputs/auto_factor")
    parser.add_argument("--secrets", default=str(DEFAULT_SECRETS_PATH))
    parser.add_argument("--data-root", default=os.environ.get("QUANT_DATA_ROOT", "data/raw"))
    parser.add_argument("--seed-cards", default=None, help="Optional path to distilled seed_cards JSON/JSONL.")
    parser.add_argument("--enable-gp-refine", action="store_true", default=None, help="Force enable GP Warm-Start refine.")
    parser.add_argument("--no-gp-refine", action="store_true", help="Disable GP Warm-Start refine.")
    parser.add_argument("--gp-max-evals", type=int, default=None, help="Override GP max_evals.")
    parser.add_argument("--post-llm-rounds", type=int, default=None, help="Override post-GP LLM sandwich rounds.")
    args = parser.parse_args()

    gp_override: bool | None = None
    if args.no_gp_refine:
        gp_override = False
    elif args.enable_gp_refine:
        gp_override = True

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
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
        if args.seed_cards
        else None
    )
    run_dir = Path(args.out_root) / args.run_id
    llm_cfg = resolve_llm_config(cfg.get("llm") or {}, secrets_path=args.secrets)
    client = LLMClient(llm_cfg, run_id=args.run_id, log_path=run_dir / "llm_calls.jsonl")
    summary = run_mining_loop(
        cfg,
        run_id=args.run_id,
        run_dir=run_dir,
        llm_client=client,
        rounds=args.rounds,
        batch_size=args.batch_size,
        data_root=args.data_root,
        seed_cards=loaded_seeds,
        enable_gp_refine=gp_override,
        gp_max_evals=args.gp_max_evals,
        post_llm_rounds=args.post_llm_rounds,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
