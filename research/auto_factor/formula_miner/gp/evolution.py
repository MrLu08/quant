"""DSL 原生遗传编程主演化调度器（纯标准库实现，支持冷启动与热启动精炼）。

核心机制：
1. 语义生态位去重（`normalize_windows=True`）：每个骨架家族最多保留 1 个最优窗口个体，防止克隆刷屏；
2. 强反向定向纠错：对 `sign_inverted` 高潜个体自动调度 `mutate_sign_flip` 翻号重测；
3. 历史记忆隔离：预处理 `existing_records`（含 `expr` 与 `tede_pruned_from`），零重复计算；
4. 两阶段解耦：演化期通过 `CandidateEvaluator.evaluate_batch` 走快评，结束后通过 `certify_elites` 统一终审。
"""

from __future__ import annotations

import inspect
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from research.auto_factor.common.trajectory import atomic_write_text
from research.auto_factor.formula_miner.ast_guard import (
    DSLNode,
    check_factor_hygiene,
    check_redundant_nesting,
    extract_intra_calls,
    parse_dsl,
    structural_similarity,
)
from research.auto_factor.formula_miner.gp.fitness import compute_gp_fitness_score
from research.auto_factor.formula_miner.gp.tree_ops import (
    crossover_trees,
    mutate_operator_or_hoist,
    mutate_param,
    mutate_sign_flip,
    random_dsl_node,
)
from research.auto_factor.formula_miner.gp.types import (
    CandidateEvaluator,
    GPConfig,
    GPGenerationStats,
    GPIndividual,
    GPResult,
)
from research.auto_factor.formula_miner.pruner import (
    classify_factor_family,
    format_dsl,
    semantic_key,
    simplify_ast,
)


def _make_individual(
    *,
    expr: str,
    node: DSLNode,
    fitness: float,
    generation: int,
    origin: str,
    hard_pass: bool,
    sign_inverted: bool,
    metrics: Mapping[str, Any],
    allow_min_k: bool,
) -> GPIndividual:
    fam = str(metrics.get("family") or "").strip()
    if not fam:
        fam = classify_factor_family(node, allow_min_k=allow_min_k)
    return GPIndividual(
        expr=expr,
        fitness=float(fitness),
        generation=int(generation),
        origin=origin,
        family=fam,
        ast_depth=node.depth,
        ast_size=node.size,
        semantic_exact_key=semantic_key(node, normalize_windows=False, strip_outer_sign=False),
        semantic_niche_key=semantic_key(node, normalize_windows=True, strip_outer_sign=True),
        hard_pass=bool(hard_pass),
        sign_inverted=bool(sign_inverted),
        metrics=dict(metrics),
    )


def _select_niche_survivors(candidates: Sequence[GPIndividual], limit: int) -> list[GPIndividual]:
    """按语义生态位去重（同一骨架跨窗口仅保留最优 1 个），再按适应度截断。"""
    best_by_niche: dict[str, GPIndividual] = {}
    for ind in candidates:
        prev = best_by_niche.get(ind.semantic_niche_key)
        if prev is None or (ind.fitness, -ind.ast_size, ind.expr) > (prev.fitness, -prev.ast_size, prev.expr):
            best_by_niche[ind.semantic_niche_key] = ind
    ranked = sorted(best_by_niche.values(), key=lambda x: (x.fitness, -x.ast_size), reverse=True)
    return ranked[: int(limit)]


def _tournament_pick(population: Sequence[GPIndividual], k: int, rng: random.Random) -> GPIndividual:
    sample_n = min(len(population), max(1, int(k)))
    pool = rng.sample(list(population), sample_n)
    return max(pool, key=lambda ind: (ind.fitness, -ind.ast_size))


def _seed_seen_keys(records: Sequence[Mapping[str, Any]], *, allow_min_k: bool) -> set[str]:
    seen: set[str] = set()
    for rec in records:
        for raw in (rec.get("expr"), (rec.get("metrics") or {}).get("tede_pruned_from")):
            text = str(raw or "").strip()
            if not text:
                continue
            try:
                node = simplify_ast(parse_dsl(text, allow_min_k=allow_min_k))
                seen.add(semantic_key(node, normalize_windows=False, strip_outer_sign=False))
            except ValueError:
                continue
    return seen


def _seed_passed_niche_keys(records: Sequence[Mapping[str, Any]], *, allow_min_k: bool) -> set[str]:
    """收集历史已通过因子的归一化骨架指纹，阻止 GP 仅做纯换窗口变体。"""
    niches: set[str] = set()
    for rec in records:
        if not bool(rec.get("passed")):
            continue
        for raw in (rec.get("expr"), (rec.get("metrics") or {}).get("tede_pruned_from")):
            text = str(raw or "").strip()
            if not text:
                continue
            try:
                node = simplify_ast(parse_dsl(text, allow_min_k=allow_min_k))
                niches.add(semantic_key(node, normalize_windows=True, strip_outer_sign=True))
            except ValueError:
                continue
    return niches


def _build_warm_start_individuals(
    warm_records: Sequence[Mapping[str, Any]],
    *,
    gp_cfg: GPConfig,
    pure_eval_cfg: Mapping[str, Any],
    seen_exact: set[str],
) -> list[GPIndividual]:
    out: list[GPIndividual] = []
    for rec in warm_records:
        expr = str(rec.get("expr") or "").strip()
        if not expr:
            continue
        try:
            node = simplify_ast(parse_dsl(expr, allow_min_k=gp_cfg.allow_min_k))
        except ValueError:
            continue
        if node.depth > gp_cfg.max_depth or node.size > gp_cfg.max_nodes:
            continue
        metrics = dict(rec.get("metrics") or {})
        exact = semantic_key(node, normalize_windows=False, strip_outer_sign=False)
        seen_exact.add(exact)
        tede_orig = str(metrics.get("tede_pruned_from") or "").strip()
        if tede_orig:
            try:
                orig_node = simplify_ast(parse_dsl(tede_orig, allow_min_k=gp_cfg.allow_min_k))
                seen_exact.add(semantic_key(orig_node, normalize_windows=False, strip_outer_sign=False))
            except ValueError:
                pass
        fit, hard_pass, sign_inv = compute_gp_fitness_score(
            metrics,
            ast_size=node.size,
            cfg=gp_cfg,
            pure_eval_cfg=pure_eval_cfg,
        )
        out.append(
            _make_individual(
                expr=format_dsl(node),
                node=node,
                fitness=fit,
                generation=0,
                origin="warm_start",
                hard_pass=hard_pass,
                sign_inverted=sign_inv,
                metrics=metrics,
                allow_min_k=gp_cfg.allow_min_k,
            )
        )
    return _select_niche_survivors(out, gp_cfg.population_size)


def _passes_batch_similarity(
    node: DSLNode,
    batch_nodes: Sequence[DSLNode],
    *,
    max_similarity: float,
) -> bool:
    for ref in batch_nodes:
        if structural_similarity(node, ref) >= float(max_similarity):
            return False
    return True


def _generate_random_batch(
    count: int,
    rng: random.Random,
    *,
    gp_cfg: GPConfig,
    seen_exact: set[str],
    blocked_niches: set[str] | None = None,
    allowed_fields: Sequence[str] | None = None,
) -> list[tuple[str, DSLNode, str]]:
    out: list[tuple[str, DSLNode, str]] = []
    batch_nodes: list[DSLNode] = []
    depths = list(range(gp_cfg.init_min_depth, gp_cfg.init_max_depth + 1))
    attempts = 0
    max_attempts = max(64, count * 20)

    while len(out) < count and attempts < max_attempts:
        attempts += 1
        d = depths[attempts % len(depths)]
        method = "full" if (attempts % 2 == 0) else "grow"
        node = random_dsl_node(
            rng,
            target_depth=d,
            method=method,
            allow_min_k=gp_cfg.allow_min_k,
            allowed_fields=allowed_fields,
            max_depth=gp_cfg.max_depth,
            max_nodes=gp_cfg.max_nodes,
        )
        exact = semantic_key(node, normalize_windows=False, strip_outer_sign=False)
        if exact in seen_exact:
            continue
        if blocked_niches and semantic_key(node, normalize_windows=True, strip_outer_sign=True) in blocked_niches:
            continue
        if not _passes_batch_similarity(node, batch_nodes, max_similarity=gp_cfg.max_similarity):
            continue
        seen_exact.add(exact)
        batch_nodes.append(node)
        out.append((format_dsl(node), node, "random"))
    return out


def _choose_operator(gp_cfg: GPConfig, rng: random.Random) -> str:
    items = [
        ("crossover", gp_cfg.crossover_prob),
        ("param_mut", gp_cfg.param_mut_prob),
        ("op_hoist", gp_cfg.op_hoist_mut_prob),
        ("sign_flip", gp_cfg.sign_flip_prob),
    ]
    total = sum(w for _, w in items)
    r = rng.random() * total
    acc = 0.0
    for name, w in items:
        acc += w
        if r <= acc:
            return name
    return items[0][0]


def _prune_hof_by_corr(
    hof: Sequence[GPIndividual],
    evaluator: CandidateEvaluator,
    gp_cfg: GPConfig,
    *,
    generation: int,
) -> tuple[list[GPIndividual], str | None]:
    """名人堂多样性监控：高相关冗余个体修剪与近亲繁殖早停。"""
    if len(hof) < 2 or not hasattr(evaluator, "compute_pairwise_corr"):
        return list(hof), None
    corr_map = evaluator.compute_pairwise_corr([ind.expr for ind in hof])  # type: ignore[attr-defined]
    if not corr_map:
        return list(hof), None

    pairs: list[float] = []
    exprs = [ind.expr for ind in hof]
    for i in range(len(exprs)):
        for j in range(i + 1, len(exprs)):
            key = (exprs[i], exprs[j])
            rev = (exprs[j], exprs[i])
            if key in corr_map or rev in corr_map:
                pairs.append(abs(float(corr_map.get(key, corr_map.get(rev, 0.0)))))

    stop_reason: str | None = None
    if generation >= 2 and len(hof) >= 4 and len(pairs) >= 3:
        mean_abs_corr = sum(pairs) / float(len(pairs))
        if mean_abs_corr > float(gp_cfg.hof_stopping_corr):
            stop_reason = f"hof_mean_abs_corr={mean_abs_corr:.3f}>{gp_cfg.hof_stopping_corr:.2f}"

    max_drop = int(round(len(hof) * float(gp_cfg.hof_prune_ratio)))
    if max_drop <= 0 or float(gp_cfg.hof_prune_ratio) <= 0.0:
        return list(hof), stop_reason

    kept: list[GPIndividual] = []
    dropped = 0
    for ind in hof:
        too_corr = False
        for prev in kept:
            key = (ind.expr, prev.expr)
            rev = (prev.expr, ind.expr)
            if key in corr_map or rev in corr_map:
                rho = abs(float(corr_map.get(key, corr_map.get(rev, 0.0))))
                if rho > float(gp_cfg.hof_max_corr):
                    too_corr = True
                    break
        if too_corr and dropped < max_drop:
            dropped += 1
            continue
        kept.append(ind)
    return kept, stop_reason


def _select_diverse_elites_for_cert(
    new_candidates: Sequence[GPIndividual],
    warm_exprs: Sequence[str],
    evaluator: CandidateEvaluator,
    gp_cfg: GPConfig,
) -> list[GPIndividual]:
    """Stage 2 终审导出前执行贪心相关去重（严格对照本批全部在池因子与彼此，宁缺毋滥）。"""
    if not new_candidates:
        return []

    max_corr = float(gp_cfg.hof_max_corr)
    pool_limit = max(int(gp_cfg.hof_size) * 3, 40)
    hard_cands = [ind for ind in new_candidates if ind.hard_pass]
    work_cands = [
        ind
        for ind in (hard_cands if hard_cands else list(new_candidates))
        if abs(float((ind.metrics or {}).get("max_pool_corr") or 0.0)) <= max_corr
    ][:pool_limit]
    if not work_cands:
        return []
    if not hasattr(evaluator, "compute_pairwise_corr"):
        return list(work_cands[: int(gp_cfg.hof_size)])

    eval_warm = getattr(evaluator, "_warm_exprs", ())
    all_warm = list(dict.fromkeys([*warm_exprs, *eval_warm]))
    all_exprs = list(dict.fromkeys([*all_warm, *(ind.expr for ind in work_cands)]))
    corr_map = evaluator.compute_pairwise_corr(all_exprs)  # type: ignore[attr-defined]
    if not corr_map:
        return list(work_cands[: int(gp_cfg.hof_size)])

    selected: list[GPIndividual] = []
    ref_exprs: list[str] = list(all_warm)
    for ind in work_cands:
        if len(selected) >= int(gp_cfg.hof_size):
            break
        too_corr = False
        for ref_ex in ref_exprs:
            if ref_ex == ind.expr:
                continue
            key = (ind.expr, ref_ex)
            rev = (ref_ex, ind.expr)
            if key in corr_map or rev in corr_map:
                rho = abs(float(corr_map.get(key, corr_map.get(rev, 0.0))))
                if rho > max_corr:
                    too_corr = True
                    break
        if too_corr:
            continue
        selected.append(ind)
        ref_exprs.append(ind.expr)
    return selected


def _render_gp_summary_md(result: GPResult) -> str:
    lines = [
        "# AutoFactor DSL-GP 演化摘要",
        "",
        f"- **配置**：`pop={result.config.population_size}`, `gens={result.config.generations}`, "
        f"`max_evals={result.config.max_evals}`, `seed={result.config.seed}`",
        f"- **实测统计**：新增评估 `{result.total_new_evals}` 个候选 | 演化 `{result.generations_run}` 代 | 耗时 `{result.elapsed_s:.2f}s`"
        + (f" | 早停：`{result.early_stopped_reason}`" if result.early_stopped_reason else ""),
        "",
        "## Hall of Fame（Stage 1 语义生态位精英）",
        "",
        "| 排名 | 来源 | 家族 | 公式 | Fitness | O2O RIC | 单调性 | LongEx | NetLEx | Turn | MaxCorr | 节点数 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, ind in enumerate(result.hall_of_fame, start=1):
        m = ind.metrics
        net_val = m.get("net_long_excess_ann_ret")
        net_str = f"{float(net_val)*100:+.2f}%" if net_val is not None else "-"
        turn_val = m.get("q_top_turnover")
        turn_str = f"{float(turn_val)*100:.1f}%" if turn_val is not None else "-"
        corr_val = m.get("max_pool_corr")
        corr_str = f"{float(corr_val):.3f}" if corr_val is not None else "-"
        lines.append(
            f"| {idx} | `{ind.origin}` | `{ind.family}` | `{ind.expr}` | {ind.fitness:+.4f} | "
            f"{float(m.get('o2o_rank_ic') or 0.0):+.4f} | {float(m.get('monotonicity') or 0.0):+.3f} | "
            f"{float(m.get('long_excess_ann_ret') or 0.0)*100:+.2f}% | {net_str} | {turn_str} | {corr_str} | {ind.ast_size} |"
        )
    if result.certified_results:
        lines.extend(["", "## Stage 2 `pure_eval` v2.2 精确终审结果", ""])
        for r in result.certified_results:
            lines.append(
                f"- **[{r.get('tier')}]** `{r.get('factor_name')}` = `{r.get('expr')}` | "
                f"O2O={float(r.get('o2o_rank_ic') or 0.0):+.4f}, ICIR={float(r.get('o2o_rank_icir') or 0.0):.2f}, "
                f"LongEx={float(r.get('long_excess_ann_ret') or 0.0)*100:+.2f}%, "
                f"NetLEx={float(r.get('net_long_excess_ann_ret') or 0.0)*100:+.2f}%, "
                f"Turn={float(r.get('q_top_turnover') or 0.0)*100:.1f}%, "
                f"MaxCorr={float(r.get('max_abs_active_corr') or 0.0):.3f}"
            )
    lines.append("")
    return "\n".join(lines)


def run_gp_evolution(
    gp_cfg: GPConfig,
    evaluator: CandidateEvaluator,
    *,
    warm_start_records: Sequence[Mapping[str, Any]] = (),
    existing_records: Sequence[Mapping[str, Any]] = (),
    pool_cols: Sequence[str] = (),
    pure_eval_cfg: Mapping[str, Any] | None = None,
    run_dir: Path | str | None = None,
    certify: bool = True,
) -> GPResult:
    """运行强类型 DSL-GP 演化闭环，返回精英档案与可选 Stage 2 终审结果。"""
    t0 = time.perf_counter()
    rng = random.Random(int(gp_cfg.seed))
    pe_cfg = dict(pure_eval_cfg or {})
    avail_fields: tuple[str, ...] | None = (
        tuple(gp_cfg.allowed_fields)
        if gp_cfg.allowed_fields is not None
        else (tuple(evaluator.available_fields) if hasattr(evaluator, "available_fields") else None)  # type: ignore[attr-defined]
    )

    seen_exact = _seed_seen_keys(existing_records, allow_min_k=True)
    passed_niches = _seed_passed_niche_keys(
        [*existing_records, *warm_start_records],
        allow_min_k=True,
    )
    all_evaluated: list[GPIndividual] = []
    gen_stats: list[GPGenerationStats] = []
    inverted_leads: list[tuple[float, DSLNode]] = []
    flipped_keys: set[str] = set()
    total_new_evals = 0
    early_stopped_reason: str | None = None

    def _eval_and_record(specs: Sequence[tuple[str, DSLNode, str]], generation: int) -> list[GPIndividual]:
        nonlocal total_new_evals
        if not specs:
            return []
        exprs = [s[0] for s in specs]
        node_map = {s[0]: (s[1], s[2]) for s in specs}
        raw_results = evaluator.evaluate_batch(exprs, generation=generation)
        inds: list[GPIndividual] = []
        for item in raw_results:
            ex = str(item["expr"])
            node, origin = node_map[ex]
            fc = item.get("flipped_candidate")
            used_flip = False
            if isinstance(fc, Mapping) and fc.get("expr"):
                f_expr = str(fc["expr"])
                try:
                    f_node = simplify_ast(parse_dsl(f_expr, allow_min_k=gp_cfg.allow_min_k))
                    f_node = parse_dsl(format_dsl(f_node), allow_min_k=gp_cfg.allow_min_k)
                except ValueError:
                    f_node = None
                if (
                    f_node is not None
                    and f_node.depth <= gp_cfg.max_depth
                    and f_node.size <= gp_cfg.max_nodes
                    and check_redundant_nesting(f_node) is None
                    and check_factor_hygiene(f_node) is None
                ):
                    f_exact = semantic_key(f_node, normalize_windows=False, strip_outer_sign=False)
                    f_niche = semantic_key(f_node, normalize_windows=True, strip_outer_sign=True)
                    if f_exact not in seen_exact and f_niche not in passed_niches:
                        seen_exact.add(f_exact)
                        ind = _make_individual(
                            expr=format_dsl(f_node),
                            node=f_node,
                            fitness=float(fc["fitness"]),
                            generation=generation,
                            origin=f"{origin}_flip",
                            hard_pass=bool(fc.get("hard_pass")),
                            sign_inverted=bool(fc.get("sign_inverted")),
                            metrics=dict(fc.get("metrics") or {}),
                            allow_min_k=gp_cfg.allow_min_k,
                        )
                        inds.append(ind)
                        all_evaluated.append(ind)
                        total_new_evals += 1
                        used_flip = True
            if used_flip:
                continue

            m = dict(item.get("metrics") or {})
            ind = _make_individual(
                expr=ex,
                node=node,
                fitness=float(item["fitness"]),
                generation=generation,
                origin=origin,
                hard_pass=bool(item.get("hard_pass")),
                sign_inverted=bool(item.get("sign_inverted")),
                metrics=m,
                allow_min_k=gp_cfg.allow_min_k,
            )
            inds.append(ind)
            all_evaluated.append(ind)
            total_new_evals += 1
            raw_ic = float(m.get("o2o_rank_ic") or 0.0)
            if ind.sign_inverted and abs(raw_ic) >= 0.012:
                inverted_leads.append((abs(raw_ic), node))
        return inds

    # --- 第 0 代：热启动导入 + 随机初始种群 ---
    population: list[GPIndividual] = []
    warm_exprs: list[str] = []
    if warm_start_records:
        warm_inds = _build_warm_start_individuals(
            warm_start_records,
            gp_cfg=gp_cfg,
            pure_eval_cfg=pe_cfg,
            seen_exact=seen_exact,
        )
        warm_exprs = [ind.expr for ind in warm_inds]
        population.extend(warm_inds)
        random_n = max(2, round(gp_cfg.population_size * gp_cfg.warm_start_random_ratio))
        init_budget = min(random_n, max(0, gp_cfg.max_evals - total_new_evals))
    else:
        init_budget = min(gp_cfg.population_size, gp_cfg.max_evals)

    init_specs = _generate_random_batch(
        init_budget,
        rng,
        gp_cfg=gp_cfg,
        seen_exact=seen_exact,
        blocked_niches=passed_niches,
        allowed_fields=avail_fields,
    )
    init_new_inds = _eval_and_record(init_specs, generation=0)
    population = _select_niche_survivors([*population, *init_new_inds], gp_cfg.population_size)
    hof = _select_niche_survivors(population, gp_cfg.hof_size)

    def _record_gen_stats(gen: int, new_cnt: int) -> None:
        best = population[0] if population else None
        fam_cnt = dict(Counter(ind.family for ind in population))
        gen_stats.append(
            GPGenerationStats(
                generation=gen,
                evaluated_new=new_cnt,
                total_evals=total_new_evals,
                pop_size=len(population),
                hard_pass_count=sum(1 for ind in population if ind.hard_pass),
                best_fitness=best.fitness if best else 0.0,
                best_o2o_ric=float((best.metrics or {}).get("o2o_rank_ic") or 0.0) if best else 0.0,
                best_expr=best.expr if best else "",
                family_counts=fam_cnt,
            )
        )

    _record_gen_stats(0, len(init_new_inds))

    # 预解析当前种群 AST 供第 1..G 代算子复用
    def _parse_pop_nodes(pop: Sequence[GPIndividual]) -> dict[str, DSLNode]:
        return {ind.expr: parse_dsl(ind.expr, allow_min_k=gp_cfg.allow_min_k) for ind in pop}

    gens_run = 0
    for gen in range(1, int(gp_cfg.generations) + 1):
        rem_budget = gp_cfg.max_evals - total_new_evals
        if rem_budget <= 0 or not population:
            break
        gens_run = gen
        offspring_target = min(max(1, gp_cfg.population_size - gp_cfg.elitism), rem_budget)
        pop_nodes = _parse_pop_nodes(population)

        cand_specs: list[tuple[str, DSLNode, str]] = []
        batch_nodes: list[DSLNode] = []

        # 1) 优先消费高潜方向反转线索做符号修复
        inverted_leads.sort(key=lambda item: item[0], reverse=True)
        while inverted_leads and len(cand_specs) < min(3, offspring_target):
            _, lead_node = inverted_leads.pop(0)
            lead_key = semantic_key(lead_node, normalize_windows=False, strip_outer_sign=False)
            if lead_key in flipped_keys:
                continue
            flipped_keys.add(lead_key)
            fixed = mutate_sign_flip(
                lead_node,
                allow_min_k=gp_cfg.allow_min_k,
                max_depth=gp_cfg.max_depth,
                max_nodes=gp_cfg.max_nodes,
            )
            if fixed is None:
                continue
            exact = semantic_key(fixed, normalize_windows=False, strip_outer_sign=False)
            if exact in seen_exact:
                continue
            if semantic_key(fixed, normalize_windows=True, strip_outer_sign=True) in passed_niches:
                continue
            seen_exact.add(exact)
            batch_nodes.append(fixed)
            cand_specs.append((format_dsl(fixed), fixed, "sign_flip"))

        # 2) 预留随机移民配额（每代持续注入全新算子/字段组合）
        imm_n = 0
        if float(gp_cfg.immigration_ratio) > 0.0 and offspring_target >= 4:
            imm_n = max(1, round(offspring_target * float(gp_cfg.immigration_ratio)))
            imm_n = min(imm_n, max(0, offspring_target - len(cand_specs)))
        evolve_target = offspring_target - imm_n

        # 3) 锦标赛选择 + 闭合遗传算子生成其余后代
        intra_pop = [ind for ind in population if extract_intra_calls(pop_nodes[ind.expr])]
        novel_pop = [ind for ind in population if ind.semantic_niche_key not in passed_niches]
        attempts = 0
        max_attempts = max(64, offspring_target * 25)
        while len(cand_specs) < evolve_target and attempts < max_attempts:
            attempts += 1
            op_choice = _choose_operator(gp_cfg, rng)
            pm_mode = "window"
            origin = op_choice
            if op_choice == "param_mut":
                if intra_pop and (not novel_pop or rng.random() < 0.60):
                    p_a = _tournament_pick(intra_pop, gp_cfg.tournament_k, rng)
                    pm_mode = "intra"
                    origin = "intra_param_mut"
                elif novel_pop:
                    p_a = _tournament_pick(novel_pop, gp_cfg.tournament_k, rng)
                    pm_mode = "window"
                    origin = "param_mut"
                else:
                    op_choice = "crossover" if len(population) >= 2 else "op_hoist"
                    origin = op_choice
                    p_a = _tournament_pick(population, gp_cfg.tournament_k, rng)
            else:
                p_a = _tournament_pick(population, gp_cfg.tournament_k, rng)
            node_a = pop_nodes[p_a.expr]
            child: DSLNode | None = None

            if op_choice == "crossover" and len(population) >= 2:
                p_b = _tournament_pick(population, gp_cfg.tournament_k, rng)
                if p_b.expr == p_a.expr:
                    others = [ind for ind in population if ind.expr != p_a.expr]
                    if others:
                        p_b = rng.choice(others)
                child = crossover_trees(
                    node_a,
                    pop_nodes[p_b.expr],
                    rng,
                    allow_min_k=gp_cfg.allow_min_k,
                    max_depth=gp_cfg.max_depth,
                    max_nodes=gp_cfg.max_nodes,
                )
            elif op_choice == "param_mut":
                child = mutate_param(
                    node_a,
                    rng,
                    mode=pm_mode,
                    allow_min_k=gp_cfg.allow_min_k,
                    max_depth=gp_cfg.max_depth,
                    max_nodes=gp_cfg.max_nodes,
                )
            elif op_choice == "op_hoist":
                child, origin = mutate_operator_or_hoist(
                    node_a,
                    rng,
                    allow_min_k=gp_cfg.allow_min_k,
                    allowed_fields=avail_fields,
                    max_depth=gp_cfg.max_depth,
                    max_nodes=gp_cfg.max_nodes,
                )
            else:
                child = mutate_sign_flip(
                    node_a,
                    allow_min_k=gp_cfg.allow_min_k,
                    max_depth=gp_cfg.max_depth,
                    max_nodes=gp_cfg.max_nodes,
                )

            if child is None:
                continue
            exact = semantic_key(child, normalize_windows=False, strip_outer_sign=False)
            if exact in seen_exact:
                continue
            if semantic_key(child, normalize_windows=True, strip_outer_sign=True) in passed_niches:
                continue
            # 窗口/日内切片变异允许同代局部精调，其余结构变体需保持批次骨架差异度
            if origin not in ("param_mut", "intra_param_mut") and not _passes_batch_similarity(
                child, batch_nodes, max_similarity=gp_cfg.max_similarity
            ):
                continue
            seen_exact.add(exact)
            batch_nodes.append(child)
            cand_specs.append((format_dsl(child), child, origin))

        # 4) 注入每代随机移民树或补齐算子碰壁缺口
        if len(cand_specs) < offspring_target:
            fill_specs = _generate_random_batch(
                offspring_target - len(cand_specs),
                rng,
                gp_cfg=gp_cfg,
                seen_exact=seen_exact,
                blocked_niches=passed_niches,
                allowed_fields=avail_fields,
            )
            cand_specs.extend(fill_specs)

        new_inds = _eval_and_record(cand_specs, generation=gen)
        population = _select_niche_survivors([*population, *new_inds], gp_cfg.population_size)
        hof = _select_niche_survivors([*hof, *new_inds], gp_cfg.hof_size)
        hof, early_reason = _prune_hof_by_corr(hof, evaluator, gp_cfg, generation=gen)
        if gen >= 1 and hasattr(evaluator, "append_ref_exprs"):
            ortho_new = [
                ind.expr
                for ind in hof
                if ind.generation == gen
                and ind.origin != "warm_start"
                and ind.hard_pass
                and abs(float((ind.metrics or {}).get("max_pool_corr") or 0.0)) <= float(gp_cfg.hof_max_corr)
            ][:2]
            if ortho_new:
                evaluator.append_ref_exprs(ortho_new)  # type: ignore[attr-defined]
        _record_gen_stats(gen, len(new_inds))
        if early_reason is not None:
            early_stopped_reason = early_reason
            break

    # Stage 2 终审只从本轮 GP 新发现中按生态位 + 本批池内相关贪心去重挑选（宁缺毋滥）
    new_only = [
        ind
        for ind in all_evaluated
        if ind.origin != "warm_start" and ind.semantic_niche_key not in passed_niches
    ]
    new_candidates = _select_niche_survivors(new_only, max(gp_cfg.hof_size * 3, len(new_only)))
    new_elites = tuple(_select_diverse_elites_for_cert(new_candidates, warm_exprs, evaluator, gp_cfg))
    certified: list[dict[str, Any]] = []
    if certify and new_elites and hasattr(evaluator, "certify_elites"):
        cert_sig = inspect.signature(evaluator.certify_elites)
        if "pool_cols" in cert_sig.parameters:
            certified = evaluator.certify_elites(
                new_elites,
                existing_records=existing_records,
                pool_cols=pool_cols,
            )
        else:
            certified = evaluator.certify_elites(new_elites, existing_records=existing_records)

    elapsed_s = time.perf_counter() - t0
    result = GPResult(
        config=gp_cfg,
        total_new_evals=total_new_evals,
        generations_run=gens_run,
        hall_of_fame=tuple(hof),
        all_evaluated=tuple(all_evaluated),
        generation_stats=tuple(gen_stats),
        certified_results=tuple(certified),
        elapsed_s=round(elapsed_s, 3),
        early_stopped_reason=early_stopped_reason,
    )

    if run_dir is not None:
        rdir = Path(run_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        hist_lines = "".join(
            json.dumps(
                {
                    "expr": ind.expr,
                    "fitness": ind.fitness,
                    "generation": ind.generation,
                    "origin": ind.origin,
                    "family": ind.family,
                    "ast_depth": ind.ast_depth,
                    "ast_size": ind.ast_size,
                    "hard_pass": ind.hard_pass,
                    "sign_inverted": ind.sign_inverted,
                    "metrics": ind.metrics,
                },
                ensure_ascii=False,
            )
            + "\n"
            for ind in all_evaluated
        )
        atomic_write_text(rdir / "gp_history.jsonl", hist_lines)
        atomic_write_text(rdir / "gp_summary.md", _render_gp_summary_md(result))

    return result
