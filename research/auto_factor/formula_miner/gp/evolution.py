"""DSL 原生遗传编程主演化调度器（纯标准库实现，支持冷启动与热启动精炼）。

核心机制：
1. 语义生态位去重（`normalize_windows=True`）：每个骨架家族最多保留 1 个最优窗口个体，防止克隆刷屏；
2. 强反向定向纠错：对 `sign_inverted` 高潜个体自动调度 `mutate_sign_flip` 翻号重测；
3. 历史记忆隔离：预处理 `existing_records`（含 `expr` 与 `tede_pruned_from`），零重复计算；
4. 两阶段解耦：演化期通过 `CandidateEvaluator.evaluate_batch` 走快评，结束后通过 `certify_elites` 统一终审。
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from research.auto_factor.common.trajectory import atomic_write_text
from research.auto_factor.formula_miner.ast_guard import DSLNode, parse_dsl, structural_similarity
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
            max_depth=gp_cfg.max_depth,
            max_nodes=gp_cfg.max_nodes,
        )
        exact = semantic_key(node, normalize_windows=False, strip_outer_sign=False)
        if exact in seen_exact:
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


def _render_gp_summary_md(result: GPResult) -> str:
    lines = [
        "# AutoFactor DSL-GP 演化摘要",
        "",
        f"- **配置**：`pop={result.config.population_size}`, `gens={result.config.generations}`, "
        f"`max_evals={result.config.max_evals}`, `seed={result.config.seed}`",
        f"- **实测统计**：新增评估 `{result.total_new_evals}` 个候选 | 演化 `{result.generations_run}` 代 | 耗时 `{result.elapsed_s:.2f}s`",
        "",
        "## Hall of Fame（Stage 1 语义生态位精英）",
        "",
        "| 排名 | 来源 | 家族 | 公式 | Fitness | O2O RIC | 单调性 | LongEx | 节点数 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for idx, ind in enumerate(result.hall_of_fame, start=1):
        m = ind.metrics
        lines.append(
            f"| {idx} | `{ind.origin}` | `{ind.family}` | `{ind.expr}` | {ind.fitness:+.4f} | "
            f"{float(m.get('o2o_rank_ic') or 0.0):+.4f} | {float(m.get('monotonicity') or 0.0):+.3f} | "
            f"{float(m.get('long_excess_ann_ret') or 0.0)*100:+.2f}% | {ind.ast_size} |"
        )
    if result.certified_results:
        lines.extend(["", "## Stage 2 `pure_eval` v2.1 精确终审结果", ""])
        for r in result.certified_results:
            lines.append(
                f"- **[{r.get('tier')}]** `{r.get('factor_name')}` = `{r.get('expr')}` | "
                f"O2O={float(r.get('o2o_rank_ic') or 0.0):+.4f}, ICIR={float(r.get('o2o_rank_icir') or 0.0):.2f}, "
                f"LongEx={float(r.get('long_excess_ann_ret') or 0.0)*100:+.2f}%, "
                f"NetLEx={float(r.get('net_long_excess_ann_ret') or 0.0)*100:+.2f}%"
            )
    lines.append("")
    return "\n".join(lines)


def run_gp_evolution(
    gp_cfg: GPConfig,
    evaluator: CandidateEvaluator,
    *,
    warm_start_records: Sequence[Mapping[str, Any]] = (),
    existing_records: Sequence[Mapping[str, Any]] = (),
    pure_eval_cfg: Mapping[str, Any] | None = None,
    run_dir: Path | str | None = None,
    certify: bool = True,
) -> GPResult:
    """运行强类型 DSL-GP 演化闭环，返回精英档案与可选 Stage 2 终审结果。"""
    t0 = time.perf_counter()
    rng = random.Random(int(gp_cfg.seed))
    pe_cfg = dict(pure_eval_cfg or {})

    seen_exact = _seed_seen_keys(existing_records, allow_min_k=gp_cfg.allow_min_k)
    all_evaluated: list[GPIndividual] = []
    gen_stats: list[GPGenerationStats] = []
    inverted_leads: list[tuple[float, DSLNode]] = []
    flipped_keys: set[str] = set()
    total_new_evals = 0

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
    if warm_start_records:
        warm_inds = _build_warm_start_individuals(
            warm_start_records,
            gp_cfg=gp_cfg,
            pure_eval_cfg=pe_cfg,
            seen_exact=seen_exact,
        )
        population.extend(warm_inds)
        random_n = max(2, round(gp_cfg.population_size * gp_cfg.warm_start_random_ratio))
        init_budget = min(random_n, max(0, gp_cfg.max_evals - total_new_evals))
    else:
        init_budget = min(gp_cfg.population_size, gp_cfg.max_evals)

    init_specs = _generate_random_batch(init_budget, rng, gp_cfg=gp_cfg, seen_exact=seen_exact)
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
            seen_exact.add(exact)
            batch_nodes.append(fixed)
            cand_specs.append((format_dsl(fixed), fixed, "sign_flip"))

        # 2) 锦标赛选择 + 闭合遗传算子生成其余后代
        attempts = 0
        max_attempts = max(64, offspring_target * 25)
        while len(cand_specs) < offspring_target and attempts < max_attempts:
            attempts += 1
            op_choice = _choose_operator(gp_cfg, rng)
            p_a = _tournament_pick(population, gp_cfg.tournament_k, rng)
            node_a = pop_nodes[p_a.expr]
            child: DSLNode | None = None
            origin = op_choice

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
                    allow_min_k=gp_cfg.allow_min_k,
                    max_depth=gp_cfg.max_depth,
                    max_nodes=gp_cfg.max_nodes,
                )
            elif op_choice == "op_hoist":
                child, origin = mutate_operator_or_hoist(
                    node_a,
                    rng,
                    allow_min_k=gp_cfg.allow_min_k,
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
            # 窗口变异允许同代局部精调，其余结构变体需保持批次骨架差异度
            if origin != "param_mut" and not _passes_batch_similarity(
                child, batch_nodes, max_similarity=gp_cfg.max_similarity
            ):
                continue
            seen_exact.add(exact)
            batch_nodes.append(child)
            cand_specs.append((format_dsl(child), child, origin))

        # 若算子碰壁导致配额未满，补少量随机新树保持探索活力
        if len(cand_specs) < offspring_target:
            fill_specs = _generate_random_batch(
                offspring_target - len(cand_specs),
                rng,
                gp_cfg=gp_cfg,
                seen_exact=seen_exact,
            )
            cand_specs.extend(fill_specs)

        new_inds = _eval_and_record(cand_specs, generation=gen)
        elites = population[: gp_cfg.elitism]
        population = _select_niche_survivors([*elites, *population, *new_inds], gp_cfg.population_size)
        hof = _select_niche_survivors([*hof, *new_inds], gp_cfg.hof_size)
        _record_gen_stats(gen, len(new_inds))

    # Stage 2 终审只送入本轮 GP 新发现的精英（不重复评测 warm_start 已过检因子）
    new_elites = tuple(ind for ind in hof if ind.origin != "warm_start")
    certified: list[dict[str, Any]] = []
    if certify and new_elites and hasattr(evaluator, "certify_elites"):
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
