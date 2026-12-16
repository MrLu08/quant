"""强类型 DSL-AST 随机建树与闭合遗传算子（纯标准库实现）。

所有生成、交叉与变异算子均动态读取 `dsl.py` 白名单，并通过 `ast_guard.parse_dsl`
与 `pruner.simplify_ast` 强制保障量纲一致、无退化自反嵌套及树深/节点封顶。
"""

from __future__ import annotations

import random
from typing import Sequence

from research.auto_factor.formula_miner.ast_guard import DSLNode, parse_dsl
from research.auto_factor.formula_miner.dsl import (
    ALLOWED_POWERS,
    ALLOWED_WINDOWS,
    OPERATOR_SPECS,
    Dimension,
    OpSpec,
    get_allowed_fields,
)
from research.auto_factor.formula_miner.pruner import format_dsl, simplify_ast

_CONCRETE_DIMS: tuple[Dimension, ...] = (
    Dimension.PRICE,
    Dimension.VOLUME_AMOUNT,
    Dimension.RETURN,
    Dimension.RATIO,
)
_SORTED_WINDOWS: tuple[int, ...] = tuple(sorted(ALLOWED_WINDOWS))
_SORTED_POWERS: tuple[float, ...] = tuple(sorted(ALLOWED_POWERS))


def _data_arity(spec: OpSpec) -> int:
    return spec.arity - (1 if (spec.has_window or spec.has_power) else 0)


def _allowed_field_names(dim: Dimension | None = None, *, allow_min_k: bool = False) -> list[str]:
    fields = get_allowed_fields(allow_min_k=allow_min_k)
    if dim is None or dim == Dimension.ANY:
        return list(fields.keys())
    return [name for name, spec in fields.items() if spec.dim == dim]


def _op_can_produce_dim(op_name: str, target_dim: Dimension | None) -> bool:
    if target_dim is None or target_dim == Dimension.ANY:
        return True
    if op_name in ("add", "sub", "neg", "abs", "signed_pow", "ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_delta", "ts_decay_linear", "ts_ema"):
        return target_dim in _CONCRETE_DIMS
    if op_name in ("mul", "ts_cov"):
        return True
    if op_name == "safe_div":
        return target_dim == Dimension.RATIO
    if op_name == "ts_pct_chg":
        return target_dim == Dimension.RETURN
    if op_name in ("safe_log1p", "ts_rank", "ts_zscore", "ts_corr", "ts_skew", "ts_argmax", "ts_argmin", "cs_rank", "cs_zscore"):
        return target_dim == Dimension.RATIO
    return False


def _sample_child_dims(op_name: str, target_dim: Dimension | None, rng: random.Random) -> list[Dimension]:
    """为指定算子采样满足量纲规则的子节点目标量纲。"""
    spec = OPERATOR_SPECS[op_name]
    k = _data_arity(spec)
    if op_name in ("add", "sub"):
        shared = target_dim if (target_dim in _CONCRETE_DIMS) else rng.choice(_CONCRETE_DIMS)
        return [shared, shared]
    if op_name in ("neg", "abs", "signed_pow", "ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_delta", "ts_decay_linear", "ts_ema"):
        d = target_dim if (target_dim in _CONCRETE_DIMS) else rng.choice(_CONCRETE_DIMS)
        return [d]
    if op_name == "mul":
        if target_dim in (Dimension.RATIO, Dimension.RETURN) and rng.random() < 0.6:
            return [target_dim, target_dim]
        return [rng.choice(_CONCRETE_DIMS), rng.choice(_CONCRETE_DIMS)]
    if op_name == "safe_div":
        if rng.random() < 0.65:
            d = rng.choice(_CONCRETE_DIMS)
            return [d, d]
        return [rng.choice(_CONCRETE_DIMS), rng.choice(_CONCRETE_DIMS)]
    if op_name in ("ts_corr", "ts_cov"):
        return [rng.choice(_CONCRETE_DIMS), rng.choice(_CONCRETE_DIMS)]
    return [rng.choice(_CONCRETE_DIMS) for _ in range(k)]


def _validate_candidate_expr(
    expr: str,
    *,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> DSLNode | None:
    """解析、化简并校验表达式是否严格满足 DSL 白名单与复杂度边界。"""
    try:
        node = simplify_ast(parse_dsl(expr, allow_min_k=allow_min_k))
    except ValueError:
        return None
    if node.depth > int(max_depth) or node.size > int(max_nodes):
        return None
    return node


def _build_random_expr(
    rng: random.Random,
    *,
    target_dim: Dimension | None,
    depth_budget: int,
    method: str,
    allow_min_k: bool,
) -> str:
    leaf_fields = _allowed_field_names(target_dim, allow_min_k=allow_min_k)
    all_fields = _allowed_field_names(None, allow_min_k=allow_min_k)

    if depth_budget <= 1:
        if leaf_fields:
            return rng.choice(leaf_fields)
        return rng.choice(all_fields)

    cand_ops = [name for name in OPERATOR_SPECS if _op_can_produce_dim(name, target_dim)]
    if not cand_ops:
        cand_ops = list(OPERATOR_SPECS.keys())

    # grow 模式下允许提前收敛为字段叶节点；若当前目标量纲无可用字段则必须继续展开算子
    if method == "grow" and leaf_fields and depth_budget <= 3 and rng.random() < 0.28:
        return rng.choice(leaf_fields)

    op_name = rng.choice(cand_ops)
    spec = OPERATOR_SPECS[op_name]
    child_dims = _sample_child_dims(op_name, target_dim, rng)
    child_exprs: list[str] = []
    for idx, cdim in enumerate(child_dims):
        sub = _build_random_expr(
            rng,
            target_dim=cdim,
            depth_budget=depth_budget - 1,
            method=method,
            allow_min_k=allow_min_k,
        )
        # 避免对称自反退化，尽早换掉完全相同的第二个操作数
        if idx == 1 and op_name in ("sub", "safe_div", "ts_corr", "ts_cov") and sub == child_exprs[0]:
            alt = _build_random_expr(
                rng,
                target_dim=cdim,
                depth_budget=max(1, depth_budget - 1),
                method="grow",
                allow_min_k=allow_min_k,
            )
            if alt != child_exprs[0]:
                sub = alt
        child_exprs.append(sub)

    if spec.has_window:
        child_exprs.append(str(rng.choice(_SORTED_WINDOWS)))
    elif spec.has_power:
        child_exprs.append(str(rng.choice(_SORTED_POWERS)))

    return f"{op_name}({', '.join(child_exprs)})"


def random_dsl_node(
    rng: random.Random,
    *,
    target_dim: Dimension | None = None,
    target_depth: int | None = None,
    method: str = "grow",
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_retries: int = 32,
) -> DSLNode:
    """使用类型安全 Ramped Half-and-Half 策略生成一棵合法的 DSL 公式树。"""
    if method not in ("grow", "full"):
        raise ValueError(f"Unsupported tree generation method={method!r}")
    depth = int(target_depth if target_depth is not None else rng.randint(2, min(5, max_depth)))
    depth = max(1, min(depth, int(max_depth)))

    for _ in range(max_retries):
        raw_expr = _build_random_expr(
            rng,
            target_dim=target_dim,
            depth_budget=depth,
            method=method,
            allow_min_k=allow_min_k,
        )
        node = _validate_candidate_expr(
            raw_expr,
            allow_min_k=allow_min_k,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        if node is not None:
            return node

    # 安全兜底：确保任何边界参数下都能返回有效合法节点
    fallback_fields = _allowed_field_names(target_dim, allow_min_k=allow_min_k) or _allowed_field_names(
        None, allow_min_k=allow_min_k
    )
    f = rng.choice(fallback_fields)
    w = rng.choice(_SORTED_WINDOWS)
    for cand in (f"cs_rank(ts_mean({f}, {w}))", f"ts_mean({f}, {w})", f):
        node = _validate_candidate_expr(cand, allow_min_k=allow_min_k, max_depth=max_depth, max_nodes=max_nodes)
        if node is not None:
            return node
    return parse_dsl(f, allow_min_k=allow_min_k)


def list_data_paths(node: DSLNode, prefix: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], DSLNode]]:
    """收集 AST 中全部非纯常数（`op` / `field`）节点及其下标路径。"""
    if node.kind == "const":
        return []
    out: list[tuple[tuple[int, ...], DSLNode]] = [(prefix, node)]
    if node.kind == "op":
        k = _data_arity(OPERATOR_SPECS[node.name])
        for idx in range(k):
            out.extend(list_data_paths(node.args[idx], (*prefix, idx)))
    return out


def _replace_expr_at_path(node: DSLNode, path: tuple[int, ...], replacement_expr: str) -> str:
    if not path:
        return replacement_expr
    idx = path[0]
    new_args = [
        _replace_expr_at_path(ch, path[1:], replacement_expr) if i == idx else format_dsl(ch)
        for i, ch in enumerate(node.args)
    ]
    return f"{node.name}({', '.join(new_args)})"


def replace_at_path(
    node: DSLNode,
    path: tuple[int, ...],
    replacement: DSLNode | str,
    *,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> DSLNode | None:
    """替换 AST 指定路径子树，并执行全量量纲/语义/复杂度重校验。"""
    rep_str = replacement if isinstance(replacement, str) else format_dsl(replacement)
    expr = _replace_expr_at_path(node, path, rep_str)
    return _validate_candidate_expr(
        expr,
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )


def _dims_compatible(dim_a: Dimension, dim_b: Dimension) -> bool:
    return dim_a == dim_b or dim_a == Dimension.ANY or dim_b == Dimension.ANY


def crossover_trees(
    parent_a: DSLNode,
    parent_b: DSLNode,
    rng: random.Random,
    *,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> DSLNode | None:
    """同量纲子树交叉：从父代 B 中挑选量纲兼容子树嫁接到父代 A。"""
    paths_a = list_data_paths(parent_a)
    paths_b = list_data_paths(parent_b)
    if not paths_a or not paths_b:
        return None

    # 优先尝试非根节点内联交叉，并偏好相同物理量纲
    non_root_a = [p for p in paths_a if p[0]] or paths_a
    matched_pairs: list[tuple[tuple[int, ...], DSLNode]] = []
    any_pairs: list[tuple[tuple[int, ...], DSLNode]] = []
    for path_a, sub_a in non_root_a:
        for _, sub_b in paths_b:
            if format_dsl(sub_a) == format_dsl(sub_b):
                continue
            if _dims_compatible(sub_a.dim, sub_b.dim):
                matched_pairs.append((path_a, sub_b))
            else:
                any_pairs.append((path_a, sub_b))

    rng.shuffle(matched_pairs)
    rng.shuffle(any_pairs)
    orig_expr = format_dsl(parent_a)
    for path_a, sub_b in [*matched_pairs[:16], *any_pairs[:8]]:
        child = replace_at_path(
            parent_a,
            path_a,
            sub_b,
            allow_min_k=allow_min_k,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        if child is not None and format_dsl(child) != orig_expr:
            return child
    return None


def mutate_param(
    node: DSLNode,
    rng: random.Random,
    *,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> DSLNode | None:
    """窗口/幂次局部变异：在允许白名单内切换 `ts_*` 窗口或 `signed_pow` 幂次。"""
    param_paths: list[tuple[tuple[int, ...], DSLNode]] = []
    for path, sub in list_data_paths(node):
        if sub.kind == "op":
            spec = OPERATOR_SPECS[sub.name]
            if spec.has_window or spec.has_power:
                param_paths.append((path, sub))

    if not param_paths:
        return None
    rng.shuffle(param_paths)
    orig_expr = format_dsl(node)
    for path, sub in param_paths:
        spec = OPERATOR_SPECS[sub.name]
        if spec.has_window:
            cur_w = int(sub.args[-1].value)
            choices = [w for w in _SORTED_WINDOWS if w != cur_w]
            if not choices:
                continue
            new_param = str(rng.choice(choices))
        else:
            cur_p = float(sub.args[-1].value)
            choices_p = [p for p in _SORTED_POWERS if p != cur_p]
            if not choices_p:
                continue
            new_param = str(rng.choice(choices_p))
        args_str = [format_dsl(a) for a in sub.args[:-1]] + [new_param]
        cand = replace_at_path(
            node,
            path,
            f"{sub.name}({', '.join(args_str)})",
            allow_min_k=allow_min_k,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        if cand is not None and format_dsl(cand) != orig_expr:
            return cand
    return None


def _same_signature_ops(op_name: str) -> list[str]:
    spec = OPERATOR_SPECS[op_name]
    arity = spec.arity
    has_w = spec.has_window
    has_p = spec.has_power
    return [
        name
        for name, other in OPERATOR_SPECS.items()
        if name != op_name and other.arity == arity and other.has_window == has_w and other.has_power == has_p
    ]


def mutate_operator_or_hoist(
    node: DSLNode,
    rng: random.Random,
    *,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> tuple[DSLNode | None, str]:
    """算子/字段替换、子树重生或 Hoist 压缩变异（返回 `(新节点, 变异类型标签)`）。"""
    paths = list_data_paths(node)
    if not paths:
        return None, "op_mut"
    orig_expr = format_dsl(node)

    op_paths = [(p, sub) for p, sub in paths if sub.kind == "op"]
    # 当树偏大时按 30% 概率执行 Hoist 子树提升，天然抑制代码膨胀
    if op_paths and (node.size >= 10 and rng.random() < 0.35 or node.size >= 5 and rng.random() < 0.25):
        rng.shuffle(op_paths)
        for path, sub in op_paths:
            k = _data_arity(OPERATOR_SPECS[sub.name])
            data_children = [sub.args[i] for i in range(k) if sub.args[i].kind != "const"]
            rng.shuffle(data_children)
            for ch in data_children:
                cand = replace_at_path(
                    node,
                    path,
                    ch,
                    allow_min_k=allow_min_k,
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                )
                if cand is not None and cand.size < node.size and format_dsl(cand) != orig_expr:
                    return cand, "hoist_mut"

    # 55% 概率做同签名算子/字段点替换，45% 做同量纲随机子树重生
    if rng.random() < 0.55:
        shuffled = list(paths)
        rng.shuffle(shuffled)
        for path, sub in shuffled:
            if sub.kind == "field":
                same_dim = [f for f in _allowed_field_names(sub.dim, allow_min_k=allow_min_k) if f != sub.name]
                other_dim = [f for f in _allowed_field_names(None, allow_min_k=allow_min_k) if f != sub.name]
                cands = same_dim or other_dim
                rng.shuffle(cands)
                for f in cands[:6]:
                    cand = replace_at_path(
                        node,
                        path,
                        f,
                        allow_min_k=allow_min_k,
                        max_depth=max_depth,
                        max_nodes=max_nodes,
                    )
                    if cand is not None and format_dsl(cand) != orig_expr:
                        return cand, "op_mut"
            else:
                alt_ops = _same_signature_ops(sub.name)
                rng.shuffle(alt_ops)
                args_str = ", ".join(format_dsl(a) for a in sub.args)
                for alt_op in alt_ops[:8]:
                    cand = replace_at_path(
                        node,
                        path,
                        f"{alt_op}({args_str})",
                        allow_min_k=allow_min_k,
                        max_depth=max_depth,
                        max_nodes=max_nodes,
                    )
                    if cand is not None and format_dsl(cand) != orig_expr:
                        return cand, "op_mut"

    # 子树重生（Regrowth Mutation）
    shuffled = list(paths)
    rng.shuffle(shuffled)
    for path, sub in shuffled[:6]:
        new_sub = random_dsl_node(
            rng,
            target_dim=sub.dim if sub.dim != Dimension.ANY else None,
            target_depth=rng.randint(1, min(3, max_depth)),
            method="grow",
            allow_min_k=allow_min_k,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        cand = replace_at_path(
            node,
            path,
            new_sub,
            allow_min_k=allow_min_k,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        if cand is not None and format_dsl(cand) != orig_expr:
            return cand, "subtree_mut"

    return None, "op_mut"


def mutate_sign_flip(
    node: DSLNode,
    *,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> DSLNode | None:
    """定向符号翻转：优先剥离外层 `neg` 或交换 `sub` 两端，否则包裹 `neg(...)`。"""
    cur = simplify_ast(node)
    if cur.kind == "op" and cur.name == "neg":
        cand_expr = format_dsl(cur.args[0])
    elif cur.kind == "op" and cur.name == "sub":
        cand_expr = f"sub({format_dsl(cur.args[1])}, {format_dsl(cur.args[0])})"
    else:
        cand_expr = f"neg({format_dsl(cur)})"

    cand = _validate_candidate_expr(
        cand_expr,
        allow_min_k=allow_min_k,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    if cand is not None and format_dsl(cand) != format_dsl(cur):
        return cand
    return None
