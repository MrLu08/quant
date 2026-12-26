"""统一强类型 DSL-AST 全空间随机建树与闭合遗传算子（纯标准库实现）。

打通日内降频算子 `intra_*(sess, filt)` 与跨日/截面算子的联合进化：
- 叶子采样：启用 `allow_min_k=True` 时在原始日频列与合法 `intra_*` 算子间 50/50 均衡抽样；
- 参数变异：同时支持 `ts_*` 窗口、`signed_pow` 幂次、以及 `intra_*` 的 `(sess, filt)` 参数切换；
- 算子替换/提升：支持同类 `intra_*` 算子互换、跨层剥壳（Hoist 直出裸 `intra_*`）与子树重生。
"""

from __future__ import annotations

import random
from typing import Sequence

from research.auto_factor.formula_miner.ast_guard import (
    DSLNode,
    check_factor_hygiene,
    check_redundant_nesting,
    parse_dsl,
)
from research.auto_factor.formula_miner.dsl import (
    ALLOWED_FILTERS,
    ALLOWED_POWERS,
    ALLOWED_SESSIONS,
    ALLOWED_WINDOWS,
    FIELD_SPECS,
    INTRA_OP_NAMES,
    OPERATOR_SPECS,
    Dimension,
    OpSpec,
    enumerate_valid_intra_calls,
    is_valid_intra_call,
)
from research.auto_factor.formula_miner.pruner import format_dsl, simplify_ast

_CONCRETE_DIMS: tuple[Dimension, ...] = (
    Dimension.PRICE,
    Dimension.VOLUME,
    Dimension.AMOUNT,
    Dimension.RETURN,
    Dimension.RATIO,
)
_POS_DIMS: tuple[Dimension, ...] = (Dimension.PRICE, Dimension.VOLUME, Dimension.AMOUNT)
_RATIO_RET_DIMS: tuple[Dimension, ...] = (Dimension.RETURN, Dimension.RATIO)
_GP_EXCLUDED_OPS: frozenset[str] = frozenset({"ts_sum", "ts_cov", "ts_argmax", "ts_argmin"})
_SORTED_POWERS: tuple[float, ...] = tuple(sorted(ALLOWED_POWERS))

_DAILY_RETURN_BLOCKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ts_pct_chg(adj_close, 1)", ("adj_close",)),
    ("ts_pct_chg(amount, 1)", ("amount",)),
    ("ts_pct_chg(circ_mv, 20)", ("circ_mv",)),
    ("rel_diff(adj_close, adj_open)", ("adj_close", "adj_open")),
    ("rel_diff(adj_open, ts_lag(adj_close, 1))", ("adj_open", "adj_close")),
)
_DAILY_RATIO_BLOCKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("bar_pos(adj_close, adj_high, adj_low)", ("adj_close", "adj_high", "adj_low")),
    ("safe_div(amount, ts_mean(amount, 20))", ("amount",)),
    ("safe_div(turn, ts_mean(turn, 20))", ("turn",)),
    ("safe_div(sub(buy_value, sell_value), circ_mv)", ("buy_value", "sell_value", "circ_mv")),
    ("safe_div(sub(buy_value, sell_value), add(buy_value, sell_value))", ("buy_value", "sell_value")),
    ("ts_rank(amount, 20)", ("amount",)),
    ("ts_rank(adj_close, 20)", ("adj_close",)),
)


def _available_blocks(
    blocks: Sequence[tuple[str, tuple[str, ...]]],
    allowed_fields: Sequence[str] | None,
) -> list[str]:
    if allowed_fields is None:
        return [expr for expr, _ in blocks]
    allow_set = set(allowed_fields)
    return [expr for expr, req in blocks if all(f in allow_set for f in req)]


def _sample_signed_cond_expr(
    rng: random.Random,
    *,
    allow_min_k: bool,
    allowed_fields: Sequence[str] | None = None,
) -> str:
    cands: list[str] = list(_available_blocks(_DAILY_RETURN_BLOCKS, allowed_fields))
    allow_set = set(allowed_fields) if allowed_fields is not None else None
    if allow_set is None or {"buy_value", "sell_value"}.issubset(allow_set):
        cands.append("sub(buy_value, sell_value)")
    if allow_set is None or "amount" in allow_set:
        cands.append("ts_zscore(amount, 20)")
    if allow_set is None or "turn" in allow_set:
        cands.append("ts_zscore(turn, 20)")
    if allow_set is None or {"adj_close", "adj_high", "adj_low"}.issubset(allow_set):
        cands.append("bar_pos(adj_close, adj_high, adj_low)")
    if allow_min_k:
        cands.extend(
            f"{op}({sess}, {filt})"
            for op, sess, filt in enumerate_valid_intra_calls()
            if op in ("intra_ret", "intra_ret_skew", "intra_pv_corr", "intra_vwap_bias")
        )
    if not cands:
        all_daily = _allowed_field_names(None, allowed_fields=allowed_fields)
        return f"ts_zscore({rng.choice(all_daily)}, 20)"
    return rng.choice(cands)


def _data_arity(spec: OpSpec) -> int:
    if spec.has_intra_params:
        return 0
    return spec.arity - (1 if (spec.has_window or spec.has_power) else 0)


def _allowed_field_names(
    dim: Dimension | None = None,
    allowed_fields: Sequence[str] | None = None,
) -> list[str]:
    allow_set = set(allowed_fields) if allowed_fields is not None else None
    if dim is None or dim == Dimension.ANY:
        return [name for name in FIELD_SPECS.keys() if allow_set is None or name in allow_set]
    return [
        name
        for name, spec in FIELD_SPECS.items()
        if spec.dim == dim and (allow_set is None or name in allow_set)
    ]


def _allowed_intra_exprs(dim: Dimension | None = None) -> list[str]:
    out: list[str] = []
    for op_name, sess, filt in enumerate_valid_intra_calls():
        out_dim = OPERATOR_SPECS[op_name].out_dim
        if dim is None or dim == Dimension.ANY or out_dim == dim:
            out.append(f"{op_name}({sess}, {filt})")
    return out


def _pick_terminal(
    rng: random.Random,
    target_dim: Dimension | None,
    *,
    allow_min_k: bool,
    allowed_fields: Sequence[str] | None = None,
) -> str:
    if target_dim == Dimension.RETURN:
        intra_cands = _allowed_intra_exprs(Dimension.RETURN) if allow_min_k else []
        daily_ret = _available_blocks(_DAILY_RETURN_BLOCKS, allowed_fields)
        if allow_min_k and intra_cands and daily_ret:
            return rng.choice(intra_cands if rng.random() < 0.65 else daily_ret)
        if intra_cands:
            return rng.choice(intra_cands)
        if daily_ret:
            return rng.choice(daily_ret)
    if target_dim == Dimension.RATIO:
        intra_cands = _allowed_intra_exprs(Dimension.RATIO) if allow_min_k else []
        daily_fields = _allowed_field_names(Dimension.RATIO, allowed_fields=allowed_fields)
        daily_ratio = [*daily_fields, *_available_blocks(_DAILY_RATIO_BLOCKS, allowed_fields)]
        if allow_min_k and intra_cands and daily_ratio:
            return rng.choice(intra_cands if rng.random() < 0.55 else daily_ratio)
        if intra_cands:
            return rng.choice(intra_cands)
        if daily_ratio:
            return rng.choice(daily_ratio)

    daily_cands = _allowed_field_names(target_dim, allowed_fields=allowed_fields)
    intra_cands = _allowed_intra_exprs(target_dim) if allow_min_k else []
    if daily_cands and intra_cands:
        return rng.choice(intra_cands if rng.random() < 0.5 else daily_cands)
    if intra_cands:
        return rng.choice(intra_cands)
    if daily_cands:
        return rng.choice(daily_cands)
    # 兜底全量池
    all_daily = _allowed_field_names(None, allowed_fields=allowed_fields)
    all_intra = _allowed_intra_exprs(None) if allow_min_k else []
    if all_daily and all_intra:
        return rng.choice(all_intra if rng.random() < 0.5 else all_daily)
    return rng.choice(all_daily)


def _op_can_produce_dim(op_name: str, target_dim: Dimension | None) -> bool:
    spec = OPERATOR_SPECS[op_name]
    if spec.category == "intra":
        return False
    if target_dim is None or target_dim == Dimension.ANY:
        return True
    if op_name in (
        "add",
        "sub",
        "neg",
        "abs",
        "signed_pow",
        "mask_pos",
        "cs_neutralize",
        "ts_mean",
        "ts_std",
        "ts_sum",
        "ts_min",
        "ts_max",
        "ts_delta",
        "ts_lag",
        "ts_decay_linear",
        "ts_median",
        "ts_slope",
        "ts_ema",
    ):
        return target_dim in _CONCRETE_DIMS
    if op_name in ("mul", "ts_cov"):
        return True
    if op_name in ("safe_div", "ts_beta"):
        return target_dim in (Dimension.RATIO, Dimension.COMPOSITE)
    if op_name in ("ts_pct_chg", "rel_diff"):
        return target_dim == Dimension.RETURN
    if op_name in (
        "bar_pos",
        "safe_log1p",
        "ts_rank",
        "ts_zscore",
        "ts_corr",
        "ts_skew",
        "ts_argmax",
        "ts_argmin",
        "cs_rank",
        "cs_zscore",
    ):
        return target_dim == Dimension.RATIO
    return False


def _sample_child_dims(op_name: str, target_dim: Dimension | None, rng: random.Random) -> list[Dimension]:
    spec = OPERATOR_SPECS[op_name]
    k = _data_arity(spec)
    if op_name in ("add", "sub"):
        shared = target_dim if (target_dim in _CONCRETE_DIMS) else rng.choice(_CONCRETE_DIMS)
        return [shared, shared]
    if op_name in (
        "neg",
        "abs",
        "signed_pow",
        "ts_mean",
        "ts_std",
        "ts_sum",
        "ts_min",
        "ts_max",
        "ts_delta",
        "ts_lag",
        "ts_decay_linear",
        "ts_median",
        "ts_slope",
        "ts_ema",
    ):
        d = target_dim if (target_dim in _CONCRETE_DIMS) else rng.choice(_CONCRETE_DIMS)
        return [d]
    if op_name == "ts_pct_chg":
        return [rng.choice(_POS_DIMS)]
    if op_name == "rel_diff":
        d = rng.choice(_POS_DIMS)
        return [d, d]
    if op_name == "bar_pos":
        d = rng.choice(_CONCRETE_DIMS)
        return [d, d, d]
    if op_name == "mask_pos":
        d = target_dim if (target_dim in _CONCRETE_DIMS) else rng.choice(_CONCRETE_DIMS)
        return [rng.choice(_CONCRETE_DIMS), d]
    if op_name == "cs_neutralize":
        d = target_dim if (target_dim in _CONCRETE_DIMS) else rng.choice(_CONCRETE_DIMS)
        return [d, rng.choice(_CONCRETE_DIMS)]
    if op_name == "mul":
        if target_dim in (Dimension.RATIO, Dimension.RETURN) and rng.random() < 0.6:
            return [target_dim, target_dim]
        return [rng.choice(_CONCRETE_DIMS), rng.choice(_CONCRETE_DIMS)]
    if op_name in ("safe_div", "ts_beta"):
        if target_dim == Dimension.RATIO or (target_dim is None and rng.random() < 0.65):
            if rng.random() < 0.35:
                return [rng.choice(_RATIO_RET_DIMS), rng.choice(_RATIO_RET_DIMS)]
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
    try:
        node = simplify_ast(parse_dsl(expr, allow_min_k=bool(allow_min_k)))
        node = parse_dsl(format_dsl(node), allow_min_k=bool(allow_min_k))
    except ValueError:
        return None
    if node.depth > int(max_depth) or node.size > int(max_nodes):
        return None
    if check_redundant_nesting(node) is not None:
        return None
    if check_factor_hygiene(node) is not None:
        return None
    return node


def _build_random_expr(
    rng: random.Random,
    *,
    target_dim: Dimension | None,
    depth_budget: int,
    method: str,
    allow_min_k: bool,
    allowed_fields: Sequence[str] | None = None,
) -> str:
    if depth_budget <= 1:
        return _pick_terminal(rng, target_dim, allow_min_k=allow_min_k, allowed_fields=allowed_fields)

    # grow 模式下允许提前收敛为叶节点（原始日频列或 intra_* 算子）
    if method == "grow" and depth_budget <= 3 and rng.random() < 0.30:
        return _pick_terminal(rng, target_dim, allow_min_k=allow_min_k, allowed_fields=allowed_fields)

    cand_ops = [name for name in OPERATOR_SPECS if name not in _GP_EXCLUDED_OPS and _op_can_produce_dim(name, target_dim)]
    if not cand_ops:
        cand_ops = [
            name
            for name, spec in OPERATOR_SPECS.items()
            if name not in _GP_EXCLUDED_OPS and spec.category != "intra"
        ]

    op_name = rng.choice(cand_ops)
    spec = OPERATOR_SPECS[op_name]
    if op_name == "bar_pos" and rng.random() < 0.60:
        return "bar_pos(adj_close, adj_high, adj_low)"

    child_dims = _sample_child_dims(op_name, target_dim, rng)
    child_exprs: list[str] = []
    for idx, cdim in enumerate(child_dims):
        if idx == 0 and op_name == "mask_pos":
            sub = _sample_signed_cond_expr(rng, allow_min_k=allow_min_k, allowed_fields=allowed_fields)
        else:
            sub = _build_random_expr(
                rng,
                target_dim=cdim,
                depth_budget=depth_budget - 1,
                method=method,
                allow_min_k=allow_min_k,
                allowed_fields=allowed_fields,
            )
        if idx == 1 and op_name in ("sub", "safe_div", "ts_corr", "ts_cov", "ts_beta", "cs_neutralize", "rel_diff") and sub == child_exprs[0]:
            alt = _build_random_expr(
                rng,
                target_dim=cdim,
                depth_budget=max(1, depth_budget - 1),
                method="grow",
                allow_min_k=allow_min_k,
                allowed_fields=allowed_fields,
            )
            if alt != child_exprs[0]:
                sub = alt
        if idx == 2 and op_name == "bar_pos" and sub == child_exprs[1]:
            alt = _build_random_expr(
                rng,
                target_dim=cdim,
                depth_budget=max(1, depth_budget - 1),
                method="grow",
                allow_min_k=allow_min_k,
                allowed_fields=allowed_fields,
            )
            if alt != child_exprs[1]:
                sub = alt
        child_exprs.append(sub)

    if spec.has_window:
        child_exprs.append(str(rng.choice(sorted(spec.window_choices))))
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
    allowed_fields: Sequence[str] | None = None,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_retries: int = 32,
) -> DSLNode:
    """使用类型安全 Ramped Half-and-Half 策略生成一棵合法的统一 DSL 公式树。"""
    if method not in ("grow", "full"):
        raise ValueError(f"Unsupported tree generation method={method!r}")
    if target_dim is None:
        target_dim = rng.choice(_RATIO_RET_DIMS)
    depth = int(target_depth if target_depth is not None else rng.randint(2, min(5, max_depth)))
    depth = max(1, min(depth, int(max_depth)))

    for _ in range(max_retries):
        raw_expr = _build_random_expr(
            rng,
            target_dim=target_dim,
            depth_budget=depth,
            method=method,
            allow_min_k=bool(allow_min_k),
            allowed_fields=allowed_fields,
        )
        node = _validate_candidate_expr(
            raw_expr,
            allow_min_k=bool(allow_min_k),
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        if node is not None:
            return node

    term = _pick_terminal(rng, target_dim, allow_min_k=bool(allow_min_k), allowed_fields=allowed_fields)
    w = rng.choice(sorted(ALLOWED_WINDOWS))
    for cand in (f"cs_rank(ts_mean({term}, {w}))", f"ts_mean({term}, {w})", term):
        node = _validate_candidate_expr(cand, allow_min_k=bool(allow_min_k), max_depth=max_depth, max_nodes=max_nodes)
        if node is not None:
            return node
    return parse_dsl(term, allow_min_k=bool(allow_min_k))


def list_data_paths(node: DSLNode, prefix: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], DSLNode]]:
    """收集 AST 中全部非纯常数、非枚举（`op` / `field`）节点及其下标路径。"""
    if node.kind in ("const", "enum"):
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
    rep_str = replacement if isinstance(replacement, str) else format_dsl(replacement)
    expr = _replace_expr_at_path(node, path, rep_str)
    return _validate_candidate_expr(
        expr,
        allow_min_k=bool(allow_min_k),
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
    """同量纲子树交叉（含跨频 `intra_*` 子树与日频子树自由交换）。"""
    paths_a = list_data_paths(parent_a)
    paths_b = list_data_paths(parent_b)
    if not paths_a or not paths_b:
        return None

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
            allow_min_k=bool(allow_min_k),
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
    mode: str = "all",
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> DSLNode | None:
    """统一参数变异：支持 `ts_*` 窗口、`signed_pow` 幂次、及 `intra_*` 的 `(sess, filt)` 参数切换。"""
    if mode not in ("all", "intra", "window"):
        raise ValueError(f"Unsupported mutate_param mode={mode!r}; expected 'all', 'intra', or 'window'")
    param_paths: list[tuple[tuple[int, ...], DSLNode]] = []
    for path, sub in list_data_paths(node):
        if sub.kind == "op":
            spec = OPERATOR_SPECS[sub.name]
            if mode == "intra" and spec.has_intra_params:
                param_paths.append((path, sub))
            elif mode == "window" and (spec.has_window or spec.has_power):
                param_paths.append((path, sub))
            elif mode == "all" and (spec.has_window or spec.has_power or spec.has_intra_params):
                param_paths.append((path, sub))

    if not param_paths:
        return None
    rng.shuffle(param_paths)
    orig_expr = format_dsl(node)
    for path, sub in param_paths:
        spec = OPERATOR_SPECS[sub.name]
        if spec.has_intra_params:
            cur_sess = sub.args[0].name
            cur_filt = sub.args[1].name
            alts = [
                (s, f)
                for s in ALLOWED_SESSIONS
                for f in ALLOWED_FILTERS
                if (s, f) != (cur_sess, cur_filt)
                and (s == cur_sess or f == cur_filt)
                and is_valid_intra_call(sub.name, s, f)[0]
            ]
            if not alts:
                continue
            rng.shuffle(alts)
            for ns, nf in alts[:8]:
                cand = replace_at_path(
                    node,
                    path,
                    f"{sub.name}({ns}, {nf})",
                    allow_min_k=bool(allow_min_k),
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                )
                if cand is not None and format_dsl(cand) != orig_expr:
                    return cand
            continue

        if spec.has_window:
            cur_w = int(sub.args[-1].value)
            choices = [w for w in sorted(spec.window_choices) if w != cur_w]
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
            allow_min_k=bool(allow_min_k),
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        if cand is not None and format_dsl(cand) != orig_expr:
            return cand
    return None


def _same_signature_ops(op_name: str) -> list[str]:
    spec = OPERATOR_SPECS[op_name]
    if spec.has_intra_params:
        return [name for name in INTRA_OP_NAMES if name != op_name]
    arity = spec.arity
    has_w = spec.has_window
    has_p = spec.has_power
    w_choices = spec.window_choices
    return [
        name
        for name, other in OPERATOR_SPECS.items()
        if name != op_name
        and name not in _GP_EXCLUDED_OPS
        and other.category != "intra"
        and other.arity == arity
        and other.has_window == has_w
        and other.has_power == has_p
        and other.window_choices == w_choices
    ]


def mutate_operator_or_hoist(
    node: DSLNode,
    rng: random.Random,
    *,
    allow_min_k: bool = False,
    allowed_fields: Sequence[str] | None = None,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> tuple[DSLNode | None, str]:
    """算子/日内算子/字段替换、子树重生或 Hoist 剥壳提升变异。"""
    paths = list_data_paths(node)
    if not paths:
        return None, "op_mut"
    orig_expr = format_dsl(node)

    # Hoist 剥壳：可把 ts_*(intra_*(...), d) 剥成裸 intra_*(...)
    hoistable_ops = [(p, sub) for p, sub in paths if sub.kind == "op" and OPERATOR_SPECS[sub.name].category != "intra"]
    if hoistable_ops and (node.size >= 10 and rng.random() < 0.35 or node.size >= 5 and rng.random() < 0.25):
        rng.shuffle(hoistable_ops)
        for path, sub in hoistable_ops:
            k = _data_arity(OPERATOR_SPECS[sub.name])
            data_children = [sub.args[i] for i in range(k) if sub.args[i].kind not in ("const", "enum")]
            rng.shuffle(data_children)
            for ch in data_children:
                cand = replace_at_path(
                    node,
                    path,
                    ch,
                    allow_min_k=bool(allow_min_k),
                    max_depth=max_depth,
                    max_nodes=max_nodes,
                )
                if cand is not None and cand.size < node.size and format_dsl(cand) != orig_expr:
                    return cand, "hoist_mut"

    # 55% 概率做同签名算子/日内算子/终端替换，45% 做随机子树重生
    if rng.random() < 0.55:
        shuffled = list(paths)
        rng.shuffle(shuffled)
        for path, sub in shuffled:
            if sub.kind == "field":
                cands = [f for f in _allowed_field_names(sub.dim, allowed_fields=allowed_fields) if f != sub.name]
                if allow_min_k:
                    cands.extend(_allowed_intra_exprs(sub.dim))
                if not cands:
                    cands = [f for f in _allowed_field_names(None, allowed_fields=allowed_fields) if f != sub.name]
                rng.shuffle(cands)
                for rep in cands[:8]:
                    cand = replace_at_path(
                        node,
                        path,
                        rep,
                        allow_min_k=bool(allow_min_k),
                        max_depth=max_depth,
                        max_nodes=max_nodes,
                    )
                    if cand is not None and format_dsl(cand) != orig_expr:
                        return cand, "op_mut"
            elif OPERATOR_SPECS[sub.name].category == "intra":
                cur_sess = sub.args[0].name
                cur_filt = sub.args[1].name
                alt_ops = [op for op in INTRA_OP_NAMES if op != sub.name and is_valid_intra_call(op, cur_sess, cur_filt)[0]]
                rng.shuffle(alt_ops)
                for alt_op in alt_ops[:6]:
                    cand = replace_at_path(
                        node,
                        path,
                        f"{alt_op}({cur_sess}, {cur_filt})",
                        allow_min_k=bool(allow_min_k),
                        max_depth=max_depth,
                        max_nodes=max_nodes,
                    )
                    if cand is not None and format_dsl(cand) != orig_expr:
                        return cand, "op_mut"
                # 兜底：替换为其他合法 intra_* 或同量纲日频字段
                alt_terms = [t for t in _allowed_intra_exprs(sub.dim) if t != format_dsl(sub)]
                rng.shuffle(alt_terms)
                for rep in alt_terms[:6]:
                    cand = replace_at_path(
                        node,
                        path,
                        rep,
                        allow_min_k=bool(allow_min_k),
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
                        allow_min_k=bool(allow_min_k),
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
            allow_min_k=bool(allow_min_k),
            allowed_fields=allowed_fields,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
        cand = replace_at_path(
            node,
            path,
            new_sub,
            allow_min_k=bool(allow_min_k),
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
        allow_min_k=bool(allow_min_k),
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    if cand is not None and format_dsl(cand) != format_dsl(cur):
        return cand
    return None
