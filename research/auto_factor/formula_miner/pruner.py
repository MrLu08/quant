"""统一公式 AST 语义化简、同构去重、逻辑家族识别与 TEDE 精英剪枝。

纯标准库实现，跨平台通用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from research.auto_factor.formula_miner.ast_guard import (
    DSLNode,
    check_factor_hygiene,
    check_redundant_nesting,
    extract_intra_calls,
    extract_required_fields,
    has_data_source,
    parse_dsl,
)
from research.auto_factor.formula_miner.dsl import FIELD_SPECS, OPERATOR_SPECS, infer_op_dimension

ECONOMIC_FAMILIES: tuple[str, ...] = (
    "reversal_trend",
    "volatility_tail",
    "liquidity_volume",
    "volume_price",
    "intraday_overnight",
)


@dataclass(frozen=True)
class SemanticDupResult:
    """语义查重结果。"""

    is_dup: bool
    reason: str
    matched_expr: str | None = None


def format_dsl(node: DSLNode) -> str:
    """将 DSLNode 还原为标准公式文本。"""
    if node.kind in ("field", "enum"):
        return node.name
    if node.kind == "const":
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return str(node.value)
        if isinstance(node.value, float) and node.value.is_integer() and "." not in node.name:
            return str(int(node.value))
        return str(node.name)
    arg_str = ", ".join(format_dsl(c) for c in node.args)
    return f"{node.name}({arg_str})"


def _make_op(name: str, args: Sequence[DSLNode]) -> DSLNode:
    arg_tuple = tuple(args)
    dim = infer_op_dimension(name, [c.dim for c in arg_tuple])
    depth = 1 + max(c.depth for c in arg_tuple)
    size = 1 + sum(c.size for c in arg_tuple)
    return DSLNode(kind="op", name=name, args=arg_tuple, dim=dim, depth=depth, size=size)


_UNARY_ODD_OPS: frozenset[str] = frozenset(
    {
        "safe_log1p",
        "signed_pow",
        "cs_zscore",
        "ts_mean",
        "ts_sum",
        "ts_ema",
        "ts_decay_linear",
        "ts_median",
        "ts_slope",
        "ts_lag",
        "ts_delta",
        "ts_pct_chg",
        "ts_zscore",
        "ts_skew",
    }
)
_BILINEAR_NEG_OPS: frozenset[str] = frozenset({"mul", "safe_div", "ts_cov", "ts_corr", "ts_beta"})
_NONNEG_OPS: frozenset[str] = frozenset(
    {
        "abs",
        "ts_std",
        "ts_rank",
        "cs_rank",
        "ts_argmax",
        "ts_argmin",
        "intra_amt_ratio",
        "intra_ret_vol",
        "intra_down_vol_ratio",
        "intra_price_pos",
    }
)


def _unwrap_neg(node: DSLNode) -> tuple[bool, DSLNode]:
    if node.kind == "op" and node.name == "neg":
        return True, node.args[0]
    return False, node


def simplify_ast(node: DSLNode) -> DSLNode:
    """对 DSL 公式树执行等价代数化简（双重取反/绝对值、线性负号穿透与最大最小值对偶）。"""
    if node.kind != "op":
        return node
    if OPERATOR_SPECS[node.name].category == "intra":
        return node

    children = [simplify_ast(c) for c in node.args]
    op = node.name
    first = children[0]

    if op == "neg" and first.kind == "op":
        if first.name == "neg":
            return first.args[0]
        if first.name == "sub":
            return _make_op("sub", (first.args[1], first.args[0]))

    if op == "abs" and first.kind == "op":
        if first.name == "neg":
            return simplify_ast(_make_op("abs", (first.args[0],)))
        if first.name in _NONNEG_OPS:
            return first

    if op == "ts_std" and first.kind == "op" and first.name == "neg":
        return _make_op("ts_std", (first.args[0], children[1]))

    if op == "cs_neutralize":
        l_neg, y0 = _unwrap_neg(children[0])
        r_neg, x0 = _unwrap_neg(children[1])
        if l_neg:
            return simplify_ast(_make_op("neg", (_make_op("cs_neutralize", (y0, x0)),)))
        if r_neg:
            return _make_op("cs_neutralize", (y0, x0))

    if op == "mask_pos":
        r_neg, x0 = _unwrap_neg(children[1])
        if r_neg:
            return simplify_ast(_make_op("neg", (_make_op("mask_pos", (children[0], x0)),)))

    if op in _UNARY_ODD_OPS and first.kind == "op" and first.name == "neg":
        return simplify_ast(_make_op("neg", (_make_op(op, (first.args[0], *children[1:])),)))

    if op in ("ts_max", "ts_min") and first.kind == "op" and first.name == "neg":
        dual = "ts_min" if op == "ts_max" else "ts_max"
        return simplify_ast(_make_op("neg", (_make_op(dual, (first.args[0], children[1])),)))

    if op in _BILINEAR_NEG_OPS:
        l_neg, a0 = _unwrap_neg(children[0])
        r_neg, b0 = _unwrap_neg(children[1])
        if l_neg and r_neg:
            return simplify_ast(_make_op(op, (a0, b0, *children[2:])))
        if l_neg or r_neg:
            return simplify_ast(_make_op("neg", (_make_op(op, (a0, b0, *children[2:])),)))

    if op == "add":
        l_neg, a0 = _unwrap_neg(children[0])
        r_neg, b0 = _unwrap_neg(children[1])
        if l_neg and r_neg:
            return simplify_ast(_make_op("neg", (_make_op("add", (a0, b0)),)))
        if l_neg:
            return simplify_ast(_make_op("sub", (b0, a0)))
        if r_neg:
            return simplify_ast(_make_op("sub", (a0, b0)))

    if op == "sub":
        l_neg, a0 = _unwrap_neg(children[0])
        r_neg, b0 = _unwrap_neg(children[1])
        if l_neg and r_neg:
            return simplify_ast(_make_op("sub", (b0, a0)))
        if l_neg:
            return simplify_ast(_make_op("neg", (_make_op("add", (a0, b0)),)))
        if r_neg:
            return simplify_ast(_make_op("add", (a0, b0)))

    if op == "cs_rank" and first.kind == "op" and first.name in ("cs_rank", "cs_zscore"):
        return _make_op("cs_rank", (first.args[0],))

    if op == "cs_zscore" and first.kind == "op" and first.name == "cs_zscore":
        return _make_op("cs_zscore", (first.args[0],))

    return _make_op(op, children)


def _core_semantic_str(node: DSLNode, *, normalize_windows: bool) -> str:
    """生成内部子树的尺度不变骨架串（合并 ts_sum/ts_mean、排序交换律算子、保留 `intra_*` 精确参数）。"""
    if node.kind in ("field", "enum"):
        return node.name
    if node.kind == "const":
        return "C"

    op = node.name
    spec = OPERATOR_SPECS[op]
    if spec.category == "intra":
        return f"{op}({node.args[0].name},{node.args[1].name})"

    if op == "neg" and node.args[0].kind == "op" and node.args[0].name == "sub":
        a, b = node.args[0].args
        op = "sub"
        spec = OPERATOR_SPECS[op]
        raw_args: Sequence[DSLNode] = (b, a)
    else:
        raw_args = node.args

    data_count = spec.arity - (1 if (spec.has_window or spec.has_power) else 0)
    data_parts = [_core_semantic_str(c, normalize_windows=normalize_windows) for c in raw_args[:data_count]]
    if spec.commutative:
        data_parts.sort()

    suffix: list[str] = []
    if spec.has_window:
        suffix.append("W" if normalize_windows else format_dsl(raw_args[-1]))
    elif spec.has_power:
        suffix.append("P" if normalize_windows else format_dsl(raw_args[-1]))

    canonical_op = "ts_agg" if op in ("ts_mean", "ts_sum") else op
    return f"{canonical_op}({','.join([*data_parts, *suffix])})"


def _peel_monotone_shell(node: DSLNode) -> tuple[int, DSLNode]:
    """剥离最外层严格保序/保号变换并追踪符号（如 cs_rank(neg(x)) -> (-1, x)）。"""
    sign = 1
    cur = simplify_ast(node)
    while cur.kind == "op":
        if cur.name == "neg":
            sign *= -1
            cur = cur.args[0]
        elif cur.name in ("cs_rank", "cs_zscore", "safe_log1p", "signed_pow"):
            cur = cur.args[0]
        else:
            break
    if sign < 0 and cur.kind == "op" and cur.name == "sub":
        sign = 1
        cur = _make_op("sub", (cur.args[1], cur.args[0]))
    return sign, cur


def semantic_key(
    node: DSLNode,
    *,
    normalize_windows: bool = False,
    strip_outer_sign: bool = False,
) -> str:
    """计算横截面排序语义指纹，识别外壳调换与尺度等价公式。"""
    sign, core = _peel_monotone_shell(node)
    body = _core_semantic_str(core, normalize_windows=normalize_windows)
    if strip_outer_sign:
        return body
    prefix = "+:" if sign > 0 else "-:"
    return f"{prefix}{body}"


def is_sign_inverted_record(record: Mapping[str, Any]) -> bool:
    """判断历史记录是否因方向猜反而淘汰（允许下一轮反转符号重测）。"""
    metrics = record.get("metrics") or {}
    if bool(metrics.get("sign_inverted")):
        return True
    for fr in record.get("fail_reasons") or ():
        if "sign_inverted" in str(fr):
            return True
    return False


def check_semantic_duplicate(
    expr: str,
    existing_records: Sequence[Mapping[str, Any]],
    *,
    allow_min_k: bool = False,
) -> SemanticDupResult:
    """比对历史候选池执行语义查重（含单调壳等价、窗口变体拦截与方向纠错豁免）。"""
    try:
        cand_node = simplify_ast(parse_dsl(expr, allow_min_k=bool(allow_min_k)))
    except ValueError:
        return SemanticDupResult(is_dup=False, reason="parse_deferred")

    cand_exact = semantic_key(cand_node, normalize_windows=False, strip_outer_sign=False)
    cand_exact_nosign = semantic_key(cand_node, normalize_windows=False, strip_outer_sign=True)
    cand_win_sign = semantic_key(cand_node, normalize_windows=True, strip_outer_sign=False)
    cand_win_nosign = semantic_key(cand_node, normalize_windows=True, strip_outer_sign=True)

    for rec in existing_records:
        raw_refs: list[str] = []
        primary_expr = str(rec.get("expr") or "").strip()
        if primary_expr:
            raw_refs.append(primary_expr)
        tede_orig = str((rec.get("metrics") or {}).get("tede_pruned_from") or "").strip()
        if tede_orig and tede_orig not in raw_refs:
            raw_refs.append(tede_orig)

        for ref_expr in raw_refs:
            try:
                ref_node = simplify_ast(parse_dsl(ref_expr, allow_min_k=True))
            except ValueError:
                continue

            ref_exact = semantic_key(ref_node, normalize_windows=False, strip_outer_sign=False)
            ref_exact_nosign = semantic_key(ref_node, normalize_windows=False, strip_outer_sign=True)
            ref_win_sign = semantic_key(ref_node, normalize_windows=True, strip_outer_sign=False)
            ref_win_nosign = semantic_key(ref_node, normalize_windows=True, strip_outer_sign=True)

            if cand_exact == ref_exact:
                return SemanticDupResult(
                    is_dup=True,
                    reason=f"Semantic duplicate of {ref_expr!r}",
                    matched_expr=ref_expr,
                )

            if rec.get("passed"):
                if cand_win_nosign == ref_win_nosign:
                    return SemanticDupResult(
                        is_dup=True,
                        reason=f"Window/sign variant of accepted {ref_expr!r}",
                        matched_expr=ref_expr,
                    )
                continue

            if is_sign_inverted_record(rec):
                if cand_exact_nosign == ref_exact_nosign:
                    continue
                if cand_win_nosign == ref_win_nosign and cand_win_sign == ref_win_sign:
                    return SemanticDupResult(
                        is_dup=True,
                        reason=f"Same-sign window variant of sign-inverted {ref_expr!r}",
                        matched_expr=ref_expr,
                    )
                continue

            metrics = rec.get("metrics") or {}
            has_eval_ic = ("o2o_rank_ic" in metrics) or ("mean_rank_ic" in metrics)
            raw_ic = abs(float(metrics.get("o2o_rank_ic", metrics.get("mean_rank_ic", 0.0)) or 0.0))
            if cand_win_sign == ref_win_sign:
                return SemanticDupResult(
                    is_dup=True,
                    reason=f"Window variant of failed {ref_expr!r}",
                    matched_expr=ref_expr,
                )
            if has_eval_ic and cand_win_nosign == ref_win_nosign and raw_ic < 0.010:
                return SemanticDupResult(
                    is_dup=True,
                    reason=f"Sign/window variant of near-zero failed {ref_expr!r}",
                    matched_expr=ref_expr,
                )

    return SemanticDupResult(is_dup=False, reason="ok")


def classify_factor_family(expr_or_node: str | DSLNode, *, allow_min_k: bool = True) -> str:
    """按原始字段、`intra_*` 算子标签与过滤特征将因子归入 5 大经济学逻辑家族之一。"""
    node = parse_dsl(expr_or_node, allow_min_k=bool(allow_min_k)) if isinstance(expr_or_node, str) else expr_or_node
    fields = extract_required_fields(node)
    intra_calls = extract_intra_calls(node)
    tags: set[str] = {FIELD_SPECS[f].family_tag for f in fields if f in FIELD_SPECS}
    for op_name, _sess, filt in intra_calls:
        ftag = OPERATOR_SPECS[op_name].family_tag
        if ftag:
            tags.add(ftag)
        if filt in ("big_amt_15", "small_amt_05"):
            tags.add("volume_price")

    has_vol = "liquidity" in tags
    has_price_or_ret = bool(tags & {"price_ret", "range_vol", "intraday_price"})
    if (has_vol and has_price_or_ret) or ("volume_price" in tags):
        return "volume_price"
    if tags & {"intraday_price", "intraday_flow"}:
        return "intraday_overnight"
    if has_vol:
        return "liquidity_volume"

    ops: set[str] = set()

    def _collect_ops(cur: DSLNode) -> None:
        if cur.kind == "op":
            ops.add(cur.name)
        for ch in cur.args:
            _collect_ops(ch)

    _collect_ops(node)
    if (ops & {"ts_std", "ts_skew", "ts_max", "ts_min"}) or (tags & {"range_vol", "vol_tail"}):
        return "volatility_tail"
    return "reversal_trend"


def generate_tede_pruned_candidates(
    expr: str,
    *,
    allow_min_k: bool = False,
    min_size: int = 8,
    max_candidates: int = 3,
) -> list[str]:
    """为偏长高分因子生成结构更简单的合法候选子表达式（支持将 `ts_*(intra_*(...), d)` 剪为裸 `intra_*`）。"""
    try:
        root = simplify_ast(parse_dsl(expr, allow_min_k=bool(allow_min_k)))
    except ValueError:
        return []

    if root.size < int(min_size):
        return []

    raw_candidates: list[str] = []

    def _emit_subtrees(cur: DSLNode, wrap: Any) -> None:
        if cur.kind != "op":
            return
        op = cur.name
        if OPERATOR_SPECS[op].category == "intra":
            return

        if op in ("cs_rank", "cs_zscore", "safe_log1p", "signed_pow", "abs"):
            inner = cur.args[0]
            if inner.kind == "op" and has_data_source(inner):
                raw_candidates.append(wrap(format_dsl(inner)))
            extra = ", ".join(format_dsl(a) for a in cur.args[1:])
            if extra:
                _emit_subtrees(inner, lambda s, w=wrap, o=op, ex=extra: w(f"{o}({s}, {ex})"))
            else:
                _emit_subtrees(inner, lambda s, w=wrap, o=op: w(f"{o}({s})"))
            return

        if op == "neg":
            _emit_subtrees(cur.args[0], lambda s, w=wrap: w(f"neg({s})"))
            return

        if op in ("ts_mean", "ts_ema", "ts_decay_linear", "ts_sum", "ts_median", "ts_slope", "ts_lag"):
            inner = cur.args[0]
            if inner.kind == "op" and has_data_source(inner):
                raw_candidates.append(wrap(format_dsl(inner)))
            wnd_str = format_dsl(cur.args[1])
            _emit_subtrees(inner, lambda s, w=wrap, o=op, ws=wnd_str: w(f"{o}({s}, {ws})"))
            return

        if op == "cs_neutralize":
            y_node, x_node = cur.args[0], cur.args[1]
            if y_node.kind != "const" and has_data_source(y_node):
                raw_candidates.append(wrap(format_dsl(y_node)))
            x_str = format_dsl(x_node)
            _emit_subtrees(y_node, lambda s, w=wrap, xs=x_str: w(f"cs_neutralize({s}, {xs})"))
            return

        if op == "mask_pos":
            c_node, x_node = cur.args[0], cur.args[1]
            if x_node.kind != "const" and has_data_source(x_node):
                raw_candidates.append(wrap(format_dsl(x_node)))
            c_str = format_dsl(c_node)
            _emit_subtrees(x_node, lambda s, w=wrap, cs=c_str: w(f"mask_pos({cs}, {s})"))
            return

        if op in ("add", "sub", "mul", "safe_div"):
            left, right = cur.args[0], cur.args[1]
            for branch in (left, right):
                if branch.kind != "const" and has_data_source(branch):
                    raw_candidates.append(wrap(format_dsl(branch)))
            l_str, r_str = format_dsl(left), format_dsl(right)
            _emit_subtrees(left, lambda s, w=wrap, o=op, rs=r_str: w(f"{o}({s}, {rs})"))
            _emit_subtrees(right, lambda s, w=wrap, o=op, ls=l_str: w(f"{o}({ls}, {s})"))

    _emit_subtrees(root, lambda s: s)

    root_sem = semantic_key(root, normalize_windows=False, strip_outer_sign=False)
    best_by_sem: dict[str, tuple[int, str]] = {}
    for cand in raw_candidates:
        try:
            cnode = simplify_ast(parse_dsl(cand, allow_min_k=bool(allow_min_k)))
            cnode = parse_dsl(format_dsl(cnode), allow_min_k=bool(allow_min_k))
        except ValueError:
            continue
        if cnode.size >= root.size:
            continue
        if check_redundant_nesting(cnode) is not None or check_factor_hygiene(cnode) is not None:
            continue
        sem = semantic_key(cnode, normalize_windows=False, strip_outer_sign=False)
        if sem == root_sem:
            continue
        canon = format_dsl(cnode)
        score = (cnode.size, canon)
        prev = best_by_sem.get(sem)
        if prev is None or (cnode.size, len(canon)) < (prev[0], len(prev[1])):
            best_by_sem[sem] = score

    valid = sorted(best_by_sem.values(), key=lambda item: (item[0], len(item[1])))
    return [item[1] for item in valid[: int(max_candidates)]]
