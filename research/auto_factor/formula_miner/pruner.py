"""公式 AST 语义化简、同构去重、逻辑家族识别与 TEDE 精英剪枝（Batch 2B）。

纯标准库实现。核心解决 LLM 因子挖掘中的三大退化问题：
1. 等价壳去重：识别 `cs_rank(neg(x)) == neg(cs_rank(x))` 与 `ts_mean(x, d) ~ ts_sum(x, d)`；
2. 窗口微调拦截：阻止通过“把 20 改成 10/40”或对已淘汰噪声加壳重复提交；
3. 方向反转豁免：当历史记录仅因 `sign_inverted` 淘汰时，放行模型去掉/翻转 `neg(...)` 的修正版；
4. TEDE 精英剪枝：对通过 `CORE` 的偏长公式尝试剪去冗余分支，若样本内效用不显著下降则用短公式替代。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from research.auto_factor.formula_miner.ast_guard import DSLNode, extract_required_fields, parse_dsl
from research.auto_factor.formula_miner.dsl import OPERATOR_SPECS, infer_op_dimension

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
    if node.kind == "field":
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
        "ts_delta",
        "ts_pct_chg",
        "ts_zscore",
        "ts_skew",
    }
)
_BILINEAR_NEG_OPS: frozenset[str] = frozenset({"mul", "safe_div", "ts_cov", "ts_corr"})


def _unwrap_neg(node: DSLNode) -> tuple[bool, DSLNode]:
    if node.kind == "op" and node.name == "neg":
        return True, node.args[0]
    return False, node


def simplify_ast(node: DSLNode) -> DSLNode:
    """对 DSL 公式树执行等价代数化简（双重取反/绝对值、线性负号穿透与最大最小值对偶）。"""
    if node.kind != "op":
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
        if first.name in ("abs", "neg"):
            return _make_op("abs", (first.args[0],))

    if op == "ts_std" and first.kind == "op" and first.name == "neg":
        return _make_op("ts_std", (first.args[0], children[1]))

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
    """生成内部子树的尺度不变骨架串（合并 ts_sum/ts_mean、排序交换律算子）。"""
    if node.kind == "field":
        return node.name
    if node.kind == "const":
        return "C"

    op = node.name
    if op == "neg" and node.args[0].kind == "op" and node.args[0].name == "sub":
        a, b = node.args[0].args
        op = "sub"
        raw_args: Sequence[DSLNode] = (b, a)
    else:
        raw_args = node.args

    spec = OPERATOR_SPECS[op]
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
        cand_node = simplify_ast(parse_dsl(expr, allow_min_k=allow_min_k))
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
                # 历史记录因正负号猜反淘汰：若新公式仅做符号翻转则放行，其余变体拦截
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
    """按底层数据依赖与算子特征将因子归入 5 大经济学逻辑家族之一。"""
    node = parse_dsl(expr_or_node, allow_min_k=allow_min_k) if isinstance(expr_or_node, str) else expr_or_node
    fields = extract_required_fields(node)
    has_vol = bool(fields & {"volume", "amount", "amt_ma20"})
    has_price_or_ret = bool(
        fields
        & {
            "ret_1d",
            "overnight_ret",
            "intraday_ret",
            "clv",
            "adj_open",
            "adj_high",
            "adj_low",
            "adj_close",
        }
    )
    if has_vol and has_price_or_ret:
        return "volume_price"
    if fields & {"overnight_ret", "intraday_ret", "clv", "adj_open", "intra_vwap_bias", "open30_amt_ratio", "close30_amt_ratio"}:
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
    if (ops & {"ts_std", "ts_skew", "ts_max", "ts_min"}) or (fields & {"adj_high", "adj_low", "intra_ret_vol"}):
        return "volatility_tail"
    return "reversal_trend"


def generate_tede_pruned_candidates(
    expr: str,
    *,
    allow_min_k: bool = False,
    min_size: int = 8,
    max_candidates: int = 3,
) -> list[str]:
    """为偏长高分因子生成结构更简单的合法候选子表达式，供 TEDE 精英精简检验。"""
    try:
        root = simplify_ast(parse_dsl(expr, allow_min_k=allow_min_k))
    except ValueError:
        return []

    if root.size < int(min_size):
        return []

    raw_candidates: list[str] = []

    def _emit_subtrees(cur: DSLNode, wrap: Any) -> None:
        if cur.kind != "op":
            return
        op = cur.name
        if op in ("cs_rank", "cs_zscore", "safe_log1p", "signed_pow", "abs"):
            inner = cur.args[0]
            if inner.kind == "op" and extract_required_fields(inner):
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

        if op in ("ts_mean", "ts_ema", "ts_decay_linear", "ts_sum"):
            inner = cur.args[0]
            if inner.kind == "op" and extract_required_fields(inner):
                raw_candidates.append(wrap(format_dsl(inner)))
            wnd_str = format_dsl(cur.args[1])
            _emit_subtrees(inner, lambda s, w=wrap, o=op, ws=wnd_str: w(f"{o}({s}, {ws})"))
            return

        if op in ("add", "sub", "mul", "safe_div"):
            left, right = cur.args[0], cur.args[1]
            for branch in (left, right):
                if branch.kind != "const" and extract_required_fields(branch):
                    raw_candidates.append(wrap(format_dsl(branch)))
            l_str, r_str = format_dsl(left), format_dsl(right)
            _emit_subtrees(left, lambda s, w=wrap, o=op, rs=r_str: w(f"{o}({s}, {rs})"))
            _emit_subtrees(right, lambda s, w=wrap, o=op, ls=l_str: w(f"{o}({ls}, {s})"))

    _emit_subtrees(root, lambda s: s)

    root_sem = semantic_key(root, normalize_windows=False, strip_outer_sign=False)
    best_by_sem: dict[str, tuple[int, str]] = {}
    for cand in raw_candidates:
        try:
            cnode = simplify_ast(parse_dsl(cand, allow_min_k=allow_min_k))
        except ValueError:
            continue
        if cnode.size >= root.size:
            continue
        sem = semantic_key(cnode, normalize_windows=False, strip_outer_sign=False)
        if sem == root_sem:
            continue
        canon = format_dsl(cnode)
        score = (cnode.size, canon)
        prev = best_by_sem.get(sem)
        if prev is None or (cnode.size, len(canon)) < (prev[0], len(prev[1])):
            best_by_sem[sem] = score

    # 优先尝试节点最少、结构最精简的合法剪枝公式
    valid = sorted(best_by_sem.values(), key=lambda item: (item[0], len(item[1])))
    return [item[1] for item in valid[: int(max_candidates)]]
