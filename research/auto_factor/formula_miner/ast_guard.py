"""统一 DSL 公式抽象语法树（AST）解析、四道静态拦截与骨架相似度查重。

纯标准库实现，无任何第三方依赖。静态检查：
1. 白名单校验（10 原始日频列、42 统一算子、窗口/幂次/日内离散枚举，严禁 fwd_ret_*）；
2. 复杂度封顶（默认树深 <= 7、总节点数 <= 20）；
3. 量纲一致、退化冗余、单参数常数误用与防同算子直接双层嵌套；
4. 结构骨架 Jaccard 查重（窗口/幂次归一化，保留 `intra_*` 精确 `(sess, filt)` 语义）。
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from research.auto_factor.formula_miner.dsl import (
    ALLOWED_POWERS,
    FIELD_SPECS,
    FORBIDDEN_FIELDS,
    OPERATOR_SPECS,
    Dimension,
    infer_op_dimension,
    is_valid_intra_call,
)


@dataclass(frozen=True)
class DSLNode:
    """已校验语义与量纲的公式 AST 节点。"""

    kind: str  # "op" | "field" | "const" | "enum"
    name: str  # 算子名、字段名、常数字符串或日内枚举名
    args: tuple["DSLNode", ...] = ()
    value: int | float | str | None = None
    dim: Dimension = Dimension.ANY
    depth: int = 1
    size: int = 1


@dataclass(frozen=True)
class GuardResult:
    """AST 静态检查结果。"""

    ok: bool
    expr: str
    reason: str
    node: DSLNode | None = None
    depth: int = 0
    size: int = 0
    max_similarity: float = 0.0
    most_similar_expr: str | None = None


def _parse_numeric_const(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = node.value
        if not math.isfinite(float(val)):
            raise ValueError("Non-finite numeric constant is not allowed")
        return val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _parse_numeric_const(node.operand)
        return -inner
    raise ValueError(f"Expected numeric constant, got {ast.dump(node)}")


def _build_dsl_node(node: ast.AST, allow_min_k: bool) -> DSLNode:
    if isinstance(node, ast.Name):
        fname = node.id
        if fname in FORBIDDEN_FIELDS:
            raise ValueError(f"Forbidden lookahead field '{fname}' cannot be used")
        spec = FIELD_SPECS.get(fname)
        if spec is None:
            raise ValueError(f"Unknown field '{fname}'")
        return DSLNode(kind="field", name=fname, dim=spec.dim, depth=1, size=1)

    if isinstance(node, (ast.Constant, ast.UnaryOp)):
        val = _parse_numeric_const(node)
        return DSLNode(kind="const", name=str(val), value=val, dim=Dimension.SCALAR, depth=1, size=1)

    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in DSL calls")
        if not isinstance(node.func, ast.Name):
            raise ValueError(f"Only simple operator calls are allowed, got {ast.dump(node.func)}")
        op_name = node.func.id
        spec = OPERATOR_SPECS.get(op_name)
        if spec is None:
            raise ValueError(f"Unknown operator '{op_name}'")
        if len(node.args) != spec.arity:
            raise ValueError(f"Operator '{op_name}' expects {spec.arity} args, got {len(node.args)}")

        # 日内降频算子：两个参数必须为合法离散裸标识符 (sess, filt)
        if spec.category == "intra":
            if not allow_min_k:
                raise ValueError(f"Operator '{op_name}' requires allow_min_k=True")
            raw_sess, raw_filt = node.args
            if not isinstance(raw_sess, ast.Name) or not isinstance(raw_filt, ast.Name):
                raise ValueError(
                    f"Operator '{op_name}' expects bare identifier args (sess, filt)"
                )
            sess_name = raw_sess.id
            filt_name = raw_filt.id
            ok, reason = is_valid_intra_call(op_name, sess_name, filt_name)
            if not ok:
                raise ValueError(reason)
            sess_node = DSLNode(kind="enum", name=sess_name, value=sess_name, dim=Dimension.SCALAR, depth=1, size=1)
            filt_node = DSLNode(kind="enum", name=filt_name, value=filt_name, dim=Dimension.SCALAR, depth=1, size=1)
            out_dim = infer_op_dimension(op_name, [sess_node.dim, filt_node.dim])
            return DSLNode(
                kind="op",
                name=op_name,
                args=(sess_node, filt_node),
                dim=out_dim,
                depth=2,
                size=3,
            )

        children: list[DSLNode] = []
        data_arg_count = spec.arity - (1 if (spec.has_window or spec.has_power) else 0)
        for idx, raw_arg in enumerate(node.args):
            if idx >= data_arg_count:
                val = _parse_numeric_const(raw_arg)
                if spec.has_window:
                    allowed_w = spec.window_choices
                    if not isinstance(val, int) or isinstance(val, bool) or val not in allowed_w:
                        raise ValueError(
                            f"Operator '{op_name}' window must be an integer in {sorted(allowed_w)}, got {val!r}"
                        )
                    children.append(DSLNode(kind="const", name=str(val), value=int(val), dim=Dimension.SCALAR))
                elif spec.has_power:
                    fval = float(val)
                    if fval not in ALLOWED_POWERS:
                        raise ValueError(
                            f"Operator '{op_name}' power must be in {sorted(ALLOWED_POWERS)}, got {val!r}"
                        )
                    children.append(DSLNode(kind="const", name=str(fval), value=fval, dim=Dimension.SCALAR))
            else:
                children.append(_build_dsl_node(raw_arg, allow_min_k=allow_min_k))

        data_children = children[:data_arg_count]
        if all(c.kind == "const" for c in data_children):
            raise ValueError(f"Operator '{op_name}' cannot take constant-only data inputs")

        # 常数项误用静态拦截（参考 TEDE 常数项误用拦截规则）
        if spec.category in ("ts", "cs") or op_name in ("rel_diff", "bar_pos", "mask_pos"):
            if any(c.kind == "const" for c in data_children):
                raise ValueError(
                    f"Operator '{op_name}' forbids numeric constants as data inputs"
                )

        _check_degenerate_redundancy(op_name, data_children)
        out_dim = infer_op_dimension(op_name, [c.dim for c in children])
        depth = 1 + max(c.depth for c in children)
        size = 1 + sum(c.size for c in children)
        return DSLNode(
            kind="op",
            name=op_name,
            args=tuple(children),
            dim=out_dim,
            depth=depth,
            size=size,
        )

    raise ValueError(f"Unsupported DSL syntax: {ast.dump(node)}")


_SCALE_PRESERVING_OPS: frozenset[str] = frozenset(
    {"neg", "abs", "ts_mean", "ts_ema", "ts_median", "ts_decay_linear", "ts_lag"}
)


def _cs_scale_kind(node: DSLNode) -> str | None:
    if node.kind == "const":
        return "const"
    if node.kind != "op":
        return None
    if node.name in ("cs_rank", "ts_rank"):
        return "rank"
    if node.name in ("cs_zscore", "ts_zscore"):
        return "zscore"
    if node.name in _SCALE_PRESERVING_OPS:
        return _cs_scale_kind(node.args[0])
    if node.name in ("add", "sub"):
        lk, rk = _cs_scale_kind(node.args[0]), _cs_scale_kind(node.args[1])
        if lk == "const":
            return rk
        if rk == "const":
            return lk
        if lk == rk:
            return lk
    return None


def _has_cs_standardize(node: DSLNode) -> bool:
    if node.kind != "op":
        return False
    if node.name in ("cs_rank", "cs_zscore"):
        return True
    if node.name in _SCALE_PRESERVING_OPS:
        return _has_cs_standardize(node.args[0])
    if node.name in ("add", "sub"):
        return _has_cs_standardize(node.args[0]) or _has_cs_standardize(node.args[1])
    return False


_NONNEG_LEAF_OPS: frozenset[str] = frozenset(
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
_SIGNED_PRODUCER_OPS: frozenset[str] = frozenset(
    {
        "sub",
        "ts_delta",
        "neg",
        "ts_slope",
        "ts_skew",
        "ts_zscore",
        "cs_zscore",
        "cs_neutralize",
        "rel_diff",
        "bar_pos",
        "ts_pct_chg",
        "ts_corr",
        "ts_cov",
        "ts_beta",
        "intra_ret",
        "intra_ret_skew",
        "intra_pv_corr",
        "intra_vwap_bias",
    }
)
_SIGN_PRESERVING_UNARY_OPS: frozenset[str] = frozenset(
    {
        "ts_mean",
        "ts_sum",
        "ts_min",
        "ts_max",
        "ts_lag",
        "ts_decay_linear",
        "ts_median",
        "ts_ema",
        "safe_log1p",
        "signed_pow",
    }
)


def _may_be_signed(node: DSLNode) -> bool:
    """递归判断表达式是否可能取零或负值（用于 ts_pct_chg 防穿零与 simplify_ast 往返一致）。"""
    if node.kind == "field":
        return False
    if node.kind == "const":
        return float(node.value or 0.0) <= 0.0
    if node.kind != "op":
        return True
    op = node.name
    if op in _NONNEG_LEAF_OPS:
        return False
    if op in _SIGNED_PRODUCER_OPS:
        return True
    if op in _SIGN_PRESERVING_UNARY_OPS:
        return _may_be_signed(node.args[0])
    if op == "mask_pos":
        return _may_be_signed(node.args[1])
    if op in ("add", "mul", "safe_div"):
        return any(_may_be_signed(c) for c in node.args[:2])
    return True


def _check_degenerate_redundancy(op_name: str, data_children: Sequence[DSLNode]) -> None:
    """拦截无意义嵌套、自反退化结构与跨尺度伪融合。"""
    if op_name == "cs_rank" and data_children[0].kind == "op" and data_children[0].name in ("cs_rank", "cs_zscore"):
        raise ValueError(f"Redundant cross-sectional nesting: {op_name}({data_children[0].name}(...))")
    if op_name == "cs_zscore" and data_children[0].kind == "op" and data_children[0].name == "cs_zscore":
        raise ValueError("Redundant cross-sectional nesting: cs_zscore(cs_zscore(...))")
    if op_name == "abs" and data_children[0].kind == "op" and data_children[0].name == "abs":
        raise ValueError("Redundant nesting: abs(abs(...))")
    if op_name == "neg" and data_children[0].kind == "op" and data_children[0].name == "neg":
        raise ValueError("Redundant nesting: neg(neg(...))")

    if op_name in ("sub", "safe_div", "ts_corr", "ts_cov", "ts_beta", "cs_neutralize", "rel_diff"):
        if canonical_skeleton(data_children[0]) == canonical_skeleton(data_children[1]):
            raise ValueError(f"Degenerate self-pair in '{op_name}' with identical operands")

    if op_name == "bar_pos":
        if canonical_skeleton(data_children[1]) == canonical_skeleton(data_children[2]):
            raise ValueError("Degenerate range in 'bar_pos' with identical hi and lo operands")

    if op_name in ("add", "sub"):
        a, b = data_children[0], data_children[1]
        if _has_cs_standardize(a) or _has_cs_standardize(b):
            ka, kb = _cs_scale_kind(a), _cs_scale_kind(b)
            if ka != "const" and kb != "const" and ka != kb:
                raise ValueError(
                    f"Scale mismatch in '{op_name}': cannot mix {ka or 'unscaled'} with {kb or 'unscaled'} "
                    "(standardize both operands with the same cs_rank/cs_zscore)"
                )

    if (
        op_name == "safe_div"
        and data_children[0].kind == "field"
        and data_children[0].name == "amount"
        and data_children[1].kind == "field"
        and data_children[1].name == "circ_mv"
    ):
        raise ValueError("Redundant ratio: safe_div(amount, circ_mv) equals turn/100; use 'turn' directly")

    if op_name == "ts_pct_chg" and _may_be_signed(data_children[0]):
        raise ValueError(
            f"Operator 'ts_pct_chg' forbids zero-crossing/signed input '{data_children[0].name}(...)'; "
            "use 'ts_delta' or 'ts_zscore' instead"
        )

    if op_name == "mask_pos" and not _may_be_signed(data_children[0]):
        raise ValueError(
            f"Operator 'mask_pos' condition '{data_children[0].name}(...)' is always non-negative "
            "(gate degenerates to identity); use a signed/zero-crossing condition"
        )


_NO_DIRECT_NEST_OPS: frozenset[str] = frozenset({"ts_mean", "ts_ema", "ts_median", "ts_lag"})
_CIRC_MV_LEVEL_SHELLS: frozenset[str] = frozenset(
    {
        "neg",
        "abs",
        "cs_rank",
        "cs_zscore",
        "safe_log1p",
        "signed_pow",
        "ts_mean",
        "ts_ema",
        "ts_median",
        "ts_decay_linear",
        "ts_lag",
        "ts_sum",
        "ts_min",
        "ts_max",
    }
)


_RAW_PRICE_LEVEL_DIMS: frozenset[Dimension] = frozenset({Dimension.PRICE, Dimension.INV_PRICE})


def check_factor_hygiene(node: DSLNode) -> str | None:
    """拦截绝对价格/价格倒数（PRICE/INV_PRICE）进入截面算子或最终输出，以及被 OLS 归零的裸 circ_mv 水平因子。"""
    def _walk(cur: DSLNode) -> str | None:
        if cur.kind == "op":
            if cur.name in ("cs_rank", "cs_zscore") and cur.args[0].dim in _RAW_PRICE_LEVEL_DIMS:
                return (
                    f"Cross-sectional operator '{cur.name}' forbids raw {cur.args[0].dim.value}-dimension input "
                    "(normalize price level to RETURN/RATIO first)"
                )
            if cur.name == "cs_neutralize" and (
                cur.args[0].dim in _RAW_PRICE_LEVEL_DIMS or cur.args[1].dim in _RAW_PRICE_LEVEL_DIMS
            ):
                bad_dim = cur.args[0].dim if cur.args[0].dim in _RAW_PRICE_LEVEL_DIMS else cur.args[1].dim
                return f"Cross-sectional operator 'cs_neutralize' forbids raw {bad_dim.value}-dimension input"
            for child in cur.args:
                err = _walk(child)
                if err is not None:
                    return err
        return None

    walk_err = _walk(node)
    if walk_err is not None:
        return walk_err

    if node.dim in _RAW_PRICE_LEVEL_DIMS:
        return f"Root expression cannot have raw {node.dim.value} dimension (normalize price level to RETURN/RATIO first)"

    stripped = node
    while stripped.kind == "op" and stripped.name in _CIRC_MV_LEVEL_SHELLS:
        stripped = stripped.args[0]
    if stripped.kind == "field" and stripped.name == "circ_mv":
        return "Bare 'circ_mv' level is neutralized out by log_circ_mv OLS; use circ_mv as a denominator or change rate"
    return None


def check_redundant_nesting(node: DSLNode) -> str | None:
    """检查新候选中禁止的同算子直接双层嵌套，及无经济解释的三层连续 ts_std 套娃。"""
    if node.kind == "op":
        if node.name in _NO_DIRECT_NEST_OPS and node.args[0].kind == "op" and node.args[0].name == node.name:
            return f"Redundant direct nesting: {node.name}({node.name}(...))"
        if (
            node.name == "ts_std"
            and node.args[0].kind == "op"
            and node.args[0].name == "ts_std"
            and node.args[0].args[0].kind == "op"
            and node.args[0].args[0].name == "ts_std"
        ):
            return "Redundant triple nesting: ts_std(ts_std(ts_std(...)))"
        for child in node.args:
            reason = check_redundant_nesting(child)
            if reason is not None:
                return reason
    return None


def extract_required_fields(node: DSLNode) -> set[str]:
    """提取公式树引用的全部原始日频字段。"""
    if node.kind == "field":
        return {node.name}
    out: set[str] = set()
    for child in node.args:
        out.update(extract_required_fields(child))
    return out


def extract_intra_calls(node: DSLNode) -> set[tuple[str, str, str]]:
    """提取公式树引用的全部 `(op_name, session, bar_filter)` 日内降频算子调用。"""
    if node.kind == "op":
        spec = OPERATOR_SPECS[node.name]
        if spec.category == "intra":
            return {(node.name, node.args[0].name, node.args[1].name)}
    out: set[tuple[str, str, str]] = set()
    for child in node.args:
        out.update(extract_intra_calls(child))
    return out


def has_data_source(node: DSLNode) -> bool:
    """判断表达式树是否至少包含一个原始日频字段或日内降频算子调用。"""
    return bool(extract_required_fields(node) or extract_intra_calls(node))


def parse_dsl(expr: str, allow_min_k: bool = False) -> DSLNode:
    """解析统一 DSL 表达式并校验白名单、量纲、常数误用与退化冗余；不合法时抛出 ValueError。"""
    text = (expr or "").strip()
    if not text:
        raise ValueError("Empty DSL expression")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"DSL syntax error: {exc.msg}") from exc
    root = _build_dsl_node(tree.body, allow_min_k=bool(allow_min_k))
    if not has_data_source(root):
        raise ValueError("DSL expression must reference at least one daily field or intra_* operator")
    return root


def canonical_skeleton(node: DSLNode) -> str:
    """生成窗口/幂次归一化且交换律算子排序后的规范骨架串（保留 `intra_*` 精确参数）。"""
    if node.kind in ("field", "enum"):
        return node.name
    if node.kind == "const":
        return "C"
    spec = OPERATOR_SPECS[node.name]
    if spec.category == "intra":
        return f"{node.name}({node.args[0].name},{node.args[1].name})"
    data_count = spec.arity - (1 if (spec.has_window or spec.has_power) else 0)
    data_parts = [canonical_skeleton(c) for c in node.args[:data_count]]
    if spec.commutative:
        data_parts.sort()
    suffix: list[str] = []
    if spec.has_window:
        suffix.append("W")
    elif spec.has_power:
        suffix.append("P")
    return f"{node.name}({','.join([*data_parts, *suffix])})"


def subtree_skeletons(node: DSLNode) -> set[str]:
    """收集公式树中全部非纯常数/非枚举节点的骨架集合（用于子树同构 Jaccard 相似度）。"""
    out: set[str] = set()
    if node.kind in ("field", "op"):
        out.add(canonical_skeleton(node))
    for child in node.args:
        out.update(subtree_skeletons(child))
    return out


def structural_similarity(node_a: DSLNode, node_b: DSLNode) -> float:
    """计算两棵公式 AST 的标准化子树 Jaccard 相似度。"""
    sa = subtree_skeletons(node_a)
    sb = subtree_skeletons(node_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def validate_formula(
    expr: str,
    existing_exprs: Iterable[str] = (),
    *,
    allow_min_k: bool = False,
    max_depth: int = 7,
    max_nodes: int = 20,
    max_similarity: float = 0.75,
) -> GuardResult:
    """执行完整 AST 静态拦截，返回结构化 GuardResult。"""
    try:
        root = parse_dsl(expr, allow_min_k=bool(allow_min_k))
    except ValueError as exc:
        return GuardResult(ok=False, expr=expr, reason=str(exc))

    if root.depth > max_depth:
        return GuardResult(
            ok=False,
            expr=expr,
            reason=f"AST depth {root.depth} exceeds limit {max_depth}",
            node=root,
            depth=root.depth,
            size=root.size,
        )
    if root.size > max_nodes:
        return GuardResult(
            ok=False,
            expr=expr,
            reason=f"AST node count {root.size} exceeds limit {max_nodes}",
            node=root,
            depth=root.depth,
            size=root.size,
        )

    nest_err = check_redundant_nesting(root)
    if nest_err is not None:
        return GuardResult(
            ok=False,
            expr=expr,
            reason=nest_err,
            node=root,
            depth=root.depth,
            size=root.size,
        )

    hygiene_err = check_factor_hygiene(root)
    if hygiene_err is not None:
        return GuardResult(
            ok=False,
            expr=expr,
            reason=hygiene_err,
            node=root,
            depth=root.depth,
            size=root.size,
        )

    max_sim = 0.0
    sim_ref: str | None = None
    for ref_expr in existing_exprs:
        try:
            ref_node = parse_dsl(ref_expr, allow_min_k=True)
        except ValueError:
            continue
        sim = structural_similarity(root, ref_node)
        if sim > max_sim:
            max_sim = sim
            sim_ref = ref_expr

    if max_sim >= max_similarity:
        return GuardResult(
            ok=False,
            expr=expr,
            reason=f"Structural similarity {max_sim:.3f} >= {max_similarity:.2f} with {sim_ref!r}",
            node=root,
            depth=root.depth,
            size=root.size,
            max_similarity=max_sim,
            most_similar_expr=sim_ref,
        )

    return GuardResult(
        ok=True,
        expr=expr,
        reason="ok",
        node=root,
        depth=root.depth,
        size=root.size,
        max_similarity=max_sim,
        most_similar_expr=sim_ref,
    )
