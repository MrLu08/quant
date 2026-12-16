"""DSL 公式抽象语法树（AST）解析、四道静态拦截与骨架相似度查重。

纯标准库实现，无任何第三方依赖。四道静态检查：
1. 白名单校验（字段/算子/窗口/幂次，明令拦截 fwd_ret_* 与未启用的 min_k 字段）；
2. 复杂度封顶（默认树深 <= 5、总节点数 <= 15）；
3. 量纲一致与退化冗余拦截（如 cs_rank(cs_rank(x))、sub(x, x)、ts_corr(x, x, d)）；
4. 结构骨架 Jaccard 查重（窗口/幂次归一化后比较子树骨架，默认相似度 < 0.75）。
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from research.auto_factor.formula_miner.dsl import (
    ALLOWED_POWERS,
    ALLOWED_WINDOWS,
    FIELD_SPECS,
    FORBIDDEN_FIELDS,
    OPERATOR_SPECS,
    Dimension,
    infer_op_dimension,
)


@dataclass(frozen=True)
class DSLNode:
    """已校验语义与量纲的公式 AST 节点。"""

    kind: str  # "op" | "field" | "const"
    name: str  # 算子名、字段名或常数字符串
    args: tuple["DSLNode", ...] = ()
    value: int | float | None = None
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
        if spec.requires_min_k and not allow_min_k:
            raise ValueError(f"Field '{fname}' requires min_k features (allow_min_k=False)")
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

        children: list[DSLNode] = []
        data_arg_count = spec.arity - (1 if (spec.has_window or spec.has_power) else 0)
        for idx, raw_arg in enumerate(node.args):
            if idx >= data_arg_count:
                val = _parse_numeric_const(raw_arg)
                if spec.has_window:
                    if not isinstance(val, int) or isinstance(val, bool) or val not in ALLOWED_WINDOWS:
                        raise ValueError(
                            f"Operator '{op_name}' window must be an integer in {sorted(ALLOWED_WINDOWS)}, got {val!r}"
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


def _check_degenerate_redundancy(op_name: str, data_children: Sequence[DSLNode]) -> None:
    """拦截无意义嵌套或自反退化结构。"""
    if op_name == "cs_rank" and data_children[0].kind == "op" and data_children[0].name in ("cs_rank", "cs_zscore"):
        raise ValueError(f"Redundant cross-sectional nesting: {op_name}({data_children[0].name}(...))")
    if op_name == "cs_zscore" and data_children[0].kind == "op" and data_children[0].name == "cs_zscore":
        raise ValueError("Redundant cross-sectional nesting: cs_zscore(cs_zscore(...))")
    if op_name == "abs" and data_children[0].kind == "op" and data_children[0].name == "abs":
        raise ValueError("Redundant nesting: abs(abs(...))")
    if op_name == "neg" and data_children[0].kind == "op" and data_children[0].name == "neg":
        raise ValueError("Redundant nesting: neg(neg(...))")

    if op_name in ("sub", "safe_div", "ts_corr", "ts_cov"):
        if canonical_skeleton(data_children[0]) == canonical_skeleton(data_children[1]):
            raise ValueError(f"Degenerate self-pair in '{op_name}' with identical operands")


def parse_dsl(expr: str, allow_min_k: bool = False) -> DSLNode:
    """解析 DSL 表达式并校验白名单、量纲与退化冗余；不合法时抛出 ValueError。"""
    text = (expr or "").strip()
    if not text:
        raise ValueError("Empty DSL expression")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"DSL syntax error: {exc.msg}") from exc
    root = _build_dsl_node(tree.body, allow_min_k=allow_min_k)
    if not extract_required_fields(root):
        raise ValueError("DSL expression must reference at least one field")
    return root


def extract_required_fields(node: DSLNode) -> set[str]:
    """提取公式树引用的全部原始白名单字段。"""
    if node.kind == "field":
        return {node.name}
    out: set[str] = set()
    for child in node.args:
        out.update(extract_required_fields(child))
    return out


def canonical_skeleton(node: DSLNode) -> str:
    """生成窗口/幂次归一化且交换律算子排序后的规范骨架串。"""
    if node.kind == "field":
        return node.name
    if node.kind == "const":
        return "C"
    spec = OPERATOR_SPECS[node.name]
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
    """收集公式树中全部非纯常数节点的骨架集合（用于子树同构 Jaccard 相似度）。"""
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
    max_depth: int = 5,
    max_nodes: int = 15,
    max_similarity: float = 0.75,
) -> GuardResult:
    """执行完整四道 AST 静态拦截，返回结构化 GuardResult。"""
    try:
        root = parse_dsl(expr, allow_min_k=allow_min_k)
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
