"""引擎 1：受限公式语言（DSL）+ AST 静态防衰减 + Polars 纯内存编译与演化。

采用惰性导出（PEP 562），确保无 Polars 环境下也可直接导入 `dsl` 与 `ast_guard`。
"""

from __future__ import annotations

from typing import Any

_DSL_EXPORTS = frozenset(
    {
        "ALLOWED_POWERS",
        "ALLOWED_WINDOWS",
        "Dimension",
        "FIELD_SPECS",
        "FORBIDDEN_FIELDS",
        "FieldSpec",
        "OPERATOR_SPECS",
        "OpSpec",
        "format_dsl_prompt_reference",
        "get_allowed_fields",
        "infer_op_dimension",
    }
)
_AST_EXPORTS = frozenset(
    {
        "DSLNode",
        "GuardResult",
        "canonical_skeleton",
        "extract_required_fields",
        "parse_dsl",
        "structural_similarity",
        "subtree_skeletons",
        "validate_formula",
    }
)
_COMPILER_EXPORTS = frozenset(
    {
        "compile_and_eval_batch",
        "compile_and_eval_formula",
        "ensure_derived_dsl_columns",
    }
)
_PRUNER_EXPORTS = frozenset(
    {
        "ECONOMIC_FAMILIES",
        "SemanticDupResult",
        "check_semantic_duplicate",
        "classify_factor_family",
        "format_dsl",
        "generate_tede_pruned_candidates",
        "is_sign_inverted_record",
        "semantic_key",
        "simplify_ast",
    }
)

__all__ = sorted(_DSL_EXPORTS | _AST_EXPORTS | _COMPILER_EXPORTS | _PRUNER_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _DSL_EXPORTS:
        from research.auto_factor.formula_miner import dsl

        return getattr(dsl, name)
    if name in _AST_EXPORTS:
        from research.auto_factor.formula_miner import ast_guard

        return getattr(ast_guard, name)
    if name in _COMPILER_EXPORTS:
        from research.auto_factor.formula_miner import compiler

        return getattr(compiler, name)
    if name in _PRUNER_EXPORTS:
        from research.auto_factor.formula_miner import pruner

        return getattr(pruner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
