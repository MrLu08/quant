"""引擎 1：统一受限公式语言（DSL）+ AST 静态防衰减 + 双引擎纯内存编译与演化。

采用惰性导出（PEP 562），确保无 Polars 环境（无 Polars 环境）也可直接导入 `dsl` 与 `ast_guard`。
"""

from __future__ import annotations

from typing import Any

_DSL_EXPORTS = frozenset(
    {
        "ALLOWED_FILTERS",
        "ALLOWED_LAG_WINDOWS",
        "ALLOWED_PCT_CHG_WINDOWS",
        "ALLOWED_POWERS",
        "ALLOWED_SESSIONS",
        "ALLOWED_WINDOWS",
        "Dimension",
        "FIELD_SPECS",
        "FORBIDDEN_FIELDS",
        "FieldSpec",
        "INTRA_OP_NAMES",
        "OPERATOR_SPECS",
        "OpSpec",
        "enumerate_valid_intra_calls",
        "format_dsl_prompt_reference",
        "get_allowed_fields",
        "get_allowed_ops",
        "infer_op_dimension",
        "intra_cache_col",
        "is_valid_intra_call",
    }
)
_AST_EXPORTS = frozenset(
    {
        "DSLNode",
        "GuardResult",
        "canonical_skeleton",
        "check_factor_hygiene",
        "check_redundant_nesting",
        "extract_intra_calls",
        "extract_required_fields",
        "has_data_source",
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
        "diagnose_factor_quality",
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
