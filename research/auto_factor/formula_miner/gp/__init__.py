"""AutoFactor 独立强类型 DSL 遗传编程（GP）子包。

模块分层（低耦合、高内聚）：
- `types.py`：不可变数据契约（`GPConfig` / `GPIndividual` / `GPResult`）与 `CandidateEvaluator` 协议；
- `tree_ops.py`：量纲感知 Ramped Half-and-Half 随机建树与闭合遗传算子（纯标准库）；
- `fitness.py`：两阶段适应度适配器（Stage 1 向量化快评 + Stage 2 `pure_eval` v2.1 终审）；
- `evolution.py`：演化主循环（语义生态位去重、反向线索修复、冷/热启动、预算控制）。
"""

from __future__ import annotations

from research.auto_factor.formula_miner.gp.evolution import run_gp_evolution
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

__all__ = [
    "CandidateEvaluator",
    "GPConfig",
    "GPGenerationStats",
    "GPIndividual",
    "GPResult",
    "PureEvalGPFitness",
    "compute_gp_fitness_score",
    "crossover_trees",
    "mutate_operator_or_hoist",
    "mutate_param",
    "mutate_sign_flip",
    "random_dsl_node",
    "run_gp_evolution",
]


def __getattr__(name: str):
    if name == "PureEvalGPFitness":
        from research.auto_factor.formula_miner.gp.fitness import PureEvalGPFitness

        return PureEvalGPFitness
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
