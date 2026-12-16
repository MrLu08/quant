"""遗传编程（GP）子包的核心数据契约与评估器抽象协议。

纯标准库实现（零 Polars/NumPy/LLM 耦合），保证演化内核与具体算力底座解耦。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class GPConfig:
    """DSL 原生强类型遗传编程超参数契约。"""

    population_size: int = 32
    generations: int = 5
    max_evals: int = 160
    tournament_k: int = 3
    elitism: int = 4
    crossover_prob: float = 0.55
    param_mut_prob: float = 0.20
    op_hoist_mut_prob: float = 0.20
    sign_flip_prob: float = 0.05
    warm_start_random_ratio: float = 0.25
    max_depth: int = 7
    max_nodes: int = 20
    init_min_depth: int = 2
    init_max_depth: int = 5
    max_similarity: float = 0.75
    allow_min_k: bool = False
    parsimony_coef: float = 0.0008
    parsimony_free_nodes: int = 8
    hof_size: int = 20
    seed: int = 42

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError(f"population_size must be >= 2, got {self.population_size}")
        if self.generations < 1:
            raise ValueError(f"generations must be >= 1, got {self.generations}")
        if self.max_evals < 1:
            raise ValueError(f"max_evals must be >= 1, got {self.max_evals}")
        if self.tournament_k < 1:
            raise ValueError(f"tournament_k must be >= 1, got {self.tournament_k}")
        if self.elitism < 0 or self.elitism >= self.population_size:
            raise ValueError(f"elitism must be in [0, population_size), got {self.elitism}")
        prob_sum = self.crossover_prob + self.param_mut_prob + self.op_hoist_mut_prob + self.sign_flip_prob
        if prob_sum <= 0.0:
            raise ValueError("Sum of genetic operator probabilities must be > 0")
        if not (0.0 <= self.warm_start_random_ratio <= 1.0):
            raise ValueError(f"warm_start_random_ratio must be in [0, 1], got {self.warm_start_random_ratio}")
        if self.init_min_depth < 1 or self.init_min_depth > self.init_max_depth or self.init_max_depth > self.max_depth:
            raise ValueError(
                f"Invalid depth bounds: init_min={self.init_min_depth}, "
                f"init_max={self.init_max_depth}, max_depth={self.max_depth}"
            )
        if self.max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {self.max_nodes}")
        if self.hof_size < 1:
            raise ValueError(f"hof_size must be >= 1, got {self.hof_size}")


@dataclass(frozen=True)
class GPIndividual:
    """单个演化个体（已编译校验并评估的 DSL 公式）。"""

    expr: str
    fitness: float
    generation: int
    origin: str
    family: str
    ast_depth: int
    ast_size: int
    semantic_exact_key: str
    semantic_niche_key: str
    hard_pass: bool
    sign_inverted: bool
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GPGenerationStats:
    """单代演化统计摘要。"""

    generation: int
    evaluated_new: int
    total_evals: int
    pop_size: int
    hard_pass_count: int
    best_fitness: float
    best_o2o_ric: float
    best_expr: str
    family_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class GPResult:
    """GP 演化与阶段 2 精确认证的最终结果汇总。"""

    config: GPConfig
    total_new_evals: int
    generations_run: int
    hall_of_fame: tuple[GPIndividual, ...]
    all_evaluated: tuple[GPIndividual, ...]
    generation_stats: tuple[GPGenerationStats, ...]
    certified_results: tuple[dict[str, Any], ...] = ()
    elapsed_s: float = 0.0


@runtime_checkable
class CandidateEvaluator(Protocol):
    """GP 演化引擎依赖的评估器接口（通过依赖注入隔离 Polars 与纯 Python 单测）。"""

    def evaluate_batch(self, exprs: Sequence[str], *, generation: int) -> list[dict[str, Any]]:
        """批量计算 Stage 1 快速适应度。

        返回列表元素需包含：`expr`、`fitness`、`hard_pass`、`sign_inverted`、`metrics`。
        """
        ...

    def certify_elites(
        self,
        elites: Sequence[GPIndividual],
        *,
        existing_records: Sequence[Mapping[str, Any]] = (),
    ) -> list[dict[str, Any]]:
        """可选 Stage 2 精确终审接口（如对齐 `pure_eval` v2.1 + TEDE 剪枝）。"""
        ...
