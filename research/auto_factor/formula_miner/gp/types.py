"""遗传编程（GP）子包的核心数据契约与评估器抽象协议。

纯标准库实现（零 Polars/NumPy/LLM 耦合），保证演化内核与具体算力底座解耦。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class GPConfig:
    """统一 DSL 原生强类型遗传编程超参数契约。"""

    population_size: int = 40
    generations: int = 6
    max_evals: int = 240
    tournament_k: int = 3
    elitism: int = 4
    crossover_prob: float = 0.42
    param_mut_prob: float = 0.20
    op_hoist_mut_prob: float = 0.33
    sign_flip_prob: float = 0.05
    immigration_ratio: float = 0.10
    warm_start_random_ratio: float = 0.25
    max_depth: int = 7
    max_nodes: int = 20
    init_min_depth: int = 2
    init_max_depth: int = 5
    max_similarity: float = 0.75
    allow_min_k: bool = False
    allowed_fields: tuple[str, ...] | None = None
    parsimony_coef: float = 0.0008
    parsimony_free_nodes: int = 8
    fitness_ic_weight: float = 0.35
    fitness_long_ex_weight: float = 0.30
    fitness_net_long_ex_weight: float = 0.35
    fitness_icir_weight: float = 0.15
    fitness_long_ex_cap: float = 0.12
    fitness_net_long_ex_cap: float = 0.10
    fitness_net_long_ex_floor: float = -0.04
    fitness_inversion_penalty: float = 0.50
    fitness_turnover_threshold: float = 0.30
    fitness_turnover_penalty: float = 0.04
    fitness_corr_threshold: float = 0.55
    fitness_corr_penalty: float = 0.18
    hof_size: int = 20
    hof_max_corr: float = 0.75
    hof_stopping_corr: float = 0.78
    hof_prune_ratio: float = 0.25
    min_cs_std: float = 1e-6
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
        if not (0.0 <= self.immigration_ratio <= 0.5):
            raise ValueError(f"immigration_ratio must be in [0, 0.5], got {self.immigration_ratio}")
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
        if not (0.0 < self.hof_max_corr <= 1.0) or not (0.0 < self.hof_stopping_corr <= 1.0):
            raise ValueError("hof_max_corr and hof_stopping_corr must be in (0, 1]")
        if not (0.0 <= self.hof_prune_ratio <= 1.0):
            raise ValueError(f"hof_prune_ratio must be in [0, 1], got {self.hof_prune_ratio}")
        if self.min_cs_std < 0.0:
            raise ValueError(f"min_cs_std must be >= 0, got {self.min_cs_std}")
        if (
            self.fitness_ic_weight < 0.0
            or self.fitness_long_ex_weight < 0.0
            or self.fitness_net_long_ex_weight < 0.0
            or self.fitness_icir_weight < 0.0
            or self.fitness_long_ex_cap < 0.0
            or self.fitness_net_long_ex_cap < 0.0
            or self.fitness_inversion_penalty < 0.0
            or self.fitness_turnover_penalty < 0.0
            or self.fitness_corr_penalty < 0.0
        ):
            raise ValueError("GP fitness weights, caps, and penalties must be >= 0")
        if self.fitness_net_long_ex_floor > self.fitness_net_long_ex_cap:
            raise ValueError("fitness_net_long_ex_floor must be <= fitness_net_long_ex_cap")
        if not (0.0 <= self.fitness_turnover_threshold <= 1.0):
            raise ValueError(f"fitness_turnover_threshold must be in [0, 1], got {self.fitness_turnover_threshold}")
        if not (0.0 < self.fitness_corr_threshold <= 1.0):
            raise ValueError(f"fitness_corr_threshold must be in (0, 1], got {self.fitness_corr_threshold}")
        if (self.fitness_ic_weight + self.fitness_long_ex_weight + self.fitness_net_long_ex_weight) <= 0.0:
            raise ValueError("Sum of fitness weights must be > 0")

    @classmethod
    def from_cfg(
        cls,
        cfg: Mapping[str, Any],
        *,
        max_evals: int | None = None,
        population_size: int | None = None,
        generations: int | None = None,
        hof_size: int | None = None,
        seed: int | None = None,
    ) -> "GPConfig":
        """从统一实验配置字典构建 GPConfig（供 engine.py 与 benchmark.py 共用，避免默认参数漂移）。"""
        dsl_cfg = cfg.get("dsl") or {}
        pe_cfg = cfg.get("pure_eval") or {}
        gp_cfg = cfg.get("gp_refine") or {}
        return cls(
            population_size=int(population_size if population_size is not None else gp_cfg.get("population_size", 40)),
            generations=int(generations if generations is not None else gp_cfg.get("generations", 6)),
            max_evals=int(max_evals if max_evals is not None else gp_cfg.get("max_evals", 240)),
            tournament_k=int(gp_cfg.get("tournament_k", 3)),
            elitism=int(gp_cfg.get("elitism", 4)),
            crossover_prob=float(gp_cfg.get("crossover_prob", 0.42)),
            param_mut_prob=float(gp_cfg.get("param_mut_prob", 0.20)),
            op_hoist_mut_prob=float(gp_cfg.get("op_hoist_mut_prob", 0.33)),
            sign_flip_prob=float(gp_cfg.get("sign_flip_prob", 0.05)),
            immigration_ratio=float(gp_cfg.get("immigration_ratio", 0.10)),
            warm_start_random_ratio=float(gp_cfg.get("warm_start_random_ratio", 0.25)),
            max_depth=int(dsl_cfg.get("max_depth", 7)),
            max_nodes=int(dsl_cfg.get("max_nodes", 20)),
            max_similarity=float(dsl_cfg.get("max_similarity", 0.75)),
            allow_min_k=bool(dsl_cfg.get("allow_min_k", False)),
            fitness_ic_weight=float(gp_cfg.get("fitness_ic_weight", 0.35)),
            fitness_long_ex_weight=float(gp_cfg.get("fitness_long_ex_weight", 0.30)),
            fitness_net_long_ex_weight=float(gp_cfg.get("fitness_net_long_ex_weight", 0.35)),
            fitness_icir_weight=float(gp_cfg.get("fitness_icir_weight", 0.15)),
            fitness_long_ex_cap=float(gp_cfg.get("fitness_long_ex_cap", 0.12)),
            fitness_net_long_ex_cap=float(gp_cfg.get("fitness_net_long_ex_cap", 0.10)),
            fitness_net_long_ex_floor=float(gp_cfg.get("fitness_net_long_ex_floor", -0.04)),
            fitness_inversion_penalty=float(gp_cfg.get("fitness_inversion_penalty", 0.50)),
            fitness_turnover_threshold=float(gp_cfg.get("fitness_turnover_threshold", 0.30)),
            fitness_turnover_penalty=float(gp_cfg.get("fitness_turnover_penalty", 0.04)),
            fitness_corr_threshold=float(gp_cfg.get("fitness_corr_threshold", 0.55)),
            fitness_corr_penalty=float(gp_cfg.get("fitness_corr_penalty", 0.18)),
            hof_size=int(hof_size if hof_size is not None else gp_cfg.get("hof_size", 20)),
            hof_max_corr=float(gp_cfg.get("hof_max_corr", 0.75)),
            hof_stopping_corr=float(gp_cfg.get("hof_stopping_corr", 0.78)),
            hof_prune_ratio=float(gp_cfg.get("hof_prune_ratio", 0.25)),
            min_cs_std=float(pe_cfg.get("min_cs_std", 1e-6)),
            seed=int(seed if seed is not None else gp_cfg.get("seed", 42)),
        )


@dataclass(frozen=True)
class GPIndividual:
    """单个演化个体（已编译校验并评估的统一 DSL 公式）。"""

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
    early_stopped_reason: str | None = None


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
        pool_cols: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """可选 Stage 2 精确终审接口（如对齐 `pure_eval` v2.2 + TEDE 剪枝）。"""
        ...
