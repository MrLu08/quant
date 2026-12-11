"""AKQuant 事件驱动组合回测适配器（纯引擎层，不耦合因子定义与研究策略）。"""

from research.backtest.akquant_runner import run_cross_section_backtest, run_target_weight_backtest

__all__ = [
    "run_cross_section_backtest",
    "run_target_weight_backtest",
]
