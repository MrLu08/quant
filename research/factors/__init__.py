"""因子层：因子定义与预处理、纯内存算子、双表元信息台账与纯因子统计评测。

采用惰性导出（PEP 562），使纯标准库工具 `research.factors.store` 可在无 Polars 环境下直接运行。
"""

from __future__ import annotations

from typing import Any

_BASE_EXPORTS = frozenset(
    {
        "FACTOR_REGISTRY",
        "combine_factors_equal_weight",
        "neutralize_industry",
        "neutralize_ols",
        "preprocess_factor",
        "register_factor",
        "winsorize_mad",
        "zscore_cs",
    }
)
_CLASSIC_PV_EXPORTS = frozenset({"compute_classic_pv_factors"})
_ETF_PV_EXPORTS = frozenset(
    {
        "apply_crowding_penalty",
        "compute_etf_pv_factors",
        "compute_etf_sector_factors",
        "cs_centered_rank",
        "cs_pct_rank",
        "cs_zscore",
        "factor_etf_crowd_amt",
        "factor_etf_intraday_vs_on_20d",
        "factor_etf_low_vol_60d",
        "factor_etf_mom_60d_skip5",
        "factor_etf_mom_continuity",
        "factor_etf_pv_corr_20d",
        "factor_etf_sharpe_20d",
        "factor_etf_trend_r2",
        "factor_etf_up_vol_ratio_20d",
        "factor_sec_breadth_20d",
        "factor_sec_down_vol_20d",
        "factor_sec_intraday_clv_20d",
        "factor_sec_leader_spread_20d",
    }
)
_ETF_FUNDAMENTAL_EXPORTS = frozenset(
    {
        "compute_etf_fundamental_factors",
        "factor_sec_fund_flow_20d",
        "factor_sec_fund_flow_accel",
        "factor_sec_roe_ttm_delta",
        "factor_sec_roe_ttm_level",
        "factor_sec_turn_pct",
        "factor_sec_val_bp_pct",
        "factor_sec_val_ep_pct",
        "factor_sec_val_sp_pct",
    }
)
_EVAL_EXPORTS = frozenset(
    {
        "PeriodSlice",
        "apply_signal_ema",
        "compute_active_correlations",
        "compute_ic_decay",
        "evaluate_factor_cs",
    }
)
_STORE_EXPORTS = frozenset(
    {
        "append_eval",
        "check_dataset_deps",
        "format_factor_table",
        "load_evals",
        "load_factors",
        "upsert_factor",
        "validate_catalog",
    }
)

__all__ = sorted(
    _BASE_EXPORTS | _CLASSIC_PV_EXPORTS | _ETF_PV_EXPORTS | _ETF_FUNDAMENTAL_EXPORTS | _EVAL_EXPORTS | _STORE_EXPORTS
)


def __getattr__(name: str) -> Any:
    if name in _BASE_EXPORTS:
        from research.factors import base

        return getattr(base, name)
    if name in _CLASSIC_PV_EXPORTS:
        from research.factors import classic_pv

        return getattr(classic_pv, name)
    if name in _ETF_PV_EXPORTS:
        from research.factors import etf_pv

        return getattr(etf_pv, name)
    if name in _ETF_FUNDAMENTAL_EXPORTS:
        from research.factors import etf_fundamental

        return getattr(etf_fundamental, name)
    if name in _EVAL_EXPORTS:
        from research.factors import eval as factor_eval

        return getattr(factor_eval, name)
    if name in _STORE_EXPORTS:
        from research.factors import store

        return getattr(store, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
