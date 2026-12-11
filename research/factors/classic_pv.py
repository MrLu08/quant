"""首批经典量价 + 分钟聚合纯内存基线因子（Phase 0 冒烟用）。

所有因子严格只使用截止当期 T 收盘及之前的历史数据，零前视偏差。
"""

from __future__ import annotations

import polars as pl

from research.factors.base import register_factor


@register_factor("rev_20d")
def factor_rev_20d(df: pl.DataFrame) -> pl.DataFrame:
    """20 日反转因子：取负号，过去 20 日跌幅越大（涨幅越小）得分越高。"""
    return df.with_columns(
        (-(pl.col("adj_close") / pl.col("adj_close").shift(20).over("symbol") - 1.0)).alias("rev_20d")
    )


@register_factor("vol_20d")
def factor_vol_20d(df: pl.DataFrame) -> pl.DataFrame:
    """20 日低波动因子：取负号，日收益率波动越小得分越高。"""
    return df.with_columns(
        (-pl.col("ret_1d").rolling_std(window_size=20, min_samples=15).over("symbol")).alias("vol_20d")
    )


@register_factor("amt_ratio_20d")
def factor_amt_ratio_20d(df: pl.DataFrame) -> pl.DataFrame:
    """20 日成交额异常缩量因子：取负号，相对 20 日均额缩量越平稳得分越高。"""
    amt_ma20 = pl.col("amount").rolling_mean(window_size=20, min_samples=15).over("symbol")
    ratio = pl.when((pl.col("amount") > 0) & (amt_ma20 > 0)).then((pl.col("amount") / amt_ma20).log()).otherwise(None)
    return df.with_columns((-ratio).alias("amt_ratio_20d"))


@register_factor("intra_pv_corr_20d")
def factor_intra_pv_corr_20d(df: pl.DataFrame) -> pl.DataFrame:
    """20 日日内量价相关性均值（取负号：日内价升量缩/量价背离度）。"""
    return df.with_columns(
        (-pl.col("intra_pv_corr").rolling_mean(window_size=20, min_samples=15).over("symbol")).alias("intra_pv_corr_20d")
    )


@register_factor("close30_ratio_20d")
def factor_close30_ratio_20d(df: pl.DataFrame) -> pl.DataFrame:
    """20 日尾盘 30 分钟成交额占比均值（取负号：低尾盘突击特征）。"""
    return df.with_columns(
        (-pl.col("close30_amt_ratio").rolling_mean(window_size=20, min_samples=15).over("symbol")).alias(
            "close30_ratio_20d"
        )
    )


def compute_classic_pv_factors(df: pl.DataFrame) -> pl.DataFrame:
    """按 symbol, dt 排序并纯内存计算全部 5 个基线因子。"""
    out = df.sort(["symbol", "dt"])
    for fn in (
        factor_rev_20d,
        factor_vol_20d,
        factor_amt_ratio_20d,
        factor_intra_pv_corr_20d,
        factor_close30_ratio_20d,
    ):
        out = fn(out)
    return out
