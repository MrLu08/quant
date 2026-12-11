"""纯内存因子注册表与 Polars 横截面预处理算子。"""

from __future__ import annotations

from typing import Callable, Sequence

import polars as pl


FactorFn = Callable[[pl.DataFrame], pl.DataFrame]
FACTOR_REGISTRY: dict[str, FactorFn] = {}


def register_factor(name: str) -> Callable[[FactorFn], FactorFn]:
    """注册纯内存因子函数。"""

    def decorator(fn: FactorFn) -> FactorFn:
        FACTOR_REGISTRY[name] = fn
        return fn

    return decorator


def winsorize_mad(
    df: pl.DataFrame,
    col: str,
    n_mad: float = 5.0,
    date_col: str = "dt",
    out_col: str | None = None,
) -> pl.DataFrame:
    """按交易日横截面执行 MAD 去极值（纯 Polars 多线程计算）。"""
    target = out_col or col
    med = pl.col(col).median().over(date_col)
    mad = (pl.col(col) - med).abs().median().over(date_col)
    scale = (mad * 1.4826).clip(lower_bound=1e-12)
    upper = med + n_mad * scale
    lower = med - n_mad * scale
    expr = (
        pl.when(pl.col(col).is_finite())
        .then(pl.col(col).clip(lower_bound=lower, upper_bound=upper))
        .otherwise(None)
        .alias(target)
    )
    return df.with_columns(expr)


def zscore_cs(
    df: pl.DataFrame,
    col: str,
    date_col: str = "dt",
    out_col: str | None = None,
) -> pl.DataFrame:
    """按交易日横截面执行 Z-Score 标准化。"""
    target = out_col or col
    clean = pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)
    mu = clean.mean().over(date_col)
    sd = clean.std().over(date_col)
    expr = (
        pl.when(sd > 1e-12)
        .then((clean - mu) / sd)
        .otherwise(None)
        .alias(target)
    )
    return df.with_columns(expr)


def neutralize_industry(
    df: pl.DataFrame,
    col: str,
    industry_col: str = "sector_code",
    date_col: str = "dt",
    out_col: str | None = None,
) -> pl.DataFrame:
    """按交易日 × 行业板块横截面去均值，剥离行业暴露。"""
    target = out_col or col
    clean = pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)
    ind_mean = clean.mean().over([date_col, industry_col])
    return df.with_columns((clean - ind_mean).alias(target))


def neutralize_ols(
    df: pl.DataFrame,
    col: str,
    industry_col: str | None = "industry_code",
    size_col: str | None = "log_amt_ma20",
    date_col: str = "dt",
    min_ind_count: int = 5,
    out_col: str | None = None,
) -> pl.DataFrame:
    """每日横截面行业哑变量 + 连续规模代理 OLS 回归取残差（FWL 定理向量化实现）。

    数学上等价于对每个交易日截面拟合：
        f_{i,t} = sum_k beta_{k,t} * I(Ind_i = k) + gamma_t * size_{i,t} + eps_{i,t}
    并输出残差 eps_{i,t}。样本数不足 `min_ind_count` 的小行业与 Unknown 归入 `_OTHER_IND`。
    """
    target = out_col or col
    has_size = bool(size_col and size_col in df.columns)
    has_ind = bool(industry_col and industry_col in df.columns)
    valid_expr = pl.col(col).is_finite()
    if has_size and size_col is not None:
        valid_expr = valid_expr & pl.col(size_col).is_finite()

    if has_ind and industry_col is not None:
        ind_raw = (
            pl.when(pl.col(industry_col).is_not_null() & (pl.col(industry_col) != "Unknown"))
            .then(pl.col(industry_col))
            .otherwise(pl.lit("_OTHER_IND"))
        )
    else:
        ind_raw = pl.lit("_ALL")

    out = df.with_columns(
        valid_expr.alias("_ols_valid"),
        ind_raw.alias("_ols_ind_raw"),
    ).with_columns(
        pl.when(pl.col("_ols_valid")).then(1).otherwise(0).sum().over([date_col, "_ols_ind_raw"]).alias("_ols_ind_cnt")
    ).with_columns(
        pl.when(pl.col("_ols_ind_cnt") >= int(min_ind_count))
        .then(pl.col("_ols_ind_raw"))
        .otherwise(pl.lit("_OTHER_IND"))
        .alias("_ols_ind_grp"),
        pl.when(pl.col("_ols_valid")).then(pl.col(col)).otherwise(None).alias("_ols_f"),
    )

    if has_size and size_col is not None:
        out = out.with_columns(
            pl.when(pl.col("_ols_valid")).then(pl.col(size_col)).otherwise(None).alias("_ols_x"),
        ).with_columns(
            (pl.col("_ols_f") - pl.col("_ols_f").mean().over([date_col, "_ols_ind_grp"])).alias("_ols_ft"),
            (pl.col("_ols_x") - pl.col("_ols_x").mean().over([date_col, "_ols_ind_grp"])).alias("_ols_xt"),
        ).with_columns(
            (pl.col("_ols_ft") * pl.col("_ols_xt")).sum().over(date_col).alias("_ols_num"),
            (pl.col("_ols_xt") * pl.col("_ols_xt")).sum().over(date_col).alias("_ols_den"),
        ).with_columns(
            pl.when(pl.col("_ols_valid"))
            .then(
                pl.col("_ols_ft")
                - pl.when(pl.col("_ols_den") > 1e-12)
                .then(pl.col("_ols_num") / pl.col("_ols_den"))
                .otherwise(0.0)
                * pl.col("_ols_xt")
            )
            .otherwise(None)
            .alias(target)
        ).drop(
            [
                "_ols_valid",
                "_ols_ind_raw",
                "_ols_ind_cnt",
                "_ols_ind_grp",
                "_ols_f",
                "_ols_x",
                "_ols_ft",
                "_ols_xt",
                "_ols_num",
                "_ols_den",
            ]
        )
        return out

    out = out.with_columns(
        pl.when(pl.col("_ols_valid"))
        .then(pl.col("_ols_f") - pl.col("_ols_f").mean().over([date_col, "_ols_ind_grp"]))
        .otherwise(None)
        .alias(target)
    ).drop(["_ols_valid", "_ols_ind_raw", "_ols_ind_cnt", "_ols_ind_grp", "_ols_f"])
    return out


def preprocess_factor(
    df: pl.DataFrame,
    col: str,
    out_col: str | None = None,
    n_mad: float = 5.0,
    industry_col: str | None = "sector_code",
    size_col: str | None = None,
    min_ind_count: int = 5,
    date_col: str = "dt",
) -> pl.DataFrame:
    """标准单因子横截面预处理流水线：MAD 去极值 -> 行业/规模 OLS 中性化 -> Z-Score。"""
    target = out_col or f"{col}_clean"
    out = winsorize_mad(df, col=col, n_mad=n_mad, date_col=date_col, out_col=target)
    if size_col and size_col in out.columns:
        out = neutralize_ols(
            out,
            col=target,
            industry_col=industry_col,
            size_col=size_col,
            date_col=date_col,
            min_ind_count=min_ind_count,
            out_col=target,
        )
    elif industry_col and industry_col in out.columns:
        out = neutralize_industry(out, col=target, industry_col=industry_col, date_col=date_col, out_col=target)
    out = zscore_cs(out, col=target, date_col=date_col, out_col=target)
    return out


def combine_factors_equal_weight(
    df: pl.DataFrame,
    factor_cols: Sequence[str],
    directions: Sequence[float] | None = None,
    out_col: str = "score",
    date_col: str = "dt",
) -> pl.DataFrame:
    """将多个已标准化因子按方向等权合成复合横截面打分。"""
    if directions is None:
        directions = [1.0] * len(factor_cols)
    if len(directions) != len(factor_cols):
        raise ValueError("directions length must match factor_cols length")

    weighted_terms = []
    valid_counts = []
    for col, d in zip(factor_cols, directions):
        c = pl.when(pl.col(col).is_finite()).then(pl.col(col) * float(d)).otherwise(0.0)
        weighted_terms.append(c)
        valid_counts.append(pl.col(col).is_finite().cast(pl.Int32))

    raw_sum = sum(weighted_terms)
    n_valid = sum(valid_counts)
    out = df.with_columns(
        pl.when(n_valid > 0).then(raw_sum / n_valid).otherwise(None).alias(out_col)
    )
    return zscore_cs(out, col=out_col, date_col=date_col, out_col=out_col)
