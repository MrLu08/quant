"""ETF 轮动纯内存量价与拥挤度因子。

严格仅使用截至当期 T 收盘及之前的历史数据，零前视偏差；
横截面标准化/秩变换默认仅在 `in_pool == True` 的候选标的池内计算，避免防御性底仓污染排名。
"""

from __future__ import annotations

import numpy as np
import polars as pl

from research.factors.base import register_factor


def _eligible_expr(col: str, eligible_col: str | None, df: pl.DataFrame) -> pl.Expr:
    base = pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)
    if eligible_col and eligible_col in df.columns:
        return pl.when(pl.col(eligible_col).fill_null(False) & pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)
    return base


def cs_zscore(
    df: pl.DataFrame,
    col: str,
    out_col: str,
    date_col: str = "dt",
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """交易日横截面 Z-Score 标准化（仅在合格候选池内计算均值与标准差）。"""
    clean = _eligible_expr(col, eligible_col, df)
    mu = clean.mean().over(date_col)
    sd = clean.std(ddof=1).over(date_col)
    expr = (
        pl.when(clean.is_not_null() & (sd > 1e-12))
        .then((clean - mu) / sd)
        .otherwise(None)
        .alias(out_col)
    )
    return df.with_columns(expr)


def cs_pct_rank(
    df: pl.DataFrame,
    col: str,
    out_col: str,
    date_col: str = "dt",
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """交易日横截面分位数变换：(r - 0.5) / n，值域严格位于 (0, 1)。"""
    clean = _eligible_expr(col, eligible_col, df)
    n = clean.count().over(date_col)
    r = clean.rank("average").over(date_col)
    expr = (
        pl.when(clean.is_not_null() & (n > 0))
        .then((r - 0.5) / n)
        .otherwise(None)
        .alias(out_col)
    )
    return df.with_columns(expr)


def cs_centered_rank(
    df: pl.DataFrame,
    col: str,
    out_col: str,
    date_col: str = "dt",
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """交易日横截面中心化秩变换：(r - 0.5) / n - 0.5，值域严格位于 (-0.5, +0.5)。"""
    clean = _eligible_expr(col, eligible_col, df)
    n = clean.count().over(date_col)
    r = clean.rank("average").over(date_col)
    expr = (
        pl.when(clean.is_not_null() & (n > 0))
        .then((r - 0.5) / n - 0.5)
        .otherwise(None)
        .alias(out_col)
    )
    return df.with_columns(expr)


@register_factor("etf_mom_continuity")
def factor_etf_mom_continuity(
    df: pl.DataFrame,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """动量延续性因子：252日收益均值/标准差(正向) + 60日最大单日涨幅(负向) -> 截面Z分等权 -> 中心化秩。"""
    out = df.sort(["symbol", "dt"]).with_columns(
        pl.col("ret_1d").rolling_mean(window_size=252, min_samples=60).over("symbol").alias("_mean_252"),
        pl.col("ret_1d").rolling_std(window_size=252, min_samples=60).over("symbol").alias("_std_252"),
        pl.col("ret_1d").rolling_max(window_size=60, min_samples=30).over("symbol").alias("mom_max_ret_60"),
    ).with_columns(
        pl.when(pl.col("_std_252") > 1e-12)
        .then(pl.col("_mean_252") / pl.col("_std_252"))
        .otherwise(None)
        .alias("mom_trend_252"),
        (-pl.col("mom_max_ret_60")).alias("_neg_jump_60"),
    ).drop(["_mean_252", "_std_252"])

    out = cs_zscore(out, col="mom_trend_252", out_col="mom_z_trend", eligible_col=eligible_col)
    out = cs_zscore(out, col="_neg_jump_60", out_col="mom_z_neg_jump", eligible_col=eligible_col)
    out = out.with_columns(
        pl.when(pl.col("mom_z_trend").is_finite() & pl.col("mom_z_neg_jump").is_finite())
        .then(0.5 * (pl.col("mom_z_trend") + pl.col("mom_z_neg_jump")))
        .otherwise(None)
        .alias("_mom_cont_raw")
    )
    out = cs_centered_rank(out, col="_mom_cont_raw", out_col="etf_mom_continuity", eligible_col=eligible_col)
    return out.drop(["_neg_jump_60", "_mom_cont_raw"])


def _rolling_ols_ann_slope_r2(log_prices: np.ndarray, window: int = 60, min_samples: int = 40) -> np.ndarray:
    """对单只标的对数后复权价计算滚动 OLS 年化斜率 * R^2。"""
    n = len(log_prices)
    res = np.full(n, np.nan, dtype=np.float64)
    for i in range(min_samples - 1, n):
        start = max(0, i - window + 1)
        win = log_prices[start : i + 1]
        valid = np.isfinite(win)
        m = int(valid.sum())
        if m < min_samples:
            continue
        y = win[valid]
        t = np.arange(m, dtype=np.float64)
        t_c = t - t.mean()
        y_c = y - y.mean()
        s_tt = float(np.dot(t_c, t_c))
        s_yy = float(np.dot(y_c, y_c))
        if s_tt <= 1e-12:
            continue
        s_ty = float(np.dot(t_c, y_c))
        slope = s_ty / s_tt
        r2 = (s_ty * s_ty) / (s_tt * s_yy) if s_yy > 1e-18 else 0.0
        res[i] = (slope * 252.0) * r2
    return res


@register_factor("etf_trend_r2")
def factor_etf_trend_r2(
    df: pl.DataFrame,
    window: int = 60,
    min_samples: int = 40,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """趋势质量对照因子：60日对数后复权价 OLS 年化斜率 * R^2 -> 截面中心化秩。"""
    sorted_df = df.sort(["symbol", "dt"])
    syms = sorted_df.get_column("symbol").to_numpy()
    closes = sorted_df.get_column("adj_close").to_numpy().astype(np.float64, copy=False)
    log_c = np.full(len(closes), np.nan, dtype=np.float64)
    np.log(closes, out=log_c, where=closes > 0)

    raw_vals = np.full(len(closes), np.nan, dtype=np.float64)
    if len(syms) > 0:
        boundaries = np.flatnonzero(syms[1:] != syms[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(syms)]))
        for s, e in zip(starts, ends):
            raw_vals[s:e] = _rolling_ols_ann_slope_r2(log_c[s:e], window=window, min_samples=min_samples)

    out = sorted_df.with_columns(pl.Series("trend_r2_raw", raw_vals))
    return cs_centered_rank(out, col="trend_r2_raw", out_col="etf_trend_r2", eligible_col=eligible_col)


def _rolling_hist_pct(values: np.ndarray, window: int = 500, min_samples: int = 120) -> np.ndarray:
    """对单只标的序列计算当前值在过去 window 交易日内的经验分位数。"""
    n = len(values)
    res = np.full(n, np.nan, dtype=np.float64)
    for i in range(min_samples - 1, n):
        cur = values[i]
        if not np.isfinite(cur):
            continue
        start = max(0, i - window + 1)
        win = values[start : i + 1]
        valid = win[np.isfinite(win)]
        if len(valid) < min_samples:
            continue
        res[i] = float(np.mean(valid <= cur))
    return res


@register_factor("etf_crowd_amt")
def factor_etf_crowd_amt(
    df: pl.DataFrame,
    window: int = 500,
    min_samples: int = 120,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """交易拥挤度代理：20日均成交额在过去500交易日历史分位数 -> 截面分位数 (0, 1)。"""
    sorted_df = df.sort(["symbol", "dt"])
    syms = sorted_df.get_column("symbol").to_numpy()
    amts = sorted_df.get_column("amt_ma20").to_numpy().astype(np.float64, copy=False)

    ts_pct = np.full(len(amts), np.nan, dtype=np.float64)
    if len(syms) > 0:
        boundaries = np.flatnonzero(syms[1:] != syms[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(syms)]))
        for s, e in zip(starts, ends):
            ts_pct[s:e] = _rolling_hist_pct(amts[s:e], window=window, min_samples=min_samples)

    out = sorted_df.with_columns(pl.Series("crowd_amt_ts_pct", ts_pct))
    return cs_pct_rank(out, col="crowd_amt_ts_pct", out_col="etf_crowd_amt", eligible_col=eligible_col)


def apply_crowding_penalty(
    df: pl.DataFrame,
    signal_col: str,
    crowd_col: str = "etf_crowd_amt",
    out_col: str = "score_penalized",
    penalty_col: str = "crowd_penalty",
    threshold: float = 0.90,
    max_penalty: float = 0.25,
) -> pl.DataFrame:
    """分段线性拥挤度扣分：C <= threshold 不扣分；超过门槛线性扣分至多 max_penalty。"""
    span = max(1.0 - float(threshold), 1e-9)
    pen_expr = (
        pl.when(pl.col(crowd_col).is_finite())
        .then(float(max_penalty) * ((pl.col(crowd_col) - float(threshold)) / span).clip(0.0, 1.0))
        .otherwise(0.0)
        .alias(penalty_col)
    )
    return df.with_columns(pen_expr).with_columns(
        pl.when(pl.col(signal_col).is_finite())
        .then(pl.col(signal_col) - pl.col(penalty_col))
        .otherwise(None)
        .alias(out_col)
    )


def _rolling_corr(
    x: np.ndarray,
    y: np.ndarray,
    window: int = 20,
    min_samples: int = 15,
) -> np.ndarray:
    """对两条对齐序列计算纯因果滚动皮尔逊相关系数。"""
    n = len(x)
    res = np.full(n, np.nan, dtype=np.float64)
    for i in range(min_samples - 1, n):
        start = max(0, i - window + 1)
        xw = x[start : i + 1]
        yw = y[start : i + 1]
        valid = np.isfinite(xw) & np.isfinite(yw)
        m = int(valid.sum())
        if m < min_samples:
            continue
        xv = xw[valid]
        yv = yw[valid]
        xc = xv - xv.mean()
        yc = yv - yv.mean()
        denom = float(np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
        if denom > 1e-12:
            res[i] = float(np.dot(xc, yc)) / denom
    return res


@register_factor("etf_intraday_vs_on_20d")
def factor_etf_intraday_vs_on_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """ETF 20日日内与隔夜收益差：mean_20(r_intraday - r_overnight) -> 截面中心化秩。"""
    out = (
        df.sort(["symbol", "dt"])
        .with_columns(pl.col("adj_close").shift(1).over("symbol").alias("_prev_c_idon"))
        .with_columns(
            pl.when((pl.col("adj_open") > 0) & (pl.col("adj_close") > 0))
            .then(pl.col("adj_close") / pl.col("adj_open") - 1.0)
            .otherwise(None)
            .alias("_r_id"),
            pl.when((pl.col("_prev_c_idon") > 0) & (pl.col("adj_open") > 0))
            .then(pl.col("adj_open") / pl.col("_prev_c_idon") - 1.0)
            .otherwise(None)
            .alias("_r_on"),
        )
        .with_columns(
            pl.when(pl.col("_r_id").is_finite() & pl.col("_r_on").is_finite())
            .then(pl.col("_r_id") - pl.col("_r_on"))
            .otherwise(None)
            .alias("_id_on_diff")
        )
        .with_columns(
            pl.col("_id_on_diff")
            .rolling_mean(window_size=int(window), min_samples=int(min_samples))
            .over("symbol")
            .alias("_id_on_raw")
        )
    )
    out = cs_centered_rank(out, col="_id_on_raw", out_col="etf_intraday_vs_on_20d", eligible_col=eligible_col)
    return out.drop(["_prev_c_idon", "_r_id", "_r_on", "_id_on_diff", "_id_on_raw"])


@register_factor("etf_sharpe_20d")
def factor_etf_sharpe_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """ETF 20日风险调整动量（日均收益 / 日收益标准差）-> 截面中心化秩。"""
    clean_ret = pl.when(pl.col("ret_1d").is_finite()).then(pl.col("ret_1d").cast(pl.Float64)).otherwise(None)
    out = (
        df.sort(["symbol", "dt"])
        .with_columns(
            clean_ret.rolling_mean(window_size=int(window), min_samples=int(min_samples)).over("symbol").alias("_m_s20"),
            clean_ret.rolling_std(window_size=int(window), min_samples=int(min_samples)).over("symbol").alias("_sd_s20"),
        )
        .with_columns(
            pl.when(pl.col("_m_s20").is_finite() & (pl.col("_sd_s20") > 1e-12))
            .then(pl.col("_m_s20") / pl.col("_sd_s20"))
            .otherwise(None)
            .alias("_sharpe_raw")
        )
    )
    out = cs_centered_rank(out, col="_sharpe_raw", out_col="etf_sharpe_20d", eligible_col=eligible_col)
    return out.drop(["_m_s20", "_sd_s20", "_sharpe_raw"])


@register_factor("etf_mom_60d_skip5")
def factor_etf_mom_60d_skip5(
    df: pl.DataFrame,
    long_window: int = 60,
    skip_window: int = 5,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """ETF 60日动量剔除近5日反转：adj_close_{t-skip} / adj_close_{t-long} - 1 -> 截面中心化秩。"""
    out = (
        df.sort(["symbol", "dt"])
        .with_columns(
            pl.col("adj_close").shift(int(skip_window)).over("symbol").alias("_c_skip"),
            pl.col("adj_close").shift(int(long_window)).over("symbol").alias("_c_long"),
        )
        .with_columns(
            pl.when((pl.col("_c_skip") > 0) & (pl.col("_c_long") > 0))
            .then(pl.col("_c_skip") / pl.col("_c_long") - 1.0)
            .otherwise(None)
            .alias("_mom_skip_raw")
        )
    )
    out = cs_centered_rank(out, col="_mom_skip_raw", out_col="etf_mom_60d_skip5", eligible_col=eligible_col)
    return out.drop(["_c_skip", "_c_long", "_mom_skip_raw"])


@register_factor("etf_pv_corr_20d")
def factor_etf_pv_corr_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """ETF 20日价量相关性：corr_20(adj_close, ln(amount)) -> 截面中心化秩。"""
    sorted_df = df.sort(["symbol", "dt"])
    syms = sorted_df.get_column("symbol").to_numpy()
    closes = sorted_df.get_column("adj_close").to_numpy().astype(np.float64, copy=False)
    amts = sorted_df.get_column("amount").to_numpy().astype(np.float64, copy=False)
    px_clean = np.where(closes > 0, closes, np.nan)
    log_amt = np.full(len(amts), np.nan, dtype=np.float64)
    np.log(amts, out=log_amt, where=amts > 0)

    corrs = np.full(len(closes), np.nan, dtype=np.float64)
    if len(syms) > 0:
        boundaries = np.flatnonzero(syms[1:] != syms[:-1]) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(syms)]))
        for s, e in zip(starts, ends):
            corrs[s:e] = _rolling_corr(px_clean[s:e], log_amt[s:e], window=int(window), min_samples=int(min_samples))

    out = sorted_df.with_columns(pl.Series("_pv_corr_raw", corrs))
    out = cs_centered_rank(out, col="_pv_corr_raw", out_col="etf_pv_corr_20d", eligible_col=eligible_col)
    return out.drop("_pv_corr_raw")


@register_factor("etf_up_vol_ratio_20d")
def factor_etf_up_vol_ratio_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """ETF 20日上行波动率占比：sum(r^2 | r>0) / sum(r^2) -> 截面中心化秩。"""
    clean_ret = pl.when(pl.col("ret_1d").is_finite()).then(pl.col("ret_1d").cast(pl.Float64)).otherwise(None)
    out = (
        df.sort(["symbol", "dt"])
        .with_columns(
            pl.when(clean_ret > 0)
            .then(clean_ret * clean_ret)
            .when(clean_ret.is_not_null())
            .then(0.0)
            .otherwise(None)
            .alias("_up_sq"),
            pl.when(clean_ret.is_not_null()).then(clean_ret * clean_ret).otherwise(None).alias("_tot_sq"),
        )
        .with_columns(
            pl.col("_up_sq").rolling_sum(window_size=int(window), min_samples=int(min_samples)).over("symbol").alias("_up_sum"),
            pl.col("_tot_sq").rolling_sum(window_size=int(window), min_samples=int(min_samples)).over("symbol").alias("_tot_sum"),
        )
        .with_columns(
            pl.when(pl.col("_up_sum").is_finite() & (pl.col("_tot_sum") > 1e-12))
            .then(pl.col("_up_sum") / pl.col("_tot_sum"))
            .otherwise(None)
            .alias("_up_ratio_raw")
        )
    )
    out = cs_centered_rank(out, col="_up_ratio_raw", out_col="etf_up_vol_ratio_20d", eligible_col=eligible_col)
    return out.drop(["_up_sq", "_tot_sq", "_up_sum", "_tot_sum", "_up_ratio_raw"])


@register_factor("etf_low_vol_60d")
def factor_etf_low_vol_60d(
    df: pl.DataFrame,
    window: int = 60,
    min_samples: int = 40,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """ETF 60日低波动因子：-std_60(ret_1d) -> 截面中心化秩（波动越小得分越高）。"""
    clean_ret = pl.when(pl.col("ret_1d").is_finite()).then(pl.col("ret_1d").cast(pl.Float64)).otherwise(None)
    out = df.sort(["symbol", "dt"]).with_columns(
        (-clean_ret.rolling_std(window_size=int(window), min_samples=int(min_samples)).over("symbol")).alias(
            "_neg_vol_60"
        )
    )
    out = cs_centered_rank(out, col="_neg_vol_60", out_col="etf_low_vol_60d", eligible_col=eligible_col)
    return out.drop("_neg_vol_60")


def compute_etf_pv_factors(
    df: pl.DataFrame,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """按 symbol, dt 排序并纯内存计算可用的 ETF 量价/拥挤度因子。"""
    out = df.sort(["symbol", "dt"])
    out = factor_etf_mom_continuity(out, eligible_col=eligible_col)
    out = factor_etf_trend_r2(out, eligible_col=eligible_col)
    out = factor_etf_crowd_amt(out, eligible_col=eligible_col)
    out = factor_etf_sharpe_20d(out, eligible_col=eligible_col)
    out = factor_etf_mom_60d_skip5(out, eligible_col=eligible_col)
    out = factor_etf_up_vol_ratio_20d(out, eligible_col=eligible_col)
    out = factor_etf_low_vol_60d(out, eligible_col=eligible_col)
    if "adj_open" in out.columns:
        out = factor_etf_intraday_vs_on_20d(out, eligible_col=eligible_col)
    if "amount" in out.columns:
        out = factor_etf_pv_corr_20d(out, eligible_col=eligible_col)
    return out


def _rolling_sector_centered_rank(
    df: pl.DataFrame,
    src_col: str,
    out_col: str,
    sign: float = 1.0,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """对自下而上行业特征做纯因果滚动均值，并在候选池内做截面中心化秩变换。"""
    tmp_col = f"_{out_col}_raw"
    clean_src = pl.when(pl.col(src_col).is_finite()).then(pl.col(src_col)).otherwise(None)
    roll = clean_src.rolling_mean(window_size=int(window), min_samples=int(min_samples)).over("symbol")
    expr = (roll if sign >= 0 else -roll).alias(tmp_col)
    out = df.sort(["symbol", "dt"]).with_columns(expr)
    out = cs_centered_rank(out, col=tmp_col, out_col=out_col, eligible_col=eligible_col)
    return out.drop(tmp_col)


@register_factor("sec_breadth_20d")
def factor_sec_breadth_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业内部广度因子：成分股站上20日均线比例的20日均值 -> 截面中心化秩。"""
    return _rolling_sector_centered_rank(
        df,
        src_col="sec_breadth_above_ma20",
        out_col="sec_breadth_20d",
        sign=1.0,
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


@register_factor("sec_down_vol_20d")
def factor_sec_down_vol_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业分钟下行波动占比因子（负向）：成分股分钟下行方差占比越低得分越高 -> 截面中心化秩。"""
    return _rolling_sector_centered_rank(
        df,
        src_col="sec_down_vol_ratio_aw",
        out_col="sec_down_vol_20d",
        sign=-1.0,
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


@register_factor("sec_intraday_clv_20d")
def factor_sec_intraday_clv_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """行业成分股日内承接位置因子：成交额加权CLV的20日均值 -> 截面中心化秩。"""
    return _rolling_sector_centered_rank(
        df,
        src_col="sec_clv_aw",
        out_col="sec_intraday_clv_20d",
        sign=1.0,
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


@register_factor("sec_leader_spread_20d")
def factor_sec_leader_spread_20d(
    df: pl.DataFrame,
    window: int = 20,
    min_samples: int = 15,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """申万行业内部龙头领涨差因子：成交额加权收益减等权收益的20日均值 -> 截面中心化秩。"""
    return _rolling_sector_centered_rank(
        df,
        src_col="sec_leader_spread",
        out_col="sec_leader_spread_20d",
        sign=1.0,
        window=window,
        min_samples=min_samples,
        eligible_col=eligible_col,
    )


def compute_etf_sector_factors(
    df: pl.DataFrame,
    eligible_col: str | None = "in_pool",
) -> pl.DataFrame:
    """按已有自下而上行业特征列计算并追加全部可用的行业结构因子。"""
    out = df.sort(["symbol", "dt"])
    if "sec_breadth_above_ma20" in out.columns:
        out = factor_sec_breadth_20d(out, eligible_col=eligible_col)
    if "sec_down_vol_ratio_aw" in out.columns:
        out = factor_sec_down_vol_20d(out, eligible_col=eligible_col)
    if "sec_clv_aw" in out.columns:
        out = factor_sec_intraday_clv_20d(out, eligible_col=eligible_col)
    if "sec_leader_spread" in out.columns:
        out = factor_sec_leader_spread_20d(out, eligible_col=eligible_col)
    return out
