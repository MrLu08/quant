"""AKQuant 0.4.x 横截面 Top-N 组合回测适配器（纯内存，零落盘）。

设计要点：
1. 严格无前视偏差：调仓日 T 日 `on_cross_section` 仅使用 T 日收盘可得的打分 `score`，
   配合 `fill_policy=akquant.NextOpen()` 在 T+1 日开盘价撮合，并开启 A 股 T+1 限制。
2. 复权价格归一化：将每只标的的后复权 OHLC 除以该标的在样本末期的复权因子，
   保持收益率与后复权 100% 数学等价的同时，使股价处于真实 A 股元级尺度，
   避免 `lot_size=100` 下因后复权因子放大百倍而触发大量资金不足拒单。
3. 性能剪枝等价性：仅向事件引擎注入在全周期调仓日曾入选过 Top-N 的活跃标的，
   与注入全市场 5,000+ 标的在订单与净值上 100% 等价，大幅降低事件调度耗时。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import akquant as aq
import numpy as np
import pandas as pd
import polars as pl


class CrossSectionTopNStrategy(aq.Strategy):
    """无参构造的多因子横截面 Top-N 调仓策略（支持可选换手缓冲带 Buffer）。"""

    _scores_by_date: dict[date, dict[str, float]] = {}
    _ranked_hold_by_date: dict[date, list[str]] = {}
    _rebal_dates: set[date] = set()
    _top_n: int = 50
    _hold_top_n: int | None = None
    _rebalance_tolerance: float = 0.0

    def on_cross_section(self, trading_date: date, timestamp: int) -> None:
        if trading_date not in self._rebal_dates:
            return
        if self._hold_top_n is not None and self._hold_top_n > self._top_n:
            ranked_hold = self._ranked_hold_by_date.get(trading_date)
            if not ranked_hold:
                return
            hold_set = set(ranked_hold)
            rank_idx = {s: i for i, s in enumerate(ranked_hold)}
            held = sorted(
                [s for s, qty in self.positions.items() if qty > 0 and s in hold_set],
                key=lambda s: rank_idx[s],
            )
            kept = held[: self._top_n]
            kept_set = set(kept)
            need = self._top_n - len(kept)
            candidates = [s for s in ranked_hold[: self._top_n] if s not in kept_set]
            target_syms = kept + candidates[:need]
            if not target_syms:
                return
            w = 1.0 / len(target_syms)
            self.rebalance_weights(
                target_weights={s: w for s in target_syms},
                liquidate_unmentioned=True,
                rebalance_tolerance=self._rebalance_tolerance,
            )
            return

        scores = self._scores_by_date.get(trading_date)
        if not scores:
            return
        self.rebalance_to_topn(
            scores=scores,
            top_n=self._top_n,
            weight_mode="equal",
            long_only=True,
            min_score=-1e9,
            liquidate_unmentioned=True,
            rebalance_tolerance=self._rebalance_tolerance,
        )


def _extract_reject_summary(res: Any) -> tuple[int, list[dict[str, Any]]]:
    """从 orders_df 直接统计真实拒单笔数与 Top-5 拒单原因（不静默吞错）。"""
    orders_df = getattr(res, "orders_df", None)
    if orders_df is None or orders_df.empty or "status" not in orders_df.columns:
        return 0, []
    rej = orders_df[orders_df["status"].astype(str).str.lower().str.contains("reject", na=False)]
    if rej.empty:
        return 0, []
    if "reject_reason" in rej.columns:
        reasons = (
            rej["reject_reason"]
            .fillna("unknown")
            .astype(str)
            .map(lambda s: s.split("Required:")[0].strip() if "Required:" in s else s)
        )
    else:
        reasons = pd.Series(["rejected"] * len(rej))
    counts = reasons.value_counts().head(5)
    top_rejects = [{"reason": str(k), "count": int(v)} for k, v in counts.items()]
    return int(len(rej)), top_rejects


def _segment_metrics(daily_ret: pd.Series, start_dt: date | None, end_dt: date | None) -> dict[str, float]:
    """按日期区间从日度收益率序列切片计算年化收益、波动、夏普与最大回撤。"""
    if daily_ret is None or len(daily_ret) == 0:
        return {"n_days": 0, "total_return_pct": 0.0, "ann_return": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0}
    s = daily_ret.copy()
    idx_dates = pd.to_datetime(s.index).date
    mask = np.ones(len(s), dtype=bool)
    if start_dt is not None:
        mask &= idx_dates >= start_dt
    if end_dt is not None:
        mask &= idx_dates <= end_dt
    sub = s.iloc[mask].dropna().to_numpy(dtype=float)
    n = len(sub)
    if n == 0:
        return {"n_days": 0, "total_return_pct": 0.0, "ann_return": 0.0, "ann_vol": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0}
    nav = np.cumprod(1.0 + sub)
    tot_ret = float(nav[-1] - 1.0)
    ann_ret = float(nav[-1] ** (252.0 / n) - 1.0) if nav[-1] > 0 else -1.0
    sd = float(np.std(sub, ddof=1)) if n > 1 else 0.0
    ann_vol = sd * float(np.sqrt(252.0))
    sharpe = float(np.mean(sub) / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    peak = np.maximum.accumulate(nav)
    mdd = float(np.min(nav / peak - 1.0))
    return {
        "n_days": int(n),
        "total_return_pct": tot_ret * 100.0,
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd_pct": abs(mdd) * 100.0,
    }


def run_cross_section_backtest(
    df: pl.DataFrame,
    score_col: str = "score",
    rebalance_freq: int = 5,
    top_n: int = 50,
    hold_top_n: int | None = None,
    rebalance_tolerance: float = 0.0,
    initial_cash: float = 1_000_000.0,
    broker_profile: str = "cn_stock_t1_low_fee",
    is_end: str | None = None,
    oos_start: str | None = None,
    export_report_path: str | None = None,
    export_review_path: str | None = None,
    review_top_symbols: int = 5,
    report_title: str = "Phase 0 基线策略回测报告（五因子等权 Top-50）",
) -> dict[str, Any]:
    """基于内存 Polars 面板运行 AKQuant 横截面组合回测并返回标准化结果。"""
    panel = df.select(
        ["symbol", "dt", "adj_open", "adj_high", "adj_low", "adj_close", "volume", "adj_factor", "tradable", score_col]
    ).sort(["dt", "symbol"])

    all_dates = panel.select("dt").unique().sort("dt").get_column("dt").to_list()
    rebal_dates = set(all_dates[::rebalance_freq])

    # 在全市场截面选出每个调仓日的可交易评分；并记录曾经入选过 Top-N 的活跃标的并集
    rebal_df = (
        panel.filter(
            pl.col("dt").is_in(list(rebal_dates))
            & pl.col("tradable")
            & pl.col(score_col).is_finite()
        )
        .sort(["dt", score_col], descending=[False, True])
    )

    scores_by_date: dict[date, dict[str, float]] = {}
    ranked_hold_by_date: dict[date, list[str]] = {}
    active_symbols: set[str] = set()
    use_buffer = hold_top_n is not None and hold_top_n > top_n
    for dt_val, grp in rebal_df.group_by("dt", maintain_order=True):
        key_dt = dt_val[0]
        top_grp = grp.head(top_n)
        sc_map = {r["symbol"]: float(r[score_col]) for r in top_grp.select(["symbol", score_col]).iter_rows(named=True)}
        if sc_map:
            scores_by_date[key_dt] = sc_map
            active_symbols.update(sc_map.keys())
        if use_buffer and hold_top_n is not None:
            hold_list = grp.head(hold_top_n).get_column("symbol").to_list()
            if hold_list:
                ranked_hold_by_date[key_dt] = hold_list

    full_universe_count = int(panel.select("symbol").n_unique())
    active_list = sorted(active_symbols)
    if not active_list:
        raise ValueError("No tradable symbols selected on rebalance dates.")

    # 仅保留活跃标的并按样本末期 adj_factor 归一化价格（保持真实元级价格，收益等价于后复权）
    last_factor = (
        panel.filter(pl.col("symbol").is_in(active_list))
        .group_by("symbol")
        .agg(pl.col("adj_factor").last().alias("last_adj_factor"))
    )
    aq_pl = (
        panel.filter(pl.col("symbol").is_in(active_list))
        .join(last_factor, on="symbol", how="left")
        .with_columns(
            pl.col("dt").cast(pl.Datetime("ns")).alias("timestamp"),
            (pl.col("adj_open") / pl.col("last_adj_factor")).alias("open"),
            (pl.col("adj_high") / pl.col("last_adj_factor")).alias("high"),
            (pl.col("adj_low") / pl.col("last_adj_factor")).alias("low"),
            (pl.col("adj_close") / pl.col("last_adj_factor")).alias("close"),
        )
        .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        .sort(["timestamp", "symbol"])
    )
    aq_pd = aq_pl.to_pandas()
    del aq_pl, last_factor, panel

    strat = CrossSectionTopNStrategy()
    strat._scores_by_date = scores_by_date
    strat._ranked_hold_by_date = ranked_hold_by_date
    strat._rebal_dates = rebal_dates
    strat._top_n = top_n
    strat._hold_top_n = hold_top_n
    strat._rebalance_tolerance = float(rebalance_tolerance)

    res = aq.run_backtest(
        data=aq_pd,
        strategy=strat,
        symbols=active_list,
        initial_cash=initial_cash,
        broker_profile=broker_profile,
        fill_policy=aq.NextOpen(),
        history_depth=0,
        show_progress=False,
    )

    metrics_map: dict[str, Any] = {}
    if getattr(res, "metrics_df", None) is not None and not res.metrics_df.empty:
        metrics_map = {str(idx): row["value"] for idx, row in res.metrics_df.iterrows()}

    rejected_orders_count, top_rejects = _extract_reject_summary(res)

    daily_ret = getattr(res, "daily_returns", None)
    is_end_dt = date.fromisoformat(is_end) if is_end else None
    oos_start_dt = date.fromisoformat(oos_start) if oos_start else None

    exported_files: dict[str, str | None] = {"report": None, "review": None}
    if export_report_path:
        report_path = Path(export_report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        res.viz.report(
            title=report_title,
            filename=str(report_path),
            show=False,
            compact_currency=True,
            include_trade_kline=False,
            curve_freq="D",
        )
        exported_files["report"] = str(report_path)

    if export_review_path:
        review_path = Path(export_review_path)
        review_path.parent.mkdir(parents=True, exist_ok=True)
        top_syms: list[str] = []
        trades_df = getattr(res, "trades_df", None)
        orders_df = getattr(res, "orders_df", None)
        if trades_df is not None and not trades_df.empty and "symbol" in trades_df.columns:
            top_syms = trades_df["symbol"].value_counts().head(review_top_symbols).index.tolist()
        elif orders_df is not None and not orders_df.empty and "symbol" in orders_df.columns:
            top_syms = orders_df["symbol"].value_counts().head(review_top_symbols).index.tolist()
        if not top_syms:
            top_syms = active_list[:review_top_symbols]
        review_data = {
            sym: g.set_index("timestamp").drop(columns=["symbol"])
            for sym, g in aq_pd[aq_pd["symbol"].isin(top_syms)].groupby("symbol")
        }
        res.viz.review(
            market_data=review_data,
            symbols=top_syms,
            title=f"{report_title} · Top-{len(top_syms)} 活跃标的复盘",
            filename=str(review_path),
            show=False,
        )
        exported_files["review"] = str(review_path)

    return {
        "full_universe_count": full_universe_count,
        "active_symbols_count": len(active_list),
        "rebalance_dates_count": len(scores_by_date),
        "orders_count": int(len(res.orders_df)) if getattr(res, "orders_df", None) is not None else 0,
        "trades_count": int(len(res.trades_df)) if getattr(res, "trades_df", None) is not None else 0,
        "metrics": {
            "total_return_pct": float(metrics_map.get("total_return_pct", 0.0)),
            "annualized_return": float(metrics_map.get("annualized_return", 0.0)),
            "volatility": float(metrics_map.get("volatility", 0.0)),
            "sharpe_ratio": float(metrics_map.get("sharpe_ratio", 0.0)),
            "max_drawdown_pct": float(metrics_map.get("max_drawdown_pct", 0.0)),
            "total_commission": float(metrics_map.get("total_commission", 0.0)),
            "closed_trade_count": float(metrics_map.get("closed_trade_count", 0.0)),
            "execution_count": float(metrics_map.get("execution_count", 0.0)),
            "win_rate": float(metrics_map.get("win_rate", 0.0)),
            "exposure_time_pct": float(metrics_map.get("exposure_time_pct", 0.0)),
            "end_market_value": float(metrics_map.get("end_market_value", initial_cash)),
        },
        "segments": {
            "ALL": _segment_metrics(daily_ret, None, None),
            "IS": _segment_metrics(daily_ret, None, is_end_dt) if is_end_dt else {},
            "OOS": _segment_metrics(daily_ret, oos_start_dt, None) if oos_start_dt else {},
        },
        "rejected_orders_count": rejected_orders_count,
        "top_reject_reasons": top_rejects,
        "exported_files": exported_files,
    }


class TargetWeightStrategy(aq.Strategy):
    """基于调仓日目标权重的 AKQuant 策略（用于 ETF 轮动与定制权重要求）。"""

    _weights_by_date: dict[date, dict[str, float]] = {}
    _rebalance_tolerance: float = 0.005

    def on_cross_section(self, trading_date: date, timestamp: int) -> None:
        weights = self._weights_by_date.get(trading_date)
        if weights is None:
            return
        self.rebalance_weights(
            target_weights=weights,
            liquidate_unmentioned=True,
            rebalance_tolerance=self._rebalance_tolerance,
        )


def _annual_returns_by_year(daily_ret: pd.Series | None) -> dict[str, float]:
    """按自然年汇总日度收益率序列的年度复合收益率。"""
    if daily_ret is None or len(daily_ret) == 0:
        return {}
    s = daily_ret.dropna()
    if len(s) == 0:
        return {}
    years = pd.to_datetime(s.index).year
    out: dict[str, float] = {}
    for yr in sorted(set(int(y) for y in years)):
        sub = s.iloc[years == yr].to_numpy(dtype=float)
        if len(sub) > 0:
            out[str(yr)] = float(np.prod(1.0 + sub) - 1.0)
    return out


def prepare_target_weight_market_data(
    df: pl.DataFrame,
    active_list: list[str] | None = None,
) -> pd.DataFrame:
    """将 Polars 后复权面板一次性转换为末期复权归一化后的 AKQuant 行情表，供多相位回测复用。"""
    sub = df.filter(pl.col("symbol").is_in(active_list)) if active_list is not None else df
    panel = sub.select(
        ["symbol", "dt", "adj_open", "adj_high", "adj_low", "adj_close", "volume", "adj_factor"]
    ).sort(["dt", "symbol"])
    last_factor = panel.group_by("symbol").agg(pl.col("adj_factor").last().alias("last_adj_factor"))
    return (
        panel.join(last_factor, on="symbol", how="left")
        .with_columns(
            pl.col("dt").cast(pl.Datetime("ns")).alias("timestamp"),
            (pl.col("adj_open") / pl.col("last_adj_factor")).alias("open"),
            (pl.col("adj_high") / pl.col("last_adj_factor")).alias("high"),
            (pl.col("adj_low") / pl.col("last_adj_factor")).alias("low"),
            (pl.col("adj_close") / pl.col("last_adj_factor")).alias("close"),
        )
        .select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        .sort(["timestamp", "symbol"])
        .to_pandas()
    )


def run_target_weight_backtest(
    df: pl.DataFrame | None,
    target_weights_by_date: dict[date, dict[str, float]],
    initial_cash: float = 1_000_000.0,
    commission_rate: float = 0.0001,
    stamp_tax_rate: float = 0.0,
    transfer_fee_rate: float = 0.0,
    min_commission: float = 1.0,
    slippage_rate: float = 0.0002,
    volume_limit_pct: float = 0.25,
    lot_size: int = 100,
    t_plus_one: bool = True,
    rebalance_tolerance: float = 0.005,
    is_end: str | None = None,
    oos_start: str | None = None,
    export_report_path: str | None = None,
    report_title: str = "ETF 轮动策略回测报告",
    include_daily_returns: bool = False,
    precomputed_data: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """按显式目标权重与 ETF 免印花税费率运行 AKQuant 回测。"""
    active_list = sorted({sym for w in target_weights_by_date.values() for sym in w.keys()})
    if not active_list:
        raise ValueError("target_weights_by_date contains no target symbols.")

    if precomputed_data is not None:
        aq_pd = precomputed_data[precomputed_data["symbol"].isin(active_list)]
    else:
        if df is None:
            raise ValueError("df must be provided when precomputed_data is None.")
        aq_pd = prepare_target_weight_market_data(df, active_list=active_list)

    strat = TargetWeightStrategy()
    strat._weights_by_date = target_weights_by_date
    strat._rebalance_tolerance = float(rebalance_tolerance)

    res = aq.run_backtest(
        data=aq_pd,
        strategy=strat,
        symbols=active_list,
        initial_cash=float(initial_cash),
        commission_rate=float(commission_rate),
        stamp_tax_rate=float(stamp_tax_rate),
        transfer_fee_rate=float(transfer_fee_rate),
        min_commission=float(min_commission),
        slippage={"type": "percent", "value": float(slippage_rate)},
        volume_limit_pct=float(volume_limit_pct),
        lot_size=int(lot_size),
        t_plus_one=bool(t_plus_one),
        fill_policy=aq.NextOpen(),
        history_depth=0,
        show_progress=False,
    )

    metrics_map: dict[str, Any] = {}
    if getattr(res, "metrics_df", None) is not None and not res.metrics_df.empty:
        metrics_map = {str(idx): row["value"] for idx, row in res.metrics_df.iterrows()}

    rejected_orders_count, top_rejects = _extract_reject_summary(res)

    daily_ret = getattr(res, "daily_returns", None)
    is_end_dt = date.fromisoformat(is_end) if is_end else None
    oos_start_dt = date.fromisoformat(oos_start) if oos_start else None

    exported_files: dict[str, str | None] = {"report": None}
    if export_report_path:
        report_path = Path(export_report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        res.viz.report(
            title=report_title,
            filename=str(report_path),
            show=False,
            compact_currency=True,
            include_trade_kline=False,
            curve_freq="D",
        )
        exported_files["report"] = str(report_path)

    out: dict[str, Any] = {
        "active_symbols_count": len(active_list),
        "rebalance_dates_count": len(target_weights_by_date),
        "orders_count": int(len(res.orders_df)) if getattr(res, "orders_df", None) is not None else 0,
        "trades_count": int(len(res.trades_df)) if getattr(res, "trades_df", None) is not None else 0,
        "metrics": {
            "total_return_pct": float(metrics_map.get("total_return_pct", 0.0)),
            "annualized_return": float(metrics_map.get("annualized_return", 0.0)),
            "volatility": float(metrics_map.get("volatility", 0.0)),
            "sharpe_ratio": float(metrics_map.get("sharpe_ratio", 0.0)),
            "max_drawdown_pct": float(metrics_map.get("max_drawdown_pct", 0.0)),
            "total_commission": float(metrics_map.get("total_commission", 0.0)),
            "closed_trade_count": float(metrics_map.get("closed_trade_count", 0.0)),
            "execution_count": float(metrics_map.get("execution_count", 0.0)),
            "win_rate": float(metrics_map.get("win_rate", 0.0)),
            "exposure_time_pct": float(metrics_map.get("exposure_time_pct", 0.0)),
            "end_market_value": float(metrics_map.get("end_market_value", initial_cash)),
        },
        "segments": {
            "ALL": _segment_metrics(daily_ret, None, None),
            "IS": _segment_metrics(daily_ret, None, is_end_dt) if is_end_dt else {},
            "OOS": _segment_metrics(daily_ret, oos_start_dt, None) if oos_start_dt else {},
        },
        "annual_returns": _annual_returns_by_year(daily_ret),
        "rejected_orders_count": rejected_orders_count,
        "top_reject_reasons": top_rejects,
        "exported_files": exported_files,
    }
    if include_daily_returns:
        out["daily_returns"] = (
            {pd.Timestamp(dt).date(): float(val) for dt, val in daily_ret.dropna().items()}
            if daily_ret is not None
            else {}
        )
    return out
