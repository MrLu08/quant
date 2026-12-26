"""通用自动化防前视（Lookahead）篡改检测沙箱。

核心原理：构造或传入合成面板，将指定日期 `cutoff_dt` 之后的所有原始行情与 `__intra__*`
缓存列做剧烈扰动，分别计算因子后，严格断言截止 `cutoff_dt`（含）的所有输出值在误差 `atol` 内完全一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Sequence

import numpy as np
import polars as pl

from research.auto_factor.formula_miner.dsl import (
    FIELD_SPECS,
    enumerate_valid_intra_calls,
    intra_cache_col,
)


@dataclass(frozen=True)
class LookaheadReport:
    """防前视篡改检查结果。"""

    ok: bool
    cutoff_dt: date
    max_abs_diff_by_col: dict[str, float]
    failed_cols: tuple[str, ...]


def _sample_intra_value(rng: np.random.Generator, op_name: str) -> float:
    if op_name == "intra_ret":
        return float(rng.normal(0.0, 0.015))
    if op_name in ("intra_amt_ratio", "intra_down_vol_ratio", "intra_price_pos"):
        return float(rng.uniform(0.05, 0.95))
    if op_name == "intra_ret_vol":
        return float(rng.uniform(0.0005, 0.005))
    if op_name == "intra_ret_skew":
        return float(rng.normal(0.0, 0.8))
    if op_name == "intra_pv_corr":
        return float(rng.uniform(-0.6, 0.6))
    if op_name == "intra_vwap_bias":
        return float(rng.normal(0.0, 0.01))
    return float(rng.normal(0.0, 0.01))


def build_synthetic_ohlcv_panel(
    n_stocks: int = 10,
    n_days: int = 100,
    seed: int = 42,
    include_min_k: bool = True,
) -> tuple[pl.DataFrame, list[date]]:
    """构造包含 10 个纯原始日频列与全部合法 `__intra__*` 缓存列的合成多股面板。"""
    rng = np.random.default_rng(seed)
    start = date(2024, 1, 2)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    industries = ["IND_A", "IND_A", "IND_A", "IND_B", "IND_B", "IND_B", "IND_C", "IND_C", "IND_D", "IND_D"]
    valid_calls = enumerate_valid_intra_calls() if include_min_k else ()

    symbols: list[str] = []
    dts: list[date] = []
    adj_open: list[float] = []
    adj_high: list[float] = []
    adj_low: list[float] = []
    adj_close: list[float] = []
    volume: list[float] = []
    amount: list[float] = []
    turn: list[float] = []
    circ_mv: list[float] = []
    buy_value: list[float] = []
    sell_value: list[float] = []
    ind_codes: list[str] = []
    log_amt_ma20: list[float] = []
    tradable: list[bool] = []

    for si in range(n_stocks):
        sym = f"{600000 + si:06d}.SH"
        close_px = 10.0 + si * 1.7
        for di, dt in enumerate(dates):
            overnight = float(rng.normal(0.0002, 0.008)) if di > 0 else 0.0
            intraday = float(rng.normal(0.0003, 0.018))
            open_px = max(1.0, close_px * (1.0 + overnight))
            close_px = max(1.0, open_px * (1.0 + intraday))
            high_px = max(open_px, close_px) * (1.0 + float(rng.uniform(0.001, 0.025)))
            low_px = min(open_px, close_px) * (1.0 - float(rng.uniform(0.001, 0.025)))
            amt = float(8e7 * np.exp(rng.normal(0.0, 0.35)))
            vol = amt / max(close_px, 1e-6)
            turn_pct = float(rng.uniform(0.5, 8.0))
            cmv = amt / (turn_pct / 100.0)
            buy_share = float(rng.uniform(0.35, 0.65))
            b_val = amt * buy_share
            s_val = amt - b_val
            symbols.append(sym)
            dts.append(dt)
            adj_open.append(open_px)
            adj_high.append(high_px)
            adj_low.append(low_px)
            adj_close.append(close_px)
            volume.append(vol)
            amount.append(amt)
            turn.append(turn_pct)
            circ_mv.append(cmv)
            buy_value.append(b_val)
            sell_value.append(s_val)
            ind_codes.append(industries[si % len(industries)])
            log_amt_ma20.append(float(np.log(amt)))
            tradable.append(True)

    data: dict[str, object] = {
        "symbol": symbols,
        "dt": dts,
        "adj_open": adj_open,
        "adj_high": adj_high,
        "adj_low": adj_low,
        "adj_close": adj_close,
        "volume": volume,
        "amount": amount,
        "turn": turn,
        "circ_mv": circ_mv,
        "buy_value": buy_value,
        "sell_value": sell_value,
        "industry_code": ind_codes,
        "log_amt_ma20": log_amt_ma20,
        "tradable": tradable,
    }
    n_rows = len(symbols)
    for op_name, sess, filt in valid_calls:
        col_name = intra_cache_col(op_name, sess, filt)
        vals = np.array([_sample_intra_value(rng, op_name) for _ in range(n_rows)], dtype=np.float32)
        data[col_name] = pl.Series(col_name, vals, dtype=pl.Float32)

    panel = pl.DataFrame(data).sort(["symbol", "dt"])
    return panel, dates


def perturb_after_cutoff(
    df: pl.DataFrame,
    cutoff_dt: date,
    cols: Sequence[str] | None = None,
) -> pl.DataFrame:
    """对 `dt > cutoff_dt` 的数值特征施加非均匀强扰动，用于检测隐蔽未来函数。"""
    intra_cols = [c for c in df.columns if c.startswith("__intra__")]
    default_cols = (
        *tuple(FIELD_SPECS.keys()),
        "log_amt_ma20",
        *intra_cols,
    )
    target_cols = [c for c in (cols or default_cols) if c in df.columns]
    exprs: list[pl.Expr] = []
    for idx, col in enumerate(target_cols):
        mult = 5.0 + (idx % 17) * 0.7
        offset = 0.25 * ((-1.0) ** idx)
        dtype = df.schema[col]
        exprs.append(
            pl.when(pl.col("dt") > cutoff_dt)
            .then((pl.col(col).cast(pl.Float64) * mult + offset).cast(dtype))
            .otherwise(pl.col(col))
            .alias(col)
        )
    return df.with_columns(exprs)


def check_no_lookahead(
    compute_fn: Callable[[pl.DataFrame], pl.DataFrame],
    output_cols: Sequence[str],
    *,
    panel: pl.DataFrame | None = None,
    cutoff_idx: int = 70,
    include_min_k: bool = True,
    atol: float = 1e-12,
) -> LookaheadReport:
    """对比原面板与 T+1 后强扰动面板，校验 `dt <= cutoff_dt` 下所有输出列严格一致。"""
    if panel is None:
        base_panel, dates = build_synthetic_ohlcv_panel(include_min_k=include_min_k)
        cutoff_dt = dates[cutoff_idx]
    else:
        base_panel = panel.sort(["symbol", "dt"])
        unique_dates = base_panel.get_column("dt").unique().sort().to_list()
        cutoff_dt = unique_dates[cutoff_idx]

    perturbed = perturb_after_cutoff(base_panel, cutoff_dt)
    orig_out = compute_fn(base_panel).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])
    pert_out = compute_fn(perturbed).filter(pl.col("dt") <= cutoff_dt).sort(["symbol", "dt"])

    max_diff_by_col: dict[str, float] = {}
    failed: list[str] = []
    for col in output_cols:
        a = orig_out.get_column(col).to_numpy().astype(float)
        b = pert_out.get_column(col).to_numpy().astype(float)
        nan_mismatch = bool(np.any(np.isnan(a) != np.isnan(b)))
        valid = ~(np.isnan(a) | np.isnan(b))
        max_diff = float(np.max(np.abs(a[valid] - b[valid]))) if np.any(valid) else 0.0
        if nan_mismatch:
            max_diff = float("inf")
        max_diff_by_col[col] = max_diff
        if nan_mismatch or max_diff > atol:
            failed.append(col)

    return LookaheadReport(
        ok=(len(failed) == 0),
        cutoff_dt=cutoff_dt,
        max_abs_diff_by_col=max_diff_by_col,
        failed_cols=tuple(failed),
    )
