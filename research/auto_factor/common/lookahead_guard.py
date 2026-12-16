"""通用自动化防前视（Lookahead）篡改检测沙箱。

核心原理：构造或传入合成面板，将指定日期 `cutoff_dt` 之后的所有行情/特征做剧烈扰动，
分别计算因子后，严格断言截止 `cutoff_dt`（含）的所有输出值在误差 `atol` 内完全一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Sequence

import numpy as np
import polars as pl


@dataclass(frozen=True)
class LookaheadReport:
    """防前视篡改检查结果。"""

    ok: bool
    cutoff_dt: date
    max_abs_diff_by_col: dict[str, float]
    failed_cols: tuple[str, ...]


def build_synthetic_ohlcv_panel(
    n_stocks: int = 10,
    n_days: int = 100,
    seed: int = 42,
    include_min_k: bool = True,
) -> tuple[pl.DataFrame, list[date]]:
    """构造包含完整日频（与可选 min_k 聚合）字段的合成多股面板。"""
    rng = np.random.default_rng(seed)
    start = date(2024, 1, 2)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    industries = ["IND_A", "IND_A", "IND_A", "IND_B", "IND_B", "IND_B", "IND_C", "IND_C", "IND_D", "IND_D"]
    rows: list[dict[str, object]] = []

    for si in range(n_stocks):
        sym = f"{600000 + si:06d}.SH"
        close_px = 10.0 + si * 1.7
        for di, dt in enumerate(dates):
            overnight = float(rng.normal(0.0002, 0.008)) if di > 0 else 0.0
            intraday = float(rng.normal(0.0003, 0.018))
            open_px = max(1.0, close_px * (1.0 + overnight))
            prev_close = close_px
            close_px = max(1.0, open_px * (1.0 + intraday))
            high_px = max(open_px, close_px) * (1.0 + float(rng.uniform(0.001, 0.025)))
            low_px = min(open_px, close_px) * (1.0 - float(rng.uniform(0.001, 0.025)))
            amt = float(8e7 * np.exp(rng.normal(0.0, 0.35)))
            vol = amt / max(close_px, 1e-6)
            rec: dict[str, object] = {
                "symbol": sym,
                "dt": dt,
                "adj_open": open_px,
                "adj_high": high_px,
                "adj_low": low_px,
                "adj_close": close_px,
                "volume": vol,
                "amount": amt,
                "amt_ma20": amt * float(rng.uniform(0.85, 1.15)),
                "ret_1d": (close_px / prev_close - 1.0) if di > 0 else None,
                "industry_code": industries[si % len(industries)],
                "log_amt_ma20": float(np.log(amt)),
                "tradable": True,
            }
            if include_min_k:
                rec.update(
                    {
                        "intra_vwap_bias": float(rng.normal(0.0, 0.01)),
                        "intra_ret_vol": float(rng.uniform(0.0005, 0.005)),
                        "intra_pv_corr": float(rng.uniform(-0.6, 0.6)),
                        "open30_amt_ratio": float(rng.uniform(0.08, 0.35)),
                        "close30_amt_ratio": float(rng.uniform(0.08, 0.30)),
                    }
                )
            rows.append(rec)

    panel = pl.DataFrame(rows).sort(["symbol", "dt"])
    return panel, dates


def perturb_after_cutoff(
    df: pl.DataFrame,
    cutoff_dt: date,
    cols: Sequence[str] | None = None,
) -> pl.DataFrame:
    """对 `dt > cutoff_dt` 的数值特征施加非均匀强扰动，用于检测隐蔽未来函数。"""
    default_cols = (
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "volume",
        "amount",
        "amt_ma20",
        "ret_1d",
        "log_amt_ma20",
        "intra_vwap_bias",
        "intra_ret_vol",
        "intra_pv_corr",
        "open30_amt_ratio",
        "close30_amt_ratio",
    )
    target_cols = [c for c in (cols or default_cols) if c in df.columns]
    exprs: list[pl.Expr] = []
    for idx, col in enumerate(target_cols):
        mult = 5.0 + idx * 1.3
        offset = 0.25 * ((-1.0) ** idx)
        exprs.append(
            pl.when(pl.col("dt") > cutoff_dt)
            .then(pl.col(col) * mult + offset)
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
        if nan_mismatch or not np.allclose(a, b, rtol=0.0, atol=atol, equal_nan=True):
            failed.append(col)

    return LookaheadReport(
        ok=(len(failed) == 0),
        cutoff_dt=cutoff_dt,
        max_abs_diff_by_col=max_diff_by_col,
        failed_cols=tuple(failed),
    )


def assert_no_lookahead(
    compute_fn: Callable[[pl.DataFrame], pl.DataFrame],
    output_cols: Sequence[str],
    **kwargs: object,
) -> LookaheadReport:
    """执行防前视检查，若任一列存在泄漏则直接抛出 AssertionError。"""
    report = check_no_lookahead(compute_fn, output_cols, **kwargs)  # type: ignore[arg-type]
    if not report.ok:
        raise AssertionError(
            f"Lookahead leakage detected at cutoff={report.cutoff_dt} in columns={report.failed_cols}: "
            f"{report.max_abs_diff_by_col}"
        )
    return report
