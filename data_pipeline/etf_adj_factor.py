"""Pure-local geometric back-adjustment (HFQ) engine and jump-scan QA for ETFs."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_etf_adj_factors(
    day_k_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute geometric back-adjustment factors from raw ETF `day_k`, splits, and dividends.

    Alignment rules:
    - Split event (`split_ratio > 0`) takes effect on the first trading date strictly AFTER `split_date`.
    - Dividend event (`cash_div > 0`) takes effect on the first trading date `>= ex_dividend_date`
      (falling back to `record_date` if `ex_dividend_date` is empty).
    Events falling on or before an ETF's first trading day, or after its last trading day, are ignored.
    """
    required_cols = {"market", "code", "date", "raw_close"}
    if not required_cols.issubset(day_k_df.columns):
        raise ValueError(f"day_k_df missing required columns: {required_cols - set(day_k_df.columns)}")

    if day_k_df.empty:
        empty = pd.DataFrame(
            columns=[
                "market",
                "code",
                "symbol",
                "date",
                "raw_close",
                "split_ratio",
                "cash_div",
                "adj_factor",
                "hfq_close",
                "source",
            ]
        )
        return empty, {"matched_split_events": 0, "matched_dividend_events": 0, "skipped_anomalous_divs": 0}

    df = day_k_df.sort_values(["market", "code", "date"]).reset_index(drop=True)
    splits_by_code: dict[str, list[tuple[str, float]]] = {}
    if not splits_df.empty:
        valid_splits = splits_df[
            splits_df["split_ratio"].notna()
            & np.isfinite(splits_df["split_ratio"])
            & (splits_df["split_ratio"] > 0)
            & (splits_df["split_date"].astype(str).str.len() >= 10)
        ]
        for code, sd, sr in zip(
            valid_splits["code"].astype(str),
            valid_splits["split_date"].astype(str).str[:10],
            valid_splits["split_ratio"].astype(float),
        ):
            splits_by_code.setdefault(code, []).append((sd, sr))

    divs_by_code: dict[str, list[tuple[str, float]]] = {}
    if not dividends_df.empty:
        eff_dates = dividends_df["ex_dividend_date"].fillna("").astype(str).str.strip()
        fallback = dividends_df["record_date"].fillna("").astype(str).str.strip()
        eff_dates = eff_dates.where(eff_dates.str.len() >= 10, fallback).str[:10]
        valid_divs = dividends_df.assign(_eff_date=eff_dates)
        valid_divs = valid_divs[
            valid_divs["cash_div"].notna()
            & np.isfinite(valid_divs["cash_div"])
            & (valid_divs["cash_div"] > 0)
            & (valid_divs["_eff_date"].str.len() >= 10)
        ]
        for code, ed, cd in zip(
            valid_divs["code"].astype(str),
            valid_divs["_eff_date"].astype(str),
            valid_divs["cash_div"].astype(float),
        ):
            divs_by_code.setdefault(code, []).append((ed, cd))

    n_total = len(df)
    split_col = np.ones(n_total, dtype=np.float64)
    div_col = np.zeros(n_total, dtype=np.float64)
    factor_col = np.ones(n_total, dtype=np.float64)
    hfq_col = np.empty(n_total, dtype=np.float64)

    dates_all = df["date"].astype(str).tolist()
    closes_all = df["raw_close"].to_numpy(dtype=np.float64)
    codes_all = df["code"].astype(str).tolist()
    markets_all = df["market"].astype(str).tolist()
    symbols_all = [f"{c}.{m}" for m, c in zip(markets_all, codes_all)]

    matched_splits = 0
    matched_divs = 0
    skipped_anomalous_divs = 0

    group_starts = [0]
    for i in range(1, n_total):
        if codes_all[i] != codes_all[i - 1] or markets_all[i] != markets_all[i - 1]:
            group_starts.append(i)
    group_starts.append(n_total)

    for g_idx in range(len(group_starts) - 1):
        start = group_starts[g_idx]
        end = group_starts[g_idx + 1]
        code = codes_all[start]
        g_dates = dates_all[start:end]
        g_closes = closes_all[start:end]
        n = end - start

        s_events = splits_by_code.get(code)
        d_events = divs_by_code.get(code)

        if not s_events and not d_events:
            hfq_col[start:end] = g_closes
            continue

        local_split = np.ones(n, dtype=np.float64)
        local_div = np.zeros(n, dtype=np.float64)

        if s_events:
            for sd, sr in s_events:
                pos = bisect_right(g_dates, sd)
                if 1 <= pos < n:
                    local_split[pos] *= sr
                    matched_splits += 1

        if d_events:
            for ed, cd in d_events:
                pos = bisect_left(g_dates, ed)
                if 1 <= pos < n:
                    local_div[pos] += cd
                    matched_divs += 1

        local_factor = np.ones(n, dtype=np.float64)
        cur = 1.0
        for i in range(1, n):
            mult = 1.0
            if local_split[i] != 1.0:
                mult *= local_split[i]
            if local_div[i] > 0.0:
                prev_c = g_closes[i - 1]
                if prev_c > local_div[i] and math.isfinite(prev_c):
                    mult *= prev_c / (prev_c - local_div[i])
                else:
                    skipped_anomalous_divs += 1
            cur *= mult
            local_factor[i] = cur

        split_col[start:end] = local_split
        div_col[start:end] = local_div
        factor_col[start:end] = local_factor
        hfq_col[start:end] = g_closes * local_factor

    out = pd.DataFrame(
        {
            "market": df["market"].astype(str),
            "code": df["code"].astype(str),
            "symbol": symbols_all,
            "date": df["date"].astype(str),
            "raw_close": closes_all,
            "split_ratio": split_col,
            "cash_div": div_col,
            "adj_factor": factor_col,
            "hfq_close": hfq_col,
            "source": "local_geometric(day_k+fund_events)",
        }
    )
    stats = {
        "matched_split_events": matched_splits,
        "matched_dividend_events": matched_divs,
        "skipped_anomalous_divs": skipped_anomalous_divs,
    }
    return out, stats


def load_raw_etf_day_k(data_dir: Path, universe_df: pd.DataFrame) -> pd.DataFrame:
    """Load raw ETF `day_k` rows for `etf_universe` symbols via read-only DuckDB."""
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        con.register("etf_univ", universe_df[["market_raw", "code"]].rename(columns={"market_raw": "market"}))
        day_k_glob = str(data_dir / "raw" / "day_k" / "day_k_*.parquet")
        return con.execute(
            f"""
            SELECT
                d.market,
                d.code,
                substr(CAST(d.date AS VARCHAR), 1, 10) AS date,
                d.close / 1000.0 AS raw_close,
                d.amount / 1.0 AS amount
            FROM read_parquet('{day_k_glob}') d
            INNER JOIN etf_univ u
                ON d.market = u.market AND d.code = u.code
            ORDER BY d.market, d.code, date
            """
        ).df()
    finally:
        con.close()


def run_jump_scan(
    adj_df: pd.DataFrame,
    amount_series: pd.Series,
    meta_path: Path | None = None,
    threshold: float = 0.22,
    min_amount: float = 30_000_000.0,
) -> dict[str, Any]:
    """Scan liquid ETFs (`amount >= 30M` or `prev_amount >= 30M`) for >22% jumps before & after adj."""
    import duckdb

    con = duckdb.connect(":memory:")
    try:
        scan_in = adj_df[["symbol", "date", "raw_close", "hfq_close", "split_ratio", "cash_div"]].copy()
        scan_in["amount"] = amount_series.to_numpy(dtype=np.float64)
        con.register("etf_panel", scan_in)

        meta_join_sql = ""
        meta_col_sql = "'' AS name"
        if meta_path is not None and meta_path.exists():
            meta_join_sql = f"LEFT JOIN read_parquet('{meta_path}') m ON w.symbol = m.symbol"
            meta_col_sql = "coalesce(m.name, '') AS name"

        base_cte = """
        WITH w AS (
            SELECT
                symbol,
                date,
                raw_close,
                hfq_close,
                split_ratio,
                cash_div,
                amount,
                lag(raw_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_raw,
                lag(hfq_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_hfq,
                lag(amount) OVER (PARTITION BY symbol ORDER BY date) AS prev_amt
            FROM etf_panel
        ),
        rets AS (
            SELECT
                symbol,
                date,
                raw_close / prev_raw - 1.0 AS raw_ret,
                hfq_close / prev_hfq - 1.0 AS adj_ret,
                split_ratio,
                cash_div,
                amount,
                prev_amt
            FROM w
            WHERE prev_raw > 0 AND prev_hfq > 0
              AND (amount >= {min_amount} OR prev_amt >= {min_amount})
        )
        """

        windows = {
            "full_2014_2026": ("2014-01-01", "2026-12-31"),
            "min5_2024_2026": ("2024-10-11", "2026-12-31"),
        }
        results: dict[str, Any] = {}
        for w_name, (d1, d2) in windows.items():
            q = base_cte.format(min_amount=min_amount) + f"""
            SELECT
                count(*) FILTER (WHERE abs(raw_ret) > {threshold}) AS raw_jump_events,
                count(DISTINCT symbol) FILTER (WHERE abs(raw_ret) > {threshold}) AS raw_jump_etfs,
                count(*) FILTER (WHERE abs(adj_ret) > {threshold}) AS adj_jump_events,
                count(DISTINCT symbol) FILTER (WHERE abs(adj_ret) > {threshold}) AS adj_jump_etfs
            FROM rets
            WHERE date BETWEEN '{d1}' AND '{d2}'
            """
            raw_ev, raw_sym, adj_ev, adj_sym = [int(x or 0) for x in con.execute(q).fetchone()]

            rem_q = f"""
            WITH w AS (
                SELECT
                    symbol, date, raw_close, hfq_close, split_ratio, cash_div, amount,
                    lag(raw_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_raw,
                    lag(hfq_close) OVER (PARTITION BY symbol ORDER BY date) AS prev_hfq,
                    lag(amount) OVER (PARTITION BY symbol ORDER BY date) AS prev_amt
                FROM etf_panel
            )
            SELECT
                w.symbol,
                {meta_col_sql},
                w.date,
                round(w.raw_close / w.prev_raw - 1.0, 4) AS raw_ret,
                round(w.hfq_close / w.prev_hfq - 1.0, 4) AS adj_ret,
                w.split_ratio,
                w.cash_div,
                round(w.amount / 1e8, 2) AS amt_yi
            FROM w
            {meta_join_sql}
            WHERE w.prev_raw > 0 AND w.prev_hfq > 0
              AND (w.amount >= {min_amount} OR w.prev_amt >= {min_amount})
              AND w.date BETWEEN '{d1}' AND '{d2}'
              AND abs(w.hfq_close / w.prev_hfq - 1.0) > {threshold}
            ORDER BY abs(w.hfq_close / w.prev_hfq - 1.0) DESC
            LIMIT 30
            """
            rem_rows = con.execute(rem_q).df().to_dict(orient="records")
            results[w_name] = {
                "raw_jump_events": raw_ev,
                "raw_jump_etfs": raw_sym,
                "adj_jump_events": adj_ev,
                "adj_jump_etfs": adj_sym,
                "remaining_top30": rem_rows,
            }
        return results
    finally:
        con.close()
