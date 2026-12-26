"""将校验通过的统一 DSL AST 编译为纯内存向量化计算（eager_grid 单轨）。

核心设计：
1. 输入统一按 `["symbol", "dt"]` 排序；
2. 统一处理 `intra_*(sess, filt)`：零拷贝读取内存面板 `__intra__*` 缓存列（`eager_grid` 0ms 命中），缺失时直接抛出 `KeyError`；
3. 凡涉及分组窗口/截面归约（`ts_*` 按 `symbol`、`cs_*` 按 `dt`）的节点，全部逐级物化为临时列，
   彻底避免 Polars 嵌套 `.over()` 报错或跨组污染；
4. 所有节点输出经过有限值清洗（`inf`/`-inf`/`nan` 统一转为 `null`），并严格丢弃临时列。
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import polars as pl

from research.auto_factor.formula_miner.ast_guard import (
    DSLNode,
    extract_intra_calls,
    extract_required_fields,
    parse_dsl,
)
from research.auto_factor.formula_miner.dsl import OPERATOR_SPECS, intra_cache_col


def _rolling_argextrema_by_symbol(
    df: pl.DataFrame,
    x_name: str,
    d: int,
    min_s: int,
    *,
    is_max: bool,
) -> np.ndarray:
    """按已排序的 `(symbol, dt)` 面板做向量化滑窗 argmax/argmin（并列取最近一天）。"""
    n = df.height
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    vals = df.get_column(x_name).cast(pl.Float64).fill_null(float("nan")).to_numpy()
    sym_col = df.get_column("symbol")
    sym_breaks = (sym_col != sym_col.shift(1)).fill_null(True).to_numpy()
    starts = np.flatnonzero(sym_breaks)
    ends = np.append(starts[1:], n)

    if d <= 1:
        return np.where(np.isfinite(vals), 0.0, np.nan)

    denom = float(d - 1)
    fill_bad = -np.inf if is_max else np.inf
    pick_fn = np.argmax if is_max else np.argmin

    for s, e in zip(starts, ends):
        seg = vals[s:e]
        m = seg.shape[0]
        if m < min_s:
            continue
        padded = np.empty(m + d - 1, dtype=np.float64)
        padded[: d - 1] = np.nan
        padded[d - 1 :] = seg
        win = np.lib.stride_tricks.sliding_window_view(padded, d)[:, ::-1]
        fin = np.isfinite(win)
        cnt = fin.sum(axis=1)
        clean_win = np.where(fin, win, fill_bad)
        k = pick_fn(clean_win, axis=1)
        res = (d - 1 - k).astype(np.float64) / denom
        res[cnt < min_s] = np.nan
        out[s:e] = res
    return out


def _clean_finite(expr: pl.Expr) -> pl.Expr:
    return pl.when(expr.is_finite()).then(expr.cast(pl.Float64)).otherwise(None)


def diagnose_factor_quality(
    df: pl.DataFrame,
    col: str,
    *,
    eligible_col: str | None = "eligible_pool",
    min_cs_std: float = 1e-6,
    min_coverage: float = 0.80,
) -> dict[str, Any]:
    """运行级硬质控（参考 TEDE 扁平输出与覆盖度衰减检测）。"""
    work = df
    if eligible_col and eligible_col in df.columns:
        work = df.filter(pl.col(eligible_col).fill_null(False))
    total = work.height
    if total == 0 or col not in work.columns:
        return {
            "coverage_rate": 0.0,
            "mean_cs_std": 0.0,
            "is_flat": True,
            "low_coverage": True,
            "ok": False,
        }
    cov = float(work.select(pl.col(col).is_finite().cast(pl.Float64).mean().alias("cov")).get_column("cov")[0] or 0.0)
    cs_std_df = (
        work.filter(pl.col(col).is_finite())
        .group_by("dt")
        .agg(pl.col(col).cast(pl.Float64).std().alias("cs_std"))
    )
    mean_cs_std = float(cs_std_df.get_column("cs_std").mean() or 0.0) if cs_std_df.height > 0 else 0.0
    is_flat = mean_cs_std < float(min_cs_std)
    low_coverage = cov < float(min_coverage)
    return {
        "coverage_rate": cov,
        "mean_cs_std": mean_cs_std,
        "is_flat": is_flat,
        "low_coverage": low_coverage,
        "ok": (not is_flat) and (not low_coverage),
    }


class _StageCompiler:
    """按自底向上阶段顺序将 AST 编译为纯内存 Polars 列操作。"""

    def __init__(self, tmp_prefix: str = "_dsl_tmp_") -> None:
        self.tmp_prefix = tmp_prefix
        self.counter = 0
        self.tmp_cols: list[str] = []

    def _new_tmp(self) -> str:
        name = f"{self.tmp_prefix}{self.counter}"
        self.counter += 1
        self.tmp_cols.append(name)
        return name

    def _materialize(self, df: pl.DataFrame, expr: pl.Expr) -> tuple[pl.DataFrame, pl.Expr]:
        col_name = self._new_tmp()
        df = df.with_columns(_clean_finite(expr).alias(col_name))
        return df, pl.col(col_name)

    def _ensure_sym_idx(self, df: pl.DataFrame) -> tuple[pl.DataFrame, pl.Expr]:
        sym_u = f"{self.tmp_prefix}sym_u"
        if sym_u not in df.columns:
            self.tmp_cols.append(sym_u)
            df = df.with_columns(pl.int_range(0, pl.len()).over("symbol").cast(pl.Float64).alias(sym_u))
        return df, pl.col(sym_u)

    def eval_node(self, df: pl.DataFrame, node: DSLNode) -> tuple[pl.DataFrame, pl.Expr]:
        if node.kind == "field":
            return df, _clean_finite(pl.col(node.name).cast(pl.Float64))

        if node.kind == "const":
            assert node.value is not None
            return df, pl.lit(float(node.value))

        op = node.name
        spec = OPERATOR_SPECS[op]

        # 日内降频算子：直接读取预热或懒补齐的 __intra__* 缓存列并升为 Float64
        if spec.category == "intra":
            cache_col = intra_cache_col(op, node.args[0].name, node.args[1].name)
            return df, _clean_finite(pl.col(cache_col).cast(pl.Float64))

        # 算术与通用结构变换
        if op in ("add", "sub", "mul", "safe_div", "rel_diff"):
            df, left = self.eval_node(df, node.args[0])
            df, right = self.eval_node(df, node.args[1])
            if op == "add":
                return df, _clean_finite(left + right)
            if op == "sub":
                return df, _clean_finite(left - right)
            if op == "mul":
                return df, _clean_finite(left * right)
            if op == "rel_diff":
                return df, _clean_finite(
                    pl.when(right.is_finite() & (right.abs() > 1e-12))
                    .then((left - right) / right.abs())
                    .otherwise(None)
                )
            return df, _clean_finite(
                pl.when(right.is_finite() & (right.abs() > 1e-12)).then(left / right).otherwise(None)
            )

        if op == "bar_pos":
            df, x = self.eval_node(df, node.args[0])
            df, hi = self.eval_node(df, node.args[1])
            df, lo = self.eval_node(df, node.args[2])
            span = hi - lo
            return df, _clean_finite(
                pl.when(
                    x.is_finite() & hi.is_finite() & lo.is_finite() & span.is_finite() & (span > 1e-12)
                )
                .then((2.0 * x - hi - lo) / span)
                .otherwise(None)
            )

        if op in ("neg", "abs", "safe_log1p"):
            df, x = self.eval_node(df, node.args[0])
            if op == "neg":
                return df, _clean_finite(-x)
            if op == "abs":
                return df, _clean_finite(x.abs())
            return df, _clean_finite(
                pl.when(x.is_finite())
                .then(
                    pl.when(x > 0)
                    .then((1.0 + x).log())
                    .when(x < 0)
                    .then(-(1.0 - x).log())
                    .otherwise(0.0)
                )
                .otherwise(None)
            )

        if op == "signed_pow":
            df, x = self.eval_node(df, node.args[0])
            p = float(node.args[1].value)
            return df, _clean_finite(
                pl.when(x.is_finite())
                .then(
                    pl.when(x > 0)
                    .then(x.pow(p))
                    .when(x < 0)
                    .then(-((-x).pow(p)))
                    .otherwise(0.0)
                )
                .otherwise(None)
            )

        if op == "mask_pos":
            df, cond = self.eval_node(df, node.args[0])
            df, x = self.eval_node(df, node.args[1])
            return df, _clean_finite(
                pl.when(cond.is_finite() & x.is_finite())
                .then(pl.when(cond > 0.0).then(x).otherwise(0.0))
                .otherwise(None)
            )

        # 截面归约算子（按 dt 分组 -> 物化）
        if op in ("cs_rank", "cs_zscore"):
            df, x = self.eval_node(df, node.args[0])
            df, x_col = self._materialize(df, x)
            if op == "cs_rank":
                cnt = x_col.is_finite().cast(pl.Int32).sum().over("dt")
                rnk = pl.when(x_col.is_finite()).then(x_col).otherwise(None).rank(method="average").over("dt")
                expr = pl.when(cnt > 0).then(rnk / cnt.cast(pl.Float64)).otherwise(None)
                return self._materialize(df, expr)
            mu = x_col.mean().over("dt")
            sd = x_col.std().over("dt")
            expr = pl.when(sd.is_finite() & (sd > 1e-12)).then((x_col - mu) / sd).otherwise(None)
            return self._materialize(df, expr)

        if op == "cs_neutralize":
            df, y = self.eval_node(df, node.args[0])
            df, y_col = self._materialize(df, y)
            df, x = self.eval_node(df, node.args[1])
            df, x_col = self._materialize(df, x)
            both_fin = y_col.is_finite() & x_col.is_finite()
            df, yv = self._materialize(df, pl.when(both_fin).then(y_col).otherwise(None))
            df, xv = self._materialize(df, pl.when(both_fin).then(x_col).otherwise(None))
            cnt = both_fin.cast(pl.Int32).sum().over("dt")
            xm = xv.mean().over("dt")
            ym = yv.mean().over("dt")
            df, xc = self._materialize(df, xv - xm)
            df, yc = self._materialize(df, yv - ym)
            sxx = (xc * xc).sum().over("dt")
            sxy = (xc * yc).sum().over("dt")
            expr = (
                pl.when((cnt >= 3) & sxx.is_finite() & (sxx > 1e-12))
                .then(yc - (sxy / sxx) * xc)
                .otherwise(None)
            )
            return self._materialize(df, expr)

        # 双序列滚动时序算子（按 symbol 分组 -> 物化）
        if op in ("ts_corr", "ts_cov", "ts_beta"):
            df, x = self.eval_node(df, node.args[0])
            df, x_col = self._materialize(df, x)
            df, y = self.eval_node(df, node.args[1])
            df, y_col = self._materialize(df, y)
            d = int(node.args[2].value)
            min_s = max(2, d // 2)
            if op == "ts_corr":
                expr = pl.rolling_corr(x_col, y_col, window_size=d, min_samples=min_s).over("symbol")
                return self._materialize(df, expr)
            if op == "ts_cov":
                expr = pl.rolling_cov(x_col, y_col, window_size=d, min_samples=min_s).over("symbol")
                return self._materialize(df, expr)
            both_fin = x_col.is_finite() & y_col.is_finite()
            df, yv = self._materialize(df, pl.when(both_fin).then(x_col).otherwise(None))
            df, xv = self._materialize(df, pl.when(both_fin).then(y_col).otherwise(None))
            cov_yx = pl.rolling_cov(yv, xv, window_size=d, min_samples=min_s).over("symbol")
            var_x = xv.rolling_var(window_size=d, min_samples=min_s).over("symbol")
            expr = pl.when(var_x.is_finite() & (var_x > 1e-12)).then(cov_yx / var_x).otherwise(None)
            return self._materialize(df, expr)

        # 单序列滚动时序算子（按 symbol 分组 -> 物化）
        df, x = self.eval_node(df, node.args[0])
        df, x_col = self._materialize(df, x)
        d = int(node.args[1].value)
        min_s_stat = max(2, d // 2)
        min_s_loc = max(1, (d + 1) // 2)

        if op == "ts_mean":
            return self._materialize(df, x_col.rolling_mean(window_size=d, min_samples=min_s_loc).over("symbol"))
        if op == "ts_std":
            return self._materialize(df, x_col.rolling_std(window_size=d, min_samples=min_s_stat).over("symbol"))
        if op == "ts_sum":
            return self._materialize(df, x_col.rolling_sum(window_size=d, min_samples=min_s_loc).over("symbol"))
        if op == "ts_min":
            return self._materialize(df, x_col.rolling_min(window_size=d, min_samples=min_s_loc).over("symbol"))
        if op == "ts_max":
            return self._materialize(df, x_col.rolling_max(window_size=d, min_samples=min_s_loc).over("symbol"))
        if op == "ts_delta":
            return self._materialize(df, x_col - x_col.shift(d).over("symbol"))
        if op == "ts_pct_chg":
            prev = x_col.shift(d).over("symbol")
            expr = pl.when(prev.is_finite() & (prev.abs() > 1e-12)).then((x_col - prev) / prev.abs()).otherwise(None)
            return self._materialize(df, expr)
        if op == "ts_rank":
            rnk = x_col.rolling_rank(window_size=d, method="average", min_samples=min_s_stat).over("symbol")
            cnt = x_col.is_finite().cast(pl.Float64).rolling_sum(window_size=d, min_samples=min_s_stat).over("symbol")
            expr = pl.when(cnt > 0).then(rnk / cnt).otherwise(None)
            return self._materialize(df, expr)
        if op == "ts_zscore":
            mu = x_col.rolling_mean(window_size=d, min_samples=min_s_stat).over("symbol")
            sd = x_col.rolling_std(window_size=d, min_samples=min_s_stat).over("symbol")
            expr = pl.when(sd.is_finite() & (sd > 1e-12)).then((x_col - mu) / sd).otherwise(None)
            return self._materialize(df, expr)
        if op == "ts_lag":
            return self._materialize(df, x_col.shift(d).over("symbol"))
        if op == "ts_median":
            return self._materialize(df, x_col.rolling_median(window_size=d, min_samples=min_s_loc).over("symbol"))
        if op == "ts_slope":
            df, u_col = self._ensure_sym_idx(df)
            df, uv_col = self._materialize(df, pl.when(x_col.is_finite()).then(u_col).otherwise(None))
            cov_xu = pl.rolling_cov(x_col, uv_col, window_size=d, min_samples=min_s_stat).over("symbol")
            var_u = uv_col.rolling_var(window_size=d, min_samples=min_s_stat).over("symbol")
            expr = pl.when(var_u.is_finite() & (var_u > 1e-12)).then(cov_xu / var_u).otherwise(None)
            return self._materialize(df, expr)
        if op == "ts_decay_linear":
            df, u_col = self._ensure_sym_idx(df)
            fin = x_col.is_finite()
            df, xv = self._materialize(df, pl.when(fin).then(x_col).otherwise(0.0))
            df, uv = self._materialize(df, pl.when(fin).then(u_col).otherwise(0.0))
            df, uxv = self._materialize(df, pl.when(fin).then(u_col * x_col).otherwise(0.0))
            df, cv = self._materialize(df, fin.cast(pl.Float64))
            sum_x = xv.rolling_sum(window_size=d, min_samples=1).over("symbol")
            sum_ux = uxv.rolling_sum(window_size=d, min_samples=1).over("symbol")
            sum_u = uv.rolling_sum(window_size=d, min_samples=1).over("symbol")
            cnt = cv.rolling_sum(window_size=d, min_samples=1).over("symbol")
            shift_c = float(d) - u_col
            num = shift_c * sum_x + sum_ux
            den = shift_c * cnt + sum_u
            expr = pl.when((cnt >= min_s_loc) & (den > 0.0)).then(num / den).otherwise(None)
            return self._materialize(df, expr)
        if op == "ts_skew":
            return self._materialize(
                df, x_col.rolling_skew(window_size=d, bias=True, min_samples=min_s_stat).over("symbol")
            )
        if op in ("ts_argmax", "ts_argmin"):
            x_name = x_col.meta.output_name()
            arr = _rolling_argextrema_by_symbol(df, x_name, d, min_s_loc, is_max=(op == "ts_argmax"))
            out_name = self._new_tmp()
            df = df.with_columns(_clean_finite(pl.Series(out_name, arr, dtype=pl.Float64)).alias(out_name))
            return df, pl.col(out_name)
        if op == "ts_ema":
            return self._materialize(
                df,
                x_col.ewm_mean(span=d, adjust=False, min_samples=min_s_loc, ignore_nulls=True).over("symbol"),
            )

        raise ValueError(f"Unsupported DSL operator: {op}")


def compile_and_eval_formula(
    df: pl.DataFrame,
    expr: str | DSLNode,
    *,
    out_col: str = "factor",
    allow_min_k: bool = False,
) -> pl.DataFrame:
    """编译并纯内存计算单个统一 DSL 因子，返回追加了 `out_col` 的 DataFrame。"""
    return compile_and_eval_batch(
        df,
        {out_col: expr},
        allow_min_k=allow_min_k,
    )


def compile_and_eval_batch(
    df: pl.DataFrame,
    formulas: Mapping[str, str | DSLNode],
    *,
    allow_min_k: bool = False,
    assume_sorted: bool = False,
) -> pl.DataFrame:
    """批量编译并纯内存计算多个统一 DSL 因子，零拷贝复用 `__intra__*` 缓存列。"""
    if not formulas:
        return df if assume_sorted else df.sort(["symbol", "dt"])

    use_mk = bool(allow_min_k)
    parsed: dict[str, DSLNode] = {}
    req_fields: set[str] = set()
    req_intra: set[tuple[str, str, str]] = set()
    for out_col, spec in formulas.items():
        node = spec if isinstance(spec, DSLNode) else parse_dsl(spec, allow_min_k=use_mk)
        calls = extract_intra_calls(node)
        if calls and not use_mk:
            raise ValueError(f"Formula {out_col!r} uses intra_* operators but allow_min_k=False")
        parsed[out_col] = node
        req_fields.update(extract_required_fields(node))
        req_intra.update(calls)

    missing_raw = sorted(f for f in req_fields if f not in df.columns)
    if missing_raw:
        raise KeyError(f"Missing required raw daily columns: {missing_raw}")

    work = df if assume_sorted else df.sort(["symbol", "dt"])

    missing_intra = sorted(c for c in req_intra if intra_cache_col(*c) not in work.columns)
    if missing_intra:
        missing_cols = [intra_cache_col(*c) for c in missing_intra]
        raise KeyError(f"Missing intraday cache columns: {missing_cols}")

    compiler = _StageCompiler()
    for out_col, node in parsed.items():
        work, out_expr = compiler.eval_node(work, node)
        work = work.with_columns(_clean_finite(out_expr).alias(out_col))
        if compiler.tmp_cols:
            work = work.drop(compiler.tmp_cols)
            compiler.tmp_cols.clear()

    return work
