"""将校验通过的 DSL AST 编译为 Polars 纯内存分步向量化计算。

关键安全设计：
1. 输入统一按 `["symbol", "dt"]` 排序；
2. 凡涉及分组窗口/截面归约（`ts_*` 按 `symbol`、`cs_*` 按 `dt`）的节点，全部逐级物化为临时列，
   彻底避免 Polars 嵌套 `.over()` 报错或跨组污染；
3. 所有节点输出经过有限值清洗（`inf`/`-inf`/`nan` 统一转为 `null`），并严格丢弃临时列。
"""

from __future__ import annotations

from typing import Collection, Mapping

import polars as pl

from research.auto_factor.formula_miner.ast_guard import DSLNode, extract_required_fields, parse_dsl


def _clean_finite(expr: pl.Expr) -> pl.Expr:
    return pl.when(expr.is_finite()).then(expr.cast(pl.Float64)).otherwise(None)


def ensure_derived_dsl_columns(
    df: pl.DataFrame,
    required_fields: Collection[str] | None = None,
) -> pl.DataFrame:
    """按严格因果方式按需补齐衍生 DSL 基础列（overnight_ret / intraday_ret / clv）。"""
    needed = set(required_fields) if required_fields is not None else {"overnight_ret", "intraday_ret", "clv"}
    out = df.sort(["symbol", "dt"])
    exprs: list[pl.Expr] = []

    if "overnight_ret" in needed and "overnight_ret" not in out.columns:
        prev_close = (
            pl.col("prev_adj_close")
            if "prev_adj_close" in out.columns
            else pl.col("adj_close").shift(1).over("symbol")
        )
        exprs.append(
            pl.when((prev_close > 0) & pl.col("adj_open").is_finite() & prev_close.is_finite())
            .then(pl.col("adj_open") / prev_close - 1.0)
            .otherwise(None)
            .alias("overnight_ret")
        )

    if "intraday_ret" in needed and "intraday_ret" not in out.columns:
        exprs.append(
            pl.when((pl.col("adj_open") > 0) & pl.col("adj_close").is_finite() & pl.col("adj_open").is_finite())
            .then(pl.col("adj_close") / pl.col("adj_open") - 1.0)
            .otherwise(None)
            .alias("intraday_ret")
        )

    if "clv" in needed and "clv" not in out.columns:
        span = pl.col("adj_high") - pl.col("adj_low")
        exprs.append(
            pl.when((span > 1e-12) & pl.col("adj_close").is_finite() & pl.col("adj_high").is_finite() & pl.col("adj_low").is_finite())
            .then((2.0 * pl.col("adj_close") - pl.col("adj_high") - pl.col("adj_low")) / span)
            .otherwise(None)
            .alias("clv")
        )

    if exprs:
        out = out.with_columns(exprs)
    return out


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

    def eval_node(self, df: pl.DataFrame, node: DSLNode) -> tuple[pl.DataFrame, pl.Expr]:
        if node.kind == "field":
            return df, _clean_finite(pl.col(node.name))

        if node.kind == "const":
            assert node.value is not None
            return df, pl.lit(float(node.value))

        op = node.name

        # 算术与点对点变换
        if op in ("add", "sub", "mul", "safe_div"):
            df, left = self.eval_node(df, node.args[0])
            df, right = self.eval_node(df, node.args[1])
            if op == "add":
                return df, _clean_finite(left + right)
            if op == "sub":
                return df, _clean_finite(left - right)
            if op == "mul":
                return df, _clean_finite(left * right)
            return df, _clean_finite(
                pl.when(right.is_finite() & (right.abs() > 1e-12)).then(left / right).otherwise(None)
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

        # 双序列滚动时序算子（按 symbol 分组 -> 物化）
        if op in ("ts_corr", "ts_cov"):
            df, x = self.eval_node(df, node.args[0])
            df, x_col = self._materialize(df, x)
            df, y = self.eval_node(df, node.args[1])
            df, y_col = self._materialize(df, y)
            d = int(node.args[2].value)
            min_s = max(2, d // 2)
            if op == "ts_corr":
                expr = pl.rolling_corr(x_col, y_col, window_size=d, min_samples=min_s).over("symbol")
            else:
                expr = pl.rolling_cov(x_col, y_col, window_size=d, min_samples=min_s).over("symbol")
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
        if op == "ts_decay_linear":
            # Avoid Polars rolling_sum(weights=...) which panics on nullable columns in Polars 2.2.
            num_terms = []
            den_terms = []
            cnt_terms = []
            for k in range(d):
                w = float(d - k)
                xk = x_col if k == 0 else x_col.shift(k).over("symbol")
                fin = xk.is_finite()
                num_terms.append(pl.when(fin).then(xk * w).otherwise(0.0))
                den_terms.append(pl.when(fin).then(w).otherwise(0.0))
                cnt_terms.append(fin.cast(pl.Int32))
            num_expr = sum(num_terms[1:], num_terms[0])
            den_expr = sum(den_terms[1:], den_terms[0])
            cnt_expr = sum(cnt_terms[1:], cnt_terms[0])
            expr = (
                pl.when((cnt_expr >= min_s_loc) & (den_expr > 0.0))
                .then(num_expr / den_expr)
                .otherwise(None)
            )
            return self._materialize(df, expr)
        if op == "ts_skew":
            return self._materialize(df, x_col.rolling_skew(window_size=d, bias=True, min_samples=min_s_stat).over("symbol"))
        if op in ("ts_argmax", "ts_argmin"):
            target_expr = (
                x_col.rolling_max(window_size=d, min_samples=min_s_loc).over("symbol")
                if op == "ts_argmax"
                else x_col.rolling_min(window_size=d, min_samples=min_s_loc).over("symbol")
            )
            df, tgt_col = self._materialize(df, target_expr)
            branches = [
                pl.when(x_col.shift(k).over("symbol") == tgt_col).then(pl.lit(float(d - 1 - k) / float(d - 1)))
                for k in range(d)
            ]
            return self._materialize(df, pl.coalesce(branches))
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
    """编译并纯内存计算单个 DSL 因子，返回追加了 `out_col` 的 DataFrame。"""
    return compile_and_eval_batch(df, {out_col: expr}, allow_min_k=allow_min_k)


def compile_and_eval_batch(
    df: pl.DataFrame,
    formulas: Mapping[str, str | DSLNode],
    *,
    allow_min_k: bool = False,
) -> pl.DataFrame:
    """批量编译并纯内存计算多个 DSL 因子，自动补齐衍生列并清理临时列。"""
    if not formulas:
        return df.sort(["symbol", "dt"])

    parsed: dict[str, DSLNode] = {}
    req_fields: set[str] = set()
    for out_col, spec in formulas.items():
        node = spec if isinstance(spec, DSLNode) else parse_dsl(spec, allow_min_k=allow_min_k)
        fields = extract_required_fields(node)
        if not allow_min_k:
            parse_dsl_fields = fields
            from research.auto_factor.formula_miner.dsl import FIELD_SPECS

            bad = [f for f in parse_dsl_fields if FIELD_SPECS[f].requires_min_k]
            if bad:
                raise ValueError(f"Formula {out_col!r} requires min_k fields {bad} with allow_min_k=False")
        parsed[out_col] = node
        req_fields.update(fields)

    missing_raw = [
        f
        for f in sorted(req_fields)
        if f not in df.columns and f not in ("overnight_ret", "intraday_ret", "clv")
    ]
    if missing_raw:
        raise KeyError(f"Missing required input columns: {missing_raw}")

    work = ensure_derived_dsl_columns(df, required_fields=req_fields)
    compiler = _StageCompiler()
    for out_col, node in parsed.items():
        work, out_expr = compiler.eval_node(work, node)
        work = work.with_columns(_clean_finite(out_expr).alias(out_col))

    if compiler.tmp_cols:
        work = work.drop(compiler.tmp_cols)
    return work
