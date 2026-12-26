"""声明式日内三维正交特征引擎（Layer A：`SessionSpec × BarFilterSpec × AggSpec`）。

设计原则：
1. 纯 Python 标准库实现数据结构与 DuckDB SQL 编译器（无 Polars/DuckDB 亦可完整单测）；
2. 单趟扫描：在同一条 `SELECT ... GROUP BY market, code, dt_str` 中通过 `FILTER (WHERE ...)` 并行算出全部特征；
3. 按需裁剪：仅在特征确实需要 `high/low` 或日内窗口基准（`avg_a` / `avg_v` / `vwap` / `day_high` / `day_low`）
   时才读取相应列或生成窗口 CTE，保证默认 8 列零额外开销；
4. 防注入：`col_name` 校验合法标识符，`BarFilterSpec.kind` 与 `AggSpec.op` 全部经受控白名单编译。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Literal, Sequence

if TYPE_CHECKING:
    import polars as pl

FilterKind = Literal[
    "all",
    "up",
    "down",
    "big_amt",
    "small_amt",
    "high_vol",
    "low_vol",
    "above_vwap",
    "below_vwap",
]

AggOp = Literal[
    "vwap",
    "amt_sum",
    "amt_ratio",
    "vol_ratio",
    "ret_cum",
    "ret_vol",
    "ret_skew",
    "down_vol_ratio",
    "pv_corr",
    "price_pos_mean",
    "bar_count",
    "vwap_bias_mean",
    "close_vwap_bias",
]

_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_MARKET_RE = re.compile(r"^[A-Z]+$")
_HHMM_RE = re.compile(r"^\d{2}:\d{2}$")

_MULTIPLIER_FILTERS: frozenset[str] = frozenset({"big_amt", "small_amt", "high_vol", "low_vol"})
_THRESHOLD_FILTERS: frozenset[str] = frozenset({"up", "down", "above_vwap", "below_vwap"})

_DEFAULT_FILTER_PARAMS: dict[str, float] = {
    "up": 0.0,
    "down": 0.0,
    "big_amt": 1.5,
    "small_amt": 0.5,
    "high_vol": 1.5,
    "low_vol": 0.5,
    "above_vwap": 0.0,
    "below_vwap": 0.0,
}
_VALID_FILTER_KINDS: frozenset[str] = frozenset(_DEFAULT_FILTER_PARAMS) | {"all"}

_VALID_AGG_OPS: frozenset[str] = frozenset(
    {
        "vwap",
        "amt_sum",
        "amt_ratio",
        "vol_ratio",
        "ret_cum",
        "ret_vol",
        "ret_skew",
        "down_vol_ratio",
        "pv_corr",
        "price_pos_mean",
        "bar_count",
        "vwap_bias_mean",
        "close_vwap_bias",
    }
)


def _validate_hhmm(value: str, label: str) -> str:
    if not isinstance(value, str) or not _HHMM_RE.match(value):
        raise ValueError(f"Invalid {label} time {value!r}; expected 'HH:MM'")
    hh, mm = int(value[:2]), int(value[3:])
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise ValueError(f"Invalid {label} time {value!r}; hour must be 00..23 and minute 00..59")
    return value


def _fmt_num(val: float) -> str:
    v = 0.0 if val == 0.0 else float(val)
    return f"{v:.12g}"


@dataclass(frozen=True)
class TimeWindow:
    """日内闭区间时间窗 `[start, end]`（格式 `HH:MM`）。"""

    start: str
    end: str

    def __post_init__(self) -> None:
        s = _validate_hhmm(self.start, "start")
        e = _validate_hhmm(self.end, "end")
        if s > e:
            raise ValueError(f"TimeWindow start {s!r} must be <= end {e!r}")

    def to_sql(self) -> str:
        return f"hm BETWEEN '{self.start}' AND '{self.end}'"


@dataclass(frozen=True)
class SessionSpec:
    """日内时间切片：`windows=()` 代表全天；多段 `windows` 按 OR 并集支持跳跃区间。"""

    name: str
    windows: tuple[TimeWindow, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("SessionSpec.name must not be empty")
        if not isinstance(self.windows, tuple):
            object.__setattr__(self, "windows", tuple(self.windows))

    def to_sql(self) -> str | None:
        if not self.windows:
            return None
        if len(self.windows) == 1:
            return self.windows[0].to_sql()
        return "(" + " OR ".join(w.to_sql() for w in self.windows) + ")"


@dataclass(frozen=True)
class BarFilterSpec:
    """受控白名单 K 线过滤条件（编译为 SQL 布尔谓词）。"""

    name: str
    kind: FilterKind = "all"
    param: float | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("BarFilterSpec.name must not be empty")
        if self.kind not in _VALID_FILTER_KINDS:
            raise ValueError(f"Unsupported BarFilterSpec.kind={self.kind!r}")
        if self.param is not None:
            p = float(self.param)
            if not math.isfinite(p):
                raise ValueError(f"BarFilterSpec.param must be finite, got {self.param!r}")
            if self.kind in _MULTIPLIER_FILTERS and p <= 0.0:
                raise ValueError(f"Multiplier filter {self.kind!r} requires param > 0, got {p}")
            if self.kind in _THRESHOLD_FILTERS and p < 0.0:
                raise ValueError(f"Threshold filter {self.kind!r} requires param >= 0, got {p}")

    def effective_param(self) -> float:
        if self.param is not None:
            return float(self.param)
        return _DEFAULT_FILTER_PARAMS.get(self.kind, 0.0)

    def to_sql(self) -> str | None:
        k = self.kind
        if k == "all":
            return None
        p = self.effective_param()
        if k == "up":
            return f"r > {_fmt_num(p)}"
        if k == "down":
            return f"r < {_fmt_num(-p)}"
        if k == "big_amt":
            return f"a >= {_fmt_num(p)} * _day_avg_a"
        if k == "small_amt":
            return f"a <= {_fmt_num(p)} * _day_avg_a"
        if k == "high_vol":
            return f"v >= {_fmt_num(p)} * _day_avg_v"
        if k == "low_vol":
            return f"v <= {_fmt_num(p)} * _day_avg_v"
        if k == "above_vwap":
            return "c > _day_vwap" if p == 0.0 else f"c > _day_vwap * (1.0 + {_fmt_num(p)})"
        if k == "below_vwap":
            return "c < _day_vwap" if p == 0.0 else f"c < _day_vwap * (1.0 - {_fmt_num(p)})"
        raise ValueError(f"Unsupported BarFilterSpec.kind={k!r}")


@dataclass(frozen=True)
class AggSpec:
    """日内聚合算子规格（所有指标均应满足日内无跨日量纲/复权不变性约定）。"""

    name: str
    op: AggOp

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AggSpec.name must not be empty")
        if self.op not in _VALID_AGG_OPS:
            raise ValueError(f"Unsupported AggSpec.op={self.op!r}")


@dataclass(frozen=True)
class IntradayFeatureSpec:
    """单个三维正交日内特征声明：`col_name = agg(bar_filter(session(bars)))`。"""

    col_name: str
    session: SessionSpec
    bar_filter: BarFilterSpec
    agg: AggSpec

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.col_name):
            raise ValueError(
                f"Invalid col_name={self.col_name!r}; must match {_IDENT_RE.pattern}"
            )


# ---- 内置预设 ----

SESSION_ALL_DAY = SessionSpec("all_day", ())
SESSION_OPEN30 = SessionSpec("open30", (TimeWindow("09:30", "10:00"),))
SESSION_CLOSE30 = SessionSpec("close30", (TimeWindow("14:30", "15:00"),))
SESSION_AM = SessionSpec("am", (TimeWindow("09:30", "11:30"),))
SESSION_PM = SessionSpec("pm", (TimeWindow("13:00", "15:00"),))
FILTER_ALL = BarFilterSpec("all", "all")

SESSION_SPEC_MAP: dict[str, SessionSpec] = {
    "all_day": SESSION_ALL_DAY,
    "open30": SESSION_OPEN30,
    "close30": SESSION_CLOSE30,
    "am": SESSION_AM,
    "pm": SESSION_PM,
}

FILTER_SPEC_MAP: dict[str, BarFilterSpec] = {
    "all": FILTER_ALL,
    "up": BarFilterSpec("up", "up", 0.0),
    "down": BarFilterSpec("down", "down", 0.0),
    "big_amt_15": BarFilterSpec("big_amt_15", "big_amt", 1.5),
    "small_amt_05": BarFilterSpec("small_amt_05", "small_amt", 0.5),
    "above_vwap": BarFilterSpec("above_vwap", "above_vwap", 0.0),
}

DSL_INTRA_OP_TO_AGG: dict[str, AggOp] = {
    "intra_ret": "ret_cum",
    "intra_amt_ratio": "amt_ratio",
    "intra_ret_vol": "ret_vol",
    "intra_ret_skew": "ret_skew",
    "intra_down_vol_ratio": "down_vol_ratio",
    "intra_pv_corr": "pv_corr",
    "intra_price_pos": "price_pos_mean",
    "intra_vwap_bias": "close_vwap_bias",
}


def intra_call_to_spec(op_name: str, session: str, bar_filter: str) -> IntradayFeatureSpec:
    """将统一 DSL 的 `op_name(session, bar_filter)` 编译为单列 `IntradayFeatureSpec`（使用缓存列名）。"""
    from research.auto_factor.formula_miner.dsl import intra_cache_col

    col_name = intra_cache_col(op_name, session, bar_filter)
    agg_op = DSL_INTRA_OP_TO_AGG[op_name]
    return IntradayFeatureSpec(
        col_name=col_name,
        session=SESSION_SPEC_MAP[session],
        bar_filter=FILTER_SPEC_MAP[bar_filter],
        agg=AggSpec(agg_op, agg_op),
    )


def aggregate_min_k_chunk_polars(
    raw_df: "pl.DataFrame",
    calls: Sequence[tuple[str, str, str]],
    *,
    float32_cache: bool = True,
) -> "pl.DataFrame":
    """用 Polars 向量化单趟聚合一个原始 `min_k` 分块（严格对齐 DuckDB 语义，空过滤返回 null）。"""
    import polars as pl

    from research.auto_factor.formula_miner.dsl import intra_cache_col

    deduped = list(dict.fromkeys((str(op), str(s), str(f)) for op, s, f in calls))
    target_dtype = pl.Float32 if float32_cache else pl.Float64
    if raw_df.height == 0 or not deduped:
        schema: dict[str, pl.DataType] = {"symbol": pl.Utf8, "dt": pl.Date}
        for op, s, f in deduped:
            schema[intra_cache_col(op, s, f)] = target_dtype
        return pl.DataFrame(schema=schema)

    need_avg_a = any(f in ("big_amt_15", "small_amt_05") for _, _, f in deduped)
    need_vwap = any(f == "above_vwap" for _, _, f in deduped)
    need_hl = any(op == "intra_price_pos" for op, _, _ in deduped)
    need_ln_r = any(op == "intra_ret" and f != "all" for op, _, f in deduped)
    need_r2 = any(op == "intra_down_vol_ratio" for op, _, _ in deduped)
    used_sessions = {s for _, s, _ in deduped}

    en = raw_df.with_columns(
        pl.when(pl.col("o").is_finite() & (pl.col("o") > 0.0))
        .then((pl.col("c") - pl.col("o")) / pl.col("o"))
        .otherwise(None)
        .alias("_r"),
    )

    extra1: list[pl.Expr] = []
    if need_ln_r:
        extra1.append(
            pl.when(pl.col("_r").is_finite() & (pl.col("_r") > -1.0))
            .then((1.0 + pl.col("_r")).log())
            .otherwise(None)
            .alias("_ln_r")
        )
    if need_r2:
        extra1.append((pl.col("_r") * pl.col("_r")).alias("_r2"))
    if need_avg_a:
        extra1.append(pl.col("a").mean().over(["symbol", "dt"]).alias("_avg_a"))
    if need_vwap:
        extra1.append(
            (
                pl.col("a").sum().over(["symbol", "dt"])
                / pl.when(pl.col("v").sum().over(["symbol", "dt"]) > 0.0)
                .then(pl.col("v").sum().over(["symbol", "dt"]))
                .otherwise(None)
            ).alias("_vwap")
        )
    if need_hl:
        extra1.append(pl.col("h").max().over(["symbol", "dt"]).alias("_dh"))
        extra1.append(pl.col("l").min().over(["symbol", "dt"]).alias("_dl"))
    if "open30" in used_sessions:
        extra1.append(pl.col("hm_i").is_between(930, 1000).alias("_s_open30"))
    if "close30" in used_sessions:
        extra1.append(pl.col("hm_i").is_between(1430, 1500).alias("_s_close30"))
    if "am" in used_sessions:
        extra1.append(pl.col("hm_i").is_between(930, 1130).alias("_s_am"))
    if "pm" in used_sessions:
        extra1.append(pl.col("hm_i").is_between(1300, 1500).alias("_s_pm"))
    if extra1:
        en = en.with_columns(extra1)

    extra2: list[pl.Expr] = []
    if need_hl:
        span = pl.col("_dh") - pl.col("_dl")
        extra2.append(
            pl.when(span.is_finite() & (span > 0.0))
            .then((pl.col("c") - pl.col("_dl")) / span)
            .otherwise(None)
            .alias("_ppos")
        )
    if any(f == "big_amt_15" for _, _, f in deduped):
        extra2.append((pl.col("a") >= 1.5 * pl.col("_avg_a")).fill_null(False).alias("_f_big"))
    if any(f == "small_amt_05" for _, _, f in deduped):
        extra2.append((pl.col("a") <= 0.5 * pl.col("_avg_a")).fill_null(False).alias("_f_small"))
    if need_vwap:
        extra2.append((pl.col("c") > pl.col("_vwap")).fill_null(False).alias("_f_avwap"))
    if extra2:
        en = en.with_columns(extra2)

    sess_map: dict[str, pl.Expr | None] = {
        "all_day": None,
        "open30": pl.col("_s_open30") if "open30" in used_sessions else None,
        "close30": pl.col("_s_close30") if "close30" in used_sessions else None,
        "am": pl.col("_s_am") if "am" in used_sessions else None,
        "pm": pl.col("_s_pm") if "pm" in used_sessions else None,
    }
    filt_map: dict[str, pl.Expr | None] = {
        "all": None,
        "up": (pl.col("_r") > 0.0).fill_null(False),
        "down": (pl.col("_r") < 0.0).fill_null(False),
        "big_amt_15": pl.col("_f_big") if any(f == "big_amt_15" for _, _, f in deduped) else None,
        "small_amt_05": pl.col("_f_small") if any(f == "small_amt_05" for _, _, f in deduped) else None,
        "above_vwap": pl.col("_f_avwap") if need_vwap else None,
    }

    aggs: list[pl.Expr] = []
    col_names: list[str] = []
    for op, s, f in deduped:
        cn = intra_cache_col(op, s, f)
        col_names.append(cn)
        se = sess_map[s]
        fe = filt_map[f]
        mask = (se & fe) if (se is not None and fe is not None) else (se if se is not None else fe)

        def _flt(e: pl.Expr, m: pl.Expr | None = mask) -> pl.Expr:
            return e.filter(m) if m is not None else e

        if op == "intra_ret":
            if f == "all":
                o0 = _flt(pl.col("o")).first()
                c1 = _flt(pl.col("c")).last()
                expr = pl.when(o0.is_finite() & (o0 > 0.0) & c1.is_finite()).then(c1 / o0 - 1.0).otherwise(None)
            else:
                ln_flt = _flt(pl.col("_ln_r"))
                expr = pl.when(ln_flt.count() > 0).then(ln_flt.sum().exp() - 1.0).otherwise(None)
        elif op == "intra_amt_ratio":
            tot_a = pl.col("a").sum()
            expr = pl.when(tot_a.is_finite() & (tot_a > 0.0)).then(_flt(pl.col("a")).sum().fill_null(0.0) / tot_a).otherwise(None)
        elif op == "intra_ret_vol":
            expr = _flt(pl.col("_r")).std()
        elif op == "intra_ret_skew":
            expr = _flt(pl.col("_r")).skew(bias=False)
        elif op == "intra_down_vol_ratio":
            dm = (mask & (pl.col("_r") < 0.0).fill_null(False)) if mask is not None else (pl.col("_r") < 0.0).fill_null(False)
            base_r2 = pl.col("_r2").filter(se).sum() if se is not None else pl.col("_r2").sum()
            expr = pl.when(base_r2.is_finite() & (base_r2 > 0.0)).then(pl.col("_r2").filter(dm).sum().fill_null(0.0) / base_r2).otherwise(None)
        elif op == "intra_pv_corr":
            cf = _flt(pl.col("c"))
            vf = _flt(pl.col("v"))
            expr = (
                pl.when((cf.n_unique() >= 2) & (vf.n_unique() >= 2) & (cf.std() > 1e-12) & (vf.std() > 1e-12))
                .then(pl.corr(cf, vf))
                .otherwise(None)
            )
        elif op == "intra_price_pos":
            expr = _flt(pl.col("_ppos")).mean()
        elif op == "intra_vwap_bias":
            va = _flt(pl.col("a")).sum()
            vv = _flt(pl.col("v")).sum()
            c1 = _flt(pl.col("c")).last()
            expr = pl.when(vv.is_finite() & (vv > 0.0) & va.is_finite() & (va > 0.0) & c1.is_finite()).then(c1 / (va / vv) - 1.0).otherwise(None)
        else:
            raise ValueError(f"Unsupported unified intra op={op!r}")
        aggs.append(expr.alias(cn))

    out = en.sort(["symbol", "dt", "hm_i"]).group_by(["symbol", "dt"], maintain_order=False).agg(aggs)
    clean_exprs = [
        pl.when(pl.col(cn).is_finite()).then(pl.col(cn).cast(target_dtype)).otherwise(None).alias(cn)
        for cn in col_names
    ]
    return out.with_columns(clean_exprs)


def materialize_intra_calls(
    loader: object,
    calls: Sequence[tuple[str, str, str]],
    *,
    start_date: str,
    end_date: str,
    markets: Sequence[str] = ("SH", "SZ"),
    exclude_0930: bool = True,
    warmup_days: int = 90,
    symbols: Sequence[str] | None = None,
    chunk_months: int = 1,
    memory_limit: str | None = "4GB",
    threads: int | None = 8,
    temp_directory: str | None = None,
    float32_cache: bool = True,
) -> "pl.DataFrame":
    """分块读取原始 `min_k` 并用 Polars 向量化物化去重后的统一 DSL 日内算子（零落盘）。"""
    import gc

    import polars as pl

    from research.auto_factor.formula_miner.dsl import intra_cache_col

    deduped = list(dict.fromkeys((str(op), str(s), str(f)) for op, s, f in calls))
    target_dtype = pl.Float32 if float32_cache else pl.Float64
    empty_schema: dict[str, pl.DataType] = {"symbol": pl.Utf8, "dt": pl.Date}
    for op, s, f in deduped:
        empty_schema[intra_cache_col(op, s, f)] = target_dtype
    if not deduped:
        return pl.DataFrame(schema=empty_schema)

    need_hl = any(op == "intra_price_pos" for op, _, _ in deduped)
    chunks: list[pl.DataFrame] = []
    for raw_chunk in loader.iter_min_k_raw_chunks(  # type: ignore[attr-defined]
        start_date=start_date,
        end_date=end_date,
        markets=markets,
        exclude_0930=exclude_0930,
        warmup_days=warmup_days,
        symbols=symbols,
        need_hl=need_hl,
        chunk_months=chunk_months,
        memory_limit=memory_limit,
        threads=threads,
        temp_directory=temp_directory,
    ):
        part = aggregate_min_k_chunk_polars(raw_chunk, deduped, float32_cache=float32_cache)
        del raw_chunk
        if part.height > 0:
            chunks.append(part)
        gc.collect()

    if not chunks:
        return pl.DataFrame(schema=empty_schema)
    return (
        pl.concat(chunks, how="vertical")
        .unique(subset=["symbol", "dt"], keep="last")
        .sort(["symbol", "dt"])
    )


def materialize_eager_grid(
    loader: object,
    *,
    start_date: str,
    end_date: str,
    markets: Sequence[str] = ("SH", "SZ"),
    exclude_0930: bool = True,
    warmup_days: int = 90,
    symbols: Sequence[str] | None = None,
    chunk_months: int = 1,
    memory_limit: str | None = "4GB",
    threads: int | None = 8,
    temp_directory: str | None = None,
    float32_cache: bool = True,
) -> "pl.DataFrame":
    """启动单趟 DuckDB 预热全部合法日内算子格点入内存缓存。"""
    from research.auto_factor.formula_miner.dsl import enumerate_valid_intra_calls

    return materialize_intra_calls(
        loader,
        enumerate_valid_intra_calls(),
        start_date=start_date,
        end_date=end_date,
        markets=markets,
        exclude_0930=exclude_0930,
        warmup_days=warmup_days,
        symbols=symbols,
        chunk_months=chunk_months,
        memory_limit=memory_limit,
        threads=threads,
        temp_directory=temp_directory,
        float32_cache=float32_cache,
    )


DEFAULT_MINK_V1_SPECS: tuple[IntradayFeatureSpec, ...] = (
    IntradayFeatureSpec("raw_vwap", SESSION_ALL_DAY, FILTER_ALL, AggSpec("vwap", "vwap")),
    IntradayFeatureSpec("intra_ret_vol", SESSION_ALL_DAY, FILTER_ALL, AggSpec("ret_vol", "ret_vol")),
    IntradayFeatureSpec("intra_pv_corr", SESSION_ALL_DAY, FILTER_ALL, AggSpec("pv_corr", "pv_corr")),
    IntradayFeatureSpec("open30_amt_ratio", SESSION_OPEN30, FILTER_ALL, AggSpec("amt_ratio", "amt_ratio")),
    IntradayFeatureSpec("close30_amt_ratio", SESSION_CLOSE30, FILTER_ALL, AggSpec("amt_ratio", "amt_ratio")),
    IntradayFeatureSpec("intra_ret_skew", SESSION_ALL_DAY, FILTER_ALL, AggSpec("ret_skew", "ret_skew")),
    IntradayFeatureSpec(
        "intra_down_vol_ratio", SESSION_ALL_DAY, FILTER_ALL, AggSpec("down_vol_ratio", "down_vol_ratio")
    ),
    IntradayFeatureSpec("tail30_ret", SESSION_CLOSE30, FILTER_ALL, AggSpec("ret_cum", "ret_cum")),
)


def _join_preds(*parts: str | None) -> str | None:
    non_empty = [p for p in parts if p]
    if not non_empty:
        return None
    if len(non_empty) == 1:
        return non_empty[0]
    return " AND ".join(non_empty)


def _filter_clause(pred: str | None) -> str:
    return f" FILTER (WHERE {pred})" if pred else ""


def _compile_agg_expr(spec: IntradayFeatureSpec) -> str:
    sess_pred = spec.session.to_sql()
    bar_pred = spec.bar_filter.to_sql()
    pred = _join_preds(sess_pred, bar_pred)
    filt = _filter_clause(pred)
    op = spec.agg.op

    if op == "vwap":
        return f"sum(a){filt} / NULLIF(sum(v){filt}, 0)"
    if op == "amt_sum":
        return f"COALESCE(sum(a){filt}, 0.0)"
    if op == "amt_ratio":
        return f"COALESCE(sum(a){filt}, 0.0) / NULLIF(sum(a), 0)"
    if op == "vol_ratio":
        return f"COALESCE(sum(v){filt}, 0.0) / NULLIF(sum(v), 0)"
    if op == "ret_cum":
        if spec.bar_filter.kind == "all" and len(spec.session.windows) <= 1:
            return f"(arg_max(c, hm){filt}) / NULLIF(arg_min(o, hm){filt}, 0) - 1.0"
        log_pred = _join_preds(pred, "r > -1.0")
        return f"exp(sum(ln(1.0 + r)){_filter_clause(log_pred)}) - 1.0"
    if op == "ret_vol":
        return f"stddev_samp(r){filt}"
    if op == "ret_skew":
        expr = f"skewness(r){filt}"
        return f"CASE WHEN isfinite({expr}) THEN {expr} ELSE NULL END"
    if op == "down_vol_ratio":
        down_pred = _join_preds(pred, "r < 0")
        sess_filt = _filter_clause(sess_pred)
        return f"COALESCE(sum(r * r){_filter_clause(down_pred)}, 0.0) / NULLIF(sum(r * r){sess_filt}, 0)"
    if op == "pv_corr":
        return f"corr(c, v){filt}"
    if op == "price_pos_mean":
        return f"avg((c - _day_low) / NULLIF(_day_high - _day_low, 0)){filt}"
    if op == "bar_count":
        return f"CAST(count(*){filt} AS DOUBLE)"
    if op == "vwap_bias_mean":
        return f"avg(c / NULLIF(_day_vwap, 0) - 1.0){filt}"
    if op == "close_vwap_bias":
        return f"(arg_max(c, hm){filt}) / NULLIF(sum(a){filt} / NULLIF(sum(v){filt}, 0), 0) - 1.0"
    raise ValueError(f"Unsupported AggSpec.op={op!r}")


def _validate_specs(specs: Sequence[IntradayFeatureSpec]) -> tuple[IntradayFeatureSpec, ...]:
    if not specs:
        raise ValueError("feature_specs must not be empty")
    seen: set[str] = set()
    out: list[IntradayFeatureSpec] = []
    for s in specs:
        if s.col_name in seen:
            raise ValueError(f"Duplicate IntradayFeatureSpec col_name={s.col_name!r}")
        seen.add(s.col_name)
        out.append(s)
    return tuple(out)


def intraday_output_schema(specs: Sequence[IntradayFeatureSpec]) -> dict[str, "pl.DataType"]:
    """返回声明特征集对应的 Polars 空表/输出 schema（延迟导入 polars）。"""
    import polars as pl

    validated = _validate_specs(specs)
    schema: dict[str, pl.DataType] = {"symbol": pl.Utf8, "dt": pl.Date}
    for s in validated:
        schema[s.col_name] = pl.Float64
    return schema


def compile_intraday_sql(
    specs: Sequence[IntradayFeatureSpec],
    *,
    chunk_files: Sequence[str],
    markets: Sequence[str],
    load_start: date,
    end_dt: date,
    exclude_0930: bool = True,
    use_target_syms_table: bool = False,
) -> str:
    """将三维正交特征列表编译为单趟 DuckDB SQL（按需裁剪列与日内窗口 CTE）。"""
    validated = _validate_specs(specs)
    if not chunk_files:
        raise ValueError("chunk_files must not be empty")
    if not markets:
        raise ValueError("markets must not be empty")

    need_avg_a = any(s.bar_filter.kind in ("big_amt", "small_amt") for s in validated)
    need_avg_v = any(s.bar_filter.kind in ("high_vol", "low_vol") for s in validated)
    need_vwap = any(
        s.bar_filter.kind in ("above_vwap", "below_vwap") or s.agg.op == "vwap_bias_mean" for s in validated
    )
    need_hl = any(s.agg.op == "price_pos_mean" for s in validated)

    for m in markets:
        if not _MARKET_RE.match(str(m)):
            raise ValueError(f"Invalid market code {m!r}; expected uppercase letters")
    market_sql = ", ".join(f"'{m}'" for m in markets)
    files_sql = repr(list(chunk_files))

    pfx = "raw." if use_target_syms_table else ""
    from_clause = (
        f"read_parquet({files_sql}) raw\n"
        "    INNER JOIN _target_syms t\n"
        "        ON raw.market = t.market AND raw.code = t.code"
        if use_target_syms_table
        else f"read_parquet({files_sql})"
    )
    extra_raw = (
        f",\n        {pfx}high / 1000.0 AS h,\n        {pfx}low / 1000.0 AS l" if need_hl else ""
    )
    bar_filter = f"AND substr({pfx}date, 12, 5) > '09:30'" if exclude_0930 else ""
    raw_source = f"""
    SELECT
        {pfx}market,
        {pfx}code,
        substr({pfx}date, 1, 10) AS dt_str,
        substr({pfx}date, 12, 5) AS hm,
        {pfx}open / 1000.0 AS o,
        {pfx}close / 1000.0 AS c,
        {pfx}volume / 10.0 AS v,
        CAST({pfx}amount AS DOUBLE) AS a{extra_raw}
    FROM {from_clause}
    WHERE {pfx}market IN ({market_sql})
      AND substr({pfx}date, 1, 10) BETWEEN '{load_start.isoformat()}' AND '{end_dt.isoformat()}'
      {bar_filter}"""

    base_cols = ["market", "code", "dt_str", "hm", "o", "c", "v", "a"]
    if need_hl:
        base_cols.extend(["h", "l"])
    base_cols_sql = ", ".join(base_cols)

    win_exprs: list[str] = []
    if need_avg_a:
        win_exprs.append("avg(a) OVER w AS _day_avg_a")
    if need_avg_v:
        win_exprs.append("avg(v) OVER w AS _day_avg_v")
    if need_vwap:
        win_exprs.append("sum(a) OVER w / NULLIF(sum(v) OVER w, 0) AS _day_vwap")
    if need_hl:
        win_exprs.append("max(h) OVER w AS _day_high")
        win_exprs.append("min(l) OVER w AS _day_low")

    ctes = [
        f"m AS ({raw_source}\n)",
        f"m_ret AS (\n    SELECT\n        {base_cols_sql},\n        (c - o) / NULLIF(o, 0) AS r\n    FROM m\n)",
    ]
    agg_from = "m_ret"
    if win_exprs:
        win_sql = ",\n        ".join(win_exprs)
        ctes.append(
            "m_enriched AS (\n"
            f"    SELECT\n        *,\n        {win_sql}\n"
            "    FROM m_ret\n"
            "    WINDOW w AS (PARTITION BY market, code, dt_str)\n"
            ")"
        )
        agg_from = "m_enriched"

    agg_lines = [f"        {_compile_agg_expr(s)} AS {s.col_name}" for s in validated]
    agg_sql = ",\n".join(agg_lines)
    out_cols_sql = ",\n    ".join(s.col_name for s in validated)

    ctes.append(
        "daily AS (\n"
        "    SELECT\n"
        "        market,\n"
        "        code,\n"
        "        dt_str,\n"
        f"{agg_sql}\n"
        f"    FROM {agg_from}\n"
        "    GROUP BY market, code, dt_str\n"
        ")"
    )
    cte_sql = ",\n".join(ctes)
    return (
        f"WITH {cte_sql}\n"
        "SELECT\n"
        "    code || '.' || market AS symbol,\n"
        "    CAST(dt_str AS DATE) AS dt,\n"
        f"    {out_cols_sql}\n"
        "FROM daily"
    )
