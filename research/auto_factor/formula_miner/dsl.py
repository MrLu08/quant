"""统一受限公式语言（DSL）白名单规范：10 个原始日频列、物理量纲与 42 个严格因果算子。

纯标准库实现，跨平台通用。禁止在此文件引入 Polars/DuckDB 等第三方算力库。
统一架构：
- 原始数据（10 列）：adj_open, adj_high, adj_low, adj_close, volume, amount, turn, circ_mv, buy_value, sell_value；
- 统一算子库（42 个，按数据形态自然分 3 组）：
  1) 日内降频算子 `intra_*`（8 个，MinBar -> Daily，离散参数 `(sess, filt)`）；
  2) 跨日时序算子 `ts_*`（20 个，Daily -> Daily，窗口 `d`；`ts_pct_chg` 含 `d=1`）；
  3) 截面与逐元素算子（14 个，含通用结构算子 `rel_diff`、`bar_pos`）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class Dimension(str, Enum):
    """字段与中间表达式的物理量纲分类。"""

    PRICE = "PRICE"
    INV_PRICE = "INV_PRICE"
    VOLUME = "VOLUME"
    AMOUNT = "AMOUNT"
    RETURN = "RETURN"
    RATIO = "RATIO"
    COMPOSITE = "COMPOSITE"
    SCALAR = "SCALAR"
    ANY = "ANY"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    dim: Dimension
    description: str
    family_tag: str = "price_ret"


ALLOWED_WINDOWS: frozenset[int] = frozenset({3, 5, 10, 20, 40, 60})
ALLOWED_LAG_WINDOWS: frozenset[int] = frozenset({1, 3, 5, 10, 20})
ALLOWED_PCT_CHG_WINDOWS: frozenset[int] = frozenset({1, 3, 5, 10, 20, 40, 60})
ALLOWED_POWERS: frozenset[float] = frozenset({0.5, 2.0})

ALLOWED_SESSIONS: tuple[str, ...] = ("all_day", "open30", "close30", "am", "pm")
ALLOWED_FILTERS: tuple[str, ...] = ("all", "up", "down", "big_amt_15", "small_amt_05", "above_vwap")

_SHORT_SESSIONS: frozenset[str] = frozenset({"open30", "close30"})
_MOMENT_CORR_INTRA_OPS: frozenset[str] = frozenset(
    {"intra_ret_vol", "intra_down_vol_ratio", "intra_pv_corr"}
)


@dataclass(frozen=True)
class OpSpec:
    name: str
    category: str  # "intra" | "arith" | "ts" | "cs"
    arity: int
    has_window: bool = False
    has_power: bool = False
    has_intra_params: bool = False
    commutative: bool = False
    window_choices: frozenset[int] = ALLOWED_WINDOWS
    out_dim: Dimension | None = None
    family_tag: str | None = None
    description: str = ""


# 严禁任何公式引用前向收益标签列
FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "fwd_ret_1d",
        "fwd_ret_5d",
        "fwd_open_to_open_1d",
    }
)

# 严格纯原始日频行情与资金流/估值基础列（10 列，零窗口、零派生宏）
FIELD_SPECS: dict[str, FieldSpec] = {
    "adj_open": FieldSpec("adj_open", Dimension.PRICE, "后复权开盘价", family_tag="intraday_price"),
    "adj_high": FieldSpec("adj_high", Dimension.PRICE, "后复权最高价", family_tag="range_vol"),
    "adj_low": FieldSpec("adj_low", Dimension.PRICE, "后复权最低价", family_tag="range_vol"),
    "adj_close": FieldSpec("adj_close", Dimension.PRICE, "后复权收盘价", family_tag="price_ret"),
    "volume": FieldSpec("volume", Dimension.VOLUME, "成交量（股）", family_tag="liquidity"),
    "amount": FieldSpec("amount", Dimension.AMOUNT, "成交额（元）", family_tag="liquidity"),
    "turn": FieldSpec("turn", Dimension.RATIO, "日换手率（%，正值比率）", family_tag="liquidity"),
    "circ_mv": FieldSpec(
        "circ_mv",
        Dimension.AMOUNT,
        "流通市值（元）；注意评测已对 log_circ_mv 中性化，勿单独使用，仅适合作为分母归一化或非线性交互",
        family_tag="liquidity",
    ),
    "buy_value": FieldSpec("buy_value", Dimension.AMOUNT, "当日逐笔主动买入成交额（元，非负）", family_tag="volume_price"),
    "sell_value": FieldSpec("sell_value", Dimension.AMOUNT, "当日逐笔主动卖出成交额（元，非负）", family_tag="volume_price"),
}

OPERATOR_SPECS: dict[str, OpSpec] = {
    # --- 1. 日内降频算子（8 个，MinBar -> Daily，参数 `(sess, filt)`） ---
    "intra_ret": OpSpec(
        "intra_ret",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RETURN,
        family_tag="intraday_price",
        description="日内累计收益率（按时段 sess 与分钟过滤 filt 聚合）",
    ),
    "intra_amt_ratio": OpSpec(
        "intra_amt_ratio",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RATIO,
        family_tag="intraday_flow",
        description="目标分钟切片成交额占全天成交额比例",
    ),
    "intra_ret_vol": OpSpec(
        "intra_ret_vol",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RATIO,
        family_tag="vol_tail",
        description="日内 1 分钟收益率标准差",
    ),
    "intra_ret_skew": OpSpec(
        "intra_ret_skew",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RATIO,
        family_tag="vol_tail",
        description="日内 1 分钟收益率偏度（仅限长时段全量分钟）",
    ),
    "intra_down_vol_ratio": OpSpec(
        "intra_down_vol_ratio",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RATIO,
        family_tag="vol_tail",
        description="日内下跌分钟收益平方和占比（下行半方差占比）",
    ),
    "intra_pv_corr": OpSpec(
        "intra_pv_corr",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RATIO,
        family_tag="volume_price",
        description="日内分钟收盘价与成交量相关系数",
    ),
    "intra_price_pos": OpSpec(
        "intra_price_pos",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RATIO,
        family_tag="intraday_price",
        description="目标分钟收盘价在日内高低区间平均相对位置 [0, 1]",
    ),
    "intra_vwap_bias": OpSpec(
        "intra_vwap_bias",
        "intra",
        2,
        has_intra_params=True,
        out_dim=Dimension.RATIO,
        family_tag="intraday_price",
        description="时段末收盘价相对该时段 VWAP 偏离度（仅限 filt=all）",
    ),
    # --- 2. 算术、门控与通用结构变换（11 个） ---
    "add": OpSpec("add", "arith", 2, commutative=True, description="加法 a + b（要求量纲兼容）"),
    "sub": OpSpec("sub", "arith", 2, description="减法 a - b（要求量纲兼容）"),
    "mul": OpSpec("mul", "arith", 2, commutative=True, description="乘法 a * b"),
    "safe_div": OpSpec("safe_div", "arith", 2, description="安全除法 a / b（分母近零返回空；跨量纲输出 COMPOSITE）"),
    "neg": OpSpec("neg", "arith", 1, description="取反 -a"),
    "abs": OpSpec("abs", "arith", 1, description="绝对值 |a|"),
    "safe_log1p": OpSpec("safe_log1p", "arith", 1, description="保号对数变换 sign(a)*ln(1+|a|)"),
    "signed_pow": OpSpec("signed_pow", "arith", 2, has_power=True, description="保号幂变换 sign(a)*|a|^p, p in {0.5, 2.0}"),
    "mask_pos": OpSpec("mask_pos", "arith", 2, description="条件门控：cond > 0 时取 x，否则取 0.0"),
    "rel_diff": OpSpec(
        "rel_diff",
        "arith",
        2,
        description="相对变化 (a - b) / |b|（仅限同量纲 PRICE/VOLUME/AMOUNT，如日内/隔夜收益与振幅）",
    ),
    "bar_pos": OpSpec(
        "bar_pos",
        "arith",
        3,
        description="区间相对位置 (2*x - hi - lo) / (hi - lo)（如 CLV 与 N 日通道位置）",
    ),
    # --- 3. 单股严格因果时序算子（20 个，按 symbol 分组） ---
    "ts_mean": OpSpec("ts_mean", "ts", 2, has_window=True, description="过去 d 日均值"),
    "ts_std": OpSpec("ts_std", "ts", 2, has_window=True, description="过去 d 日标准差"),
    "ts_sum": OpSpec("ts_sum", "ts", 2, has_window=True, description="过去 d 日求和"),
    "ts_min": OpSpec("ts_min", "ts", 2, has_window=True, description="过去 d 日最小值"),
    "ts_max": OpSpec("ts_max", "ts", 2, has_window=True, description="过去 d 日最大值"),
    "ts_delta": OpSpec("ts_delta", "ts", 2, has_window=True, description="d 日差分 x_t - x_{t-d}"),
    "ts_pct_chg": OpSpec(
        "ts_pct_chg",
        "ts",
        2,
        has_window=True,
        window_choices=ALLOWED_PCT_CHG_WINDOWS,
        description="d 日相对变化率（仅限 PRICE/VOLUME/AMOUNT 非负量纲，d in {1,3,5,10,20,40,60}）",
    ),
    "ts_lag": OpSpec(
        "ts_lag",
        "ts",
        2,
        has_window=True,
        window_choices=ALLOWED_LAG_WINDOWS,
        description="严格因果 d 日滞后 x_{t-d}，d in {1,3,5,10,20}",
    ),
    "ts_rank": OpSpec("ts_rank", "ts", 2, has_window=True, description="过去 d 日窗口内时序分位 (0, 1]"),
    "ts_zscore": OpSpec("ts_zscore", "ts", 2, has_window=True, description="过去 d 日窗口内时序 Z-Score"),
    "ts_decay_linear": OpSpec("ts_decay_linear", "ts", 2, has_window=True, description="过去 d 日线性加权均值（近大远小）"),
    "ts_median": OpSpec("ts_median", "ts", 2, has_window=True, description="过去 d 日稳健滚动中位数"),
    "ts_slope": OpSpec("ts_slope", "ts", 2, has_window=True, description="过去 d 日线性时间回归斜率（单位时间变化速度）"),
    "ts_corr": OpSpec("ts_corr", "ts", 3, has_window=True, commutative=True, description="过去 d 日两序列滚动相关系数"),
    "ts_cov": OpSpec("ts_cov", "ts", 3, has_window=True, commutative=True, description="过去 d 日两序列滚动协方差"),
    "ts_beta": OpSpec("ts_beta", "ts", 3, has_window=True, description="过去 d 日滚动回归斜率 cov(y,x)/var(x)"),
    "ts_skew": OpSpec("ts_skew", "ts", 2, has_window=True, description="过去 d 日滚动偏度"),
    "ts_argmax": OpSpec("ts_argmax", "ts", 2, has_window=True, description="过去 d 日最高值距今相对位置 [0, 1]"),
    "ts_argmin": OpSpec("ts_argmin", "ts", 2, has_window=True, description="过去 d 日最低值距今相对位置 [0, 1]"),
    "ts_ema": OpSpec("ts_ema", "ts", 2, has_window=True, description="span=d 的严格因果指数移动平均"),
    # --- 4. 每日截面算子（3 个，按 dt 分组） ---
    "cs_rank": OpSpec("cs_rank", "cs", 1, description="当日截面百分位排名 (0, 1]"),
    "cs_zscore": OpSpec("cs_zscore", "cs", 1, description="当日截面 Z-Score 标准化"),
    "cs_neutralize": OpSpec("cs_neutralize", "cs", 2, description="当日截面一元线性回归残差（从 y 中正交剥离 x）"),
}

INTRA_OP_NAMES: tuple[str, ...] = tuple(k for k, v in OPERATOR_SPECS.items() if v.category == "intra")


def is_valid_intra_call(op_name: str, session: str, bar_filter: str) -> tuple[bool, str]:
    """判断日内降频算子调用 `op_name(session, bar_filter)` 是否合法且非退化。"""
    spec = OPERATOR_SPECS.get(op_name)
    if spec is None or spec.category != "intra":
        return False, f"Unknown intraday operator {op_name!r}"
    if session not in ALLOWED_SESSIONS:
        return False, f"Invalid session {session!r}; allowed: {list(ALLOWED_SESSIONS)}"
    if bar_filter not in ALLOWED_FILTERS:
        return False, f"Invalid bar filter {bar_filter!r}; allowed: {list(ALLOWED_FILTERS)}"

    if op_name == "intra_amt_ratio" and session == "all_day" and bar_filter == "all":
        return False, "Degenerate intraday call: intra_amt_ratio(all_day, all) is identically 1.0"
    if op_name == "intra_vwap_bias" and bar_filter != "all":
        return False, f"Operator 'intra_vwap_bias' only allows bar_filter='all', got {bar_filter!r}"
    if op_name == "intra_down_vol_ratio" and bar_filter in ("up", "down"):
        return False, f"Degenerate intraday call: intra_down_vol_ratio with bar_filter={bar_filter!r} is constant"
    if op_name == "intra_ret_skew" and (session in _SHORT_SESSIONS or bar_filter != "all"):
        return False, (
            f"Operator 'intra_ret_skew' requires long session (all_day/am/pm) and bar_filter='all', "
            f"got ({session}, {bar_filter})"
        )
    if op_name in _MOMENT_CORR_INTRA_OPS and session in _SHORT_SESSIONS and bar_filter != "all":
        return False, (
            f"Operator '{op_name}' on short session '{session}' only allows bar_filter='all', got {bar_filter!r}"
        )
    if op_name != "intra_amt_ratio" and bar_filter == "above_vwap" and session not in ("all_day", "am"):
        return False, (
            f"Operator '{op_name}' with bar_filter='above_vwap' requires session in ('all_day', 'am'), got {session!r}"
        )
    if op_name != "intra_amt_ratio" and session == "open30" and bar_filter == "small_amt_05":
        return False, (
            f"Operator '{op_name}' on 'open30' forbids sparse bar_filter='small_amt_05'"
        )
    return True, "ok"


def enumerate_valid_intra_calls() -> tuple[tuple[str, str, str], ...]:
    """按确定性顺序枚举全部合法且非退化的 `(op_name, session, bar_filter)` 格点。"""
    out: list[tuple[str, str, str]] = []
    for op_name in INTRA_OP_NAMES:
        for sess in ALLOWED_SESSIONS:
            for filt in ALLOWED_FILTERS:
                ok, _ = is_valid_intra_call(op_name, sess, filt)
                if ok:
                    out.append((op_name, sess, filt))
    return tuple(out)


def intra_cache_col(op_name: str, session: str, bar_filter: str) -> str:
    """返回日内降频算子在内存缓存面板中的唯一列名。"""
    ok, reason = is_valid_intra_call(op_name, session, bar_filter)
    if not ok:
        raise ValueError(reason)
    return f"__intra__{op_name}__{session}__{bar_filter}"


def get_allowed_fields(allow_min_k: bool = False) -> dict[str, FieldSpec]:
    """返回允许使用的原始日频字段（统一架构下恒为 10 个纯原始日频列）。"""
    del allow_min_k
    return dict(FIELD_SPECS)


def get_allowed_ops(allow_min_k: bool = False) -> dict[str, OpSpec]:
    """返回当前模式下允许使用的算子字典（未启用 `allow_min_k` 时屏蔽 `intra_*`）。"""
    if bool(allow_min_k):
        return dict(OPERATOR_SPECS)
    return {k: v for k, v in OPERATOR_SPECS.items() if v.category != "intra"}


def _add_sub_compatible(left: Dimension, right: Dimension) -> Dimension | None:
    """判断加减法两端量纲是否兼容；兼容则返回结果量纲，否则返回 None。"""
    if left == right:
        return left
    if left == Dimension.ANY:
        return right
    if right == Dimension.ANY:
        return left
    pair = {left, right}
    if pair == {Dimension.RATIO, Dimension.SCALAR}:
        return Dimension.RATIO
    if pair == {Dimension.RETURN, Dimension.SCALAR}:
        return Dimension.RETURN
    return None


def _nonneg_pair_compatible(left: Dimension, right: Dimension) -> bool:
    allowed = (Dimension.PRICE, Dimension.VOLUME, Dimension.AMOUNT, Dimension.ANY)
    if left not in allowed or right not in allowed:
        return False
    if left == Dimension.ANY or right == Dimension.ANY:
        return True
    return left == right


def infer_op_dimension(op_name: str, arg_dims: Sequence[Dimension]) -> Dimension:
    """校验算子调用的量纲合法性并推导输出量纲；不合法时抛出 ValueError。"""
    spec = OPERATOR_SPECS[op_name]
    if len(arg_dims) != spec.arity:
        raise ValueError(f"Operator '{op_name}' expects {spec.arity} args, got {len(arg_dims)}")

    if spec.category == "intra":
        assert spec.out_dim is not None
        return spec.out_dim

    if op_name in ("add", "sub"):
        out = _add_sub_compatible(arg_dims[0], arg_dims[1])
        if out is None:
            raise ValueError(
                f"Incompatible dimensions for '{op_name}': {arg_dims[0].value} vs {arg_dims[1].value}"
            )
        return out

    if op_name == "mul":
        a, b = arg_dims[0], arg_dims[1]
        if a == Dimension.SCALAR:
            return b
        if b == Dimension.SCALAR:
            return a
        if a == Dimension.ANY or b == Dimension.ANY:
            return Dimension.ANY
        ratio_ret = (Dimension.RATIO, Dimension.RETURN)
        if a in ratio_ret and b in ratio_ret:
            return Dimension.RATIO
        preserved_dims = (Dimension.PRICE, Dimension.INV_PRICE, Dimension.VOLUME, Dimension.AMOUNT)
        if a in preserved_dims and b in ratio_ret:
            return a
        if b in preserved_dims and a in ratio_ret:
            return b
        if {a, b} == {Dimension.PRICE, Dimension.VOLUME}:
            return Dimension.AMOUNT
        return Dimension.COMPOSITE

    if op_name == "safe_div":
        a, b = arg_dims[0], arg_dims[1]
        if b == Dimension.SCALAR:
            return a
        if a == b and a not in (Dimension.ANY, Dimension.COMPOSITE):
            return Dimension.RATIO
        if a in (Dimension.RETURN, Dimension.RATIO) and b in (Dimension.RETURN, Dimension.RATIO):
            return Dimension.RATIO
        if a == Dimension.AMOUNT and b == Dimension.VOLUME:
            return Dimension.PRICE
        if a == Dimension.VOLUME and b == Dimension.AMOUNT:
            return Dimension.INV_PRICE
        if a == Dimension.AMOUNT and b == Dimension.PRICE:
            return Dimension.VOLUME
        return Dimension.COMPOSITE

    if op_name == "rel_diff":
        if not _nonneg_pair_compatible(arg_dims[0], arg_dims[1]):
            raise ValueError(
                f"Operator 'rel_diff' requires matching PRICE/VOLUME/AMOUNT dimensions, "
                f"got {arg_dims[0].value} vs {arg_dims[1].value}"
            )
        return Dimension.RETURN

    if op_name == "bar_pos":
        concrete = [d for d in arg_dims if d != Dimension.ANY]
        if any(d == Dimension.COMPOSITE for d in concrete):
            raise ValueError("Operator 'bar_pos' does not accept COMPOSITE dimensions")
        if concrete and any(d != concrete[0] for d in concrete[1:]):
            dims_str = ", ".join(d.value for d in arg_dims)
            raise ValueError(f"Operator 'bar_pos' requires matching dimensions for (x, hi, lo), got ({dims_str})")
        return Dimension.RATIO

    if op_name in ("neg", "abs"):
        return arg_dims[0]

    if op_name == "safe_log1p":
        return arg_dims[0] if arg_dims[0] in (Dimension.PRICE, Dimension.INV_PRICE) else Dimension.RATIO

    if op_name == "signed_pow":
        return arg_dims[0]

    if op_name == "mask_pos":
        return arg_dims[1]

    if op_name in (
        "ts_mean",
        "ts_std",
        "ts_sum",
        "ts_min",
        "ts_max",
        "ts_delta",
        "ts_lag",
        "ts_decay_linear",
        "ts_median",
        "ts_slope",
        "ts_ema",
    ):
        return arg_dims[0]

    if op_name == "ts_pct_chg":
        if arg_dims[0] not in (Dimension.PRICE, Dimension.VOLUME, Dimension.AMOUNT, Dimension.ANY):
            raise ValueError(
                f"Operator 'ts_pct_chg' only accepts non-negative PRICE/VOLUME/AMOUNT dimensions, "
                f"got {arg_dims[0].value}; use 'ts_delta' or 'ts_zscore' for zero-crossing series"
            )
        return Dimension.RETURN

    if op_name in ("ts_rank", "ts_zscore", "ts_corr", "ts_skew", "ts_argmax", "ts_argmin", "cs_rank", "cs_zscore"):
        return Dimension.RATIO

    if op_name == "ts_beta":
        y_dim, x_dim = arg_dims[0], arg_dims[1]
        if (y_dim == x_dim and y_dim not in (Dimension.ANY, Dimension.COMPOSITE)) or (
            y_dim in (Dimension.RETURN, Dimension.RATIO) and x_dim in (Dimension.RETURN, Dimension.RATIO)
        ):
            return Dimension.RATIO
        if y_dim == Dimension.AMOUNT and x_dim == Dimension.VOLUME:
            return Dimension.PRICE
        if y_dim == Dimension.VOLUME and x_dim == Dimension.AMOUNT:
            return Dimension.INV_PRICE
        if y_dim == Dimension.AMOUNT and x_dim == Dimension.PRICE:
            return Dimension.VOLUME
        return Dimension.COMPOSITE

    if op_name == "cs_neutralize":
        return arg_dims[0]

    if op_name == "ts_cov":
        if arg_dims[0] in (Dimension.RATIO, Dimension.RETURN) and arg_dims[1] in (Dimension.RATIO, Dimension.RETURN):
            return Dimension.RATIO
        return Dimension.COMPOSITE

    raise ValueError(f"Unhandled operator dimension rule: {op_name}")


def format_dsl_prompt_reference(
    allow_min_k: bool = False,
    *,
    max_depth: int = 7,
    max_nodes: int = 20,
) -> str:
    """生成给外部 LLM 提示词嵌入的统一 DSL 白名单参考手册。"""
    fields = get_allowed_fields(allow_min_k=allow_min_k)
    ops = get_allowed_ops(allow_min_k=allow_min_k)
    field_lines = [f"- `{f.name}` ({f.dim.value}): {f.description}" for f in fields.values()]

    intra_lines = [
        f"- `{op.name}(sess, filt)` -> {(op.out_dim or Dimension.RATIO).value}: {op.description}"
        for op in ops.values()
        if op.category == "intra"
    ]
    ts_lines = [f"- `{op.name}` (arity={op.arity}): {op.description}" for op in ops.values() if op.category == "ts"]
    other_lines = [
        f"- `{op.name}` (arity={op.arity}): {op.description}"
        for op in ops.values()
        if op.category in ("arith", "cs")
    ]

    win_str = ", ".join(str(w) for w in sorted(ALLOWED_WINDOWS))
    lag_win_str = ", ".join(str(w) for w in sorted(ALLOWED_LAG_WINDOWS))
    pct_win_str = ", ".join(str(w) for w in sorted(ALLOWED_PCT_CHG_WINDOWS))
    pow_str = ", ".join(str(p) for p in sorted(ALLOWED_POWERS))

    sections = [
        "### Raw Daily Fields (10 pure daily columns — NO pre-baked derived fields)\n"
        + "\n".join(field_lines),
    ]
    if intra_lines:
        sess_str = ", ".join(ALLOWED_SESSIONS)
        filt_str = ", ".join(ALLOWED_FILTERS)
        sections.append(
            "### Group 1: Intraday Reduction Operators (`intra_*(sess, filt)`, MinBar -> Daily)\n"
            + "\n".join(intra_lines)
            + f"\n- Allowed `sess` bare identifiers: {{{sess_str}}}"
            + f"\n- Allowed `filt` bare identifiers: {{{filt_str}}}"
            + "\n- Non-degenerate & high-coverage rules: no `intra_amt_ratio(all_day, all)`; `intra_vwap_bias` requires `filt=all`; "
            "`intra_down_vol_ratio` forbids `up`/`down`; `intra_ret_skew` requires `all_day`/`am`/`pm` + `all`; "
            "`intra_ret_vol`/`intra_down_vol_ratio`/`intra_pv_corr` on `open30`/`close30` require `filt=all`; "
            "for non-ratio ops, `above_vwap` requires `all_day`/`am` and `open30` forbids `small_amt_05`."
        )
    sections.append("### Group 2: Time-Series Operators (`ts_*`, Daily -> Daily)\n" + "\n".join(ts_lines))
    sections.append(
        "### Group 3: Arithmetic, Structural & Cross-Sectional Operators\n" + "\n".join(other_lines)
    )

    examples = [
        "- 1-day return: `ts_pct_chg(adj_close, 1)`",
        "- Intraday return: `rel_diff(adj_close, adj_open)`",
        "- Overnight return: `rel_diff(adj_open, ts_lag(adj_close, 1))`",
        "- CLV (close location value): `bar_pos(adj_close, adj_high, adj_low)`",
        "- 20-day amount ratio: `safe_div(amount, ts_mean(amount, 20))`",
        "- Active net inflow scaled by float cap: `safe_div(sub(buy_value, sell_value), circ_mv)`",
        "- Inverted-U / crowding-avoidance (keep moderate middle, penalize both extremes): `neg(abs(cs_zscore(ts_mean(safe_div(sub(buy_value, sell_value), circ_mv), 20))))`",
        "- Turnover surge ratio: `safe_div(turn, ts_mean(turn, 20))`",
    ]
    if intra_lines:
        examples.extend(
            [
                "- Bare intraday factor (no ts smoothing needed): `neg(intra_ret(close30, all))`",
                "- Intraday low-freq spread: `ts_mean(sub(intra_ret(all_day, big_amt_15), intra_ret(all_day, small_amt_05)), 10)`",
                "- Cross-frequency interaction: `ts_beta(ts_pct_chg(adj_close, 1), intra_pv_corr(all_day, big_amt_15), 20)`",
            ]
        )

    sections.append(
        "### Parameter Constraints\n"
        f"- Window `d` for `ts_*`: {{{win_str}}}\n"
        f"- Window `d` for `ts_pct_chg`: {{{pct_win_str}}}\n"
        f"- Window `d` for `ts_lag`: {{{lag_win_str}}}\n"
        f"- Power `p` for `signed_pow`: {{{pow_str}}}\n"
        "- Never pass constants as data inputs to `ts_*`/`cs_*`/`rel_diff`/`bar_pos`/`mask_pos`.\n"
        "- Never pass always non-negative expressions as the condition (first arg) of `mask_pos` — use a signed/zero-crossing condition.\n"
        "- Never pass zero-crossing/signed expressions (`sub(...)`, `ts_delta(...)`, `neg(...)`) directly into `ts_pct_chg`; use `ts_delta` or `ts_zscore` instead.\n"
        "- `circ_mv` is ALREADY neutralized via `log_circ_mv` OLS in evaluation: NEVER output bare `circ_mv` or `neg(circ_mv)` — use it only as a scaling denominator or nonlinear interaction.\n"
        "- `safe_div(amount, circ_mv)` is algebraically identical to `turn / 100.0` — use `turn` directly, and reserve `circ_mv` for scaling `buy_value`/`sell_value` or lagged interactions.\n"
        "- Raw PRICE/INV_PRICE-dimension expressions (including `mul(adj_price, turn)`, `safe_div(amount, volume)`, and `safe_div(volume, amount)`) must be normalized to RETURN/RATIO before `cs_rank`/`cs_zscore`/`cs_neutralize` or final output.\n"
        "- Never mix cs_rank/cs_zscore with unstandardized expressions (or mix cs_rank with cs_zscore) directly inside add/sub — standardize both sides identically.\n"
        f"- Max AST depth <= {int(max_depth)}, max AST nodes <= {int(max_nodes)}; `add`/`sub`/`bar_pos` require compatible dimensions.\n"
        "\n### Syntax Examples\n"
        + "\n".join(examples)
    )
    return "\n\n".join(sections) + "\n"
