"""受限公式语言（DSL）白名单规范：物理量纲、可用字段与 26 个严格因果算子。

纯标准库实现，禁止在此文件引入 Polars/DuckDB 等第三方算力库。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class Dimension(str, Enum):
    """字段与中间表达式的物理量纲分类。"""

    PRICE = "PRICE"
    VOLUME_AMOUNT = "VOLUME_AMOUNT"
    RETURN = "RETURN"
    RATIO = "RATIO"
    SCALAR = "SCALAR"
    ANY = "ANY"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    dim: Dimension
    requires_min_k: bool
    description: str


@dataclass(frozen=True)
class OpSpec:
    name: str
    category: str  # "arith" | "ts" | "cs"
    arity: int
    has_window: bool = False
    has_power: bool = False
    commutative: bool = False
    description: str = ""


ALLOWED_WINDOWS: frozenset[int] = frozenset({3, 5, 10, 20, 40, 60})
ALLOWED_POWERS: frozenset[float] = frozenset({0.5, 2.0})

# 严禁任何公式引用前向收益标签列
FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "fwd_ret_1d",
        "fwd_ret_5d",
        "fwd_open_to_open_1d",
    }
)

FIELD_SPECS: dict[str, FieldSpec] = {
    # --- 日频基础价格（后复权） ---
    "adj_open": FieldSpec("adj_open", Dimension.PRICE, False, "后复权开盘价"),
    "adj_high": FieldSpec("adj_high", Dimension.PRICE, False, "后复权最高价"),
    "adj_low": FieldSpec("adj_low", Dimension.PRICE, False, "后复权最低价"),
    "adj_close": FieldSpec("adj_close", Dimension.PRICE, False, "后复权收盘价"),
    # --- 日频成交量与成交额 ---
    "volume": FieldSpec("volume", Dimension.VOLUME_AMOUNT, False, "成交量（股）"),
    "amount": FieldSpec("amount", Dimension.VOLUME_AMOUNT, False, "成交额（元）"),
    "amt_ma20": FieldSpec("amt_ma20", Dimension.VOLUME_AMOUNT, False, "20日均成交额（元）"),
    # --- 日频收益率（严格因果） ---
    "ret_1d": FieldSpec("ret_1d", Dimension.RETURN, False, "日收益率 adj_close_t/adj_close_{t-1}-1"),
    "overnight_ret": FieldSpec("overnight_ret", Dimension.RETURN, False, "隔夜收益率 adj_open_t/adj_close_{t-1}-1"),
    "intraday_ret": FieldSpec("intraday_ret", Dimension.RETURN, False, "日内收益率 adj_close_t/adj_open_t-1"),
    # --- 日频无量纲结构比值 ---
    "clv": FieldSpec("clv", Dimension.RATIO, False, "日内收盘位置 (2*close-high-low)/(high-low)"),
    # --- min_k 日内分钟聚合特征（仅 load_min_k=True 时可用） ---
    "intra_vwap_bias": FieldSpec("intra_vwap_bias", Dimension.RATIO, True, "收盘相对日内VWAP偏离度"),
    "intra_ret_vol": FieldSpec("intra_ret_vol", Dimension.RATIO, True, "1分钟收益率波动率"),
    "intra_pv_corr": FieldSpec("intra_pv_corr", Dimension.RATIO, True, "1分钟价格与成交量相关系数"),
    "open30_amt_ratio": FieldSpec("open30_amt_ratio", Dimension.RATIO, True, "早盘前30分钟成交额占比"),
    "close30_amt_ratio": FieldSpec("close30_amt_ratio", Dimension.RATIO, True, "尾盘后30分钟成交额占比"),
}

OPERATOR_SPECS: dict[str, OpSpec] = {
    # --- 1. 算术与安全变换（8 个） ---
    "add": OpSpec("add", "arith", 2, commutative=True, description="加法 a + b（要求量纲兼容）"),
    "sub": OpSpec("sub", "arith", 2, description="减法 a - b（要求量纲兼容）"),
    "mul": OpSpec("mul", "arith", 2, commutative=True, description="乘法 a * b"),
    "safe_div": OpSpec("safe_div", "arith", 2, description="安全除法 a / b（分母近零返回空）"),
    "neg": OpSpec("neg", "arith", 1, description="取反 -a"),
    "abs": OpSpec("abs", "arith", 1, description="绝对值 |a|"),
    "safe_log1p": OpSpec("safe_log1p", "arith", 1, description="保号对数变换 sign(a)*ln(1+|a|)"),
    "signed_pow": OpSpec("signed_pow", "arith", 2, has_power=True, description="保号幂变换 sign(a)*|a|^p, p in {0.5, 2.0}"),
    # --- 2. 单股严格因果时序算子（16 个，按 symbol 分组） ---
    "ts_mean": OpSpec("ts_mean", "ts", 2, has_window=True, description="过去 d 日均值"),
    "ts_std": OpSpec("ts_std", "ts", 2, has_window=True, description="过去 d 日标准差"),
    "ts_sum": OpSpec("ts_sum", "ts", 2, has_window=True, description="过去 d 日求和"),
    "ts_min": OpSpec("ts_min", "ts", 2, has_window=True, description="过去 d 日最小值"),
    "ts_max": OpSpec("ts_max", "ts", 2, has_window=True, description="过去 d 日最大值"),
    "ts_delta": OpSpec("ts_delta", "ts", 2, has_window=True, description="d 日差分 x_t - x_{t-d}"),
    "ts_pct_chg": OpSpec("ts_pct_chg", "ts", 2, has_window=True, description="d 日相对变化率 (x_t - x_{t-d})/|x_{t-d}|"),
    "ts_rank": OpSpec("ts_rank", "ts", 2, has_window=True, description="过去 d 日窗口内时序分位 (0, 1]"),
    "ts_zscore": OpSpec("ts_zscore", "ts", 2, has_window=True, description="过去 d 日窗口内时序 Z-Score"),
    "ts_decay_linear": OpSpec("ts_decay_linear", "ts", 2, has_window=True, description="过去 d 日线性加权均值（近大远小）"),
    "ts_corr": OpSpec("ts_corr", "ts", 3, has_window=True, commutative=True, description="过去 d 日两序列滚动相关系数"),
    "ts_cov": OpSpec("ts_cov", "ts", 3, has_window=True, commutative=True, description="过去 d 日两序列滚动协方差"),
    "ts_skew": OpSpec("ts_skew", "ts", 2, has_window=True, description="过去 d 日滚动偏度"),
    "ts_argmax": OpSpec("ts_argmax", "ts", 2, has_window=True, description="过去 d 日最高值距今相对位置 [0, 1]"),
    "ts_argmin": OpSpec("ts_argmin", "ts", 2, has_window=True, description="过去 d 日最低值距今相对位置 [0, 1]"),
    "ts_ema": OpSpec("ts_ema", "ts", 2, has_window=True, description="span=d 的严格因果指数移动平均"),
    # --- 3. 每日截面算子（2 个，按 dt 分组） ---
    "cs_rank": OpSpec("cs_rank", "cs", 1, description="当日截面百分位排名 (0, 1]"),
    "cs_zscore": OpSpec("cs_zscore", "cs", 1, description="当日截面 Z-Score 标准化"),
}


def get_allowed_fields(allow_min_k: bool = False) -> dict[str, FieldSpec]:
    """返回当前模式下允许使用的白名单字段字典。"""
    if allow_min_k:
        return dict(FIELD_SPECS)
    return {k: v for k, v in FIELD_SPECS.items() if not v.requires_min_k}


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


def infer_op_dimension(op_name: str, arg_dims: Sequence[Dimension]) -> Dimension:
    """校验算子调用的量纲合法性并推导输出量纲；不合法时抛出 ValueError。"""
    spec = OPERATOR_SPECS[op_name]
    if len(arg_dims) != spec.arity:
        raise ValueError(f"Operator '{op_name}' expects {spec.arity} args, got {len(arg_dims)}")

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
        if a == b and a in (Dimension.RATIO, Dimension.RETURN):
            return a
        return Dimension.ANY

    if op_name == "safe_div":
        a, b = arg_dims[0], arg_dims[1]
        if b == Dimension.SCALAR:
            return a
        if a == b and a != Dimension.ANY:
            return Dimension.RATIO
        return Dimension.RATIO

    if op_name in ("neg", "abs"):
        return arg_dims[0]

    if op_name == "safe_log1p":
        return Dimension.RATIO

    if op_name == "signed_pow":
        return arg_dims[0]

    if op_name in ("ts_mean", "ts_std", "ts_sum", "ts_min", "ts_max", "ts_delta", "ts_decay_linear", "ts_ema"):
        return arg_dims[0]

    if op_name == "ts_pct_chg":
        return Dimension.RETURN

    if op_name in ("ts_rank", "ts_zscore", "ts_corr", "ts_skew", "ts_argmax", "ts_argmin", "cs_rank", "cs_zscore"):
        return Dimension.RATIO

    if op_name == "ts_cov":
        return Dimension.ANY

    raise ValueError(f"Unhandled operator dimension rule: {op_name}")


def format_dsl_prompt_reference(
    allow_min_k: bool = False,
    *,
    max_depth: int = 5,
    max_nodes: int = 15,
) -> str:
    """生成给外部 LLM 提示词嵌入的简洁白名单参考手册。"""
    fields = get_allowed_fields(allow_min_k=allow_min_k)
    field_lines = [f"- `{f.name}` ({f.dim.value}): {f.description}" for f in fields.values()]
    op_lines = [f"- `{op.name}` (arity={op.arity}): {op.description}" for op in OPERATOR_SPECS.values()]
    win_str = ", ".join(str(w) for w in sorted(ALLOWED_WINDOWS))
    pow_str = ", ".join(str(p) for p in sorted(ALLOWED_POWERS))
    return (
        "### Allowed Fields\n"
        + "\n".join(field_lines)
        + "\n\n### Allowed Operators\n"
        + "\n".join(op_lines)
        + f"\n\n### Parameter Constraints\n- Window `d` for `ts_*`: {{{win_str}}}\n"
        + f"- Power `p` for `signed_pow`: {{{pow_str}}}\n"
        + f"- Max AST depth <= {int(max_depth)}, max AST nodes <= {int(max_nodes)}; `add`/`sub` require compatible dimensions.\n"
    )
