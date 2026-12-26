# Research Engine

本目录是纯内存量化策略与因子研究层：**基于本地只读 Parquet 数据湖执行 DuckDB（`:memory:`）→ Apache Arrow 零拷贝 → Polars 内存计算 → AKQuant 事件驱动撮合**。

## 目录结构与四层单向依赖

```text
research/
├── README.md                  # 本说明与数据口径约定
├── core/                      # ① 数据层：只读 DuckDB 内存数据访问（data_loader.py）与分钟特征分块物化引擎（intraday_engine.py）
├── factors/                   # ② 因子层：算子/预处理（base.py, classic_pv.py, etf_pv.py）+ 双表台账（factors.jsonl, factor_evals.jsonl, store.py）+ 6-Gate 纯因子评测（eval.py）
├── backtest/                  # ③ 回测层：AKQuant 撮合与绩效引擎（akquant_runner.py）
├── strategies/                # ④ 策略层（按策略家族组织）
│   ├── stock_multifactor/     #   沪深股票横截面多因子（factor_lab.py, run.py）
│   └── etf_rotation/          #   申万行业 ETF 轮动（factor_lab.py, run.py）
├── auto_factor/               # ⑤ LLM + 强类型 GP 自动化因子挖掘实验区（v3.1 统一架构，详见 ../docs/auto_factor_design.md）
└── configs/                   # 声明式实验配置（JSON，含 auto_factor_v3_unified.json）
```

- **单向依赖原则**：`core` ← `factors` ← `strategies`；`backtest` 为纯撮合引擎，不耦合 `factors` 与 `strategies`；`strategies` 负责先定标的池、频率、执行与风控框架，再统筹调用 `core + factors + backtest`。

## 核心数据口径与约束

1. **数据分层与纯内存研究**：数据目录默认为 `data/`（可通过环境变量 `QUANT_DATA_ROOT` / `QUANT_DATA_META_CATALOG` 覆盖），收敛为 `raw/`（不可变原始表，严格只读）+ `derived/`（可重建主表，如 `etf_adj_factor`）+ `meta/`（含 `dataset_catalog.json` 总账）。研究阶段因子宽表与特征**全部走纯内存实时计算，不落盘**。
2. **缩放还原（`raw_scale`）**：
   - `day_k` 与 `min_k` 中价格按 `/ 1000.0` 还原为元，成交量按 `/ 10.0` 还原，成交额为原始元；
   - 后复权价格：`adj_price = price * factor`（锚定上市首日基准）。
3. **基线样本窗与股票池**：
   - 研究范围聚焦沪深两市（`SH`、`SZ`）；
   - 完整后复权基线窗口覆盖 **`2021-01-04 ~ 2026-12-04`**（早期基线实验 `phase1_v1_clean` 使用 `2021-01-04 ~ 2026-10-30`，IS `2021~2024` / OOS `2025~2026-10`）；
   - 通过静态目录（`type = 'CS'`）过滤指数代码，支持剔除 ST/*ST/退市警示股（联合 `special_type == 'Normal'` 与证券简称不含 `ST`/`退`）、剔除上市不满 ~60 交易日（90 自然日）次新股、过滤 20 日均成交额低于门槛（如 3,000 万）的冷门标的及停牌/一字涨跌停样本。
4. **横截面预处理与调仓**：
   - 支持每日横截面 5 倍 MAD 去极值 → FWL 定理 84 行业（`industry_code`）+ 对数成交额规模代理（`log_amt_ma20`）OLS 回归取残差 → Z-Score 标准化；
   - `min_k` 默认过滤 `09:30` 集合竞价 bar（`substr(date, 12, 5) > '09:30'`），可通过参数开关；
   - AKQuant 组合回测支持 Buy-N / Hold-M 换手缓冲带（Buffer）与 `rebalance_tolerance`。
5. **防前视偏差**：
   - `T` 日收盘后才能算出的因子/打分，绝不用于 `T` 日收盘成交；
   - 评测层默认主裁判为 `fwd_open_to_open`（`T+1` 开盘买入、剔除 `T+1` 停牌与一字涨停）；
   - AKQuant 调仓按 `T` 日收盘信号通过 `NextOpen()` 在 `T+1` 日开盘执行，严格遵守 A 股 T+1。

## 常用命令行

```bash
# 1. 仅用 Python 标准库校验因子库双表与 AST 源码双向对账
python -m research.factors.store --check

# 2. 运行股票 6-Gate 单因子体检（需安装计算依赖及准备本地数据目录）
python -m research.strategies.stock_multifactor.factor_lab \
  --config research/configs/stock_eval_hs_a_30m.json \
  --factors rev_20d,amt_ratio_20d,vol_20d \
  --ema 3,5

# 3. 运行股票多因子与 AKQuant 回测流水线
python -m research.strategies.stock_multifactor.run \
  --config research/configs/phase1_v1_clean.json \
  --export-report outputs/phase1_v1_clean/backtest.html
```
