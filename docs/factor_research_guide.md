# Quant Research Lab 因子库与投研闭环指南

> **文档定位**：帮助你在不落盘因子值的前提下，管好因子元信息、测试场景配置、六关体检标准与投研 SOP。  
> **更新日期**：2026-12-15  
> **设计原则**：奥卡姆剃刀（纯内存计算 + 纯标准库双 JSONL 台账 + 三层职责分离 + `pure_eval` v2.2 A1 全项目统一标尺，详见 [auto_factor_design.md](auto_factor_design.md)）。

---

## 1. 一页纸设计思想

### 1.1 为什么「不落盘因子值，只用 JSONL 存元信息」？
- **算力够快**：DuckDB + Polars 实测 5.8 年沪深全 A 日频加载约 2 秒、因子计算 + 中性化 + 六关快评约十余秒。不落盘因子宽表，可彻底避免“复权/清洗口径更新后磁盘里残留过期脏数据”的隐患，保证 `data/raw/` 永远是唯一事实源。
- **真正值钱的是经验与墓碑**：量化研究最容易浪费时间的是“几个月后忘记哪些因子试过、为什么失败、依赖什么数据、跟现有 `active` 因子是不是高度共线”。双 JSONL 台账专门把**因子定义、经济逻辑与所有通过/证伪证据**结构化留档。

### 1.2 参考经典多因子诊断范式的奥卡姆剃刀取舍

| 档位 | 经典研究对应模块 | 本框架落地位置与做法 | 原因 |
|---|---|---|---|
| **已吸收（极简高 ROI）** | 第 2、8 讲（防前瞻泄漏） | [tests/test_factor_lookahead.py](../tests/test_factor_lookahead.py)：篡改 `T+1` 以后行情，断言 `T` 日及以前因子、预处理与 EMA 平滑严格不变 | 几十行单测守住底线 |
| **已吸收（极简高 ROI）** | 第 14–16 讲（因子诊断） | [research/factors/eval.py](../research/factors/eval.py)：`open_to_open`（T+1 开盘买、剔涨停停牌）+ **全相位遍历** + **扣费净超额** + **双口径 IC 衰减** + **现役相关性 Top-3** + **`apply_signal_ema`** | 识别“隔夜假因子”“高换手扣费亏”与 Timing Luck |
| **已吸收（极简高 ROI）** | 第 27 讲（快筛与精细回测分离） | [factor_lab.py](../research/strategies/stock_multifactor/factor_lab.py) 专职六关快筛；[run.py](../research/strategies/stock_multifactor/run.py) 专职多因子组合回测 | 试错秒出结论，减少无效等待 |
| **延后按需** | 第 6、10、18–19 讲 | 真实流通市值/估值/PIT ST、Purged CV + LightGBM | 等 `active` 因子 ≥ 8~10 个后再考虑 |
| **现阶段砍掉** | L2 OFI、对称正交、深度学习、Barra+cvxpy、手写引擎、归因看板 | 不引入 | 复杂度远大于当前阶段收益 |

---

## 2. 目录结构树与对称设计

```text
quant/
├── docs/
│   └── factor_research_guide.md            # 本文档：因子库结构、三层契约与六关体检 SOP
├── research/
│   ├── core/
│   │   ├── data_loader.py                  # ① 数据层：DuckDB 内存直读 data/raw/*.parquet
│   │   └── intraday_engine.py              #    Polars 向量化分块物化 140 个合法日内格点
│   ├── factors/                            # ② 共享因子层（股票与 ETF 共用底座）
│   │   ├── __init__.py                     #    PEP 562 惰性导出（无 Polars 时也能跑 store.py）
│   │   ├── base.py                         #    FACTOR_REGISTRY + @register_factor + MAD / FWL OLS / Z-Score
│   │   ├── classic_pv.py                   #    股票经典量价与分钟聚合因子实现
│   │   ├── etf_pv.py                       #    ETF 轮动因子实现
│   │   ├── etf_fundamental.py              #    ETF 非量价（整体法估值 / 资金流 / PIT 财报）因子实现
│   │   ├── eval.py                         #    ★ 共享参数化统计内核（T+1开盘 / 全相位 / 扣费 / Top-N / 年度 / IC衰减 / EMA平滑）
│   │   ├── store.py                        #    ★ 双表大管家（纯标准库，跨平台通用）
│   │   ├── factors.jsonl                   #    [主表] 因子定义、asset_class、公式、依赖与生命周期状态
│   │   └── factor_evals.jsonl              #    [流水表] append-only 历史评测证据（靠 factor_id 连资产、靠 experiment 连配置）
│   ├── backtest/
│   │   └── akquant_runner.py               # ③ 回测层：AKQuant 事件驱动撮合（NextOpen / T+1 / Buffer）
│   ├── configs/                            # ★ 实验场景层：标的池 / 预处理 / 持有期 / Top-N / 费率
│   │   ├── phase1_v1_clean.json            #    Phase 1 基线全量实验配置（历史扁平格式，向后兼容）
│   │   ├── stock_eval_hs_a_30m.json        #    沪深全 A 流动性池（日均额 ≥ 3,000 万，T+1 开盘，0.15% 单边）
│   │   ├── stock_eval_hs_a_100m.json       #    沪深大中盘对照池（日均额 ≥ 1 亿，验证流动性稳健性）
│   │   ├── etf_sw_l1_framework_v1.json     #    申万一级行业 ETF 五模块轮动配置
│   │   ├── etf_eval_sw_l1_24.json          #    ETF 量价因子多频率体检配置
│   │   └── etf_eval_sw_l1_nonpv.json       #    ETF 非量价因子多频率体检配置
│   └── strategies/                         # ④ 策略层（股票与 ETF 对称目录）
│       ├── stock_multifactor/
│       │   ├── factor_lab.py               #    ★ 股票因子六关体检实验室（全参数 CLI 可覆盖）
│       │   └── run.py                      #    股票多因子合成 + AKQuant 组合回测
│       └── etf_rotation/
│           ├── alpha_model.py              #    M2 Alpha 合成与拥挤刹车
│           ├── portfolio.py                #    M3 进攻组合 / M4 风控预留 / M5 四笔归因
│           ├── factor_lab.py               #    ETF 因子多频率相关性体检实验室
│           └── run.py                      #    ETF 五模块可插拔框架并行回测主入口
└── tests/
    ├── test_factor_store.py                # 双表一致性、AST 对账、T+1/全相位/扣费/Top-N/ETF 参数化单测
    └── test_factor_lookahead.py            # 防未来函数注入单测（含 apply_signal_ema）
```

### 2.1 `store.py` 职能与 AST 静态扫描
`store.py` 刻意只用 Python 标准库（不引入 Polars / DuckDB），在无算力包的轻量环境下也能运行，只管 5 件事：
1. **查全景与墓碑**：`format_factor_table()` / `format_factor_detail()`（支持 `--asset` / `--category` / `--search` / `--detail`）；
2. **安全读写**：`upsert_factor()` 临时文件原子替换；`append_eval()` 严格只追加且拒重；
3. **一致性校验**：必填字段、枚举值、主键唯一、`factors.jsonl ↔ factor_evals.jsonl` 外键；
4. **数据总账联动**：核对 `data_deps` 与 `data/meta/dataset_catalog.json` 是否缺失或 `stale`；
5. **AST 静态源码对账**：用 Python 标准库 `ast` 只读解析 `research/factors/*.py` 里的 `@register_factor("...")`，**无需 import Polars** 即可双向核对代码与台账是否一致。

---

## 3. 三层解耦契约（绝对不冗余、不混杂）

- **`factors.jsonl`**（只管**因子本身**）：`factor_id + version`、`asset_class`、`paradigm`、`formula`、`economic_logic`、`entrypoint`、`data_deps`、`freq`、`status`。
- **`research/configs/<exp>.json`**（只管**测试场景参数**）：`window`、`universe`、`preprocess`、`factors`、`eval`（`holding_days`、`n_quantiles`、`top_n`、`ret_mode`、`one_way_cost`、`decay_horizons`）、可选 `akquant`。
- **`factor_evals.jsonl`**（只管**某因子 × 某场景的证据流水**）：通过 `factor_id` 关联资产类别、通过 `experiment` 关联完整实验配置，并用 `horizon` 简明标出口径与周期（如 `o2o_5d` / `c2c_5d`），不在流水表冗余复制配置大字段。

---

## 4. 六关因子体检体系（`factor_lab.py`）

| 关卡 | 检验内容 | 核心指标 / 做法 | 参考门槛 |
|---|---|---|---|
| **Gate 1 · 数据合规** | 防前瞻泄漏与截面覆盖 | Lookahead 注入单测 + 每日合格池非空覆盖率 `Cov` | 0 泄漏，`Cov >= 85%` |
| **Gate 2 · T+1 实战口径** | 识破隔夜跳空假因子 | 主裁判 `open_to_open`（T+1 开盘买、剔 T+1 停牌与一字涨停）对比 `close_to_close` | OOS `RankIC >= 0.02` 且留存率 `>= 60%` |
| **Gate 3 · 多头与扣费** | A 股做空受限 & 摩擦侵蚀 | 拆分 `LongEx` / `ShortEx`，按每期真实换手扣成本算 `NetLEx` 与 `Top-N 净超额` | OOS `LongEx > 0` 且 `NetLEx > 0` |
| **Gate 4 · 稳健与抗运气** | 消除单相位运气（Timing Luck） | 遍历 `0..H-1` 全部非重叠轨道（全相位均值 + 最差相位 `WorstPh`）+ `2021~2026` 逐年拆解 | ≥2/3 年份同向，`WorstPh` 不崩溃 |
| **Gate 5 · 衰减与平滑** | 匹配调仓周期 & 降换手 | 双口径 `1/3/5/10/20d` IC 衰减 + `--ema 3,5` 严格因果 EMA 平滑对照 | 确认最佳持有期 / 是否可平滑救活 |
| **Gate 6 · 去重与裁决** | 防止同质化堆叠 | 计算与现役 `active` 因子的截面 Rank 相关 Top-3 | 最大 `|corr| < 0.70` |

---

## 5. 日常新因子投研 SOP（4 步标准闭环）

### Step 1：先查账本与墓碑（纯标准库秒查）

```bash
python3 -m research.factors.store --check
python3 -m research.factors.store --asset cn_stock --search "波动"
python3 -m research.factors.store --detail rev_20d
```

### Step 2：提出公式审阅 → 编码 → 过防泄漏与对账单测

```bash
# 纯标准库检查 AST 对账与台账一致性
python3 -m research.factors.store --check
python3 -m unittest discover -s tests -p "test_factor_*.py" -v

# 安装 Polars/DuckDB 后执行全量单测（含 T+1/全相位/扣费/EMA防前视）
python -m unittest discover -s tests -p "test_factor_*.py" -v
```

### Step 3：六关体检快筛（默认零写盘，全参数 CLI 可调）

```bash
# 1. 标准池（3000万）+ EMA 平滑对照
python -m research.strategies.stock_multifactor.factor_lab \
  --config research/configs/stock_eval_hs_a_30m.json \
  --factors rev_20d,amt_ratio_20d,vol_20d \
  --ema 3,5

# 2. 大中盘对照池（1亿）+ 临时调 Top-100 / 10日持有期
python -m research.strategies.stock_multifactor.factor_lab \
  --config research/configs/stock_eval_hs_a_100m.json \
  --factors rev_20d,amt_ratio_20d,vol_20d \
  --top-n 100 --holding-days 10
```

### Step 4：显式留档 &（通过后）全真 AKQuant 组合验证

```bash
# 仅当需要留档或导出体检卡时显式传参：
python -m research.strategies.stock_multifactor.factor_lab \
  --config research/configs/stock_eval_hs_a_30m.json \
  --factors <candidate_factor> \
  --export-md results/factor_lab/<candidate_factor>.md \
  --record-eval

# 通过后运行 AKQuant 精细组合回测（NextOpen / T+1 / Buffer）
python -m research.strategies.stock_multifactor.run \
  --config research/configs/phase1_v1_clean.json \
  --export-report results/<exp_id>/backtest.html \
  --export-review results/<exp_id>/review_top5.html
```

---

## 6. 演进与版本纪律

1. **何时原地改，何时升 `v2`**：`proposed`/`testing` 阶段修 bug 可原地改 `v1`；一旦已有正式留档（尤其 `active` / `rejected`），改公式或窗长必须新开 `v2`。
2. **墓碑保留**：证伪因子不删代码也不删记录，保留在 `factors.jsonl` 标 `rejected` 并写清死因。
3. **默认零写盘**：`factor_lab.py` 与 `run.py` 默认只计算与打印，只有显式传入 `--record-eval` / `--export-md` 才写入磁盘。
