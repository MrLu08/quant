# Quant Research Lab · 偏绝对收益行业 ETF 轮动策略框架设计文档

> **文档定位**：确立独立于具体因子公式的**五模块可插拔框架、统一契约边界、风控分层设计与渐进施工路线**。所有后续因子挖掘、模型升级、组合优化与风控迭代，均须在本框架内通过 IS 消融验证后准入。  
> **创建日期**：2026-12-10（**更新日期**：2026-12-15，完成 Stage 1 M2 量价+估值扩维、12 因子正式归档与奥卡姆剃刀工程瘦身）  
> **北极星定位**：**A 仓位 —— 稳健偏绝对收益主仓**（夏普与收益回撤比优先，目标全样本最大回撤 `15%–20%`）  
> **设计哲学**：奥卡姆剃刀 · 蓝图完整、模块正交、逐块替换 · 消融准入制 · 通用方法论见 [quant_research_methodology.md](quant_research_methodology.md)

---

## 0. 五模块可插拔策略架构（树状图）

全策略严格拆解为**五个职责正交、契约明确、可独立替换内部实现的标准模块**，剔除一切历史 V1/V2 硬编码与临时补丁：

```text
五模块可插拔行业 ETF 轮动框架（Modular Architecture）
│
├── 0. 顶层契约与研发铁律（Mandate & Governance）
│   ├── 目标定位：偏绝对收益主仓（Sharpe / Calmar 优先，目标全样本 MDD 15%–20%）
│   └── 研发铁律：IS(2021–2025) 唯一裁决 · OOS(2026) 严禁反调 · 全相位抗运气 · 零写盘默认
│
├── Module 1 · 资产宇宙与数据准备层（Universe & Data）   ── [research/core/data_loader.py]
│   ├── 进攻资产池：24 只申万一级行业代表 ETF（一行业一只，防伪分散与重仓集中）
│   ├── 防御资产池（契约预留）：国债 ETF（511010.SH / 511260.SH）+ 黄金 ETF（518880.SH）
│   └── 特征供给：ETF 后复权日频 + PIT 申万成分股自下而上聚合 + valuation_daily / fund_flow_daily / PIT 财报
│
├── Module 2 · Alpha 模型与拥挤过滤层（Alpha Model）     ── [research/strategies/etf_rotation/alpha_model.py]
│   ├── 合成方式：支持 `equal_weight_rank` 与 Missing-Safe 两层结构 `hierarchical_rank`
│   ├── [当前核心主线 S2_pv_2f_brake]：
│   │   ├── 维度 1 · 盘口日内微观承接：`sec_intraday_clv_20d`（active，50%）
│   │   └── 维度 2 · 短中期风险调整动量：`etf_sharpe_20d`（active，50%）
│   │   └── 实证效果（5d 全5相位）：IS 年化 +10.52% | Sharpe 0.57 (Min 0.55) | PhStd 0.48% | Alpha +7.71%
│   ├── [低回撤备选拼图 S3_hier_2pillar]：量价强弱 (50%) + 整体法估值水位 `sec_val_bp_pct` (50%)（IS MDD 28.09%）
│   └── 外置拥挤刹车 Overlay：`crowd_amt_ts_pct > 0.90` 时线性扣分（最高 -0.25，不与进攻维度 1:1 抢票）
│
├── Module 3 · 进攻组合构建层（Offensive Portfolio）     ── [research/strategies/etf_rotation/portfolio.py]
│   ├── 输出契约：严格归一化的纯进攻目标权重字典（每调仓日 sum(w) == 1.0）
│   ├── 调仓频率与惯性：5d（全 5 相位）/ 10d（全 10 相位）+ Buy-5 / Hold-8 换仓缓冲带
│   └── 权重分配（可插拔）：当前 `equal` 等权 → 下一阶段可独立升级 `inverse_vol` 逆波动配权
│
├── Module 4 · 标准四层风控覆盖层（Risk Overlay）       ── [research/strategies/etf_rotation/portfolio.py]
│   ├── 当前模式：`mode="passthrough"`（保留四层接口契约，仅按 `max_total_weight=0.98` 留 2% 现金缓冲）
│   ├── Layer 1（预留）：组合目标波动率控制 (Volatility Targeting)
│   ├── Layer 2（预留）：账户净值回撤滞回保护 (Drawdown Guard with Hysteresis)
│   ├── Layer 3（预留）：极端宏观/流动性尾部熔断 (Tail Circuit Breaker)
│   └── Layer 4（执行规则）：2% 现金缓冲保零拒单；防御预算未来自动配入「国债 + 黄金」双底仓
│
└── Module 5 · 真实撮合与外部四笔归因层（Exec & Attr）   ── [akquant_runner.py + portfolio.py]
    ├── 真实撮合（AKQuant 独立纯引擎）：T+1 NextOpen · 免印花税 · 万1佣金+万2滑点 · 主动策略全相位 0 拒单
    └── 外部四笔归因账本（MaxAbsErr < 1e-12）：
        Real_Return = Beta（大盘暴露） + Timing（仓位与防御择时） + Alpha（纯选行业超额） + Friction（摩擦拖累）
```

---

## 1. 模块契约与策略核心理念

### 1.1 五层清晰分工

策略收益可无遗漏拆分为四笔账本：$\text{实际收益} = \text{市场 Beta} + \text{仓位择时 Timing} + \text{选行业 Alpha} + \text{交易摩擦}$。

| 模块 | 职责与代码载体 | 严格输入 → 输出契约 | 当前实现状态 | 下一步可独立替换空间 |
|---|---|---|---|---|
| **M1 · 宇宙与数据** | `core/data_loader.py` + `factors/` | 标的池/起止日 → 含特征的日频 PIT 面板 | 24 申万 ETF + PIT 成分股 PV / 非 PV（估值/资金流/PIT财报）全就位 | 启用债金防御底仓；后续按需补充利润率边际因子 |
| **M2 · Alpha 模型** | `alpha_model.py` (`generate_alpha_scores`) | 日频面板 + `alpha` 配置 → `score_col` + 刹车审计 | `S2_pv_2f_brake`（CLV + Sharpe20d + 拥挤刹车）作主线；支持 `hierarchical_rank` | 未来可在 M2 内接入单季盈利/净利率边际因子 |
| **M3 · 进攻组合** | `portfolio.py` (`build_offensive_portfolio`) | `score_col` + 调仓日 → 进攻权重（严格 `sum=1.0`） | `Buy-5/Hold-8` + `equal` 等权，支持任意 `Nd` 全相位 | **Stage 2**：升级逆波动率配权（`inverse_vol`） |
| **M4 · 风控覆盖层** | `portfolio.py` (`apply_risk_overlay`) | 进攻权重（`sum=1.0`）+ `risk` 配置 → 最终权重 | **设计保留、默认 `passthrough`（`0.98`）** | **Stage 3**：实现四层标准风控与 15%–20% MDD 压降 |
| **M5 · 撮合与归因** | `akquant_runner.py` + `portfolio.py` | 最终目标权重 → AKQuant 真实净值 + 4 笔账本 | 6 进程 `spawn` 并行撮合 + NextOpen 四笔归因 | 保持引擎纯洁不耦合策略逻辑；兼容多资产防御池 |

### 1.2 已通过实证确立的四条策略认知

1. **信号先中心化秩、再合成、经刹车与缓冲带生成持仓**：不同量纲因子在 24 只行业池内统一转化为中心化秩 `(-0.5, +0.5)` 后相加重排；高拥挤品种（自身 500 日成交额历史分位 `> 0.90`）独立受非对称扣分（至多 `-0.25`）；换仓执行 `Buy-5 / Hold-8` 缓冲带抑制无效换手。
2. **「微盘承接 + 短线夏普质量」大幅降噪增厚 Alpha**：将 `etf_sharpe_20d` 与 `sec_intraday_clv_20d` 等权合成并配拥挤刹车（`S2_pv_2f_brake`），`5d` IS 选行业 Alpha 从单 CLV 的 `+3.77%` 翻倍至 **`+7.71%`**，年化从 `+6.51%` 跃升至 **`+10.52%`**，5 个起跑相位标准差 `PhStd` 从 `2.12%` 收窄至 **`0.48%`**（最差相位仍 `+10.03%`，Sharpe `0.57`，Min `0.55`）。
3. **跨大类估值安全边际（`sec_val_bp_pct`）具备天然防守互补性**：与 CLV 相关性 `-0.3357`，在 `S3_hier_2pillar` 中无需任何择时即可把 IS 最大回撤从 `33.19%~40.91%` 压低至 `28.09%`，2026 OOS 仅 `-4.81%`（Alpha `+12.75%`），但 50/50 权重会在进攻年折损部分弹性，适合在后续结合 M3/M4 做统一系统评估。
4. **A 股行业轮动中的常规趋势与静态财报已大面积证伪**：经实证，纯 60 日/252 日动量趋势外推（`etf_mom_60d_skip5` / `etf_trend_r2`）、日频价量相关（`etf_pv_corr_20d`）、行业普涨广度（`sec_breadth_20d`）、分钟下行波动（`sec_down_vol_20d`）、静态高 `ROE_TTM` 及 `EP` 均在 IS 2021–2025 为负向或无效，全部归档至墓碑。

---

## 2. 行业公开研究对标与本地数据能力边界

对照公开《多维因子驱动的 ETF 轮动策略》经典框架设计：

| 维度 | 传统多维 ETF 轮动范式 | 本框架实盘级适配与数据边界 |
|---|---|---|
| **组合结构** | 宽基/行业指数月度 Top-10 等权、无择时、单行业暴露 `<= 35%` | 24 只申万一级代表 ETF 每行业 1 只天然分散，主用 `5d` 全 5 相位 + NextOpen 含滑点佣金真实撮合 |
| **盈利能力边际逻辑** | 单季利润/利润率边际改善（净利率环比、归母净利变化、ROE 变化） | 本地 4 张 PIT 财报覆盖 `2021-04-07 ~ 2026-08-31`（缺 2021 Q1；银行 `gross_profit`/`selling_expense` 为 `0%`）。简单 TTM ROE 已证伪，后续若接入财报需用 `financial_income` YTD 拆单季且走通用利润表科目 |
| **外部受限数据取舍** | 商业终端一致预期、公募季报持仓、全指数 PIT 权重 | 不依赖受限外部数据源；量价大类本身已跑出 `+7.71%` 选行业 Alpha，估值安全边际由 `valuation_daily` 满格日频接替 |
| **风控定位差异** | 纯多头不控回撤（历史极端年份回撤 `> 20%`） | 本框架主仓目标回撤 `15%–20%`，故独立预留 **Module 4 四层风控** |

---

## 3. Module 4 · 标准四层风控设计规范（架构预留 · Stage 3 专项实施）

> **当前执行约束**：`portfolio.py::apply_risk_overlay` 当前仅执行 `mode="passthrough"`（`max_total_weight=0.98`），任何未实现动态开关开启都会显式报错 `NotImplementedError`。已证伪的敏感 `MA60` 市场天气代码已彻底删除。

1. **Layer 1 · 目标波动率控制（Volatility Targeting）**：近期实现波动率超阈值时平滑缩放总权益暴露 $w_{\text{equity}} = w_{\max}\cdot\min(1, \sigma_{\text{target}}/\sigma_{\text{realized}})$。
2. **Layer 2 · 账户回撤滞回保护（Drawdown Guard with Hysteresis）**：基于净值自身回撤设预警/硬控双阈值 + 滞回恢复带，防止震荡市来回打脸。
3. **Layer 3 · 极端尾部熔断**：仅在极低频系统性危机期削减 Beta（IS 触发天数控制在 `< 10%–15%`，杜绝 `MA60` 式 45% 误判）。
4. **Layer 4 · 债金双防御池与 2% 现金缓冲**：统一保留 `2%` 现金保证一手高价债基 `511010.SH` 零拒单；防御预算未来配入「`511010.SH` 国债 + `518880.SH` 黄金」。

---

## 4. 模块化演进路线图（Stage 0–3）

| 阶段 | 核心目标 | 涉及模块 | 当前状态 & 实证结果 |
|---|---|---|---|
| **Stage 0 · 五模块骨架** | 搭起 M1–M5 正交契约、4 笔归因、删去 `MA60` 与旧 V1/V2 代码 | 全局框架 | **✅ 已完成**（`etf_sw_l1_framework_v1.json` 唯一主配置） |
| **Stage 1 · M2 Alpha 扩维** | 6 个量价 + 6 个非量价快筛归档；构建 `S2_pv_2f_brake` 与 `hierarchical_rank` | `M2 (alpha_model.py)` | **✅ 已完成**：`5d` IS 年化 **`+10.52%`**、Sharpe **`0.57`**、`PhStd` **`0.48%`**、Alpha **`+7.71%`** |
| **Stage 2 · M3 组合风险配权** | 消融检验逆波动率配权 `inverse_vol` + 行业权重上下限 vs 名义等权 | `M3 (portfolio.py)` | **⏳ 下一可选**：固定 `S2_pv_2f_brake` 与 `M4=passthrough`，检验能否进一步抬升夏普与最差相位 |
| **Stage 3 · M4 四层风控落地** | 实现 Vol Targeting + 滞回 Drawdown Guard + 「国债+黄金」双底仓 | `M4 (portfolio.py)` | **⏳ 核心痛点**：目标将当前 `33.19%` 回撤压降至 A 仓位 **`15%–20%`** 红线，且 IS Timing 不大亏 |
