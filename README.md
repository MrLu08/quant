# Quant Research Lab

[![CI](https://github.com/MrLu08/quant/actions/workflows/ci.yml/badge.svg)](https://github.com/MrLu08/quant/actions/workflows/ci.yml)

面向 A 股横截面多因子与行业 ETF 轮动的**纯内存量化研究与数据湖治理框架**。工程架构围绕 **无服务型 Parquet 数据湖 + DuckDB (`:memory:`) + Apache Arrow 零拷贝 + Polars 向量化 + AKQuant 事件驱动撮合** 构建，并附带沉淀后的 AI-Native 投研 Skill 与确定性审计规范。

> **说明**：本仓库为纯粹的方法论、数据治理与策略研究内核展示（不含任何外部行情抓取通道或私有数据）；所有核心功能均配备基于合成数据的离线单元测试，可零外部行情直接复现与验证。

---

## 整体架构（数据工程 × 量化研究 × AI-Native 规范）

```text
quant/
├── data_pipeline/                 # ① 数据工程层：Parquet 数据湖治理与全量质检
│   ├── merge_delta_duckdb.py      #    不可变历史主键反连接幂等入湖 + 脏包拦截与自动回滚备份
│   ├── qa_full_duckdb.py          #    L1–L5 低内存零抽样全量 QA（分区互斥主键去重 / 数值 / 跨周期对账）
│   ├── refresh_catalog.py         #    Parquet Metadata 零拷贝扫描 + 自动断尾（Stale）巡检
│   └── etf_adj_factor.py          #    ETF 拆分/分红几何再投资后复权计算与跳空清零验收
│
├── research/                      # ② 量化研究层（严格四层单向依赖：core ← factors ← strategies，backtest 独立）
│   ├── core/data_loader.py        #    DuckDB (:memory:) 分区/列裁剪 + Arrow 零拷贝 → Polars 1m 流式聚合
│   ├── factors/
│   │   ├── base.py                #    @register_factor 注册表 + 5×MAD 去极值 + FWL 定理行业/规模 OLS 双中性化
│   │   ├── classic_pv.py          #    A 股日频/分钟聚合量价因子
│   │   ├── etf_pv.py              #    ETF 动量/历史分位拥挤度 + PIT 成分股自下而上（Bottom-Up）行业因子
│   │   ├── eval.py                #    ★ 6-Gate 参数化统计内核（T+1 开盘 / 全相位 / 扣费 / IC 衰减 / EMA / 去重）
│   │   ├── store.py               #    ★ 纯标准库双 JSONL 台账（定义主表 + 证据流水表）+ Python AST 源码对账
│   │   ├── factors.jsonl          #    因子主表（含 active / watch / rejected 证伪墓碑记录）
│   │   └── factor_evals.jsonl     #    追加式评测证据流水表
│   ├── backtest/akquant_runner.py #    AKQuant NextOpen T+1 撮合 + 股票/ETF 差异化费率 + Buy-N/Hold-M 缓冲带
│   ├── strategies/                #    股票横截面多因子（stock_multifactor）& 申万行业 ETF 轮动（etf_rotation）
│   └── configs/                   #    声明式 JSON 实验场景配置
│
├── tests/                         # ③ 离线单测（合成数据全绿验证，覆盖入湖、复权、防前视与 6-Gate）
├── skills/                        # ④ AI-Native 投研 Skill（单因子审计 / 非单调形态判定 / 时序挖掘规范）
└── docs/                          # ⑤ 方法论文档（因子闭环指南 & 行业 ETF 轮动策略框架设计）
```

---

## 核心技术亮点

### 1. 数据湖工程治理（`data_pipeline/`）
- **不可变历史幂等入湖**：增量包通过 DuckDB 主键反连接（Anti-Join）追加，写入 `.tmp` 后先跑 Schema/主键/历史零漂移/L2 分区/L4 数值增量 QA，再原子替换并保留回滚备份；任何脏包直接拒绝且不污染主库。
- **低内存 L1–L5 全量质检**：利用分区边界互斥性（L2）将全局主键去重拆解为逐文件独立聚合（L3），实现有限内存下的零抽样全量核验与 `min_k` 聚合 vs `day_k` 跨周期一致性对账（L5）。
- **零拷贝总账与几何复权**：`refresh_catalog.py` 直接读取 Parquet File Metadata 生成总账并检测 `stale` 断尾；`etf_adj_factor.py` 严格对齐拆分与分红除权日重建几何后复权因子。

### 2. 6-Gate 单因子体检体系（`research/factors/eval.py`）

| 关卡 | 检验内容 | 核心做法 |
|---|---|---|
| **Gate 1 · 数据合规** | 防前瞻泄漏与截面覆盖 | 篡改 `T+1` 以后行情注入单测断言 `T` 日前因子严格不变 + 每日合格池覆盖率 |
| **Gate 2 · T+1 实战口径** | 识别隔夜跳空假因子 | 主裁判 `open_to_open`（T+1 开盘买、剔除 T+1 停牌与一字涨停）对比 `close_to_close` |
| **Gate 3 · 多头与扣费** | A 股做空受限 & 摩擦侵蚀 | 拆分 `LongEx` / `ShortEx`，按真实换手扣费计算净超额 `NetLEx` 与 `Top-N` 净超额 |
| **Gate 4 · 抗运气检验** | 消除单相位 Timing Luck | 遍历 `0..H-1` 全部非重叠调仓相位（全相位均值 + 最差相位 `WorstPh`）+ 逐年拆解 |
| **Gate 5 · 衰减与平滑** | 匹配持仓周期 & 降换手 | `1/3/5/10/20d` 双口径 IC 衰减曲线 + 严格因果 `apply_signal_ema` 平滑对照 |
| **Gate 6 · 去重与台账** | 防同质化堆叠与可追溯 | 计算现役 `active` 因子相关性 Top-3；双 JSONL 台账配合 `ast` 静态源码双向对账并保留证伪墓碑 |

### 3. 精确双中性化与真实交易约束
- **FWL 定理向量化双中性化**：基于 Frisch-Waugh-Lovell 定理在每日横截面同时剥离 84 个行业哑变量与对数成交额规模代理（`log_amt_ma20`），数值误差与 `numpy.linalg.lstsq` 等价至 `< 1e-14`。
- **PIT 自下而上行业因子 & 换手缓冲带**：结合申万历史成分股区间聚合微观承接（CLV）因子；回测侧支持 `Buy-N / Hold-M` 缓冲带与差异化费率（ETF 免印花税 + 1% 现金缓冲零拒单）。

---

## 快速验证（零外部行情即可运行）

### 1. 纯 Python 标准库校验因子台账与 AST 源码对账
无需安装 `polars` / `duckdb`：
```bash
python -m research.factors.store --check
python -m research.factors.store --asset cn_stock
```

### 2. 安装核心依赖并运行离线单测
```bash
pip install duckdb polars numpy pandas scipy pyarrow pytest
pytest tests -v
```

单元测试覆盖：
- `tests/test_merge_delta.py`：增量入湖幂等性、历史行不可变、脏包回滚拦截、快照归档
- `tests/test_refresh_catalog.py`：Parquet 元数据总账扫描、来源追溯与 `stale` 断尾检测
- `tests/test_etf_adj.py`：ETF 拆分、反向合并折算与现金分红几何后复权计算
- `tests/test_factor_lookahead.py`：防未来函数篡改注入单测（含股票、ETF、自下而上行业因子与因果 EMA）
- `tests/test_factor_store.py`：双表一致性、AST 双向对账、T+1 可买入过滤、全相位与扣费统计内核单测
- `tests/test_etf_rotation.py`：PIT 行业区间过滤、ETF 免印花税费率、历史分位拥挤度扣分与 `Buy-N/Hold-M` 缓冲带

---

## 延伸阅读

- [data_pipeline/README.md](data_pipeline/README.md)：Parquet 数据湖分层契约与 QA 工具说明
- [research/README.md](research/README.md)：研究层四层单向依赖与统一预处理口径
- [docs/factor_research_guide.md](docs/factor_research_guide.md)：因子库设计思想与 6-Gate 投研闭环 SOP
- [docs/etf_strategy_design.md](docs/etf_strategy_design.md)：偏绝对收益行业 ETF 轮动策略框架与消融演进设计
- [skills/README.md](skills/README.md)：AI-Native 投研 Skill 设计原则与独立审计规范
