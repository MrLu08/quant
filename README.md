# Quant Research Lab

[![CI](https://github.com/MrLu08/quant/actions/workflows/ci.yml/badge.svg)](https://github.com/MrLu08/quant/actions/workflows/ci.yml)

面向 A 股横截面多因子与行业 ETF 轮动的**纯内存量化数据工程、因子研究与 LLM + 强类型 GP 自动化挖掘框架**。工程架构围绕 **无服务型 Parquet 数据湖 + DuckDB (`:memory:`) + Apache Arrow 零拷贝 + Polars 向量化 + OpenAI 兼容 SSE 流式上下文工程 + AKQuant 事件驱动撮合** 构建，并附带沉淀后的 AI-Native 投研 Skill 与确定性审计规范。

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
├── research/                      # ② 量化研究与自动化挖掘层（严格单向依赖：core ← factors ← strategies；auto_factor 物理隔离）
│   ├── core/
│   │   ├── data_loader.py         #    DuckDB (:memory:) 分区/列裁剪 + Arrow 零拷贝 → 按月流式读取日/分钟表
│   │   └── intraday_engine.py     #    DuckDB SQL 编译 + Polars 向量化分块物化（140 合法日内格点 eager_grid）
│   ├── factors/
│   │   ├── base.py                #    @register_factor 注册表 + 5×MAD 去极值 + FWL 定理行业/规模 OLS 双中性化
│   │   ├── classic_pv.py          #    A 股日频/分钟聚合量价因子
│   │   ├── etf_pv.py              #    ETF 动量/历史分位拥挤度 + PIT 成分股自下而上（Bottom-Up）行业因子
│   │   ├── etf_fundamental.py     #    ETF 非量价（整体法估值 / 资金流 / PIT 财报）因子
│   │   ├── eval.py                #    ★ 6-Gate 参数化统计内核（T+1 开盘 / 全相位 / 扣费 / IC 衰减 / EMA / 去重）
│   │   ├── store.py               #    ★ 纯标准库双 JSONL 台账（定义主表 + 证据流水表）+ Python AST 源码对账
│   │   ├── factors.jsonl          #    因子主表（含 active / watch / rejected 证伪墓碑记录）
│   │   └── factor_evals.jsonl     #    追加式评测证据流水表
│   ├── auto_factor/               #    ★ LLM + 研报蒸馏 + 强类型 GP 双向接力自动化因子挖掘引擎（v3.1 统一架构）
│   │   ├── common/                #       panel_loader / pure_eval v2.2 / llm_client (SSE & KV Lock) / trajectory（本批动态软引导）/ lookahead_guard
│   │   └── formula_miner/         #       10 原始列 + 42 统一算子 + 140 日内格点 DSL/AST 守卫 + Polars 编译器 + gp/ + benchmark.py (--audit-run)
│   ├── backtest/akquant_runner.py #    AKQuant NextOpen T+1 撮合 + 股票/ETF 差异化费率 + Buy-N/Hold-M 缓冲带
│   ├── strategies/                #    股票横截面多因子（stock_multifactor）& 申万行业 ETF 五模块轮动（etf_rotation）
│   └── configs/                   #    声明式 JSON 实验场景配置（含 auto_factor_v3_unified.json & ETF 轮动配置）
│
├── monitor/                       # ③ 只读可观测性监控台（Flask + 异步 WebSocket + HTTP 自动降级 + --demo）
│   ├── app.py                     #    严格只读 Flask 服务（GET / /api/status /api/health）与合成预览模式
│   ├── agent.py                   #    异步 WebSocket 推送与低负载按需探活 Agent（无客户端零探测）
│   ├── snapshot.py                #    元数据聚合、TCP 轻探活与 --demo 确定性快照生成器
│   ├── manifest.py                #    纯标准库单趟流式落盘清单去重聚合
│   ├── config.example.json        #    声明式 3 节点通用拓扑配置模板
│   └── templates/ · static/       #    前端只读看板、SVG 数据流拓扑、吞吐趋势图与 Catalog 筛选视图
│
├── tests/                         # ④ 离线单测（合成数据全绿验证，覆盖入湖、复权、防前视、auto_factor 与监控台）
├── skills/                        # ⑤ AI-Native 投研 Skill（单因子审计 / 非单调形态判定 / 时序挖掘规范）
└── docs/                          # ⑥ 方法论与架构文档（auto_factor 契约 / 因子闭环指南 / ETF 轮动设计 / 通用方法论）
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
- **PIT 自下而上行业因子 & 五模块 ETF 轮动**：结合申万历史成分股区间聚合微观承接（CLV）与整体法估值/资金流/PIT 财报因子；支持 M1–M5 正交插拔框架、`Buy-N / Hold-M` 缓冲带与四笔外部归因审计。

### 4. LLM + 强类型 GP 双向接力因子挖掘引擎（`research/auto_factor/`，v3.1 统一架构）
- **统一 DSL 与五道静态守卫**：10 个纯原始日频列（含换手/流通市值/主动买卖额）+ 42 个统一因果算子（`intra_*` 日内降频 8 个 / `ts_*` 时序 20 个 / 算术结构截面 14 个）+ 140 个合法日内格点。基于 AST 实现 `VOLUME`/`AMOUNT`/`INV_PRICE` 物理量纲拆分、`mask_pos` 恒非负条件拦截、`abs` 尺度传递、`simplify_ast` 往返校验、`ts_std` 三层连续套娃拦截（允许双层 Vol-of-Vol）、因子卫生守卫与 **TEDE 剪枝**。
- **LLM ⇄ 强类型 GP 三明治协同与本批软引导**：`Round 0 种子卡（可选） → multi_turn LLM 挖掘 → 温启动强类型 GP 进化 → post_llm_rounds 轮反哺精炼`。通过仅统计当前批次轨迹的动态软引导（家族集中度、`cross_freq` 占比、`ts_std` 集中度与冷门算子补位）提升结构多样性；GP 端直接优化扣费净多头超额 `NetLEx` 并实施跨代防克隆与本批相关惩罚。
- **Polars 单趟向量化 `pure_eval` v2.2 与单次独立簇审计**：内置中证 1000 PIT 与申万一级 + `log_circ_mv` FWL 双中性化、T+1 防停牌跳行与 IC 衰减半衰期单趟计算；`benchmark.py --audit-run` 支持对任意运行目录执行严格 IS 独立簇去重（`|corr|<0.70 / <0.60`）与 4 组等权合成审计。

### 5. 只读可观测性监控台（`monitor/`）
- **实时推流 + 降级兜底**：基于 `websockets` 的异步 Agent 向前端推送实时入湖吞吐、DuckDB L1–L5 QA 与 Parquet Catalog；连接断开时前端自动降级为 Flask `/api/status` HTTP 轮询与指数退避重连。
- **零空闲开销与按需探活**：无浏览器连接时零快照采集与零网络探测；末位客户端断开后自动关闭 `Auto Probe`；手动 `Probe Now` 内置冷却防抖。
- **严格只读与一键 `--demo`**：接口全部限定 `GET`（写请求统一 `405`），声明式 3 节点模板零硬编码端点，支持 `python -m monitor.app --demo` 零依赖本地启动预览。

---

## 快速验证（零外部行情即可运行）

### 1. 纯 Python 标准库校验因子台账与 AST 源码对账
无需安装 `polars` / `duckdb`：
```bash
python -m research.factors.store --check
python -m research.factors.store --asset cn_stock
```

### 2. 一键预览只读监控台（`--demo` 合成模式）
```bash
pip install flask websockets
python -m monitor.app --demo
# 访问 http://127.0.0.1:8050/ 查看数据流拓扑、吞吐趋势与 Parquet 目录账本
```

### 3. 安装核心依赖并运行离线单测
```bash
pip install duckdb polars numpy pandas scipy pyarrow httpx flask websockets pytest
pytest tests -v
```

单元测试覆盖：
- `tests/test_merge_delta.py`、`test_refresh_catalog.py`、`test_etf_adj.py`：增量入湖幂等性与回滚、Parquet 元数据总账扫描与 `stale` 检测、ETF 拆分与分红几何后复权
- `tests/test_factor_lookahead.py`、`test_factor_store.py`、`test_etf_rotation.py`：防未来函数注入、双表与 AST 双向对账、PIT 行业区间与五模块 ETF 轮动回归
- `tests/test_auto_factor_*.py`（9 个专项套件）与 `tests/test_intraday_engine.py`：统一 10 列 + 42 算子 + 140 日内格点 DSL/AST 静态守卫、`intraday_engine` Polars 分块物化与 SQL 一致性、SSE 流式预算熔断与断点续跑、`pure_eval` v2.2 与 IC 半衰期、`pruner` 负号穿透与 TEDE 剪枝、强类型 GP 校准与防克隆、`benchmark.py` 消融与 `--audit-run` 单次独立簇审计
- `tests/test_monitor.py`：单趟 manifest 去重聚合、live/demo 快照采集、TCP 轻探活、Flask 只读路由契约（`405` 拒写）与 WebSocket 冷却/空闲自动复位

---

## 延伸阅读

- [data_pipeline/README.md](data_pipeline/README.md)：Parquet 数据湖分层契约与 QA 工具说明
- [monitor/README.md](monitor/README.md)：只读可观测性监控台架构、安全边界与 `--demo` 启动指南
- [research/README.md](research/README.md)：研究层四层单向依赖与统一预处理口径
- [docs/auto_factor_design.md](docs/auto_factor_design.md)：LLM + 强类型 GP 双向接力自动化因子挖掘引擎架构契约与 AST/SSE 规范
- [docs/factor_research_guide.md](docs/factor_research_guide.md)：因子库设计思想与 6-Gate 投研闭环 SOP
- [docs/etf_strategy_design.md](docs/etf_strategy_design.md)：偏绝对收益行业 ETF 轮动策略框架与消融演进设计
- [docs/quant_research_methodology.md](docs/quant_research_methodology.md)：通用量化多维轮动与跨层聚合方法论手册
- [skills/README.md](skills/README.md)：AI-Native 投研 Skill 设计原则与独立审计规范
