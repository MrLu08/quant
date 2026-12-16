# Quant Research Lab 自动化因子挖掘（`auto_factor`）设计方案与架构契约

> **文档定位**：`research/auto_factor/` 的顶层架构契约、参数口径说明书与技术设计蓝图。  
> **更新日期**：2026-12-16  
> **当前阶段**：LLM + 研报蒸馏 + 自研强类型 GP 双向接力（Architecture A1）与四规则消融评估引擎已落地，全套离线单测通过验证。

---

## 一、目标定位与双业务线边界

本模块在既有「DuckDB + Polars 纯内存计算 + 纯净单因子裸测 + AKQuant 撮合」底座之上，引入 **LLM + 研报蒸馏 + 轻量 GP 双向接力驱动的自动化因子挖掘能力**，避免从零拼凑重框架导致的数据口径漂移与上下文污染。

### 1.1 双业务线分工（研究主考场 × 个人可实盘线）

| 业务线 | 定位与核心目标 | 标的池与交易口径 | 与 `auto_factor` 的关系 |
|---|---|---|---|
| **业务线 1 · 研究主线**<br>中证 1000 / 沪深全 A 多因子 | **机构级标准投研范式 + 自动化挖掘主考场** | **Phase 1 主考场**：中证 1000 PIT 成分股（`000852.XSHG`，基于 `raw/index_membership` 严格因果对齐），PIT 非 ST/停牌/一字板，周频 5 日。<br>区间严格切分：`IS = 2021-01-04 ~ 2025-12-31`（5 年完整周期，含分年度检验）；`OOS = 2026-01-01 ~ 2026-12-08`（物理封存盲测）。<br>后续跨池复核与组合双视图：扩至沪深全 A 3,000 万池与中证 500（`000905.XSHG`）；组合输出 Top-50 机构标准版 + Top-10~15 个人小资金浓缩对照版。 | 直接由 `auto_factor` 双引擎开展自动化挖掘、消融实验与纯净单因子严审 + 策略验收。 |
| **业务线 2 · 个人实盘线**<br>申万一级行业 ETF 轮动 | **个人小资金真实可交易落地策略** | 24 只申万一级行业代表 ETF + 国债防御锚，免印花税，5~10 日调仓，持 Top-4~5 只 + 换手缓冲带。 | **严禁直接对 24 只 ETF 做暴力公式搜索**；承接业务线 1 验证成立的股票微观逻辑，按申万 PIT 成分股自下而上（Bottom-Up）聚合。 |

### 1.2 核心术语白话速查

- **DSL（受限公式语言）**：提前固定字段与因果算子两张白名单，只允许大模型拼装嵌套一行数学公式，从语法层堵死未来函数与随机代码报错。
- **AST（抽象语法树）**：把公式拆成树状结构，用来精确限制树深/节点数、拦截不合理量纲相加，并计算两公式骨架相似度。
- **量纲检查**：保证加减运算两边物理单位一致（例如禁止把价格 `adj_close` 与成交量 `volume` 直接相加）。
- **防前视（防未来函数）**：任何计算只允许读取当日 `T` 收盘及以前数据；通过篡改 `T+1` 以后行情断言 `T` 日前因子值严格不变来验证。
- **因子蒸馏（Pdf2Fac）**：用固定 6 字段 JSONL 模板把本地金工研报里的文字思路提炼为可执行 DSL 种子（Round 0 直测），解决冷启动并补齐空缺经济家族。
- **TEDE 剪枝（Top-down Elimination of Redundant Expressions）**：对通过 CORE 门槛的精英公式逐个剥离可简化子分支并重测；若保留绝大部分 IC/多头超额且复杂度更低则自动替换并记录 `tede_pruned_from`。
- **消融实验**：在相同预算下拆掉关键机制做对照（`RandomGP` vs `NaiveLLM` vs `AutoFactor v2 + 种子 + GP`），用实证表现证明每一层设计的真实贡献。
- **IS / OOS 物理隔离**：演化与试错全程只读取 `IS (2021~2025)`；`OOS (2026)` 物理封存，直到候选名单冻结后再一次性盲测。

---

## 二、目录隔离、架构树状图与红线纪律

### 2.1 目录物理隔离（不污染正式因子库）

```text
quant/
├── docs/
│   ├── factor_research_guide.md        # [既有] 正式因子库双表台账指南
│   └── auto_factor_design.md           # [本文] 顶层设计契约与架构蓝图
├── research/
│   ├── core/                           # [既有] ① 数据层（只读 Parquet -> DuckDB -> Polars）
│   ├── factors/                        # [既有] ② 正式因子库（只收经样本外盲测确认的成品因子与正式双 JSONL）
│   ├── backtest/                       # [既有] ③ 纯撮合引擎（AKQuant）
│   ├── strategies/                     # [既有] ④ 策略层（股票多因子、ETF 轮动；与 auto_factor 物理隔离）
│   ├── configs/
│   │   ├── auto_factor_v1.json         # [阶段 1] 基线契约（MVP C2C 对照）
│   │   └── auto_factor_v2.json         # [阶段 2] 主契约（depth<=7/nodes<=20 + multi_turn + pure_eval v2.1 + gp_refine）
│   └── auto_factor/                    # [核心] ⑤ 自动化挖掘实验区（与 factors/ 平级隔离）
│       ├── common/                     #    公共底座（panel_loader, pure_eval, fast_eval, llm_client, lookahead_guard, trajectory）
│       └── formula_miner/              #    双引擎挖掘内核（dsl, ast_guard, compiler, pruner, pdf_distill, seed_cards.jsonl, engine, benchmark）
│           └── gp/                     #    自研轻量 DSL 原生强类型 GP 子包（types, tree_ops, fitness, evolution）
├── artifacts/
│   └── auto_factor/                    #    实验运行产出与轨迹目录（trajectory.jsonl, llm_calls.jsonl, audit.md）
└── tests/                              # 离线合成数据单测套件
    ├── test_auto_factor_dsl.py         # DSL 解析、AST 查重/量纲、Polars 编译与防前视单测
    ├── test_auto_factor_batch1b.py     # 配置契约、LLM 预算/SSE、轨迹续跑与 PIT 成分股单测
    ├── test_auto_factor_batch1c.py     # v1 闭环挖掘、断点续跑与预算熔断单测
    ├── test_auto_factor_pure_eval.py   # PIT 申万一级、T+1 防停牌、v2.1 净超额/最差相位/IC衰减半衰期单测
    ├── test_auto_factor_batch2b.py     # pruner 语义去重/线性负号穿透/TEDE 剪枝与 v2 闭环方向纠错单测
    ├── test_auto_factor_batch2c1.py    # 研报种子 JSONL 校验、Round 0/1 衔接、TEDE 索引与 multi_turn 确定性重放单测
    ├── test_auto_factor_gp.py          # 自研 GP 树操作、双阶段适应度、生态位与 A1 三明治协同单测
    └── test_auto_factor_benchmark.py   # benchmark 四规则消融审计、贪心去重合成与单测契约
```

### 2.2 执行流水线与阶段演进

```text
[离线研究卡片 / 种子池] ──(pdf_distill.py)──▶ seed_cards.jsonl (Round 0 冷启动)
                                                     │
[OpenAI 兼容 SSE 流式网关] ◀──(multi_turn + KV Prefix Lock)──▶ engine.py (LLM ⇄ 强类型 GP 双向接力)
                                                     │
                                                     ▼
  [阶段 1 · 基础受限编译器]                                  [阶段 2 · 纯净严审、GP 进化与四规则消融]
    IS 样本池 PIT -> DSL/AST 静态拦截                           pure_eval v2.1 (PIT申万 + log_circ_mv + NetLEx + WorstPh + 衰减)
    -> fast_eval 快速冒烟                                       + pruner 语义去重/TEDE 剪枝 + 强类型 GP & 三路公平消融
```

### 2.3 五条工程红线

1. **物理隔离**：`research/auto_factor/` 与 `research/factors/` 平级；实验草稿与中间产物与正式因子库完全隔离，严禁直接污染正式 `factors.jsonl` / `factor_evals.jsonl` 及 `etf_rotation/`。
2. **样本物理封存**：挖掘程序在加载数据时硬截断到 `is_end = 2025-12-31`，`OOS (2026+)` 在演化阶段完全物理不可见。
3. **纯内存零因子落盘**：所有候选因子均在 Polars 内存中实时编译计算并释放（多轮对话历史也仅走内存，按需从 `trajectory.jsonl` 确定性重建），不向 `data/` 写入衍生宽表。
4. **零重框架侵入**：直接使用标准轻量栈（Python 3.11+ / DuckDB / Polars / httpx），自研强类型 GP，不引入 `gplearn` / `AgentScope` / `Docker` 污染主环境。
5. **凭据隔离**：API Key 仅通过环境变量（`QUANT_LLM_API_KEY`）或本地权限受限文件（`.secrets.env`）注入，绝不硬编码写入源码、文档或配置模板。

---

## 三、LLM SSE 流式客户端与上下文工程约定

### 3.1 OpenAI 兼容 SSE 网关与参数协议（`llm_client.py` + `auto_factor_v2.json`）

- **流式协议与认证**：采用标准 OpenAI Chat Completions 协议（`stream=True` + `/v1/chat/completions`），通过 `QUANT_LLM_BASE_URL`、`QUANT_LLM_API_KEY`、`QUANT_LLM_MODEL` 或本地 `.secrets.env` 解耦端点与凭据；
- **推理控制与上下文锁**：支持透传推理强度参数 `reasoning_effort = "max"`，多轮对话严格锁定系统提示词与历史前缀以最大化服务端 KV Prefix Cache 命中率；
- **遥测与预算熔断**：`llm_calls.jsonl` 独立审计 `reasoning_tokens`、`cached_tokens`、延迟与累计成本；现行默认契约为 `max_depth=7`、`max_nodes=20`、`conversation_mode="multi_turn"`、`max_output_tokens=128000`、`timeout_s=450`、`max_calls_per_run=80`、`max_total_tokens_per_run=5000000`、指数退避重试 `2` 次。

---

## 四、DSL 规格、AST 防线与 `pure_eval` v2.1 评测口径

### 4.1 允许字段白名单与物理量纲（严禁引用 `fwd_ret_*`）

| 物理量纲 | 白名单字段 | 说明与来源 |
|---|---|---|
| `PRICE` | `adj_open`, `adj_high`, `adj_low`, `adj_close` | 后复权日频四价（源自 `QuantDataLoader`） |
| `VOLUME_AMOUNT` | `volume`, `amount`, `amt_ma20` | 还原后成交量、成交额及 20 日均额 |
| `RETURN` | `ret_1d`, `overnight_ret`, `intraday_ret` | `ret_1d` 既有；`overnight_ret = adj_open/prev_adj_close - 1`；`intraday_ret = adj_close/adj_open - 1` |
| `RATIO` | `clv`, `intra_vwap_bias`*, `intra_ret_vol`*, `intra_pv_corr`*, `open30_amt_ratio`*, `close30_amt_ratio`* | `clv = (2*adj_close - adj_high - adj_low) / NULLIF(adj_high - adj_low, 0)`；带 `*` 项在 `allow_min_k=true`（Batch 2D）时启用 |

### 4.2 严格因果算子白名单（26 个，仅向后看）

- **算术与安全变换（8 个）**：`add(a, b)`, `sub(a, b)`, `mul(a, b)`, `safe_div(a, b)`, `neg(a)`, `abs(a)`, `safe_log1p(a)`, `signed_pow(a, p)`（常数 `p` 限 `0.5 / 2.0`）。
- **单股时序算子（16 个，按 `symbol` 分组，窗口 `d` 限定 `{3, 5, 10, 20, 40, 60}`）**：`ts_mean(x, d)`, `ts_std(x, d)`, `ts_sum(x, d)`, `ts_min(x, d)`, `ts_max(x, d)`, `ts_delta(x, d)`, `ts_pct_chg(x, d)`, `ts_rank(x, d)`, `ts_zscore(x, d)`, `ts_decay_linear(x, d)`, `ts_corr(x, y, d)`, `ts_cov(x, y, d)`, `ts_skew(x, d)`, `ts_argmax(x, d)`, `ts_argmin(x, d)`, `ts_ema(x, d)`。
- **每日截面算子（2 个，按 `dt` 分组）**：`cs_rank(x)`, `cs_zscore(x)`。

### 4.3 AST 四道静态拦截与语义去重

1. **白名单校验**：仅允许上述字段、算子与合法窗口数字；解析失败直接打回。
2. **复杂度封顶（配置参数化驱动 `dsl.py` / `ast_guard.py` / `engine.py`）**：现行 v2 放宽为最大深度 **`<= 7`**，总节点数 **`<= 20`**（仍受 `tede` 事后精简约束防臃肿）。
3. **量纲与冗余拦截**：`add`/`sub` 两端量纲须一致（`PRICE ± PRICE`、`RETURN ± RETURN`、`RATIO ± RATIO`；允许 `VOLUME_AMOUNT` 与同类运算，禁止跨量纲直加减）；拦截 `cs_rank(cs_rank(x))`、`abs(abs(x))`、`ts_corr(x, x, d)` 等退化嵌套。
4. **结构骨架 & 语义去重**：骨架 Jaccard `< 0.75`；`pruner.py` 的 `simplify_ast` 消除 `cs_rank`/`cs_zscore` 单调壳与 `ts_sum`/`ts_mean` 尺度等价重复，并实施**线性负号穿透规约**（`_UNARY_ODD_OPS`、`add/sub` 展开归一化、`_BILINEAR_NEG_OPS` 符号归一化、`abs/ts_std` 吸收 `neg`、`ts_max <-> ts_min` 对偶反转，同时严守非线性变换 `cs_rank/ts_rank/ts_argmax/ts_argmin` 不透穿边界）；`check_semantic_duplicate` 与 `engine._collect_ast_refs` 同步索引 `metrics.tede_pruned_from`（且 TEDE 替换先经 `_tede_utility_ok` 检查换手率与 `NetLEx`，并对比 `existing_records` 避免重复入库），对既往 `G2_sign_inverted` 记录开放翻转重测豁免。`pdf_distill.py` 通过 `_load_dsl_limits` 使 `--validate` 与 `--distill` 统一读取 `--config` 中的深度/节点上限。

### 4.4 纯净单因子 `pure_eval` v2.1 口径

1. **样本池与预处理**：中证 1000 PIT + PIT `is_st==0` + 连续交易日 `_td_idx` 严防 T+1 停牌跳行 → 5x MAD → **`sw_l1_name`（31 申万一级）+ `log_circ_mv` FWL OLS 双中性** → Z-Score；
2. **核心评级门限**（`core_require_net_long_pos` 与 `core_require_worst_phase_pos` 均由 `auto_factor_v2.json["pure_eval"]` 透传至 `audit_run_pure` 与 `evaluate_dsl_batch_pure`）：
   - 通用硬门槛：`coverage >= 85%`、不反向（`o2o_ric >= -0.005`，不静默翻号）、`retention >= 60%`、`long_excess_ann_ret > 0`；
   - `CORE`（A1 口径）：通用门槛 + **`worst_phase_o2o_ric > 0`（`core_require_worst_phase_pos: true`，5 相位全正）** + `o2o_ric >= 0.020` + `monotonicity >= 0.50`（10 组年化收益 Spearman 相关）；`core_require_net_long_pos: false` 时 `NetLEx` 仅作画像记录并在未达正时打 **`INFO_neg_net_long`** 诊断标签、不作硬杀门槛；
   - `SATELLITE`：通用门槛 + `o2o_ric >= 0.012`；
3. **只记录不淘汰的画像指标与单趟向量化**：`max_abs_active_corr`（仅打 `INFO_corr>=0.70` 标记）、分年度 `yearly_rank_ic / yearly_net_long_ex`（`min_pos_ric_years=0` 默认不淘汰）、**IC 衰减双指标（`ic_persist_20_5` + `ic_half_life_d`）**（`compute_marginal_ic_half_life` 对 `max_lag` 内未跌破一半者返回 `max_lag + 1`，由 `format_half_life` 渲染为 `>20d`）；`compute_strict_ic_decay`、`compute_marginal_ic_half_life`（Lag-1 免 join 速退 + 稠密 `(symbol, _td_idx)` 网格 shift）与 `_compute_active_corrs_single_pass` 均已重构为**纯 Polars 单趟向量化**（400x400 合成面板实测 `0.196s`）。

### 4.5 自研轻量 GP（`gp/`）、架构 A1 接力与 `benchmark.py` 四规则消融

1. **模块化 GP 子包（`formula_miner/gp/`）**：零第三方重包、面向 `CandidateEvaluator` 协议解耦：`types.py`（`GPConfig`、`GPStats`、统计与协议）、`tree_ops.py`（类型安全 Ramped Half-and-Half 初始化 + 子树交叉/点变异/子树变异/收缩变异 4 种闭算子）、`fitness.py`（`PureEvalGPFitness` 两阶段粗精筛选：Stage 1 向量化快筛 + Stage 2 `pure_eval` v2.1 终审与 TEDE）、`evolution.py`（`run_gp_evolution`：温启动不消耗 `max_evals`、语义生态位去重 `normalize_windows=True`、`sign_inverted` 优先翻号修复与锦标赛选择）；
2. **架构 A1 三明治接力（`engine.py` + `auto_factor_v2.json["gp_refine"]`）**：流程为 **`Round 0 研报种子 → multi_turn LLM 挖掘 → GP 温启动进化 → +post_llm_rounds 轮 multi_turn LLM`**；通过仅在最后一轮末尾向已有纯内存对话流追加一条包含 GP 发现摘要（`format_gp_discoveries_for_prompt`）与待纠错线索的新 `user` 消息，**完整保留前序轮次的字节级 KV Cache 前缀**（`gp_refine` 默认参数：`population_size=32, generations=5, max_evals=160, hof_size=20, post_llm_rounds=1, seed=42`，`get_resume_state` 通过 `gp_refine_done` 支持断点续跑）；
3. **`benchmark.py` 四规则公平消融契约**：
   - **Rule 1 统一纯尺重审**：三路产物（`RandomGP` vs `NaiveLLM v1` vs `AutoFactor v2 + 种子 + GP`）全部经 `pure_eval` v2.1 同尺审计；
   - **Rule 2 相关性去重（`greedy_corr_dedup`）**：按质量排序后按面板截面均值归一阵列对 `|corr| < 0.70` 做贪心去重，剔除共线克隆；
   - **Rule 3 覆盖度与纯 IS 等权合成**：统计去重后有效池的 `5/5` 家族覆盖度，并计算纯样本内等权合成组合的 `IC`、`ICIR` 与多空超额参考值（严禁触碰 `2026+ OOS`）；
   - **Rule 4 总产出与单位算力效率双汇报**：同时报告有效池绝对产出（去重后 `CORE` / `SATELLITE` 数）及归一化到每 100 次评估（per-100-evals）的发现效率。

---

## 五、阶段路线图与完整 6 模块策略全局定位

- **股票多因子 6 模块全局定位**：`① 数据与治理层（已建成）` → **`② 因子研发与自动化挖掘层（当前核心）`** → `③ 多因子合成与 Alpha 模型层（等权 / 滚动 Ridge / Purged-CV LightGBM）` → `④ 组合构建与交易执行层（换手频率 / 约束优化）` → `⑤ 股票风险控制与择时防御层` → `⑥ OOS 盲测与实盘闭环`。
- **关键实证与演进方向**：
  1. **严审口径揭示盲区**：在同口径 `pure_eval` v2.1 审计下，早期粗放式基准约 **83.3%** 表面通过因子在 T+1 开盘、双中性化与最差相位校验下失效（多为方向翻转或隔夜虚高）；引入研报种子冷启动、KV 前缀锁定多轮纠错与强类型 GP 双向接力后，跨 `5/5` 经济家族的有效产出显著提升；
  2. **四规则公平消融验证**：通过 `benchmark.py` 在同等评估预算下对 `RandomGP`、`NaiveLLM` 与 `AutoFactor v2 + Seed + GP` 执行去重合成与单位算力效率审计；
  3. **高频微结构流式聚合**：基于 DuckDB 分区裁剪与季度流式窗口推进日内微观结构因子构造，持续丰富量价与非量价双线 Alpha 储备。
