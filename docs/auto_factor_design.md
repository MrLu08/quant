# Quant Research Lab 自动化因子挖掘（`auto_factor` v3.1 统一架构）设计方案

> **文档定位**：`research/auto_factor/` 的顶层架构契约、统一算子规范、静态守卫体系与 LLM+GP 闭环设计说明书。  
> **更新日期**：2026-12-26  
> **核心架构**：**统一单一 DSL（10 纯原始日频列 + 42 统一因果算子 + 140 合法日内格点）+ 单轨 Polars `eager_grid` 编译 + `pure_eval` v2.2 A1 + 前缀锁死 `multi_turn` LLM + 本批去重感知型统一 GP**。

---

## 一、设计原则与双业务线定位

1. **第一性原理统一语言**：日内降频算子 `intra_*(sess, filt)` 与跨日 `ts_*`、截面 `cs_*` 都是同一棵 AST 树上的平等节点，由统一的 LLM+GP 联合搜索与变异，彻底取消人为割裂的 Layer A/B 与预烘焙宏。
2. **纯原始数据原料（10 列，零衍生宏）**：仅暴露 `adj_open`, `adj_high`, `adj_low`, `adj_close`, `volume`, `amount`, `turn`, `circ_mv`, `buy_value`, `sell_value`。不放入 `ret_1d`、`amt_ma20`、`net_value`、`net_pct` 等衍生冗余列。
3. **高内聚低耦合**：`data_loader.py` 只管纯数据 IO；`intraday_engine.py` 只管分钟算子物化；`panel_loader.py` 只管 IS 封存与面板装配（零因子公式）；`dsl.py` 为纯标准库唯一规范源；`ast_guard.py` 负责全部静态安检；`GPConfig.from_cfg` 统一供给 `engine.py` 与 `benchmark.py`。
4. **严格防伪与纯多头导向**：结合 A 股只能做多、交易有成本的特点，在静态层拦住量纲/尺度/裸市值陷阱，在 GP 演化层直接优化扣费净多头超额 `NetLEx` 并惩罚高换手与本批高相关克隆。
5. **双业务线隔离**：
   - 业务线 1（`auto_factor` 主考场）：中证 1000 PIT（`000852.XSHG`），严格 `IS = 2021-01-04 ~ 2025-12-31`，物理封存 `OOS = 2026-01-01+`。
   - 业务线 2（`etf_rotation` / `stock_multifactor`）：与 `auto_factor` 物理隔离，绝不改动正式 `factors.jsonl` / `factor_evals.jsonl` 与既有策略代码。

---

## 二、统一模块与全流程架构

### 2.1 模块结构树

```text
research/
├── core/
│   ├── data_loader.py               # 纯 IO：读原始日频 + iter_min_k_raw_chunks（保留 aggregate_intraday_features 兼容既有策略）
│   └── intraday_engine.py           # DuckDB SQL 编译 + Polars 向量化分块聚合（aggregate_min_k_chunk_polars + materialize_eager_grid）
├── configs/
│   └── auto_factor_v3_unified.json  # 唯一主配置：10列 + eager_grid + fund_flow + high + batch=15 + GP(pop=40/gens=6/evals=240)
└── auto_factor/
    ├── common/
    │   ├── panel_loader.py          # IS 硬隔离 + PIT 裁剪 + eager_grid (140列 Float32) + valuation_daily + fund_flow_daily
    │   ├── pure_eval.py             # 合格池 5x MAD → 31申万一级 + log_circ_mv 双中性化 → G1_flat_output → 16列分批相关 → Float32 池
    │   ├── lookahead_guard.py       # 自动化防前视沙箱（动态生成与扰动 10 原始列 + 全部 140 合法 __intra__* 缓存列）
    │   ├── trajectory.py            # 轨迹账本、断点续跑、快照锁 (load_min_k, allow_min_k, load_fund_flow_daily)、本批动态软引导
    │   └── llm_client.py            # SSE 流式 OpenAI 网关客户端（top-level reasoning_effort + cached_tokens + 预算熔断）
    └── formula_miner/
        ├── dsl.py                   # 10 原始日频列 + 42 统一算子（精确 mul/ts_cov 量纲）+ 140 合法格点唯一真相源（纯标准库）
        ├── ast_guard.py             # 五大静态守卫（白名单/复杂度/量纲+跨尺度+防穿零/PRICE与裸circ_mv卫生检查/Jaccard）
        ├── compiler.py              # 单轨内存编译器：零拷贝查 __intra__* 缓存（缺失直抛 KeyError）+ Polars 向量化
        ├── pruner.py                # 代数化简 + 语义指纹查重 + 5 家族归类 + TEDE 剪枝（支持剪回裸 intra_*）
        ├── pdf_distill.py           # 研报/文献蒸馏工具（按统一 DSL 校验，支持脱敏种子卡）
        ├── seed_cards_v3.jsonl      # 15 张脱敏通用示例种子卡（覆盖 5 大家族与纯日频/纯日内/跨频）
        ├── gp/                      # GPConfig.from_cfg、均衡采样、NetLEx/换手/本批相关软惩罚、10% 移民、终审贪心去重
        ├── engine.py                # 闭环总控：Seed（可选）→ Multi-turn LLM → GP → Post-LLM
        └── benchmark.py             # 同尺消融审计与 `--audit-run` 单次严格 IS 独立簇去重合成体检
```

### 2.2 统一 LLM + GP 因子挖掘流程图

```text
[Stage 0 · 纯内存数据底座与物理隔离]
├── panel_loader.load_is_panel()      → 锁死 IS (2021-01-04 ~ 2025-12-31)，加载 OHLCVA + PIT 31申万 + valuation(turn/circ_mv) + fund_flow(buy_value/sell_value)
├── intraday_engine.materialize_eager_grid() → Polars 按月物化 140 列 Float32 `__intra__*` 内存缓存
└── prepare_pure_eval_panel()         → `_td_idx` 防停牌跳行 O2O/C2C 8 档前瞻收益 + 2 基线因子

         │
         ▼
[Stage 1 · Round 0 种子直测（可选，支持零种子冷启动）]
         │
         ▼
[Stage 2 · 前置 Multi-Turn LLM 探索]  (batch=15 | reasoning_effort=high | 前缀锁死 KV Cache)
├── 固定 System Prompt（10列 + 42算子 + 规则 + circ_mv/PRICE 提醒）+ 只增不改前缀的增量成绩单与本批动态软引导（trajectory.py）
├── ast_guard 五大静态守卫 + pruner 语义去重（豁免方向反转翻号重测）
├── compiler 零拷贝编译 → pure_eval v2.2（CORE/SATELLITE/FAIL）+ TEDE 剪枝
└── 通过因子 `{fname}_clean` 转 Float32 常驻本批活跃池（淘汰列即算即弃）

         │
         ▼
[Stage 3 · 强类型统一 DSL-GP 演化精炼]  (pop=40, gens=6, max_evals=240)
├── 热启动：本批前置全部精英（上限 200 个预建 Float32 活跃池秩矩阵，绝不碰正式因子库）+ 25% 随机新树
├── 建树约束：排除 `ts_sum/ts_cov/ts_argmax/ts_argmin`；根节点限定 `RATIO/RETURN`；`RETURN/RATIO` 终端均衡采样；`mask_pos` 条件分支仅采样带符号表达式
├── 算子配比：交叉 42% / 算子与子树变异 33% / 参数变异 20%（含对 `warm_start` 放行的 `intra_param_mut`）/ 翻号 5% + 每代 10% 随机移民
├── Stage 1 快评（IC>=0.012，含 O2O/LongEx/NetLEx/ICIR/换手/相关；`O2O<-0.010` 触发对称翻号快探 `flipped_candidate`）：
│     AlphaScore = (0.35·O2O + 0.30·LongEx_cap + 0.35·NetLEx_clip) × √max(0, Mono) × icir_mult
│     Fitness    = AlphaScore - P_inv(头部倒挂) - P_turn(换手>30%) - P_corr(本批相关>0.55, 系数0.18) - P_bloat(>8节点)
├── 跨代防自克隆：每代 `gen>=1` 结束后将前 2 个新晋正交 HOF 精英通过 `append_ref_exprs` 追加至参考矩阵
├── 导出前贪心去重：预过滤 `|max_pool_corr|<=0.75`，对照本批全部在池因子及已选新精英筛选（最多 20 个）
└── Stage 2 pure_eval v2.2 精确终审 + TEDE 剪枝 → del evaluator, gp_res; gc.collect()

         │
         ▼
[Stage 4 · 后置 Multi-Turn LLM 接力深化]  (post_llm_rounds=2 × 15条 = 30 候选)
└── 喂入 GP 终审 Top-8 结构杂交新发现 → 经济学解释、化简、泛化衍生 → 同尺评测入池

         │
         ▼
[Stage 5 · 轨迹落盘 & 同尺 IS 独立簇审计（benchmark.py --audit-run）]
└── outputs/auto_factor/<run_id>/{config_snapshot.json, trajectory.jsonl, llm_calls.jsonl, gp_refine/, is_cluster_audit/, run_meta.json, summary.md}
```

---

## 三、统一 DSL 规范（10 原始列 + 42 算子）

### 3.1 原始日频列（10 列）

| 字段 | 量纲 `Dimension` | 数据源表 | 备注 |
|---|---|---|---|
| `adj_open` / `adj_high` / `adj_low` / `adj_close` | `PRICE` | `day_k` + `stock_adj_factor` | 后复权价；须先归一化为 `RETURN/RATIO` 再做截面算子或输出 |
| `volume` | `VOLUME` | `day_k` | 成交量（股）；禁止与金额类字段直接加减或做 `rel_diff` |
| `amount` | `AMOUNT` | `day_k` | 成交额（元） |
| `turn` | `RATIO` | `valuation_daily` | 日换手率（%），零额外 IO |
| `circ_mv` | `AMOUNT` | `valuation_daily` | 流通市值（元）；已被 `log_circ_mv` 中性化，禁裸用 |
| `buy_value` / `sell_value` | `AMOUNT` | `fund_flow_daily` | 主动买卖成交额（元，非负，`buy+sell ≈ amount`） |

> 衍生量纲 `INV_PRICE`（股/元）：由 `safe_div(VOLUME, AMOUNT)` 或 `ts_beta(VOLUME, AMOUNT, d)` 推导，与 `PRICE` 一并受 `check_factor_hygiene` 拦截，避免股价/倒数股价水平混入截面排名或因子输出。

### 3.2 统一算子总表（42 个）

| 分组 | 数量 | 算子清单 | 参数域与核心规则 |
|---|---:|---|---|
| **1. 日内降频 (`intra_*`)**<br>`MinBar → Daily` | `8` | `intra_ret`, `intra_amt_ratio`, `intra_ret_vol`, `intra_ret_skew`, `intra_down_vol_ratio`, `intra_pv_corr`, `intra_price_pos`, `intra_vwap_bias` | `sess ∈ {all_day, open30, close30, am, pm}`<br>`filt ∈ {all, up, down, big_amt_15, small_amt_05, above_vwap}`<br>经退化与覆盖率裁剪共 **`140`** 个合法格点 |
| **2. 跨日时序 (`ts_*`)**<br>`Daily → Daily` | `20` | `ts_mean`, `ts_std`, `ts_sum`, `ts_min`, `ts_max`, `ts_delta`, `ts_pct_chg`, `ts_lag`, `ts_rank`, `ts_zscore`, `ts_decay_linear`, `ts_median`, `ts_slope`, `ts_corr`, `ts_cov`, `ts_beta`, `ts_skew`, `ts_argmax`, `ts_argmin`, `ts_ema` | 通用窗口 `{3, 5, 10, 20, 40, 60}`；`ts_pct_chg` 含 `d=1` 且禁穿零输入；`ts_lag` 窗口 `{1, 3, 5, 10, 20}`；`ts_cov` 仅同为 `RATIO/RETURN` 时输出 `RATIO`，否则 `COMPOSITE` |
| **3. 算术、结构与截面**<br>`Daily → Daily` | `14` | `add`, `sub`, `mul`, `safe_div`, `neg`, `abs`, `safe_log1p`, `signed_pow`, `mask_pos`, `rel_diff`, `bar_pos`, `cs_rank`, `cs_zscore`, `cs_neutralize` | `mul` 保留 `PRICE/INV_PRICE/VOLUME/AMOUNT` 且 `PRICE*VOLUME→AMOUNT`；`safe_div`/`ts_beta` 区分 `AMOUNT/VOLUME→PRICE`、`VOLUME/AMOUNT→INV_PRICE`、`AMOUNT/PRICE→VOLUME`；`rel_diff` = `(a-b)/|b|`；`bar_pos` = `(2x-hi-lo)/(hi-lo)`；`signed_pow` 幂次 `{0.5, 2.0}` |

### 3.3 `ast_guard.py` 五大静态守卫

1. **白名单与防前视**：仅允许 10 原始列 + 42 算子 + 140 合法日内格点，严禁 `fwd_ret_*`。
2. **复杂度与防套娃**：`depth <= 7`、`nodes <= 20`，禁 `ts_mean/ts_ema/ts_median/ts_lag` 直接双层嵌套，禁 **`ts_std` 三层连续套娃**（`ts_std(ts_std(ts_std(...)))`，允许双层 Vol-of-Vol）。
3. **量纲与尺度安全**：拆分 `VOLUME`（股）与 `AMOUNT`（元）并新增 `INV_PRICE`（股/元）；禁常数作数据输入；`_SCALE_PRESERVING_OPS` 含 `abs`，禁 `add/sub` 混用 `cs_rank`/`cs_zscore` 与未标准化量或彼此混加减；禁 `ts_pct_chg` 递归穿零输入；禁 `mask_pos` 恒非负条件退化；禁 `safe_div(amount, circ_mv)`（等价 `turn/100`）；`simplify_ast` 后强制重跑 `parse_dsl` 保证往返一致。
4. **因子卫生守卫 (`check_factor_hygiene`)**：禁 `cs_rank/cs_zscore/cs_neutralize` 接收原始 `PRICE/INV_PRICE` 量纲输入、禁根节点输出 `PRICE/INV_PRICE`、禁剥去单调/平滑壳后的裸 `circ_mv`。
5. **去重查重**：骨架 Jaccard `< 0.75` + `pruner.py` 语义等价与换窗口查重（对方向反转失败项豁免翻号重测）。

### 3.4 本批动态软引导（`trajectory.py`）

提示词软引导**仅统计当前运行批次 `trajectory.jsonl` 的通过池**，不读取正式 `factors.jsonl`：
- **家族集中度提示**：通过池 `n >= 10` 且单一经济家族占比 `> 45%` 时，引导向低频家族迁移。
- **跨频占比提示**：通过池 `n >= 8` 且 `cross_freq` 占比 `< 15%` 时，提示组合日内算子与日频字段。
- **算子多样性提示**：通过池 `n >= 10` 且 `ts_std` 出现率 `> 45%` 时，提示尝试 `ts_ema`、`ts_decay_linear`、`ts_corr`、`ts_beta`、`bar_pos`、`mask_pos` 等聚合。
- **冷门算子补位**：`under_ops` 优先列出零次使用算子；不足 4 个时补入 count=1 算子（最多展示 8 个）。

---

## 四、方法论实证摘要（中证 1000 PIT，严格 IS `2021-01-04 ~ 2025-12-31`）

在同一 10 列、140 日内格点与 `pure_eval` v2.2 A1 裁判口径下，对比「有种子热启动」与「零种子冷启动」两种工作流：
- **有种子热启动（55 种子 + 4 轮 LLM + GP + 2 轮 LLM）**：在低换手与扣费净超额上表现突出（`|corr|<0.70` 独立 `CORE` `38` 个、正 `NetLEx` `26` 个；等权 `C1 O2O +0.0709, NetLEx +6.35%, Turn 14.7%`；`C2 Top-5 NetLEx +7.14%, ICIR 5.18`；`C3 NetLEx +6.66%, Turn 11.6%`；GP `avg_MaxCorr=0.516, >0.75=0`）。
- **零种子冷启动（无种子 + 6 轮 LLM + GP + 2 轮 LLM + 全套现行守卫）**：在现行全套守卫下实现 `0` 历史违规、原始字段覆盖 **`10/10`**、更低的 GP 相关度 `avg_MaxCorr=0.484` 与更均衡的家族分布（`|corr|<0.70` 独立 `CORE` `34` 个、`|corr|<0.60` `28` 个；等权 `C1 O2O +0.0711, ICIR 4.78`；`C4 O2O +0.0714`），证明静态守卫 + 本批软引导 + 净超额感知 GP 在无先验种子下亦具备独立探索能力。

---

## 五、常用命令行

```bash
# 1. 校验脱敏种子卡（纯标准库）
python -m research.auto_factor.formula_miner.pdf_distill \
  --validate research/auto_factor/formula_miner/seed_cards_v3.jsonl

# 2. 启动 v3.1 统一挖掘闭环（数据路径通过 QUANT_DATA_ROOT 覆盖，凭据通过 QUANT_SECRETS_PATH 指定）
QUANT_DATA_ROOT=data/raw python -m research.auto_factor.formula_miner.engine \
  --config research/configs/auto_factor_v3_unified.json \
  --run-id v3_unified_demo \
  --seed-cards research/auto_factor/formula_miner/seed_cards_v3.jsonl

# 3. 对单次运行执行严格 IS 独立簇去重与 4 组等权合成审计
QUANT_DATA_ROOT=data/raw python -m research.auto_factor.formula_miner.benchmark \
  --config research/configs/auto_factor_v3_unified.json \
  --audit-run v3_unified_demo
```

---

## 六、核心红线

1. **物理隔离**：实验草稿只写 `outputs/auto_factor/`，严禁改动正式 `factors.jsonl` / `factor_evals.jsonl`、`etf_rotation/`、`stock_multifactor/`。
2. **样本物理封存**：硬截断 `is_end = 2025-12-31`，绝不触碰 `2026+ OOS`。
3. **纯内存零因子落盘**：所有候选因子与 `__intra__*` 缓存仅存内存，不向 `data/` 写衍生宽表。
4. **零重框架侵入**：不引入 `gplearn` / `AgentScope` / `Qlib`。
5. **凭据隔离**：API Key 仅存环境变量或本地 `.secrets.env`（`0600`），严禁打印或提交。
