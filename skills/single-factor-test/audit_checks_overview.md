# 单因子交付产物 · 22 项零依赖自动审计架构（`audit.py`）

> 对应核心理念：**Never Trust LLM Self-Report（零信任自动核验）**。  
> 审计器完全不 `import` 业务仓库 `src/`，仅凭一份 JSON 配置文件与磁盘落盘契约执行六层（L0–L5）硬门禁校验；任意一项读取异常或逻辑不符即输出 `FAIL` 并返回退出码 `1`，严禁静默跳过。

---

## 一、设计边界

- **零项目耦合**：仅依赖 `pandas` / `numpy` / `pyarrow`，把输出契约内建为独立副本 `_delivery_contract.py`，杜绝“用被测代码自己审计自己”。
- **双版本兼容**：严格按 `mainline_manifest.json` 声明的 `schema_version` 校验——现行版 `20261026`（10 列精简契约），历史版 `20261021`（15 列只读兼容）；未知版本直接判 `FAIL`。
- **退出码契约**：全通过返回 `0`，只要存在任意 1 项 `FAIL` 返回 `1`，可直接接入 CI/CD 或多 Agent 任务门禁。

---

## 二、六层 22 项校验清单总表

| 层级 | 编号 | 检查项 | 核心核验逻辑（确定性规则） |
|---|---|---|---|
| **L0 入口** | `A1` | 频率目录存在 | 检查 `<root>/<freq>` 目录是否存在，缺失即熔断后续检查 |
| **L1 版本** | `M1` | manifest 存在 | 检查 `mainline_manifest.json` 是否存在 |
| | `M2` | 版本与合法性 | 校验 `schema_version` 是否在支持列表且与 config 期望一致 |
| | `M3` | 完成状态 | `status` 必须为 `complete`（`running` 或未完成判 `FAIL`） |
| | `M4` | 身份一致 | manifest 记录的 `batch` / `freq` 必须与待验配置完全一致 |
| **L2 结构** | `S1` | 五阶段目录齐全 | 核验 `01_因子值` ~ `06_回测输入` 共 5 个标准目录完整 |
| | `S2` | 11 个核心诊断产物 | 逐一核验 IC、IC衰减、自相关、3/5组收益、可执行信号、方向表、稳定性、V1门禁、样本外对照 CSV 齐全 |
| | `S3` | 退役产物缺席 | 扫描全目录确认不存在已退役前缀文件（防旧逻辑产物混入） |
| | `S4` | 退役字段缺席 | 扫描所有 CSV 表头，确认不存在已退役列名（如“零点”“推荐_做*”） |
| **L3 语义** | `P1` | Parquet 数 = 标的数 | 校验交付 Parquet 文件数量与预期标的池数量一致 |
| | `P2` | 10/15 列契约 | 逐文件核对列名与精确列序：`symbol, datetime, combo, equal_weight, p20, p80, signal_long, signal_short, is_oos, _seg` |
| | `P2b` | Arrow 类型契约 | 对比底层 `pyarrow` Schema，防止类型漂移（如 `float32` vs `object`） |
| | `P2c` | 身份/主键/分段/标志 | 核验单文件内 `symbol` 唯一且匹配文件名；`(datetime, combo)` 无重复；`_seg` 与日期界定严格吻合；二元标志仅 `{0, 1}` |
| | `P3` | 阈值别名一致 | 新版记录说明无 `thr_*` 别名；旧版逐行验证 `thr == p` 精确相等 |
| | `P4` | 严格滚动触发 | 独立复算 `signal_long = (equal_weight > p80)` 与 `signal_short = (equal_weight < p20)`（相等/NaN 不触发） |
| | `P5` | 多空互斥 | 严禁任意一行出现 `(signal_long == 1) & (signal_short == 1)` |
| | `P6` | Rolling 120 独立复算 | 非 `--fast` 模式下，逐组合按时间排序重新计算 `rolling(120, min_periods=120).quantile(q)`，容差 `atol=3e-6, rtol=3e-7` 逐值比对 |
| **L4 口径** | `C4` | 组合集合一致 | 逐文件检查 `combo` 集合与 `01_组合表.csv` 严格一致（禁止只做并集） |
| | `C5/C3/C6` | 组合表口径 | 校验组合表存在、固定 `q_long=80 / q_short=20`、每组合唯一行 |
| | `C0/C1/C2` | 可读/起点/OOS 边界 | 校验全部 Parquet 可读、全部时间 `>= output_start`、`is_oos` 与 `eval_end` 切分点零误差 |
| **L5 统计** | `T0/T1/T2` | 可读/无 `inf`/经验触发率 | 校验数值列无 `±inf`；汇总并披露全样本实际做多/做空触发比例作异常参考 |
