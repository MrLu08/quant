---
name: single-factor-test
description: 解读、校验与运行单因子测试产物（通用口径 / 10 列交付 / 双版本兼容）。用于回答“这批因子怎么样”“产物合不合格”“为什么某个数不能这么用”，或在给定因子值与标签后跑完整链路。零项目依赖：只认一份 JSON 配置。
---

# 单因子测试：解读 · 校验 · 运行

> **定位**：将单因子测试流程固化为可复用的零依赖 Skill；只保留入口规范、能力边界与最小命令，不与业务主仓库源码耦合。

## 触发条件

| 场景 | 使用能力 |
|---|---|
| 「这批因子怎么样」 | **summarize（解读）** |
| 「产物合不合格 / 能不能交付」 | **audit（校验）** |
| 「帮我跑一下这批因子」 | **run（运行）** |
| 「为什么这个数不能当业绩」 | **summarize + 陷阱清单** |

**不适用**：判断因子是否为非单调 U 型 / 倒 U 型 → 转交 `u-factor-decision` skill。

## 三条铁律

1. **只有 `07_可执行信号规则` / 交付信号统计是交易业绩**；`04/05_分组收益` 是静态分位诊断，`06_分组阈值` 是静态组边界，都不能当交易业绩。
2. **执行阈值是逐 bar trailing 120 根滚动 P20/P80**；含当根、满窗、严格比较（`>` / `<`，相等不触发）。静态五组 P20~P80 不是执行阈值。
3. **V1 门禁的多项诊断指标中只有 `|IC| > 频率门禁` 是硬筛**；其余仅作诊断展示。对称 U 型因子在构造上 IC 可能恒为 0，不能仅靠 IC 淘汰。

## 交付契约（标准 10 列）

```text
symbol, datetime, combo, equal_weight, p20, p80,
signal_long, signal_short, is_oos, _seg
```

- 现行 `schema_version=20261026`（10 列）；历史 `20261021`（15 列）只读兼容、不再维护。
- `p20/p80` 即执行阈值：`signal_long ⇔ equal_weight > p80`，`signal_short ⇔ equal_weight < p20`，相等或缺失时不触发。
- 时间分段纪律：`T_train`（训练期）用于方向冻结、门禁与组合选择；`T_out`~`T_train` 前为参考段（不作样本外业绩）；`T_oos` 起为样本外，严格禁止参与任何选择。

## 能力分层

### 能力 A · 解读（`summarize`）

```bash
python scripts/summarize.py --config cfg.json
```

- 只读落盘 CSV 与 `mainline_manifest.json`，不加载行情、不重算新指标。
- 显式检查并展示实际 `schema_version`、列数与 `status`；未知版本、身份错配或 `running` 状态不得展示为可信完成。

### 能力 B · 校验（`audit`）

```bash
python scripts/audit.py --config cfg.json
python scripts/audit.py --config cfg.json --fast      # 跳过 rolling120 复算
```

- **零项目依赖**：不 `import` 业务仓库 `src/`，不读取主流程私有配置。
- 按 manifest 版本切换 10/15 列 Arrow Schema 契约，覆盖 22 项检查（见 `audit_checks_overview.md`）。
- 任一文件读取失败必须直接判 `FAIL`（退出码 `1`），严禁 `try/except` 静默跳过。

### 能力 C · 运行编排（`run`，可选）

```bash
python scripts/run.py --config cfg.json --batch-entry <批次目录>
```

- 只做流水线编排（阶段一 → 阶段二 → 报告），不重写计算逻辑；任一步失败即中止，默认不覆盖 `complete` 产物（显式 `--force` 除外）。

## Skill 间组合路由

```text
single-factor-test（解读现有产物）
        │ 发现 Pearson/Spearman 异号或双尾对称导致 IC≈0
        ▼
u-factor-decision（Legendre 二次形态测定 + 四门判定 + 平方折叠变换 w）
        │ 产出单调化序列 w
        ▼
single-factor-test（重新纳入统一 P20/P80 框架评估与审计）
```
