# AI-Native 投研 Skill 清单

本目录沉淀了日常量化投研中面向 Agent 协作的可复用 Skill 规范与防错清单，核心设计原则为：
1. **核心规则前置与边界声明**：明确 Point-in-Time、样本外隔离与统计范式边界；
2. **读 / 审 / 跑职责拆分**：配合 Planner/Executor 读写分离与零依赖审计脚本，不轻信模型自述；
3. **错误沉淀机制**：将历史排查过的统计与口径问题固化为陷阱清单与反例清单。

| Skill | 适用场景 | 核心文件 |
|---|---|---|
| `single-factor-test` | 单因子测试摘要、独立契约审计与交付口径校验 | [SKILL.md](single-factor-test/SKILL.md)、[陷阱清单.md](single-factor-test/陷阱清单.md) |
| `u-factor-decision` | 非单调 / U 型因子的二阶形态识别、平方折叠与阈值评估 | [SKILL.md](u-factor-decision/SKILL.md)、[反例清单.md](u-factor-decision/反例清单.md) |
| `a-share-t0-factor-mining` | 单标的时序微观结构因子挖掘规范与无状态流式接口约束 | [SKILL.md](a-share-t0-factor-mining/SKILL.md) |
