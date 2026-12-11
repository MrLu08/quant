# Data Pipeline & Parquet Lake Governance

本模块提供无服务型本地 Parquet 数据湖（`raw / derived / meta` 三层扁平架构）的核心入湖、全量质检、元数据总账与几何后复权计算内核，严格只依赖嵌入式 DuckDB（`:memory:`）与列式存储，不绑定特定外部数据通道。

## 目录与标准数据湖布局

```text
data/
├── raw/                       # 不可变原始分区表（day_k, min_k, etf_min5_k, stock_adj_factor, ...）
├── derived/                   # 可秒级重建的本地融合主表（如 etf_adj_factor, etf_metadata）
├── archive/                   # 历史快照归档（每次替换静态表前自动归档）
├── backup/<run_id>/           # 增量合并前受影响分区的回滚备份
└── meta/                      # 治理中心：dataset_catalog.json, manifest.jsonl, schema_*.json
```

## 核心组件

| 模块 | 职责 | 关键工程设计 |
|---|---|---|
| `merge_delta_duckdb.py` | 增量包安全入湖 | 主键反连接（Anti-Join）追加；写入 `.tmp` → 增量 QA（Schema/主键/历史零漂移/L2分区/L4数值）→ 备份旧文件 → 原子替换 |
| `qa_full_duckdb.py` | L1–L5 低内存全量验收 | 利用 L2 分区互斥性将亿级主键去重拆分为逐文件聚合（L3），配数值审计（L4）与跨周期 `min_k` vs `day_k` 对账（L5） |
| `refresh_catalog.py` | 统一元数据总账与断尾巡检 | 零拷贝读取 `parquet_file_metadata` 统计行数/Schema/日期区间，自动比对 `raw/day_k` 标出 `stale` 断尾数据集 |
| `etf_adj_factor.py` | ETF 几何再投资后复权内核 | 严格对齐拆分日（`T+1` 生效）与除权除息日现金分红再投资公式，附带 `>22%` 跳空清零前后验收扫描 |

## 常用 CLI

```bash
# 1. 增量包干跑校验与原子入湖
python -m data_pipeline.merge_delta_duckdb --bundle data/incoming/20261206 --dry-run
python -m data_pipeline.merge_delta_duckdb --bundle data/incoming/20261206

# 2. 刷新统一目录总账（data/meta/dataset_catalog.json）
python -m data_pipeline.refresh_catalog --data-dir data

# 3. 执行低内存 DuckDB L1-L5 全量 QA
python -m data_pipeline.qa_full_duckdb --raw-root data/raw --meta-root data/meta
```
