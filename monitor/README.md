# Quant Lake Read-Only Observability Console

只读、零空闲开销（Zero-Idle-Overhead）的 Parquet 数据湖与计算任务实时监控台，展示 **Flask + 异步 WebSocket 实时推送 + HTTP 自动降级轮询 + 低负载按需探活** 工程实现。

---

## 架构设计与技术栈

```text
data/meta/ (只读契约)
 ├── status.json             # 当前同步批次、Worker 通道速率与进度
 ├── metrics.jsonl           # 吞吐时序指标流 (rows/s, MB/s)
 ├── manifest.jsonl          # 幂等去重落盘流水（单趟流式聚合）
 ├── qa_status.json          # DuckDB L1-L5 全量 QA 状态
 └── dataset_catalog.json    # Parquet 元数据总账与 Stale 断尾状态
        │
        ├──▶ monitor.agent (Async WebSocket · 127.0.0.1:8051)
        │      • 无客户端连接时零快照采集、零网络探测
        │      • 客户端断开后 Auto Probe 自动复位关闭
        │      • 手动 Probe Now 内置 3s 防抖冷却
        │
        └──▶ monitor.app   (Read-Only Flask UI · 127.0.0.1:8050)
               • 仅暴露 GET 接口，严格禁止任何写入或远端命令下发
               • WebSocket 断线时自动降级为 /api/status HTTP 轮询
               • 内置 --demo 合成模式，零依赖一键预览全部可视化面板
```

---

## 安全与脱敏边界

- **严格回环绑定**：默认仅监听 `127.0.0.1:8050`（UI）与 `127.0.0.1:8051`（WebSocket Agent），不暴露公网或内网物理地址。
- **配置驱动 3 节点拓扑**：节点信息通过 `monitor/config.example.json` 或 `--config` 参数声明（`Upstream Feed` / `Parquet Lake Engine` / `Read-Only Console`），源码不含任何硬编码 IP、主机名或外部商业数据源接口。
- **严格只读契约**：Flask 与 WebSocket 仅响应状态查询与轻量 TCP 探活，`POST/PUT/DELETE` 全部返回 `405 Method Not Allowed`。

---

## 快速启动（零外部依赖 Demo 预览）

### 1. 一键启动纯合成 Demo 看板

```bash
pip install flask websockets
python -m monitor.app --demo
# 浏览器打开 http://127.0.0.1:8050/
```

### 2. Live 元数据模式（WebSocket Agent + Flask UI）

```bash
# 终端 1：启动回环 WebSocket 推送与按需探活 Agent
python -m monitor.agent --meta data/meta --raw data/raw --logs logs

# 终端 2：启动只读 Web UI（断线自动降级 HTTP /api/status）
python -m monitor.app --meta data/meta --raw data/raw --logs logs
```
