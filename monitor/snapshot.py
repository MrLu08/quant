"""Pure-stdlib snapshot collector, config loader, TCP probe, and demo generator."""

from __future__ import annotations

import copy
import json
import math
import shutil
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from monitor.manifest import read_manifest

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "config.example.json"

_FALLBACK_CONFIG: dict[str, Any] = {
    "nodes": [
        {
            "id": "source-primary",
            "role": "source",
            "label": "Upstream Feed",
            "host": "127.0.0.1",
            "port": 19001,
            "probe_type": "tcp",
            "enabled": False,
        },
        {
            "id": "lake-compute",
            "role": "compute",
            "label": "Parquet Lake Engine",
            "host": "127.0.0.1",
            "port": 8051,
            "probe_type": "local",
            "enabled": True,
        },
        {
            "id": "observer-ui",
            "role": "observer",
            "label": "Read-Only Console",
            "host": "127.0.0.1",
            "port": 8050,
            "probe_type": "local",
            "enabled": True,
        },
    ],
    "probe": {
        "machine_interval_s": 30,
        "manual_cooldown_s": 3.0,
        "timeout_s": 1.5,
    },
}


def now_iso() -> str:
    """Return local timezone-aware ISO-8601 timestamp with second precision."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _read_jsonl(path: Path, limit: int = 300) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[-max(1, limit) :]:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
            except Exception:
                continue
    except Exception:
        pass
    return rows


def _tail_lines(path: Path, n: int = 20) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
    except Exception:
        return []


def _read_disk_bytes(target: Path | None) -> dict[str, int]:
    if target is None or not target.exists():
        return {"total": 0, "used": 0, "free": 0}
    try:
        usage = shutil.disk_usage(target)
        return {
            "total": int(usage.total),
            "used": int(usage.used),
            "free": int(usage.free),
        }
    except Exception:
        return {"total": 0, "used": 0, "free": 0}


def load_monitor_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load declarative monitor configuration, falling back to config.example.json."""
    candidate = config_path if (config_path is not None and config_path.exists()) else DEFAULT_CONFIG_PATH
    loaded = _read_json(candidate) if candidate.exists() else None
    cfg = copy.deepcopy(_FALLBACK_CONFIG)
    if loaded:
        if isinstance(loaded.get("nodes"), list):
            cfg["nodes"] = loaded["nodes"]
        if isinstance(loaded.get("probe"), dict):
            cfg["probe"].update(loaded["probe"])
    return cfg


def probe_tcp_endpoint(host: str, port: int, timeout_s: float = 1.5) -> dict[str, Any]:
    """Perform a single lightweight TCP handshake-and-close probe."""
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, int(port)), timeout=float(timeout_s)):
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"status": "online", "rtt_ms": rtt_ms, "error": None}
    except OSError as exc:
        return {"status": "offline", "rtt_ms": None, "error": str(exc)}


def probe_nodes(
    config: dict[str, Any],
    probe_fn: Callable[[str, int, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate lightweight connectivity state across configured topology nodes."""
    probe_cfg = config.get("probe") or {}
    timeout_s = float(probe_cfg.get("timeout_s", 1.5))
    checker = probe_fn or probe_tcp_endpoint

    probed_nodes: list[dict[str, Any]] = []
    online_count = 0
    for node in config.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("id") or "unknown")
        role = str(node.get("role") or "worker")
        label = str(node.get("label") or node_id)
        host = str(node.get("host") or "127.0.0.1")
        port = int(node.get("port") or 0)
        probe_type = str(node.get("probe_type") or "tcp")
        enabled = bool(node.get("enabled", True))

        if probe_type == "local":
            res = {"status": "online", "rtt_ms": 0.0, "error": None}
        elif not enabled:
            res = {"status": "standby", "rtt_ms": None, "error": None}
        else:
            raw_res = checker(host, port, timeout_s)
            res = {
                "status": str(raw_res.get("status") or "offline"),
                "rtt_ms": raw_res.get("rtt_ms"),
                "error": raw_res.get("error"),
            }

        if res["status"] == "online":
            online_count += 1

        probed_nodes.append(
            {
                "id": node_id,
                "role": role,
                "label": label,
                "host": host,
                "port": port,
                "probe_type": probe_type,
                "enabled": enabled,
                "status": res["status"],
                "rtt_ms": res["rtt_ms"],
                "error": res["error"],
            }
        )

    return {
        "probed_at": now_iso(),
        "nodes": probed_nodes,
        "online_count": online_count,
        "total_count": len(probed_nodes),
    }


def _classify_catalog_channel(layer: str, sources: Any) -> tuple[str, list[str]]:
    """Map dataset layer and source lineage channels into UI filter categories."""
    chans: list[str] = []
    if isinstance(sources, list):
        for item in sources:
            if isinstance(item, dict):
                ch = str(item.get("channel") or "").strip()
                if ch and ch not in chans:
                    chans.append(ch)
    if layer == "derived":
        return "derived", chans
    if any("alpha_events" in c or "event" in c for c in chans):
        return "alpha_events", chans
    return "primary_lake", chans


def read_catalog_summary(meta_dir: Path) -> dict[str, Any] | None:
    """Read and normalize dataset_catalog.json for UI filtering and stale detection."""
    raw_cat = _read_json(meta_dir / "dataset_catalog.json")
    if raw_cat is None:
        return None

    summary = raw_cat.get("summary") or {}
    ds_map = raw_cat.get("datasets") or {}
    stale_set = set(summary.get("stale_datasets") or [])
    items: list[dict[str, Any]] = []

    for key, info in ds_map.items():
        if not isinstance(info, dict):
            continue
        ds_name = str(info.get("dataset") or str(key).split("/")[-1])
        layer = str(info.get("layer") or str(key).split("/")[0])
        channel, source_channels = _classify_catalog_channel(layer, info.get("sources"))
        is_stale = key in stale_set or ds_name in stale_set or info.get("status") == "stale"
        items.append(
            {
                "key": str(key),
                "layer": layer,
                "channel": channel,
                "source_channels": source_channels,
                "dataset": ds_name,
                "files": int(info.get("files") or 0),
                "rows": int(info.get("rows") or 0),
                "bytes": int(info.get("bytes") or 0),
                "min_date": info.get("min_date") or "",
                "max_date": info.get("max_date") or "",
                "status": "stale" if is_stale else str(info.get("status") or "ok"),
            }
        )

    items.sort(
        key=lambda x: (
            0 if x["status"] == "stale" else 1,
            0 if x["layer"] == "raw" else 1,
            -x["rows"],
            x["dataset"],
        )
    )

    raw_count = sum(1 for item in items if item["layer"] == "raw")
    derived_count = sum(1 for item in items if item["layer"] == "derived")
    stale_count = sum(1 for item in items if item["status"] == "stale")
    total_files = int(summary.get("total_files") or sum(i["files"] for i in items))
    total_rows = int(summary.get("total_rows") or sum(i["rows"] for i in items))
    total_bytes = int(summary.get("total_bytes") or sum(i["bytes"] for i in items))

    return {
        "generated_at": raw_cat.get("generated_at"),
        "anchor_day_k_max_date": raw_cat.get("anchor_day_k_max_date"),
        "summary": {
            "total_datasets": int(summary.get("total_datasets") or len(items)),
            "raw_datasets": int(summary.get("raw_datasets") or raw_count),
            "derived_datasets": int(summary.get("derived_datasets") or derived_count),
            "stale_count": stale_count,
            "total_files": total_files,
            "total_rows": total_rows,
            "total_bytes": total_bytes,
        },
        "items": items,
    }


def collect_snapshot(
    meta_dir: Path,
    raw_dir: Path | None = None,
    logs_dir: Path | None = None,
    config: dict[str, Any] | None = None,
    node_health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect a read-only observability snapshot from local Parquet metadata files."""
    resolved_meta = Path(meta_dir)
    resolved_raw = Path(raw_dir) if raw_dir is not None else None
    resolved_cfg = config if config is not None else load_monitor_config()

    status_obj = _read_json(resolved_meta / "status.json")
    metrics_rows = _read_jsonl(resolved_meta / "metrics.jsonl", limit=300)
    manifest_recent, landed = read_manifest(resolved_meta / "manifest.jsonl", recent_limit=300)
    qa_obj = _read_json(resolved_meta / "qa_status.json")
    catalog_obj = read_catalog_summary(resolved_meta)

    disk_target = resolved_raw if (resolved_raw and resolved_raw.exists()) else resolved_meta
    disk = _read_disk_bytes(disk_target if disk_target.exists() else resolved_meta.parent)

    logs: list[str] = []
    if logs_dir is not None:
        resolved_logs = Path(logs_dir)
        if resolved_logs.exists():
            candidates = sorted(
                resolved_logs.glob("*.log"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                logs = _tail_lines(candidates[0], n=20)

    effective_health = (
        node_health
        if node_health is not None
        else probe_nodes(
            resolved_cfg,
            probe_fn=lambda _h, _p, _t: {"status": "standby", "rtt_ms": None, "error": None},
        )
    )

    return {
        "schema_version": "1.0",
        "mode": "live",
        "read_only": True,
        "timestamp": now_iso(),
        "status": status_obj,
        "metrics": metrics_rows,
        "manifest_recent": manifest_recent,
        "landed": landed,
        "qa": qa_obj,
        "catalog": catalog_obj,
        "disk": disk,
        "node_health": effective_health,
        "logs": logs,
    }


def build_demo_snapshot(
    now_ts: float | None = None, start_ts: float | None = None
) -> dict[str, Any]:
    """Generate a deterministic synthetic snapshot for zero-dependency --demo previews."""
    t_now = float(time.time() if now_ts is None else now_ts)
    t_start = float(t_now - 36.0 if start_ts is None else start_ts)
    elapsed = max(0.0, t_now - t_start)

    total_batches = 120
    completed_batches = 24 + (int(elapsed // 2) % 90)
    phase = elapsed * 0.45

    w1_speed = int(42000 + 8500 * math.sin(phase))
    w2_speed = int(38500 + 7200 * math.cos(phase * 0.85))
    total_rps = w1_speed + w2_speed
    total_mbps = round(total_rps * 184 / (1024 * 1024), 2)

    metrics: list[dict[str, Any]] = []
    for idx in range(40):
        offset = (39 - idx) * 2
        point_ts = datetime.fromtimestamp(t_now - offset, tz=timezone.utc).astimezone().isoformat(
            timespec="seconds"
        )
        wave = math.sin((elapsed - offset) * 0.45)
        worker = "W1" if idx % 2 == 0 else "W2"
        rps = int(40000 + 9000 * wave)
        mbps = round(rps * 184 / (1024 * 1024), 2)
        metrics.append(
            {
                "ts": point_ts,
                "rows_per_sec": rps,
                "mb_per_sec": mbps,
                "rows": rps * 2,
                "net_bytes": rps * 2 * 184,
                "worker": worker,
            }
        )

    catalog_items = [
        {
            "key": "raw/stock_research_reports",
            "layer": "raw",
            "channel": "alpha_events",
            "source_channels": ["alpha_events_pit"],
            "dataset": "stock_research_reports",
            "files": 12,
            "rows": 318_400,
            "bytes": 28_400_120,
            "min_date": "2021-01-04",
            "max_date": "2026-12-09",
            "status": "stale",
        },
        {
            "key": "raw/day_k",
            "layer": "raw",
            "channel": "primary_lake",
            "source_channels": ["local_parquet_sync"],
            "dataset": "day_k",
            "files": 120,
            "rows": 7_420_500,
            "bytes": 612_340_000,
            "min_date": "2021-01-04",
            "max_date": "2026-12-16",
            "status": "ok",
        },
        {
            "key": "raw/valuation_daily",
            "layer": "raw",
            "channel": "primary_lake",
            "source_channels": ["local_parquet_sync"],
            "dataset": "valuation_daily",
            "files": 120,
            "rows": 7_190_120,
            "bytes": 495_820_000,
            "min_date": "2021-01-04",
            "max_date": "2026-12-16",
            "status": "ok",
        },
        {
            "key": "raw/index_membership",
            "layer": "raw",
            "channel": "primary_lake",
            "source_channels": ["pit_index_table"],
            "dataset": "index_membership",
            "files": 24,
            "rows": 485_200,
            "bytes": 19_200_000,
            "min_date": "2021-01-04",
            "max_date": "2026-12-16",
            "status": "ok",
        },
        {
            "key": "raw/stock_earnings_forecast",
            "layer": "raw",
            "channel": "alpha_events",
            "source_channels": ["alpha_events_pit"],
            "dataset": "stock_earnings_forecast",
            "files": 18,
            "rows": 214_600,
            "bytes": 16_900_400,
            "min_date": "2021-01-04",
            "max_date": "2026-12-16",
            "status": "ok",
        },
        {
            "key": "derived/etf_adj_factor",
            "layer": "derived",
            "channel": "derived",
            "source_channels": ["corporate_action_adj"],
            "dataset": "etf_adj_factor",
            "files": 14,
            "rows": 142_800,
            "bytes": 8_310_000,
            "min_date": "2021-01-04",
            "max_date": "2026-12-16",
            "status": "ok",
        },
    ]

    total_files = sum(i["files"] for i in catalog_items)
    total_rows = sum(i["rows"] for i in catalog_items)
    total_bytes = sum(i["bytes"] for i in catalog_items)

    return {
        "schema_version": "1.0",
        "mode": "demo",
        "read_only": True,
        "timestamp": datetime.fromtimestamp(t_now, tz=timezone.utc).astimezone().isoformat(
            timespec="seconds"
        ),
        "status": {
            "run_id": "demo_lake_sync_20261216",
            "state": "running",
            "channel": "primary_lake",
            "dataset": "day_k",
            "completed_batches": completed_batches,
            "total_batches": total_batches,
            "rows_per_sec": total_rps,
            "mb_per_sec": total_mbps,
            "landed_bytes": 418_520_000 + completed_batches * 1_620_000,
            "landed_rows": 6_250_000 + completed_batches * 8_800,
            "workers": [
                {
                    "id": "W1",
                    "state": "active",
                    "partition": "2026/12",
                    "rows_per_sec": w1_speed,
                    "batch": completed_batches,
                    "bytes": 48_200_000,
                },
                {
                    "id": "W2",
                    "state": "active",
                    "partition": "2026/11",
                    "rows_per_sec": w2_speed,
                    "batch": completed_batches - 1,
                    "bytes": 43_900_000,
                },
            ],
        },
        "metrics": metrics,
        "manifest_recent": [
            {
                "file": "day_k/2026_12.parquet",
                "dataset": "day_k",
                "status": "done",
                "rows": 148200,
                "bytes": 12480320,
            },
            {
                "file": "valuation_daily/2026_12.parquet",
                "dataset": "valuation_daily",
                "status": "done",
                "rows": 146910,
                "bytes": 10392100,
            },
        ],
        "landed": {
            "day_k": {"bytes": 612_340_000, "files": 120, "rows": 7_420_500, "empty": 0},
            "valuation_daily": {"bytes": 495_820_000, "files": 120, "rows": 7_190_120, "empty": 0},
        },
        "qa": {
            "state": "passed",
            "title": "DuckDB L1-L5 Full Verification",
            "config": "zero-sampling · partition-disjoint",
            "completed_files": 290,
            "total_files": 290,
            "rows_verified": total_rows,
            "duplicate_pks": 0,
            "anomalies": 0,
            "throughput_rps": 1_840_000,
            "elapsed_s": 3.82,
        },
        "catalog": {
            "generated_at": datetime.fromtimestamp(t_now, tz=timezone.utc).astimezone().isoformat(
                timespec="seconds"
            ),
            "anchor_day_k_max_date": "2026-12-16",
            "summary": {
                "total_datasets": len(catalog_items),
                "raw_datasets": 5,
                "derived_datasets": 1,
                "stale_count": 1,
                "total_files": total_files,
                "total_rows": total_rows,
                "total_bytes": total_bytes,
            },
            "items": catalog_items,
        },
        "disk": {
            "total": 1_000_000_000_000,
            "used": 342_000_000_000,
            "free": 658_000_000_000,
        },
        "node_health": {
            "probed_at": datetime.fromtimestamp(t_now, tz=timezone.utc).astimezone().isoformat(
                timespec="seconds"
            ),
            "online_count": 3,
            "total_count": 3,
            "nodes": [
                {
                    "id": "source-primary",
                    "role": "source",
                    "label": "Upstream Feed",
                    "host": "127.0.0.1",
                    "port": 19001,
                    "probe_type": "tcp",
                    "enabled": True,
                    "status": "online",
                    "rtt_ms": 1.4,
                    "error": None,
                },
                {
                    "id": "lake-compute",
                    "role": "compute",
                    "label": "Parquet Lake Engine",
                    "host": "127.0.0.1",
                    "port": 8051,
                    "probe_type": "local",
                    "enabled": True,
                    "status": "online",
                    "rtt_ms": 0.0,
                    "error": None,
                },
                {
                    "id": "observer-ui",
                    "role": "observer",
                    "label": "Read-Only Console",
                    "host": "127.0.0.1",
                    "port": 8050,
                    "probe_type": "local",
                    "enabled": True,
                    "status": "online",
                    "rtt_ms": 0.0,
                    "error": None,
                },
            ],
        },
        "logs": [
            "[demo] DuckDB anti-join delta merge validated (0 historical mutations)",
            "[demo] W1 partition=2026/12 committed via atomic .tmp -> rename",
            "[demo] W2 partition=2026/11 committed via atomic .tmp -> rename",
            "[demo] L1-L5 QA check passed: 0 duplicate primary keys, 0 cross-period drift",
            "[demo] Detected stale tail on raw/stock_research_reports (anchor 2026-12-16)",
            "[demo] Read-only WebSocket/HTTP observability snapshot ready",
        ],
    }
