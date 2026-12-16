"""Offline unit tests for the sanitized read-only observability monitor."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monitor.manifest import read_manifest
from monitor.snapshot import (
    build_demo_snapshot,
    collect_snapshot,
    load_monitor_config,
    probe_nodes,
)

HAS_FLASK = importlib.util.find_spec("flask") is not None
HAS_WEBSOCKETS = importlib.util.find_spec("websockets") is not None


class TestMonitorStdlib(unittest.TestCase):
    """Pure-stdlib unit tests for manifest parsing, snapshots, demo mode, and probing."""

    def test_manifest_single_pass_dedup_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.jsonl"
            # Missing file returns empty recent list and None landed totals.
            missing_recent, missing_totals = read_manifest(manifest_path)
            self.assertEqual(missing_recent, [])
            self.assertIsNone(missing_totals)

            records = [
                # Invalid / malformed records that must be rejected
                "not json at all",
                json.dumps({"file": "", "dataset": "day_k", "status": "done", "bytes": 10, "rows": 1}),
                json.dumps({"file": "a.parquet", "dataset": "day_k", "status": "done", "bytes": -5, "rows": 1}),
                json.dumps({"file": "b.parquet", "dataset": "day_k", "status": "done", "bytes": True, "rows": 1}),
                # Valid records: p1 updated twice (dedup should keep latest only)
                json.dumps({"file": "p1.parquet", "dataset": "day_k", "status": "done", "bytes": 100, "rows": 10}),
                json.dumps({"file": "p1.parquet", "dataset": "day_k", "status": "done", "bytes": 250, "rows": 25}),
                json.dumps({"file": "p2.parquet", "dataset": "day_k", "status": "empty"}),
                json.dumps({"file": "p3.parquet", "dataset": "val_daily", "status": "done", "bytes": 500, "rows": 50}),
            ]
            manifest_path.write_text("\n".join(records) + "\n", encoding="utf-8")

            recent, totals = read_manifest(manifest_path, recent_limit=2)
            self.assertEqual(len(recent), 2)
            self.assertEqual([r["file"] for r in recent], ["p2.parquet", "p3.parquet"])
            self.assertIsNotNone(totals)
            assert totals is not None
            self.assertEqual(
                totals["day_k"],
                {"bytes": 250, "files": 1, "rows": 25, "empty": 1},
            )
            self.assertEqual(
                totals["val_daily"],
                {"bytes": 500, "files": 1, "rows": 50, "empty": 0},
            )

    def test_snapshot_live_directory_and_catalog_classification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "meta"
            logs = root / "logs"
            meta.mkdir(parents=True)
            logs.mkdir(parents=True)

            (meta / "status.json").write_text(
                json.dumps(
                    {
                        "run_id": "sync_20261216",
                        "state": "running",
                        "dataset": "day_k",
                        "completed_batches": 3,
                        "total_batches": 10,
                    }
                ),
                encoding="utf-8",
            )
            (meta / "metrics.jsonl").write_text(
                json.dumps({"ts": "2026-12-16T10:00:00+08:00", "rows_per_sec": 12000, "mb_per_sec": 2.1, "worker": "W1"}) + "\n",
                encoding="utf-8",
            )
            (meta / "manifest.jsonl").write_text(
                json.dumps({"file": "2026_12.parquet", "dataset": "day_k", "status": "done", "bytes": 4096, "rows": 400}) + "\n",
                encoding="utf-8",
            )
            (meta / "qa_status.json").write_text(
                json.dumps({"state": "passed", "duplicate_pks": 0, "anomalies": 0, "rows_verified": 400}),
                encoding="utf-8",
            )
            (meta / "dataset_catalog.json").write_text(
                json.dumps(
                    {
                        "generated_at": "2026-12-16T10:00:00+08:00",
                        "anchor_day_k_max_date": "2026-12-16",
                        "summary": {"stale_datasets": ["raw/stock_research_reports"]},
                        "datasets": {
                            "raw/day_k": {
                                "dataset": "day_k",
                                "layer": "raw",
                                "files": 10,
                                "rows": 500000,
                                "bytes": 1024000,
                                "min_date": "2021-01-04",
                                "max_date": "2026-12-16",
                                "sources": [{"channel": "local_parquet_sync"}],
                            },
                            "raw/stock_research_reports": {
                                "dataset": "stock_research_reports",
                                "layer": "raw",
                                "files": 2,
                                "rows": 1000,
                                "bytes": 20480,
                                "min_date": "2021-01-04",
                                "max_date": "2026-12-09",
                                "sources": [{"channel": "alpha_events_pit"}],
                            },
                            "derived/etf_adj_factor": {
                                "dataset": "etf_adj_factor",
                                "layer": "derived",
                                "files": 4,
                                "rows": 8000,
                                "bytes": 65536,
                                "min_date": "2021-01-04",
                                "max_date": "2026-12-16",
                                "sources": [{"channel": "corporate_action_adj"}],
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            (logs / "sync.log").write_text("line 1\nline 2\nline 3\n", encoding="utf-8")

            snap = collect_snapshot(meta, logs_dir=logs)
            self.assertEqual(snap["mode"], "live")
            self.assertTrue(snap["read_only"])
            self.assertEqual(snap["qa"]["duplicate_pks"], 0)
            self.assertEqual(snap["logs"], ["line 1", "line 2", "line 3"])
            self.assertEqual(len(snap["manifest_recent"]), 1)

            items = snap["catalog"]["items"]
            # Stale item must be sorted first regardless of smaller row count.
            self.assertEqual(items[0]["dataset"], "stock_research_reports")
            self.assertEqual(items[0]["status"], "stale")
            self.assertEqual(items[0]["channel"], "alpha_events")
            by_name = {item["dataset"]: item for item in items}
            self.assertEqual(by_name["day_k"]["channel"], "primary_lake")
            self.assertEqual(by_name["etf_adj_factor"]["channel"], "derived")

    def test_demo_snapshot_deterministic_and_complete(self) -> None:
        snap1 = build_demo_snapshot(now_ts=1_765_880_000.0, start_ts=1_765_879_960.0)
        snap2 = build_demo_snapshot(now_ts=1_765_880_000.0, start_ts=1_765_879_960.0)
        self.assertEqual(snap1, snap2)
        self.assertEqual(snap1["mode"], "demo")
        self.assertTrue(snap1["read_only"])
        self.assertEqual(len(snap1["status"]["workers"]), 2)
        self.assertEqual(len(snap1["metrics"]), 40)
        self.assertEqual(len(snap1["catalog"]["items"]), 6)
        self.assertEqual(snap1["catalog"]["summary"]["stale_count"], 1)
        self.assertEqual(len(snap1["node_health"]["nodes"]), 3)

    def test_node_probing_local_standby_and_mock_tcp(self) -> None:
        cfg = load_monitor_config(None)
        cfg["nodes"].append(
            {
                "id": "tcp-online",
                "role": "source",
                "label": "Mock Online Feed",
                "host": "127.0.0.1",
                "port": 19991,
                "probe_type": "tcp",
                "enabled": True,
            }
        )
        cfg["nodes"].append(
            {
                "id": "tcp-offline",
                "role": "source",
                "label": "Mock Offline Feed",
                "host": "127.0.0.1",
                "port": 19992,
                "probe_type": "tcp",
                "enabled": True,
            }
        )

        def fake_probe(host: str, port: int, timeout_s: float) -> dict:
            if port == 19991:
                return {"status": "online", "rtt_ms": 1.25, "error": None}
            return {"status": "offline", "rtt_ms": None, "error": "connection refused"}

        res = probe_nodes(cfg, probe_fn=fake_probe)
        by_id = {n["id"]: n for n in res["nodes"]}
        self.assertEqual(by_id["source-primary"]["status"], "standby")
        self.assertEqual(by_id["lake-compute"]["status"], "online")
        self.assertEqual(by_id["lake-compute"]["rtt_ms"], 0.0)
        self.assertEqual(by_id["tcp-online"]["status"], "online")
        self.assertEqual(by_id["tcp-online"]["rtt_ms"], 1.25)
        self.assertEqual(by_id["tcp-offline"]["status"], "offline")


@unittest.skipUnless(HAS_FLASK and HAS_WEBSOCKETS, "flask and websockets required")
class TestMonitorFlaskAndWebSocket(unittest.TestCase):
    """Integration tests for strictly read-only Flask routes and MonitorAgent WS protocol."""

    def test_flask_routes_demo_live_and_readonly_contract(self) -> None:
        from monitor.app import create_app

        demo_app = create_app(demo=True)
        client = demo_app.test_client()

        r_home = client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn(b"Quant Lake", r_home.data)

        r_health = client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        health_json = r_health.get_json()
        self.assertTrue(health_json["ok"])
        self.assertTrue(health_json["read_only"])
        self.assertEqual(health_json["mode"], "demo")

        r_status = client.get("/api/status")
        self.assertEqual(r_status.status_code, 200)
        self.assertEqual(r_status.get_json()["mode"], "demo")

        # Strictly read-only: writes must be rejected with 405 Method Not Allowed.
        self.assertEqual(client.post("/api/status", json={"cmd": "stop"}).status_code, 405)

        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp)
            (meta / "status.json").write_text(json.dumps({"run_id": "live_test"}), encoding="utf-8")
            live_app = create_app(demo=False, meta_dir=meta)
            live_client = live_app.test_client()
            live_resp = live_client.get("/api/status")
            self.assertEqual(live_resp.status_code, 200)
            payload = live_resp.get_json()
            self.assertEqual(payload["mode"], "live")
            self.assertEqual(payload["status"]["run_id"], "live_test")

    def test_websocket_agent_handshake_ping_probe_cooldown_and_idle_reset(self) -> None:
        import websockets
        from monitor.agent import MonitorAgent

        async def scenario() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                cfg = load_monitor_config(None)
                cfg["probe"]["manual_cooldown_s"] = 3.0
                agent = MonitorAgent(
                    meta_dir=Path(tmp),
                    config=cfg,
                    demo=True,
                    push_interval_s=10.0,
                )
                port = await agent.start(host="127.0.0.1", port=0)
                try:
                    async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
                        msg1 = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        self.assertEqual(msg1["type"], "snapshot")
                        self.assertEqual(msg1["payload"]["mode"], "demo")

                        msg2 = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        self.assertEqual(msg2["type"], "auto_probe_state")
                        self.assertFalse(msg2["enabled"])

                        # Keep-alive ping / pong RTT check
                        await ws.send("ping")
                        self.assertEqual(await asyncio.wait_for(ws.recv(), timeout=3.0), "pong")

                        # First probe_now succeeds and broadcasts updated snapshot
                        await ws.send(json.dumps({"type": "probe_now"}))
                        ack1 = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        self.assertEqual(ack1["type"], "probe_ack")
                        self.assertTrue(ack1["accepted"])
                        snap_after = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        self.assertEqual(snap_after["type"], "snapshot")

                        # Immediate second probe_now hits cooldown protection
                        await ws.send(json.dumps({"type": "probe_now"}))
                        ack2 = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        self.assertEqual(ack2["type"], "probe_ack")
                        self.assertFalse(ack2["accepted"])
                        self.assertGreater(ack2["cooldown_remaining_s"], 0.0)

                        # Enable auto_probe while client is active
                        await ws.send(json.dumps({"type": "set_auto_probe", "enabled": True}))
                        ap_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                        self.assertEqual(ap_msg, {"type": "auto_probe_state", "enabled": True})
                        self.assertTrue(agent.auto_probe)

                    # Once last client disconnects, auto_probe must reset to False (zero-idle overhead).
                    await asyncio.sleep(0.05)
                    self.assertEqual(len(agent.clients), 0)
                    self.assertFalse(agent.auto_probe)
                finally:
                    await agent.stop()

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
