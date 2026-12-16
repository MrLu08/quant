"""Async WebSocket observability agent with zero-client idle guarantee."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
from pathlib import Path
from typing import Any, Callable

import websockets

from monitor.snapshot import (
    build_demo_snapshot,
    collect_snapshot,
    load_monitor_config,
    now_iso,
    probe_nodes,
)


class MonitorAgent:
    """Loopback WebSocket server that pushes snapshots only when clients connect."""

    def __init__(
        self,
        meta_dir: Path,
        raw_dir: Path | None = None,
        logs_dir: Path | None = None,
        config: dict[str, Any] | None = None,
        demo: bool = False,
        push_interval_s: float = 2.0,
        probe_fn: Callable[[str, int, float], dict[str, Any]] | None = None,
    ) -> None:
        self.meta_dir = Path(meta_dir)
        self.raw_dir = Path(raw_dir) if raw_dir is not None else None
        self.logs_dir = Path(logs_dir) if logs_dir is not None else None
        self.config = config if config is not None else load_monitor_config()
        self.demo = bool(demo)
        self.push_interval_s = max(0.05, float(push_interval_s))
        self.probe_fn = probe_fn

        self.clients: set[Any] = set()
        self.auto_probe: bool = False
        self._last_manual_probe_ts: float = 0.0
        self._cached_node_health: dict[str, Any] | None = None
        self._demo_start_ts: float = time.time()

        self._server: Any = None
        self._tasks: list[asyncio.Task[Any]] = []
        self._stop_event: asyncio.Event | None = None

    def _run_probe(self) -> dict[str, Any]:
        if self.demo and self.probe_fn is None:
            health = build_demo_snapshot(now_ts=time.time(), start_ts=self._demo_start_ts)["node_health"]
        else:
            health = probe_nodes(self.config, probe_fn=self.probe_fn)
        self._cached_node_health = health
        return health

    def build_snapshot_message(self) -> str:
        if self.demo:
            payload = build_demo_snapshot(now_ts=time.time(), start_ts=self._demo_start_ts)
            if self._cached_node_health is not None:
                payload["node_health"] = self._cached_node_health
        else:
            payload = collect_snapshot(
                self.meta_dir,
                raw_dir=self.raw_dir,
                logs_dir=self.logs_dir,
                config=self.config,
                node_health=self._cached_node_health,
            )
        return json.dumps({"type": "snapshot", "payload": payload}, ensure_ascii=False)

    async def _broadcast_text(self, text: str) -> None:
        if not self.clients:
            return
        stale: list[Any] = []
        for ws in list(self.clients):
            try:
                await ws.send(text)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)
        if not self.clients:
            self.auto_probe = False

    async def _handle_message(self, websocket: Any, raw_msg: Any) -> None:
        if raw_msg == "ping":
            await websocket.send("pong")
            return
        if not isinstance(raw_msg, str):
            return
        try:
            cmd = json.loads(raw_msg)
        except ValueError:
            return
        if not isinstance(cmd, dict):
            return

        msg_type = cmd.get("type")
        if msg_type == "probe_now":
            cooldown_s = float((self.config.get("probe") or {}).get("manual_cooldown_s", 3.0))
            now_mono = time.monotonic()
            elapsed = now_mono - self._last_manual_probe_ts
            if self._last_manual_probe_ts > 0.0 and elapsed < cooldown_s:
                remaining = round(cooldown_s - elapsed, 2)
                await websocket.send(
                    json.dumps(
                        {
                            "type": "probe_ack",
                            "accepted": False,
                            "cooldown_remaining_s": remaining,
                        }
                    )
                )
                return

            self._last_manual_probe_ts = now_mono
            self._run_probe()
            await websocket.send(
                json.dumps(
                    {
                        "type": "probe_ack",
                        "accepted": True,
                        "cooldown_remaining_s": 0.0,
                        "probed_at": now_iso(),
                    }
                )
            )
            await self._broadcast_text(self.build_snapshot_message())

        elif msg_type == "set_auto_probe":
            self.auto_probe = bool(cmd.get("enabled"))
            await self._broadcast_text(
                json.dumps({"type": "auto_probe_state", "enabled": self.auto_probe})
            )

    async def _ws_handler(self, websocket: Any) -> None:
        self.clients.add(websocket)
        try:
            if self._cached_node_health is None:
                self._run_probe()
            await websocket.send(self.build_snapshot_message())
            await websocket.send(
                json.dumps({"type": "auto_probe_state", "enabled": self.auto_probe})
            )
            async for message in websocket:
                await self._handle_message(websocket, message)
        except websockets.ConnectionClosed:
            pass
        finally:
            self.clients.discard(websocket)
            if not self.clients:
                self.auto_probe = False

    async def _push_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.push_interval_s)
                break
            except asyncio.TimeoutError:
                pass
            if not self.clients:
                continue
            await self._broadcast_text(self.build_snapshot_message())

    async def _auto_probe_loop(self) -> None:
        assert self._stop_event is not None
        interval_s = max(
            1.0, float((self.config.get("probe") or {}).get("machine_interval_s", 30))
        )
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=interval_s)
                break
            except asyncio.TimeoutError:
                pass
            if not self.clients or not self.auto_probe:
                continue
            self._run_probe()
            await self._broadcast_text(self.build_snapshot_message())

    async def start(self, host: str = "127.0.0.1", port: int = 8051) -> int:
        """Start the WebSocket server and background loops; return the bound port."""
        self._stop_event = asyncio.Event()
        self._server = await websockets.serve(self._ws_handler, host, port)
        self._tasks = [
            asyncio.create_task(self._push_loop()),
            asyncio.create_task(self._auto_probe_loop()),
        ]
        if self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return int(port)

    async def stop(self) -> None:
        """Stop background loops and close the WebSocket server cleanly."""
        if self._stop_event is not None:
            self._stop_event.set()
        for task in self._tasks:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None


async def _serve_forever(agent: MonitorAgent, host: str, port: int) -> None:
    bound_port = await agent.start(host=host, port=port)
    mode = "DEMO" if agent.demo else "LIVE"
    print(f"[monitor.agent] {mode} WebSocket listening on ws://{host}:{bound_port}/ws")
    try:
        while True:
            await asyncio.sleep(3600)
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        await agent.stop()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Read-only WebSocket observability agent for Parquet lake metadata."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8051)
    parser.add_argument("--meta", type=Path, default=Path("data/meta"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--demo", action="store_true", help="Serve deterministic demo snapshots.")
    parser.add_argument("--interval", type=float, default=2.0, help="Push interval in seconds.")
    args = parser.parse_args(argv)

    cfg = load_monitor_config(args.config)
    agent = MonitorAgent(
        meta_dir=args.meta,
        raw_dir=args.raw,
        logs_dir=args.logs,
        config=cfg,
        demo=args.demo,
        push_interval_s=args.interval,
    )
    try:
        asyncio.run(_serve_forever(agent, args.host, args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
