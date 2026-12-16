"""Read-only Flask observability server with HTTP polling fallback and --demo mode."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from flask import Flask, jsonify, render_template

from monitor.snapshot import (
    build_demo_snapshot,
    collect_snapshot,
    load_monitor_config,
    now_iso,
)

PACKAGE_DIR = Path(__file__).resolve().parent


def create_app(
    demo: bool = False,
    meta_dir: Path | None = None,
    raw_dir: Path | None = None,
    logs_dir: Path | None = None,
    config_path: Path | None = None,
    ws_url: str | None = None,
) -> Flask:
    """Create the strictly read-only Flask observability application."""
    app = Flask(
        __name__,
        template_folder=str(PACKAGE_DIR / "templates"),
        static_folder=str(PACKAGE_DIR / "static"),
    )
    start_ts = time.time()
    resolved_meta = Path(meta_dir) if meta_dir is not None else Path("data/meta")
    resolved_raw = Path(raw_dir) if raw_dir is not None else None
    resolved_logs = Path(logs_dir) if logs_dir is not None else None
    cfg = load_monitor_config(config_path)
    effective_ws_url = ws_url or "ws://127.0.0.1:8051/ws"

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            demo_mode=bool(demo),
            ws_url=effective_ws_url,
            schema_version="1.0",
        )

    @app.get("/api/status")
    def api_status():
        if demo:
            snap = build_demo_snapshot(now_ts=time.time(), start_ts=start_ts)
        else:
            snap = collect_snapshot(
                resolved_meta,
                raw_dir=resolved_raw,
                logs_dir=resolved_logs,
                config=cfg,
            )
        return jsonify(snap)

    @app.get("/api/health")
    def api_health():
        return jsonify(
            {
                "ok": True,
                "mode": "demo" if demo else "live",
                "read_only": True,
                "schema_version": "1.0",
                "timestamp": now_iso(),
            }
        )

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Read-only Flask UI console for Parquet lake observability."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--meta", type=Path, default=Path("data/meta"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8051/ws")
    parser.add_argument("--demo", action="store_true", help="Serve synthetic demo data.")
    args = parser.parse_args(argv)

    app = create_app(
        demo=args.demo,
        meta_dir=args.meta,
        raw_dir=args.raw,
        logs_dir=args.logs,
        config_path=args.config,
        ws_url=args.ws_url,
    )
    mode = "DEMO" if args.demo else "LIVE"
    print(f"[monitor.app] {mode} console ready at http://{args.host}:{args.port}/")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
