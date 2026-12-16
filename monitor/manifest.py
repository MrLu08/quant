"""Single-pass streaming reader for append-only ingestion manifest logs."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any


def read_manifest(
    path: Path, recent_limit: int = 300
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]] | None]:
    """Read recent manifest records and full dataset completion totals in one pass.

    Deduplicates records by ``file`` (latest state wins) and rejects malformed
    records where ``status == "done"`` has non-integer, boolean, or negative
    ``bytes``/``rows``. Returns ``([], None)`` when ``path`` is unreadable.
    """
    recent: deque[dict[str, Any]] = deque(maxlen=max(1, int(recent_limit)))
    latest: dict[str, dict[str, Any]] = {}

    try:
        with Path(path).open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(record, dict):
                    continue
                file_key = record.get("file")
                dataset = record.get("dataset")
                if (
                    not isinstance(file_key, str)
                    or not file_key
                    or not isinstance(dataset, str)
                    or not dataset
                ):
                    continue
                if record.get("status") == "done" and any(
                    type(record.get(k)) is not int or record[k] < 0 for k in ("bytes", "rows")
                ):
                    continue
                recent.append(record)
                latest[file_key] = record
    except OSError:
        return list(recent), None

    totals: dict[str, dict[str, int]] = {}
    for record in latest.values():
        dataset = record["dataset"]
        summary = totals.setdefault(
            dataset, {"bytes": 0, "files": 0, "rows": 0, "empty": 0}
        )
        if record.get("status") == "done":
            summary["bytes"] += record["bytes"]
            summary["files"] += 1
            summary["rows"] += record["rows"]
        elif record.get("status") == "empty":
            summary["empty"] += 1

    return list(recent), totals
