"""Lightweight opt-in JSONL performance telemetry for Live Trans (`LIVE_TIMING_LOG=1`).

Zero overhead when disabled: callers check ``is_enabled()`` or call ``record()``
which returns immediately when ``LIVE_TIMING_LOG`` is not enabled.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter, time
from typing import Any

_WRITE_LOCK = Lock()
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def is_enabled() -> bool:
    """Return True when timing telemetry is opted in via environment variable."""
    raw = os.getenv("LIVE_TIMING_LOG", "").strip().casefold()
    return raw in _TRUE_VALUES or bool(os.getenv("LIVE_TIMING_LOG_PATH", "").strip())


def default_log_path() -> Path:
    custom = os.getenv("LIVE_TIMING_LOG_PATH", "").strip()
    if custom:
        return Path(custom)
    base = os.getenv("LOCALAPPDATA") or os.getenv("TEMP") or "."
    return Path(base) / "Live Trans" / "perf" / "live_timings.jsonl"


def record(event: str, **fields: Any) -> None:
    """Append one JSONL timing record when ``LIVE_TIMING_LOG`` is enabled."""
    if not is_enabled():
        return
    payload: dict[str, Any] = {
        "ts": round(time(), 6),
        "mono": round(perf_counter(), 6),
        "event": event,
    }
    for key, value in fields.items():
        if value is not None:
            payload[key] = value
    path = default_log_path()
    line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
    with _WRITE_LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        except OSError:
            pass
