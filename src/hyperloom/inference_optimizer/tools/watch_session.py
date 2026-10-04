# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Follow complete terminal-safe records from a session's trace ledgers."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from hyperloom.common.env_safety import redact_secret_values
from hyperloom.inference_optimizer.session.session_paths import trace_dir

_TERMINAL_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class TraceReader:
    """Track per-file byte offsets without losing partial lines or newly created shards."""

    def __init__(self, session_dir: Path, *, from_now: bool = False) -> None:
        self.root = trace_dir(session_dir)
        self.positions: dict[Path, tuple[int, int]] = {}
        if from_now:
            for path in self.root.rglob("*.jsonl"):
                stat = path.stat()
                self.positions[path] = (stat.st_ino, stat.st_size)

    def poll(self) -> list[tuple[Path, dict[str, Any]]]:
        rows = []
        for path in sorted(self.root.rglob("*.jsonl")):
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                inode, offset = self.positions.get(path, (stat.st_ino, 0))
                if inode != stat.st_ino or offset > stat.st_size:
                    offset = 0
                stream.seek(offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeDecodeError) as exc:
                        row = {"watch_error": str(exc), "raw_record": line.decode("utf-8", errors="replace")}
                    if not isinstance(row, dict):
                        row = {"record": row}
                    rows.append((path.relative_to(self.root), row))
                    offset = stream.tell()
                self.positions[path] = (stat.st_ino, offset)
        return sorted(rows, key=lambda item: (str(item[1].get("ts", "")), str(item[0])))


def render_record(path: Path, row: dict[str, Any]) -> str:
    """Render the whole record, redacting recognizable secrets and terminal controls."""
    label = row.get("method") or row.get("event_type") or path.name
    component = row.get("component") or "session"
    body = json.dumps(row, ensure_ascii=False, indent=2)
    return _TERMINAL_CONTROL.sub("", redact_secret_values(f"\n[{component}] {label} ({path})\n{body}"))


def watch(session_dir: Path, *, follow: bool = True, from_now: bool = False) -> int:
    """Replay existing records and optionally follow until the operator interrupts."""
    reader = TraceReader(session_dir, from_now=from_now)
    print(f"Watching {reader.root}; Ctrl-C stops this viewer only.", flush=True)
    try:
        while True:
            for path, row in reader.poll():
                print(render_record(path, row), flush=True)
            if not follow:
                return 0
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
