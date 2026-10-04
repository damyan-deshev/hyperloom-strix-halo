# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Persist public Codex turn events without recording private reasoning content."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hyperloom.common.env_safety import redact_secret_values
from hyperloom.common.io import append_jsonl

CODEX_EVENT_DIR_ENV = "HYPERLOOM_CODEX_EVENT_DIR"


def _public_payload(value: Any) -> Any:
    if isinstance(value, list):
        return [_public_payload(item) for item in value]
    if isinstance(value, dict):
        if value.get("type") == "reasoning":
            return {key: value[key] for key in ("id", "type", "summary") if key in value}
        return {key: _public_payload(item) for key, item in value.items()}
    return value


class CodexEventLog:
    """One append-only shard per SDK session, shared by its successive turns."""

    def __init__(self, directory: Path, *, model: str, component: str, operation: str) -> None:
        self.path = directory / f"{os.getpid()}-{uuid.uuid4().hex}.jsonl"
        self.labels = {"model": model, "component": component, "operation": operation}

    def write(self, method: str, payload: dict[str, Any], *, thread_id: str, turn_id: str = "") -> None:
        """Store exposed summaries, messages, and tools; exclude raw reasoning deltas."""
        if "reasoning" in method.lower() and "summary" not in method.lower():
            return
        if method.startswith("raw"):
            return
        row = {
            "schema_version": "hyperloom.codex-event.v1",
            "ts": datetime.now(timezone.utc).isoformat(),
            **self.labels,
            "thread_id": thread_id,
            "turn_id": turn_id,
            "method": method,
            "payload": _public_payload(payload),
        }
        redacted = json.loads(redact_secret_values(json.dumps(row, ensure_ascii=False)))
        append_jsonl(self.path, redacted, make_parents=True, ensure_ascii=False)


async def collect_observed_turn(handle: Any, log: CodexEventLog, *, thread_id: str) -> Any:
    """Consume the public SDK stream and retain its final-answer/usage semantics."""
    completed = None
    usage = None
    final_response = None
    unknown_phase_response = None
    stream = handle.stream()
    try:
        async for event in stream:
            payload = event.payload.model_dump(mode="json", by_alias=True)
            log.write(event.method, payload, thread_id=thread_id, turn_id=handle.id)
            if payload.get("turnId", handle.id) != handle.id:
                continue
            if event.method == "item/completed":
                item = payload["item"]
                if item.get("type") == "agentMessage":
                    if item.get("phase") == "final_answer":
                        final_response = item["text"]
                    elif item.get("phase") is None:
                        unknown_phase_response = item["text"]
            elif event.method == "thread/tokenUsage/updated":
                usage = getattr(event.payload, "token_usage", None)
            elif event.method == "turn/completed" and payload["turn"]["id"] == handle.id:
                completed = event.payload.turn
    finally:
        await stream.aclose()
    if completed is None:
        raise RuntimeError("Codex stream ended without a turn/completed event")
    if completed.status == "failed":
        raise RuntimeError(str(getattr(completed.error, "message", None) or "Codex turn failed"))
    return SimpleNamespace(
        final_response=final_response if final_response is not None else unknown_phase_response,
        usage=usage,
        error=completed.error,
    )
