# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Crash-safe publication of a validated engine measurement, distinct from a KEEP."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from .io import EngineError, digest_file, read_object, write_json

MARKER = "engine_run.json"
RECEIPT = "engine_receipt.json"
RESULT = "inferencex_result.json"


def begin_measurement(workspace: Path, contract_sha: str) -> None:
    """Invalidate a previous receipt before an evaluator can emit unverified numbers."""
    for filename in (RECEIPT, RESULT, "engine_failure.json", "engine_runtime.json", "engine_reference.json"):
        (workspace / filename).unlink(missing_ok=True)
    write_json(workspace / MARKER, {
        "schema": "hyperloom.engine-run/1", "run_id": uuid.uuid4().hex, "contract_sha256": contract_sha,
    })


def publish_measurement(workspace: Path, report: dict[str, Any]) -> None:
    """Only the runner calls this, after correctness and all input/output checks pass."""
    marker = read_object(workspace / MARKER)
    result = workspace / RESULT
    write_json(result, report)
    write_json(workspace / RECEIPT, {
        "schema": "hyperloom.engine-receipt/1", "run_id": marker["run_id"],
        "contract_sha256": marker["contract_sha256"], "result_sha256": digest_file(result),
        "runtime_key": report["engine_runtime_key"], "validation_passed": True,
    })


def read_validated_measurement(workspace: Path) -> dict[str, Any]:
    """Never salvage numbers emitted before an interrupted runner completed its checks."""
    marker = read_object(workspace / MARKER)
    receipt = read_object(workspace / RECEIPT)
    if (marker.get("schema") != "hyperloom.engine-run/1"
            or receipt.get("schema") != "hyperloom.engine-receipt/1"
            or not marker.get("run_id") or marker["run_id"] != receipt.get("run_id")
            or receipt.get("validation_passed") is not True
            or marker.get("contract_sha256") != receipt.get("contract_sha256")):
        raise EngineError("Engine measurement has no matching validation receipt")
    path = workspace / RESULT
    if digest_file(path) != receipt.get("result_sha256"):
        raise EngineError("Engine result changed after validation")
    raw = read_object(path)
    runtime = raw.get("engine_runtime") or {}
    if not isinstance(runtime, dict):
        raise EngineError("Malformed runtime in engine receipt")
    if (runtime.get("contract_sha256") != receipt["contract_sha256"]
            or raw.get("engine_runtime_key") != receipt.get("runtime_key")):
        raise EngineError("Engine receipt does not bind this runtime and contract")
    return raw
