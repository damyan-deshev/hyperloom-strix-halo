# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Observed host identity and explicitly measured device/profiler evidence."""

from __future__ import annotations

import os
import platform
import sys
from pathlib import Path
from typing import Any

from . import artifacts
from .contract import EngineContractError, digest, number, read_json, relative_path


def observe_host() -> dict[str, Any]:
    """Record observations without collecting environment values or credentials."""
    import psutil

    return {
        "hostname": platform.node(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "physical_memory_bytes": psutil.virtual_memory().total,
        "python_executable": sys.executable,
    }


def qualify_device(candidate: Path, policy: dict[str, Any], host: dict[str, Any]) -> dict[str, Any]:
    """Require measured values backed by sealed raw files, never static roofs."""
    report = read_json(candidate / "qualification.json")
    if report.get("candidate_id") != candidate.name:
        raise EngineContractError("device qualification belongs to another candidate")
    device = report.get("device")
    if not isinstance(device, dict) or any(device.get(k) != v for k, v in policy["device"].items()):
        raise EngineContractError("device qualification differs from the sealed device")
    toolchain, measurements = report.get("toolchain"), report.get("measurements")
    if (
        not isinstance(toolchain, dict)
        or not toolchain
        or any(not isinstance(v, str) or not v for v in toolchain.values())
    ):
        raise EngineContractError("device qualification requires observed toolchain versions")
    if not isinstance(measurements, dict) or set(measurements) != set(policy["capabilities"]):
        raise EngineContractError("device qualification requires measured machine capabilities")
    raw = artifacts.inventory(candidate / "qualification")
    for name, row in measurements.items():
        if not isinstance(row, dict) or set(row) != {"value", "unit", "method", "evidence_file"}:
            raise EngineContractError(f"invalid measured capability {name}")
        value = number(row["value"], name, positive=True)
        bounds = policy["capabilities"][name]
        if (
            row["unit"] != bounds["unit"]
            or ("min" in bounds and value < bounds["min"])
            or ("max" in bounds and value > bounds["max"])
        ):
            raise EngineContractError(f"measured capability {name} violates the sealed unit/bounds")
        if not isinstance(row["method"], str) or not row["method"]:
            raise EngineContractError(f"capability {name} has no unit or measurement method")
        key = relative_path(row["evidence_file"], "capability evidence")
        if key not in raw["files"] or raw["files"][key]["size_bytes"] == 0:
            raise EngineContractError(f"capability {name} has no raw measurement evidence")
    identity = {
        "host": {k: v for k, v in host.items() if k != "python_executable"},
        "device": device,
        "toolchain": toolchain,
    }
    return {
        "level": "measured_by_external_harness",
        "identity_sha256": digest(identity),
        **identity,
        "measurements": measurements,
        "raw": raw,
    }


def qualify_profile(directory: Path) -> dict[str, Any]:
    """A profile claim needs a parseable Chrome trace with timed events."""
    traces = []
    for path in sorted(directory.rglob("*.json")):
        document = read_json(path, max_bytes=None)
        events = document.get("traceEvents")
        if not isinstance(events, list):
            continue
        timed = [event for event in events if isinstance(event, dict) and event.get("ph") == "X"]
        for event in timed:
            number(event.get("ts"), "trace timestamp")
            number(event.get("dur"), "trace duration", positive=True)
            if not event.get("name") or "pid" not in event or "tid" not in event:
                raise EngineContractError("timed profile event is missing name/pid/tid")
        if timed:
            traces.append(
                {
                    "file": str(path.relative_to(directory)),
                    "timed_events": len(timed),
                    "sha256": artifacts.file_hash(path),
                }
            )
    if not traces:
        raise EngineContractError("profile has no parseable timed Chrome trace events")
    return {
        "format": "chrome_trace",
        "traces": traces,
        "scope": "timed events parsed; GPU attribution and TraceLens interpretation remain explicit harness work",
    }
