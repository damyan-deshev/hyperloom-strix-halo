# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Validate the immutable measurement contract for a native inference engine."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

CONTRACT_ENV = "HYPERLOOM_ENGINE_CONTRACT"
MAX_JSON_BYTES = 4 * 1024 * 1024
STAGES = ("qualify", "build", "prepare", "validate", "benchmark", "confirm", "profile")


class EngineContractError(ValueError):
    """A contract or a measurement cannot be used for this campaign."""


def _reject_constant(value: str) -> None:
    raise EngineContractError(f"non-finite JSON constant: {value}")


def read_json(path: Path, *, max_bytes: int | None = MAX_JSON_BYTES) -> dict[str, Any]:
    """Read finite JSON; operator reports are bounded, owned inventories can grow."""
    with path.open("rb") as stream:
        data = stream.read(max_bytes + 1 if max_bytes is not None else -1)
    if max_bytes is not None and len(data) > max_bytes:
        raise EngineContractError(f"JSON exceeds {max_bytes} bytes: {path}")
    try:
        value = json.loads(data, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EngineContractError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise EngineContractError(f"expected a JSON object: {path}")
    try:
        canonical_json(value)
    except (ValueError, TypeError) as exc:
        raise EngineContractError(f"non-finite JSON value: {path}") from exc
    return value


def canonical_json(value: Any) -> str:
    """Stable serialization for sealed contracts and provenance hashes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    """SHA-256 of a canonical JSON value."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def number(value: Any, label: str, *, positive: bool = False) -> float:
    """Require a finite real JSON number, excluding booleans and numeric strings."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EngineContractError(f"{label} must be a finite number")
    try:
        parsed = float(value)
    except OverflowError as exc:
        raise EngineContractError(f"{label} is outside the finite range") from exc
    if not math.isfinite(parsed) or (positive and parsed <= 0):
        raise EngineContractError(f"{label} must be {'positive and ' if positive else ''}finite")
    return parsed


def relative_path(value: Any, label: str) -> str:
    """Require a portable path inside a candidate-owned directory."""
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise EngineContractError(f"invalid {label}")
    path = Path(value)
    if path.is_absolute() or any(part in ("..", ".") for part in value.split("/")):
        raise EngineContractError(f"{label} must be a relative contained path")
    return value


def _command(value: Any, label: str) -> None:
    if not isinstance(value, dict) or set(value) != {"argv", "timeout_s"}:
        raise EngineContractError(f"{label} requires exactly argv and timeout_s")
    argv = value["argv"]
    if not isinstance(argv, list) or not argv or any(not isinstance(v, str) or not v or "\x00" in v for v in argv):
        raise EngineContractError(f"{label}.argv must be a non-empty string array, not a shell command")
    number(value["timeout_s"], f"{label}.timeout_s", positive=True)


def _constraints(value: Any) -> None:
    if not isinstance(value, dict):
        raise EngineContractError("constraints must be an object")
    for metric, bounds in value.items():
        if not metric or not isinstance(bounds, dict) or not bounds or set(bounds) - {"min", "max"}:
            raise EngineContractError(f"invalid constraints for {metric!r}")
        for side, bound in bounds.items():
            number(bound, f"constraints.{metric}.{side}")
        if "min" in bounds and "max" in bounds and bounds["min"] > bounds["max"]:
            raise EngineContractError(f"inverted constraints for {metric!r}")


def validate_contract(data: dict[str, Any]) -> dict[str, Any]:
    """Validate once at ingress; return a JSON copy of the versioned contract."""
    if not isinstance(data, dict):
        raise EngineContractError("contract must be an object")
    required = {"version", "workload_id", "objective", "commands", "runtime_files", "harness_files"}
    allowed = required | {"constraints", "reference", "identity", "workload", "qualification"}
    if required - set(data) or set(data) - allowed:
        raise EngineContractError(
            f"contract keys: missing {sorted(required - set(data))}, unknown {sorted(set(data) - allowed)}"
        )
    if type(data["version"]) is not int or data["version"] not in (1, 2):
        raise EngineContractError("engine contract version must be 1 or 2")
    if not isinstance(data["workload_id"], str) or not data["workload_id"].strip():
        raise EngineContractError("workload_id is required")
    objective = data["objective"]
    if not isinstance(objective, dict) or set(objective) != {"metric", "unit"}:
        raise EngineContractError("objective requires exactly metric and unit (maximized)")
    if any(not isinstance(v, str) or not v.strip() for v in objective.values()):
        raise EngineContractError("objective metric and unit must be non-empty strings")
    commands = data["commands"]
    if (
        not isinstance(commands, dict)
        or {"build", "validate", "benchmark"} - set(commands)
        or set(commands) - set(STAGES)
    ):
        raise EngineContractError("commands requires build, validate, benchmark; prepare and profile are optional")
    for name, command in commands.items():
        _command(command, f"commands.{name}")
    if data["version"] == 2:
        from .evidence import validate_policy

        validate_policy(data.get("qualification"), objective)
        if {"qualify", "confirm"} - set(commands):
            raise EngineContractError("v2 commands require qualify and confirm")
    elif "qualification" in data or {"qualify", "confirm"} & set(commands):
        raise EngineContractError("qualification, qualify and confirm require contract v2")
    outputs = data["runtime_files"]
    if not isinstance(outputs, list) or not outputs or len(set(map(str, outputs))) != len(outputs):
        raise EngineContractError("runtime_files must be a non-empty list of unique relative paths")
    for output in outputs:
        relative_path(output, "runtime_files entry")
    harness = data["harness_files"]
    if not isinstance(harness, list) or not harness:
        raise EngineContractError("harness_files must list the external validator and benchmark inputs")
    for name in harness:
        if not isinstance(name, str) or not Path(name).is_absolute() or "\x00" in name:
            raise EngineContractError("harness_files requires absolute file paths")
    _constraints(data.get("constraints", {}))
    for key in ("identity", "workload"):
        if key in data and not isinstance(data[key], dict):
            raise EngineContractError(f"{key} must be an object")
    if "reference" in data:
        _reference(data["reference"], data)
    try:
        return json.loads(canonical_json(data))
    except (ValueError, TypeError) as exc:
        raise EngineContractError("contract must contain only finite JSON values") from exc


def _reference(reference: Any, contract: dict[str, Any]) -> None:
    if not isinstance(reference, dict) or set(reference) != {"label", "value", "unit", "workload_id"}:
        raise EngineContractError("reference requires label, value, unit, workload_id")
    if not isinstance(reference["label"], str) or not reference["label"].strip():
        raise EngineContractError("reference label is required")
    number(reference["value"], "reference.value", positive=True)
    if reference["unit"] != contract["objective"]["unit"] or reference["workload_id"] != contract["workload_id"]:
        raise EngineContractError(
            "reference must use the same unit and workload_id; do not compare warm/cold or other workloads"
        )


def load_contract(path: Path) -> dict[str, Any]:
    """Read and validate an operator contract."""
    return validate_contract(read_json(path))


def reference_evidence(contract: dict[str, Any], measured: float) -> dict[str, Any]:
    """Describe a reference gap, never use it to change correctness or KEEP gates."""
    reference = contract.get("reference")
    if not reference:
        return {}
    target = float(reference["value"])
    return {**reference, "advisory_only": True, "measured": measured, "fraction_of_reference": measured / target}


def qualify_measurement(contract: dict[str, Any], validation: dict[str, Any], measurement: dict[str, Any]) -> float:
    """Both the external validator and every fixed measurement guardrail must pass."""
    if validation.get("passed") is not True:
        raise EngineContractError("external validation did not pass")
    if contract["version"] == 2:
        from .evidence import validate_numerics

        validate_numerics(contract["qualification"], validation)
    if measurement.get("workload_id") != contract["workload_id"]:
        raise EngineContractError("measurement workload_id differs from the sealed contract")
    if measurement.get("throughput_unit") != contract["objective"]["unit"]:
        raise EngineContractError("measurement throughput_unit differs from the sealed contract")
    metric = contract["objective"]["metric"]
    result = number(measurement.get(metric), metric, positive=True)
    for name, bounds in contract.get("constraints", {}).items():
        value = number(measurement.get(name), name)
        if ("min" in bounds and value < bounds["min"]) or ("max" in bounds and value > bounds["max"]):
            raise EngineContractError(f"constraint failed: {name}={value}, bounds={bounds}")
    return result
