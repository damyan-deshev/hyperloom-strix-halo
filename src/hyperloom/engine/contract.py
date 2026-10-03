# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Operator-owned engine experiment contracts, sealed before source mutation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .io import EngineError, content_digest, digest_file, read_object, relative_path, write_json

CONTRACT_ENV = "HYPERLOOM_ENGINE_CONTRACT"
CONTRACT_SHA_ENV = "HYPERLOOM_ENGINE_CONTRACT_SHA256"
_DEFAULT_CACHE_ENV = ("PATH", "LD_LIBRARY_PATH", "CC", "CXX", "CFLAGS", "CXXFLAGS", "HIP_PATH", "ROCM_PATH",
                      "CMAKE_PREFIX_PATH", "PYTORCH_ROCM_ARCH", "HSA_OVERRIDE_GFX_VERSION")
_OPERATOR_FIELDS = {"schema_version", "recipe", "cache_root", "runtime_id", "benchmark_script", "evaluator_files",
                    "build_timeout_s", "reference_targets", "workload_id", "cache_env", "toolchain_probes",
                    "workload_env", "throughput_unit"}


def _absolute_path(raw: Any, field: str) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\u0000" in raw:
        raise EngineError(f'{field} must be an absolute path')
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise EngineError(f'{field} must be an absolute path')
    return path.resolve()


def validate_argv(raw: Any, field: str) -> list[str]:
    """Require an explicit argv array, not an implicitly evaluated shell command."""
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and "\u0000" not in x for x in raw):
        raise EngineError(f'{field} must be a nonempty argv string array')
    if not raw[0].strip():
        raise EngineError(f'{field} requires an executable')
    return raw


def validate_targets(raw: Any) -> list[dict[str, Any]]:
    """Reference measurements are advisory and name their units and metric explicitly."""
    if not isinstance(raw, list):
        raise EngineError("reference_targets must be an array")
    seen = set()
    for target in raw:
        if not isinstance(target, dict) or set(target) != {"metric", "value", "unit"}:
            raise EngineError("Each reference target requires exactly metric, value, unit")
        for field in ("metric", "unit"):
            if not isinstance(target[field], str) or not target[field].strip():
                raise EngineError(f'Reference {field} must be a nonempty string')
        value = target["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise EngineError("Reference values must be finite and positive")
        if target["metric"] in seen:
            raise EngineError("Duplicate reference metric")
        seen.add(target["metric"])
    return raw


def validate_workload_env(raw: Any) -> dict[str, str]:
    """Fixed workload knobs, distinct from the candidate's editable build environment."""
    from hyperloom.common.env_safety import (
        BENCHMARK_SECRET_ENV_NAMES, BLOCKED_UNTRUSTED_ENV_NAMES, GPU_MASK_ENV_NAMES, valid_env_key,
    )

    if not isinstance(raw, dict):
        raise EngineError("workload_env must be a string-to-string object")
    forbidden = BENCHMARK_SECRET_ENV_NAMES | BLOCKED_UNTRUSTED_ENV_NAMES | GPU_MASK_ENV_NAMES
    for key, value in raw.items():
        if (not valid_env_key(key) or not isinstance(value, str) or "\u0000" in value
                or key in forbidden or key.startswith(("ENGINE_", "HYPERLOOM_ENGINE_"))
                or key in {"HOME", "MODEL", "MODEL_PATH", "RESULT_DIR", "RESULT_FILENAME", "PROFILE"}):
            raise EngineError(f'Invalid workload_env key/value: {key}')
    return raw


def load_request(path: Path) -> dict[str, Any]:
    """Validate operator configuration before any build, GPU allocation or hashing."""
    obj = read_object(path)
    if set(obj) - _OPERATOR_FIELDS:
        raise EngineError(f'Unknown engine contract keys: {sorted(set(obj) - _OPERATOR_FIELDS)}')
    if type(obj.get("schema_version")) is not int or obj["schema_version"] != 1:
        raise EngineError("Engine contract schema_version must be 1")
    for field in ("runtime_id", "workload_id"):
        if not isinstance(obj.get(field), str) or not obj[field].strip():
            raise EngineError(f'{field} is required; do not mix hardware stacks or workload definitions')
    unit = obj.get("throughput_unit", "tokens/s")
    if not isinstance(unit, str) or not unit.strip():
        raise EngineError("throughput_unit must name the fixed objective unit")
    obj["throughput_unit"] = unit
    obj["workload_env"] = validate_workload_env(obj.get("workload_env", {}))
    obj["recipe"] = relative_path(obj.get("recipe", "hyperloom.engine.json"), field="recipe").as_posix()
    obj["cache_root"] = str(_absolute_path(obj.get("cache_root"), "cache_root"))
    obj["benchmark_script"] = str(_absolute_path(obj.get("benchmark_script"), "benchmark_script"))
    files = obj.get("evaluator_files", [])
    if not isinstance(files, list):
        raise EngineError("evaluator_files must be an array of absolute paths")
    obj["evaluator_files"] = sorted({str(_absolute_path(p, "evaluator_files")) for p in files})
    timeout = obj.get("build_timeout_s", 1800)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise EngineError("build_timeout_s must be finite and positive")
    obj["build_timeout_s"] = float(timeout)
    obj["reference_targets"] = validate_targets(obj.get("reference_targets", []))
    env_keys = obj.get("cache_env", list(_DEFAULT_CACHE_ENV))
    if not isinstance(env_keys, list) or not all(isinstance(k, str) and k.isidentifier() for k in env_keys):
        raise EngineError("cache_env must be an array of environment variable names")
    obj["cache_env"] = sorted(set(env_keys))
    probes = obj.get("toolchain_probes", [])
    if not isinstance(probes, list):
        raise EngineError("toolchain_probes must be an array of argv arrays")
    obj["toolchain_probes"] = [validate_argv(p, "toolchain_probes") for p in probes]
    return obj


def seal_contract(request_path: Path, *, source: Path, model: Path, destination: Path) -> dict[str, str]:
    """Freeze experiment inputs separately from the candidate's editable build recipe."""
    obj = load_request(request_path)
    source, model = source.resolve(), model.resolve()
    if not source.is_dir() or not model.exists():
        raise EngineError("Engine source and input model must exist")
    cache = Path(obj["cache_root"])
    if cache.is_relative_to(source) or cache.is_relative_to(model) or source.is_relative_to(cache) or model.is_relative_to(cache):
        raise EngineError("Engine cache must be separate from source and model")
    if model.is_relative_to(source) or source.is_relative_to(model) or destination.resolve().is_relative_to(source):
        raise EngineError("Input model and sealed contract must be outside the editable source tree")
    if not (source / obj["recipe"]).is_file():
        raise EngineError(f'Create an initial build recipe in {source / obj["recipe"]}')
    evaluator = {}
    for filename in [obj["benchmark_script"], *obj["evaluator_files"]]:
        path = Path(filename)
        if not path.is_file() or path.resolve().is_relative_to(source):
            raise EngineError(f'Evaluator must be a file outside editable source: {path}')
        evaluator[str(path)] = digest_file(path)
    sealed = {
        "schema": "hyperloom.engine-contract/1", "request": obj,
        "source_root": str(source), "model": str(model),
        "model_digest": content_digest(model, allow_input_symlinks=True),
        "evaluator_sha256": evaluator,
    }
    write_json(destination, sealed)
    return {"path": str(destination.resolve()), "sha256": digest_file(destination),
            "throughput_unit": obj["throughput_unit"], "workload_id": obj["workload_id"]}


def read_sealed(path: Path, expected_sha: str) -> dict[str, Any]:
    """Reject changed contracts/evaluators rather than accepting incomparable results."""
    if not expected_sha or digest_file(path) != expected_sha:
        raise EngineError("Engine contract digest mismatch; start a new campaign for a new contract")
    obj = read_object(path)
    if obj.get("schema") != "hyperloom.engine-contract/1":
        raise EngineError("Not a sealed engine contract")
    for name, expected in obj["evaluator_sha256"].items():
        if digest_file(Path(name)) != expected:
            raise EngineError(f'Evaluator changed after contract sealing: {name}')
    return obj


def contract_pins(record: dict[str, str]) -> dict[str, str]:
    """Export the immutable contract reference through the existing operator-env pins."""
    return {CONTRACT_ENV: record["path"], CONTRACT_SHA_ENV: record["sha256"]}


def reference_comparison(report: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    """Compare only identically named/unit metrics from this sealed workload; never gate KEEP."""
    request = contract["request"]
    if report.get("workload_id") != request["workload_id"]:
        raise EngineError("Engine report workload_id does not match the contract")
    metrics = report.get("engine_metrics") or {}
    if not isinstance(metrics, dict):
        raise EngineError("engine_metrics must be an object")
    comparisons = []
    for target in request["reference_targets"]:
        metric = metrics.get(target["metric"])
        entry = dict(target, status="unavailable")
        if isinstance(metric, dict) and metric.get("unit") == target["unit"]:
            value = metric.get("value")
            if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                entry.update(status="measured", achieved=value, fraction_of_reference=value / target["value"])
        comparisons.append(entry)
    return {"advisory_only": True, "workload_id": request["workload_id"], "metrics": comparisons}
