# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Build, prepare, validate and benchmark one independently owned engine candidate."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from hyperloom.common.env_safety import build_benchmark_env

from . import artifacts
from .contract import (
    CONTRACT_ENV, STAGES, EngineContractError, digest, load_contract, number, qualify_measurement, read_json, reference_evidence,
)
from .process import run_stage


def _resolve_paths(contract_path: Path, source: Path, model: Path, workspace: Path) -> tuple[Path, Path, Path, Path]:
    paths = contract_path.resolve(strict=True), source.resolve(strict=True), model.resolve(strict=True), workspace.resolve()
    contract_path, source, model, workspace = paths
    if not source.is_dir():
        raise EngineContractError("engine source must be a git source directory")
    if workspace == source or workspace.is_relative_to(source) or source.is_relative_to(workspace):
        raise EngineContractError("candidate workspace and mutable source must be disjoint")
    if contract_path.is_relative_to(source) or model.is_relative_to(source) or source.is_relative_to(model):
        raise EngineContractError("contract and original model must be outside mutable source")
    if workspace == model or workspace.is_relative_to(model) or model.is_relative_to(workspace):
        raise EngineContractError("candidate workspace and original model must be disjoint")
    return paths


def _substitutions(contract_path: Path, source: Path, model: Path, candidate: Path) -> dict[str, str]:
    return {"contract": str(contract_path), "source": str(source), "model": str(model),
            "candidate": str(candidate), "candidate_id": candidate.name,
            "build": str(candidate / "build"), "derived": str(candidate / "derived"),
            "profile_dir": str(candidate / "profile"),
            "validation": str(candidate / "validation.json"), "result": str(candidate / "measurement.json")}


def _stage_env(base: dict[str, str], substitutions: dict[str, str]) -> dict[str, str]:
    scoped = {f"ENGINE_{key.upper()}": value for key, value in substitutions.items()}
    scoped.update({CONTRACT_ENV: substitutions["contract"], "MODEL": substitutions["model"],
                   "MODEL_PATH": substitutions["model"], "RESULT_DIR": substitutions["candidate"],
                   "RESULT_FILENAME": "measurement"})
    return build_benchmark_env({}, base, scoped)


def _inputs(contract: dict[str, Any], source: Path, model: Path, session: Path, deadline: float) -> dict[str, Any]:
    origin = artifacts.inventory(source, source=True, deadline=deadline)
    if not origin["files"]:
        raise EngineContractError("source tree contains no files")
    model_record = artifacts.inventory(model, allow_external_links=True, deadline=deadline)
    if not model_record["files"]:
        raise EngineContractError("original model contains no files")
    harness = artifacts.harness_inventory(contract["harness_files"], source, deadline=deadline)
    artifacts.seal_inputs(session, digest(contract), model_record, harness)
    return {"source": origin, "model": model_record, "harness": harness}


def _stable_inputs(inputs: dict[str, Any]) -> None:
    artifacts.assert_stable(inputs["source"])
    artifacts.assert_stable(inputs["model"])
    artifacts.assert_harness_stable(inputs["harness"])


def _run(contract_path: Path, contract: dict[str, Any], *, source: Path, model: Path, candidate: Path,
         env: dict[str, str], deadline: float) -> dict[str, Any]:
    substitutions = _substitutions(contract_path, source, model, candidate)
    profiling = env.get("PROFILE", "").strip().lower() in ("1", "true", "yes")
    requested_profile = env.get("ENGINE_PROFILE_DIR") or env.get("SGLANG_TORCH_PROFILER_DIR")
    if profiling and requested_profile:
        profile_dir = Path(requested_profile).resolve()
        if profile_dir.is_relative_to(source) or profile_dir.is_relative_to(model):
            raise EngineContractError("profile output must be outside source and original model")
        profile_dir.mkdir(parents=True, exist_ok=True)
        substitutions["profile_dir"] = str(profile_dir)
    for name in ("build", "derived", "profile"):
        (candidate / name).mkdir()
    artifacts.write_json(candidate / "stages.json", {"stage": "fingerprint", "status": "running"})
    inputs = _inputs(contract, source, model, contract_path.parent, deadline)
    environment = _stage_env(env, substitutions)
    stages = []
    runtime: dict[str, Any] = {}
    derived: dict[str, Any] = {}
    validated_file: dict[str, Any] = {}
    measured_file: dict[str, Any] = {}
    for stage in STAGES:
        if stage not in contract["commands"] or (stage == "profile" and not profiling):
            continue
        if load_contract(contract_path) != contract:
            raise EngineContractError("sealed contract changed during candidate execution")
        _stable_inputs(inputs)
        stages.append(run_stage(stage, contract["commands"][stage], substitutions=substitutions,
                                env=environment, source=source, candidate=candidate, deadline=deadline))
        artifacts.write_json(candidate / "stages.json", {"stages": stages})
        if stage == "build":
            runtime = artifacts.runtime_inventory(candidate / "build", contract["runtime_files"], deadline=deadline)
        if stage in ("build", "prepare"):
            derived = artifacts.inventory(candidate / "derived", deadline=deadline)
        if stage == "validate":
            validation = read_json(candidate / "validation.json")
            if validation.get("passed") is not True or validation.get("candidate_id") != candidate.name:
                raise EngineContractError("external validator did not qualify this candidate identity")
            validated_file = artifacts.file_record(candidate / "validation.json")
        if stage == "benchmark":
            measured_file = artifacts.file_record(candidate / "measurement.json")
    _stable_inputs(inputs)
    artifacts.assert_stable(runtime)
    artifacts.assert_stable(derived)
    if load_contract(contract_path) != contract:
        raise EngineContractError("sealed contract changed during candidate execution")
    if artifacts.stamp(candidate / "validation.json") != validated_file["stamp"]:
        raise EngineContractError("benchmark changed the independently written validation result")
    if artifacts.stamp(candidate / "measurement.json") != measured_file["stamp"]:
        raise EngineContractError("profile stage changed the independently measured benchmark result")
    if time.monotonic() >= deadline:
        raise EngineContractError("candidate wall budget exhausted during provenance checks")
    measurement = read_json(candidate / "measurement.json")
    validation = read_json(candidate / "validation.json")
    if measurement.get("candidate_id") != candidate.name or validation.get("candidate_id") != candidate.name:
        raise EngineContractError("measurement/validation is for a different candidate")
    objective = qualify_measurement(contract, validation, measurement)
    manifest = {"version": 1, "candidate_id": candidate.name, "state": "qualified", "contract_sha256": digest(contract),
                "workload_id": contract["workload_id"], **inputs, "runtime": runtime, "derived": derived,
                "validation": validation, "measurement": measurement, "stages": stages,
                "objective": objective, "environment_sha256": digest(environment),
                "reference": reference_evidence(contract, objective)}
    artifacts.write_json(candidate / "candidate.json", manifest)
    receipt = {"manifest_path": str(candidate / "candidate.json"),
               "sha256": artifacts.file_hash(candidate / "candidate.json"), "candidate_id": candidate.name}
    return {**measurement, "framework": "custom", "workload_kind": "scriptable", "output_throughput": objective,
            "quality_gate": {"passed": True, "external_validation": True, "fixed_constraints": True},
            "engine_candidate": receipt, "engine_reference": manifest["reference"],
            "engine_profile": {"requested": profiling, "configured": "profile" in contract["commands"],
                               "command_succeeded": profiling and "profile" in contract["commands"],
                               "output_present": profiling and "profile" in contract["commands"]
                               and any(p.is_file() for p in Path(substitutions["profile_dir"]).rglob("*")),
                               "directory": substitutions["profile_dir"]}}


def run_candidate(*, contract_path: Path, source: Path, model: Path, workspace: Path,
                  timeout_s: float, env: dict[str, str] | None = None) -> tuple[int, str | None]:
    """Run the fixed contract, with a fresh build and fail-closed output every time.

    Hashing, compilation and preparation consume the wall budget but are not the
    reported objective. The external benchmark owns timed workload measurement.
    """
    contract_path, source, model, workspace = _resolve_paths(contract_path, source, model, workspace)
    contract = load_contract(contract_path)
    workspace.mkdir(parents=True, exist_ok=True)
    output = workspace / "inferencex_result.json"
    artifacts.write_json(output, {"framework": "custom", "status": "running", "quality_gate": {"passed": False}})
    candidate = workspace / "engine_candidates" / uuid.uuid4().hex
    candidate.mkdir(parents=True)
    deadline = time.monotonic() + number(timeout_s, "timeout_s", positive=True)
    try:
        result = _run(contract_path, contract, source=source, model=model, candidate=candidate,
                      env=env if env is not None else dict(os.environ), deadline=deadline)
        artifacts.write_json(output, result)
        return 0, None
    except (EngineContractError, OSError, subprocess.SubprocessError) as exc:
        message = str(exc)
        failure = {"framework": "custom", "status": "failed", "quality_gate": {"passed": False},
                   "error": message, "candidate_id": candidate.name}
        artifacts.write_json(candidate / "failure.json", failure)
        artifacts.write_json(output, failure)
        return 1, message


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=3600)
    args = parser.parse_args()
    rc, error = run_candidate(contract_path=args.contract, source=args.source, model=args.model,
                              workspace=args.workspace, timeout_s=args.timeout_s)
    if error:
        print(error)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
