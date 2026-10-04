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

from . import artifacts, evidence, execution, history, qualification, snapshot
from .contract import (
    STAGES,
    EngineContractError,
    digest,
    load_contract,
    number,
    qualify_measurement,
    read_json,
    reference_evidence,
)
from .process import run_stage


def _resolve_paths(contract_path: Path, source: Path, model: Path, workspace: Path) -> tuple[Path, Path, Path, Path]:
    paths = (
        contract_path.resolve(strict=True),
        source.resolve(strict=True),
        model.resolve(strict=True),
        workspace.resolve(),
    )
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


def _baseline(session: Path, contract: dict[str, Any]) -> dict[str, Any] | None:
    path = session / "engine_active.json"
    if not path.exists():
        path = session / "engine_baseline.json"
    if not path.exists():
        return None
    receipt = read_json(path)["receipt"]
    return artifacts.load_receipt(receipt, session=session, contract_hash=digest(contract))


def _execute_stages(
    contract_path: Path,
    contract: dict[str, Any],
    *,
    inputs: dict[str, Any],
    source: Path,
    candidate: Path,
    substitutions: dict[str, str],
    env: dict[str, str],
    deadline: float,
    profiling: bool,
    baseline: dict[str, Any] | None,
    host: dict[str, Any],
) -> dict[str, Any]:
    records: dict[str, Any] = {"stages": []}
    for stage in STAGES:
        if stage not in contract["commands"] or (stage == "profile" and not profiling):
            continue
        if load_contract(contract_path) != contract:
            raise EngineContractError("sealed contract changed during candidate execution")
        _stable_inputs(inputs)
        scoped = execution.for_stage(substitutions, stage)
        history.record(candidate, {"stage": stage, "status": "running"})
        result = run_stage(
            stage,
            contract["commands"][stage],
            substitutions=scoped,
            env=execution.environment(env, scoped),
            source=source,
            candidate=candidate,
            deadline=deadline,
        )
        for key in ("stdout", "stderr"):
            result[key + "_sha256"] = artifacts.file_hash(Path(result[key]))
        records["stages"].append(result)
        artifacts.write_json(candidate / "stages.json", {"stages": records["stages"]})
        history.record(candidate, result)
        if stage == "qualify":
            records["machine"] = qualification.qualify_device(candidate, contract["qualification"], host)
            records["qualification_file"] = artifacts.file_record(candidate / "qualification.json")
            if baseline and baseline["machine"]["identity_sha256"] != records["machine"]["identity_sha256"]:
                raise EngineContractError("machine/toolchain identity changed from the matched baseline")
        if stage == "build":
            records["runtime"] = artifacts.runtime_inventory(
                candidate / "build", contract["runtime_files"], deadline=deadline
            )
        if stage in ("build", "prepare"):
            records["derived"] = artifacts.inventory(candidate / "derived", deadline=deadline)
        if stage in ("validate", "benchmark", "confirm"):
            name = {"validate": "validation", "benchmark": "measurement", "confirm": "confirmation"}[stage]
            path = candidate / f"{name}.json"
            document = read_json(path)
            if document.get("candidate_id") != candidate.name and stage != "validate":
                raise EngineContractError("measurement is for a different candidate")
            if document.get("candidate_id") != candidate.name or (
                stage == "validate" and document.get("passed") is not True
            ):
                raise EngineContractError("external validator did not qualify this candidate identity")
            records[name] = document
            records[name + "_file"] = artifacts.file_record(path)
            if stage == "validate" and contract["version"] == 2:
                evidence.validate_numerics(contract["qualification"], document)
        if stage == "profile":
            profile_dir = Path(substitutions["profile_dir"])
            records["profile"] = (
                qualification.qualify_profile(profile_dir)
                if contract["version"] == 2
                else {"level": "v1_unvalidated_output"}
            )
            records["profile_files"] = artifacts.inventory(profile_dir)
            if profile_dir != candidate / "profile":
                snapshot.copy_inventory(records["profile_files"], candidate / "profile")
                artifacts.assert_stable(records["profile_files"])
                records["profile_files"] = artifacts.inventory(candidate / "profile")
    return records


def _run(
    contract_path: Path,
    contract: dict[str, Any],
    *,
    source: Path,
    model: Path,
    candidate: Path,
    env: dict[str, str],
    deadline: float,
) -> dict[str, Any]:
    substitutions = execution.substitutions(contract_path, source, model, candidate)
    profiling = env.get("PROFILE", "").strip().lower() in ("1", "true", "yes")
    requested_profile = env.get("ENGINE_PROFILE_DIR") or env.get("SGLANG_TORCH_PROFILER_DIR")
    if profiling and requested_profile:
        profile_dir = Path(requested_profile).resolve() / candidate.name
        if profile_dir.is_relative_to(source) or profile_dir.is_relative_to(model):
            raise EngineContractError("profile output must be outside source and original model")
        profile_dir.mkdir(parents=True, exist_ok=True)
        substitutions["profile_dir"] = str(profile_dir)
    for name in ("build", "derived", "profile", "qualification"):
        (candidate / name).mkdir()
    artifacts.write_json(candidate / "stages.json", {"stage": "fingerprint", "status": "running"})
    inputs = _inputs(contract, source, model, contract_path.parent, deadline)
    artifacts.write_json(candidate / "inputs.json", inputs)
    preserved = snapshot.preserve(candidate, inputs, contract_path, deadline=deadline)
    host = qualification.observe_host()
    artifacts.write_json(candidate / "host.json", host)
    baseline = _baseline(contract_path.parent, contract)
    selected_env = {
        name: execution.environment(env, substitutions).get(name)
        for name in contract.get("qualification", {}).get("environment_keys", [])
    }
    artifacts.write_json(candidate / "launch_environment.json", selected_env)
    substitutions.update(
        {
            "baseline_id": baseline["candidate_id"] if baseline else candidate.name,
            "baseline_build": baseline["runtime"]["root"] if baseline else substitutions["build"],
            "baseline_derived": baseline["derived"]["root"] if baseline else substitutions["derived"],
            "baseline_env_file": str(candidate / "baseline_environment.json"),
        }
    )
    artifacts.write_json(
        candidate / "baseline_environment.json", baseline.get("launch_environment", {}) if baseline else selected_env
    )
    records = _execute_stages(
        contract_path,
        contract,
        inputs=inputs,
        source=source,
        candidate=candidate,
        substitutions=substitutions,
        env=env,
        deadline=deadline,
        profiling=profiling,
        baseline=baseline,
        host=host,
    )
    _stable_inputs(inputs)
    for key in ("runtime", "derived", "profile_files"):
        if key in records:
            artifacts.assert_stable(records[key])
    if records.get("machine", {}).get("raw"):
        artifacts.assert_stable(records["machine"]["raw"])
    if baseline:
        artifacts.assert_stable(baseline["runtime"])
        artifacts.assert_stable(baseline["derived"])
    if load_contract(contract_path) != contract:
        raise EngineContractError("sealed contract changed during candidate execution")
    if artifacts.stamp(candidate / "validation.json") != records["validation_file"]["stamp"]:
        raise EngineContractError("benchmark changed the independently written validation result")
    if artifacts.stamp(candidate / "measurement.json") != records["measurement_file"]["stamp"]:
        raise EngineContractError("profile stage changed the independently measured benchmark result")
    for key in ("confirmation", "qualification"):
        if key + "_file" in records and artifacts.stamp(candidate / f"{key}.json") != records[key + "_file"]["stamp"]:
            raise EngineContractError(f"later stage changed independently written {key}")
    if time.monotonic() >= deadline:
        raise EngineContractError("candidate wall budget exhausted during provenance checks")
    measurement = records.get("confirmation", records["measurement"])
    validation = records["validation"]
    if measurement.get("candidate_id") != candidate.name or validation.get("candidate_id") != candidate.name:
        raise EngineContractError("measurement/validation is for a different candidate")
    objective = qualify_measurement(contract, validation, measurement)
    performance: dict[str, Any] = {}
    if contract["version"] == 2:
        kwargs = {"objective": contract["objective"]["metric"], "baseline_id": substitutions["baseline_id"]}
        exploration = evidence.assess(contract["qualification"], records["measurement"], phase="benchmark", **kwargs)
        confirmation = evidence.assess(contract["qualification"], measurement, phase="confirm", **kwargs)
        performance = evidence.confirmed(exploration, confirmation, baseline_exists=baseline is not None)
    manifest = {
        "version": 1,
        "candidate_id": candidate.name,
        "state": "qualified",
        "contract_sha256": digest(contract),
        "workload_id": contract["workload_id"],
        **inputs,
        "runtime": records["runtime"],
        "derived": records["derived"],
        "validation": validation,
        "measurement": measurement,
        "stages": records["stages"],
        "exploration": records["measurement"],
        "performance": performance,
        "snapshot": preserved,
        "machine": records.get("machine", {"level": "host_observation_only", "host": host}),
        "profile": records.get("profile", {}),
        "profile_files": records.get("profile_files", {}),
        "objective": objective,
        "environment_sha256": digest(execution.environment(env, substitutions)),
        "launch_environment": selected_env,
        "reference": reference_evidence(contract, objective),
    }
    history.record(candidate, {"status": "qualified", "objective": objective})
    manifest["evidence"] = artifacts.candidate_evidence(candidate, deadline=deadline)
    artifacts.write_json(candidate / "candidate.json", manifest)
    receipt = {
        "manifest_path": str(candidate / "candidate.json"),
        "sha256": artifacts.file_hash(candidate / "candidate.json"),
        "candidate_id": candidate.name,
    }
    if baseline is None:
        artifacts.write_json(
            contract_path.parent / "engine_baseline.json", {"version": 1, "decision": "baseline", "receipt": receipt}
        )
    return {
        **measurement,
        "framework": "custom",
        "workload_kind": "scriptable",
        "output_throughput": objective,
        "quality_gate": {"passed": True, "external_validation": True, "fixed_constraints": True},
        "engine_candidate": receipt,
        "engine_reference": manifest["reference"],
        "engine_performance": performance,
        "engine_machine": manifest["machine"],
        "engine_profile_evidence": manifest["profile"],
        "engine_profile": {
            "requested": profiling,
            "configured": "profile" in contract["commands"],
            "command_succeeded": profiling and "profile" in contract["commands"],
            "output_present": profiling
            and "profile" in contract["commands"]
            and any(p.is_file() for p in Path(substitutions["profile_dir"]).rglob("*")),
            "directory": substitutions["profile_dir"],
        },
    }


def run_candidate(
    *,
    contract_path: Path,
    source: Path,
    model: Path,
    workspace: Path,
    timeout_s: float,
    env: dict[str, str] | None = None,
) -> tuple[int, str | None]:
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
    history.record(
        candidate,
        {
            "status": "started",
            "contract_sha256": digest(contract),
            "source": str(source),
            "model": str(model),
            "hypothesis": (env or {}).get("ENGINE_HYPOTHESIS", ""),
        },
    )
    deadline = time.monotonic() + number(timeout_s, "timeout_s", positive=True)
    try:
        result = _run(
            contract_path,
            contract,
            source=source,
            model=model,
            candidate=candidate,
            env=env if env is not None else dict(os.environ),
            deadline=deadline,
        )
        artifacts.write_json(output, result)
        return 0, None
    except (EngineContractError, OSError, subprocess.SubprocessError) as exc:
        message = str(exc)
        failure = {
            "framework": "custom",
            "status": "failed",
            "quality_gate": {"passed": False},
            "error": message,
            "candidate_id": candidate.name,
        }
        history.record(candidate, {"status": "failed", "error": message})
        failure["evidence"] = artifacts.candidate_evidence(candidate)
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
    rc, error = run_candidate(
        contract_path=args.contract,
        source=args.source,
        model=args.model,
        workspace=args.workspace,
        timeout_s=args.timeout_s,
    )
    if error:
        print(error)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
