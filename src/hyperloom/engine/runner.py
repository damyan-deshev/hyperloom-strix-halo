# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Build, select and independently evaluate one native-engine candidate."""

from __future__ import annotations

import math
import time
from pathlib import Path

from hyperloom.common.env_safety import scrub_benchmark_process_env

from .artifacts import prepare_runtime, verify_runtime
from .contract import CONTRACT_ENV, CONTRACT_SHA_ENV, read_sealed, reference_comparison
from .io import EngineError, content_digest, digest_file, read_object, write_json
from .process import run_logged
from .recipe import source_identity
from .receipt import RECEIPT, begin_measurement, publish_measurement


def run_engine(env: dict[str, str], workspace: Path, *, timeout_s: float, source: Path | None = None) -> tuple[int, str | None]:
    """Native engine leg for bypass/custom and leased specialist exploration.

    The quality gate is mandatory. A source/binary/cache/reference change never
    edits the Coordinator's KEEP thresholds, policy or baseline measurement.
    """
    workspace.mkdir(parents=True, exist_ok=True)
    result_path = workspace / "inferencex_result.json"
    begin_measurement(workspace, env.get(CONTRACT_SHA_ENV, ""))
    try:
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise EngineError("Engine leg timeout must be finite and positive")
        if not env.get(CONTRACT_ENV) or not env.get(CONTRACT_SHA_ENV):
            raise EngineError("Engine leg requires both sealed contract pins")
        deadline = time.monotonic() + timeout_s
        return _evaluate(env, workspace, deadline=deadline, source=source)
    except (EngineError, OSError) as exc:
        result_path.unlink(missing_ok=True)
        (workspace / RECEIPT).unlink(missing_ok=True)
        write_json(workspace / "engine_failure.json", {"status": "failed", "reason": str(exc)})
        return 2, str(exc)


def _evaluate(env: dict[str, str], workspace: Path, *, deadline: float, source: Path | None) -> tuple[int, str | None]:
    contract_path = Path(env[CONTRACT_ENV])
    contract = read_sealed(contract_path, env.get(CONTRACT_SHA_ENV, ""))
    source = (source or Path(contract["source_root"])).resolve()
    source_before = source_identity(source)
    artifact = prepare_runtime(contract, source, env, workspace, deadline)
    request = contract["request"]
    runtime_manifest = {
        "schema": "hyperloom.engine-runtime/1", "runtime_key": artifact.key,
        "source_root": str(source), "source_digest": source_before, "contract_sha256": env[CONTRACT_SHA_ENV],
        "executable": str(artifact.executable), "runtime_sha256": digest_file(artifact.executable),
        "model": str(artifact.model), "input_model": contract["model"],
        "artifact_manifest": str(artifact.manifest), "cache_reused": artifact.reused,
    }
    write_json(workspace / "engine_runtime.json", runtime_manifest)
    bench_env = scrub_benchmark_process_env(dict(
        {**env, **request["workload_env"]}, RESULT_DIR=str(workspace), RESULT_FILENAME="inferencex_result",
        ENGINE_EXECUTABLE=str(artifact.executable), ENGINE_RUNTIME_KEY=artifact.key,
        ENGINE_RUNTIME_MANIFEST=str(workspace / "engine_runtime.json"), ENGINE_SOURCE_ROOT=str(source),
        ENGINE_BUILD_DIR=str(artifact.build_dir), ENGINE_INPUT_MODEL=contract["model"],
        ENGINE_MODEL_PATH=str(artifact.model), MODEL=str(artifact.model), MODEL_PATH=str(artifact.model),
        ENGINE_WORKLOAD_ID=request["workload_id"], PYTHONDONTWRITEBYTECODE="1",
    ))
    script = Path(request["benchmark_script"])
    code = run_logged(["bash", str(script)], cwd=workspace, env=bench_env,
                      log=workspace / "scriptable_stdout.log", deadline=deadline)
    if code:
        raise EngineError(f'Engine evaluator exited with status {code}')
    read_sealed(contract_path, env[CONTRACT_SHA_ENV])
    if content_digest(Path(contract["model"]), allow_input_symlinks=True) != contract["model_digest"]:
        raise EngineError("Evaluator or runtime modified original input model bytes")
    verify_runtime(artifact)
    if source_identity(source) != source_before:
        raise EngineError("Evaluation modified candidate source after its build")
    report = read_object(workspace / "inferencex_result.json")
    _validate_report(report, artifact.key, request["throughput_unit"])
    comparison = reference_comparison(report, contract)
    report["engine_runtime"] = runtime_manifest
    report["engine_reference"] = comparison
    report["framework"] = "custom"
    report["workload_kind"] = "scriptable"
    write_json(workspace / "engine_reference.json", comparison)
    publish_measurement(workspace, report)
    return 0, None


def _validate_report(report: dict, runtime_key: str, throughput_unit: str) -> None:
    gate = report.get("quality_gate")
    if not isinstance(gate, dict) or gate.get("passed") is not True:
        raise EngineError("Engine correctness gate must explicitly pass")
    throughput = report.get("output_throughput")
    if (isinstance(throughput, bool) or not isinstance(throughput, (int, float))
            or not math.isfinite(throughput) or throughput <= 0):
        raise EngineError("Engine output_throughput must be finite and positive")
    if not isinstance(report.get("throughput_unit"), str) or not report["throughput_unit"].strip():
        raise EngineError("Engine report must name its throughput_unit")
    if report["throughput_unit"] != throughput_unit:
        raise EngineError("Engine objective unit changed from the sealed contract")
    if report.get("engine_runtime_key") != runtime_key:
        raise EngineError("Evaluator report does not identify the selected runtime (stale/wrong binary report)")
