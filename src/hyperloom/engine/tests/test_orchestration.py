# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Cross-component tests for actual Coordinator routing, leases and report consumers."""

from __future__ import annotations

import json

import pytest
import yaml

from hyperloom.engine.contract import CONTRACT_ENV, CONTRACT_SHA_ENV, seal_contract
from hyperloom.engine.io import EngineError, read_object
from hyperloom.engine.tests.test_runtime import activate, native as native


def configure_benchmark(e, monkeypatch):
    """Seal the inputs and exercise the common YAML materializer, not a parallel fake path."""
    from hyperloom.orchestrator.actions.executors import _workload_envs as we

    request = e.root / "request.json"
    request.write_text(json.dumps(e.request))
    record = seal_contract(request, source=e.source, model=e.model, destination=e.root / "sealed.json")
    pins = {CONTRACT_ENV: record["path"], CONTRACT_SHA_ENV: record["sha256"]}
    for key in ("CUSTOM_DIR", "CUSTOM_REPO_PATH", "FRAMEWORK_REPO_PATH"):
        monkeypatch.setenv(key, str(e.source))
    monkeypatch.setenv("FRAMEWORK", "custom")
    monkeypatch.setenv("GPU_TYPE", "radeon8060s")
    monkeypatch.setenv("MODEL_PATH", str(e.model))
    monkeypatch.setenv("HYPERLOOM_BENCHMARK_BACKEND", "bypass")
    monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", str(e.root))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", json.dumps(pins))
    monkeypatch.setattr(we, "resolve_reference_launch", lambda: ("", {}, {}))
    config = e.root / "baseline.yaml"
    config.write_text(yaml.safe_dump({"benchmark": {
        "framework": "custom", "model": str(e.model), "runner_type": "radeon8060s",
        "timeout_seconds": 20, "envs": {},
    }}))
    return we, config, record


def test_materialize_build_benchmark_and_existing_measurement_consumer(native, monkeypatch):
    from hyperloom.orchestrator.actions.executors.bypass_runner import run_benchmark
    from hyperloom.orchestrator.actions.executors.benchmark_result import extract_benchmark_measurement

    e = native
    we, config, record = configure_benchmark(e, monkeypatch)
    materialized = we.materialize_config_with_envs(config, e.root / "rendered")
    config_env = yaml.safe_load(materialized.read_text())["benchmark"]["envs"]
    assert config_env[CONTRACT_SHA_ENV] == record["sha256"]
    assert run_benchmark(materialized, e.root / "benchmarks") == 0
    report_path, = (e.root / "benchmarks").glob("**/benchmark_report.json")
    report = read_object(report_path)
    measurement = extract_benchmark_measurement(report, workspace=report_path.parent)
    assert report["success"] is True
    assert measurement["valid_measurement"] is True
    assert measurement["quality_gate"]["passed"] is True
    assert measurement["output_throughput"] == 625
    assert report["engine_runtime"]["runtime_key"]
    assert report["engine_reference"]["advisory_only"] is True


@pytest.mark.parametrize("mutation", ["replace-path", "replace-sha", "unset-path", "unset-sha", "model", "source"])
def test_common_materializer_refuses_engine_retargeting(native, monkeypatch, mutation):
    e = native
    we, config, _ = configure_benchmark(e, monkeypatch)
    kwargs = {}
    if mutation == "replace-path":
        kwargs["extra_envs"] = {CONTRACT_ENV: "/another-contract.json"}
    elif mutation == "replace-sha":
        kwargs["extra_envs"] = {CONTRACT_SHA_ENV: "0" * 64}
    elif mutation == "unset-path":
        kwargs["unset_envs"] = [CONTRACT_ENV]
    elif mutation == "unset-sha":
        kwargs["unset_envs"] = [CONTRACT_SHA_ENV]
    elif mutation == "model":
        kwargs["model_path"] = str(e.root / "other-model.gguf")
    else:
        kwargs["extra_envs"] = {"CUSTOM_DIR": str(e.root / "other-source")}
    with pytest.raises(EngineError, match="(contract pin|input model|source root)"):
        we.materialize_config_with_envs(config, e.root / "rendered", **kwargs)


def test_engine_flag_seeds_persisted_state_and_resumes(native, monkeypatch):
    from hyperloom.inference_optimizer.cli.parser import _build_parser
    from hyperloom.inference_optimizer.cli.bootstrap import _seed_shared_state
    from hyperloom.orchestrator.state.shared_state import SharedState
    from hyperloom.engine.session import configure_engine_session

    e = native
    _, _, _ = configure_benchmark(e, monkeypatch)
    args = _build_parser().parse_args([
        "optimize", "--framework", "custom", "--model", str(e.model), "--max-hours", "1",
        "--framework-path", str(e.source), "--benchmark-scripts-dir", str(e.root),
        "--gpu-type", "radeon8060s", "--tp", "1", "--engine-contract", str(e.root / "request.json"),
    ])
    session = e.root / "session"
    session.mkdir()
    state = _seed_shared_state(session, args, session_id="engine-state-test")
    assert state.engine_contract["sha256"]
    restored = SharedState.load_or_init(session)
    assert restored.engine_contract == state.engine_contract
    args.engine_contract = None
    args.resume_from = str(session)
    configure_engine_session(args, restored, session)
    assert restored.operator_extra_env[CONTRACT_SHA_ENV] == state.engine_contract["sha256"]


@pytest.mark.asyncio
async def test_real_coordinator_routes_engine_and_leases_single_gpu_without_spare(native, monkeypatch):
    from hyperloom.inference_optimizer.tests.test_framework_whole_machine_gpu import _build_coord, _GpuProbe
    from hyperloom.inference_optimizer.tests._dispatch_helpers import pump_until_settled

    e = native
    request = e.root / "request.json"
    request.write_text(json.dumps(e.request))
    record = seal_contract(request, source=e.source, model=e.model, destination=e.root / "sealed.json")
    coord = _build_coord(e.root / "coord", monkeypatch, gpu_specialist_capacity=0, visible_devices="0", tp=1)
    state = coord.shared_state
    state.framework = "custom"
    state.engine_contract = record
    state.framework_repo_path = str(e.source)
    state.model_path = str(e.model)
    probe = _GpuProbe()
    coord.sub.register_executor("specialist", probe)
    task_id = await coord.phase_framework._enqueue_framework_agent_local_explore_specialist({})
    task = await coord.tasks.get(task_id)
    assert task.params["domain"] == "engine_specialist"
    assert task.params["task_kind"] == "engine_authoring"
    assert task.params["bench"] is True and task.params["needs_gpu"] is True
    assert coord.gpu_specialist_pool.capacity == 0
    assert coord.framework_gpu_pool.capacity == 1
    await pump_until_settled(coord)
    assert probe.gpu_ids_by_task[task_id] == [0]
    assert not await coord.tasks.queued()


def test_interrupted_unverified_engine_json_is_not_salvaged(native, monkeypatch):
    from hyperloom.engine.receipt import begin_measurement
    from hyperloom.orchestrator.actions.executors.benchmark_result import extract_benchmark_measurement

    e = native
    workspace = e.root / "interrupted"
    workspace.mkdir()
    begin_measurement(workspace, "a" * 64)
    raw = {"output_throughput": 99999, "completed": 100, "workload_kind": "scriptable",
           "quality_gate": {"passed": True}, "framework": "custom"}
    # Looks like a successful benchmark, but the runner was killed before validation.
    (workspace / "inferencex_result.json").write_text(json.dumps(raw))
    external = e.root / "leaked.json"
    external.write_text(json.dumps(raw))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_RESCUE_PATHS", str(external))
    measurement = extract_benchmark_measurement(None, workspace=workspace)
    assert measurement["valid_measurement"] is False
    assert measurement["raw_result_path"] is None
    assert "engine_validation_incomplete" in measurement["nonfatal_warnings"][0]


def test_changing_result_after_validation_invalidates_existing_consumer(native):
    from hyperloom.orchestrator.actions.executors.benchmark_result import extract_benchmark_measurement
    from hyperloom.orchestrator.actions.executors.bypass_report import build_report

    code, error, raw, workspace = activate(native)
    assert code == 0, error
    report = build_report(raw, framework="custom", model=str(native.model), success=True,
                          workspace_dir=str(workspace), execution_time=1, errors=[])
    assert extract_benchmark_measurement(report, workspace=workspace)["valid_measurement"] is True
    raw["output_throughput"] *= 100
    (workspace / "inferencex_result.json").write_text(json.dumps(raw))
    measurement = extract_benchmark_measurement(report, workspace=workspace)
    assert measurement["valid_measurement"] is False
    assert "changed after validation" in measurement["nonfatal_warnings"][0]


def test_native_units_and_mode_are_visible_without_invented_latency(native):
    from hyperloom.orchestrator.state.shared_state import SharedState
    from hyperloom.engine.display import format_metric
    from hyperloom.inference_optimizer.roofline_ceiling import compute_roofline_breakdown_from_state

    e = native
    request = e.root / "request.json"
    request.write_text(json.dumps(e.request))
    record = seal_contract(request, source=e.source, model=e.model, destination=e.root / "sealed.json")
    state = SharedState(framework="custom", engine_contract=record)
    state.baseline_tput = 625
    state.current_best = {"tput": 700, "action": "integrate_patch"}
    state._backfill_scriptable_latency()
    assert "e2el_mean_ms" not in state.current_best
    assert state._scriptable_latency_roofline("custom", 700, "") == (0.0, 0.0)
    assert state._roofline_throughput_unit() == "tokens/s"
    assert compute_roofline_breakdown_from_state(state).peak_tok_per_sec == 0
    assert "native_engine_mode=true" in state.to_prompt_summary()
    assert "625.0 tokens/s" in state.to_mission_summary()
    assert "700.0 tokens/s" in state.to_mission_summary()
    assert format_metric("custom", 2) == "500.0 ms"  # Non-engine display is unchanged.


def test_engine_author_status_is_not_diffusion_reciprocal_latency(native):
    from hyperloom.orchestrator.specialists.domains import get_domain
    from hyperloom.orchestrator.prompts.specialist_prompt_builder import SpecialistPromptInputs, build_specialist_prompts

    _, prompt = build_specialist_prompts(SpecialistPromptInputs(
        task_id="native-metric", domain=get_domain("engine_specialist"), framework="custom",
        baseline_tput=625, current_tput=700, bench=True, allocated_gpu_ids=(0,),
    ))
    assert "625.0 (objective units" in prompt
    assert "700.0 (objective units" in prompt
    assert "- baseline: 1.6 ms" not in prompt
