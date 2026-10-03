# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Native-engine opt-in, fixed measurement contract and existing GPU lane reuse."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.engine.contract import (
    CONTRACT_ENV, EngineContractError, qualify_measurement, reference_evidence, validate_contract,
)
from hyperloom.inference_optimizer.engine.session import bind_session, prepare_launch, restore_session
from hyperloom.orchestrator.specialists.domains import authoring_domain_for_framework, get_domain
from hyperloom.orchestrator.state.shared_state import SharedState


@pytest.fixture(autouse=True)
def isolate_engine_environment(monkeypatch):
    monkeypatch.setenv(CONTRACT_ENV, "")


def engine_contract():
    return {
        "version": 1, "workload_id": "toy-fixed",
        "objective": {"metric": "prefill_tps", "unit": "tok/s"},
        "commands": {s: {"argv": ["true"], "timeout_s": 10} for s in ("build", "validate", "benchmark")},
        "runtime_files": ["bin/engine"], "harness_files": ["/opt/harness/validate.py", "/opt/harness/bench.py"], "constraints": {"decode_tps": {"min": 2}},
        "reference": {"label": "comparable reference", "value": 100, "unit": "tok/s", "workload_id": "toy-fixed"},
    }


def test_contract_and_reference_are_not_a_keep_requirement():
    c = validate_contract(engine_contract())
    objective = qualify_measurement(c, {"passed": True}, {
        "workload_id": "toy-fixed", "throughput_unit": "tok/s", "prefill_tps": 10, "decode_tps": 2,
    })
    assert objective == 10
    assert reference_evidence(c, objective)["fraction_of_reference"] == .1
    assert reference_evidence(c, objective)["advisory_only"] is True


@pytest.mark.parametrize("value", [True, "10", float("nan"), float("inf"), -1, 0, 10 ** 1000])
def test_invalid_objective_fails_closed(value):
    with pytest.raises(EngineContractError):
        qualify_measurement(engine_contract(), {"passed": True}, {
            "workload_id": "toy-fixed", "throughput_unit": "tok/s", "prefill_tps": value, "decode_tps": 2,
        })


@pytest.mark.parametrize("patch", [{"passed": False}, {}, {"passed": "true"}, {"passed": 1}])
def test_validator_must_pass_explicitly(patch):
    with pytest.raises(EngineContractError, match="external validation"):
        qualify_measurement(engine_contract(), patch, {})


@pytest.mark.parametrize("path", ["/tmp/out", "../out", "bin/../../out", "bin/./out", "bin\\out"])
def test_runtime_files_are_contained(path):
    c = engine_contract()
    c["runtime_files"] = [path]
    with pytest.raises(EngineContractError):
        validate_contract(c)


def test_reference_workload_and_units_cannot_drift():
    c = engine_contract()
    c["reference"]["workload_id"] = "cold-vs-warm"
    with pytest.raises(EngineContractError):
        validate_contract(c)


def test_contract_state_roundtrip_and_resume(tmp_path, monkeypatch):
    monkeypatch.delenv(CONTRACT_ENV, raising=False)
    state = SharedState(session_id="engine", framework="custom", tp=1)
    state.engine_contract = engine_contract()
    state.framework_repo_path = str(tmp_path / "source")
    session = tmp_path / "session"
    bind_session(state, session)
    state.save(session)
    restored = SharedState.load_or_init(session)
    assert restored.engine_contract == state.engine_contract
    original = tmp_path / "operator.json"
    original.write_text(json.dumps(engine_contract()))
    args = SimpleNamespace(engine_contract=str(original), nodes=1, tp=1)
    restore_session(args, restored, session)
    monkeypatch.setenv(CONTRACT_ENV, str(original))
    bind_session(restored, session)
    assert os.environ[CONTRACT_ENV] == str(session / "engine_contract.json")
    c = engine_contract()
    c["constraints"]["decode_tps"]["min"] = 0
    original.write_text(json.dumps(c))
    with pytest.raises(EngineContractError, match="differs"):
        restore_session(args, restored, session)


def test_seal_is_not_allowed_in_mutable_source(tmp_path):
    state = SharedState(session_id="engine", framework="custom", tp=1)
    state.engine_contract = engine_contract()
    state.framework_repo_path = str(tmp_path)
    with pytest.raises(EngineContractError, match="outside"):
        bind_session(state, tmp_path / "session")


def test_opt_in_does_not_change_other_domains():
    assert authoring_domain_for_framework("custom", engine=True) == "engine_specialist"
    assert authoring_domain_for_framework("custom") == "framework_rewrite_specialist"
    assert authoring_domain_for_framework("vllm") == "serving_specialist"
    assert get_domain("engine_specialist").kb_anchor == "framework"


@pytest.mark.parametrize("framework,tp,nodes", [("vllm", 1, 1), ("custom", 2, 1), ("custom", 1, 2)])
def test_unsupported_campaign_shape_rejected(tmp_path, monkeypatch, framework, tp, nodes):
    monkeypatch.delenv(CONTRACT_ENV, raising=False)
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(engine_contract()))
    with pytest.raises(EngineContractError):
        prepare_launch(SimpleNamespace(engine_contract=str(path), tp=tp, nodes=nodes), framework)


@pytest.mark.asyncio
async def test_engine_authoring_uses_existing_single_gpu_benchmark_lane(tmp_path, monkeypatch):
    from .test_framework_whole_machine_gpu import _build_coord, _GpuProbe
    from ._dispatch_helpers import pump_until_settled
    from hyperloom.orchestrator.specialists.profile import specialist_lanes

    coord = _build_coord(tmp_path, monkeypatch, gpu_specialist_capacity=0, visible_devices="0", tp=1)
    coord.shared_state.framework = "custom"
    coord.shared_state.engine_contract = engine_contract()
    assert coord.phase_framework._authoring_specialist_domain() == "engine_specialist"
    params = {"domain": "engine_specialist", "mode": "patch", "task_kind": "framework_authoring",
              "gap_canonical_id": "gap.framework.engine", "source": "coordinator_internal",
              "framework_agent_authoring": True}
    await coord._warm_specialist_params(params)
    assert params["bench"] is True
    assert params["needs_gpu"] is True
    assert params["engine_contract"] == engine_contract()
    lanes = specialist_lanes(params, ["research_lane"])
    assert "gpu_research_lane" in lanes and "benchmark_lane" in lanes
    probe = _GpuProbe()
    coord.sub.register_executor("specialist", probe)
    await coord.tasks.create_or_return_existing(
        kind="specialist", params=params, idempotency_key="engine-one-gpu", requires_lanes=lanes, lease_ttl_sec=3600,
    )
    await pump_until_settled(coord)
    assert list(probe.gpu_ids_by_task.values()) == [[0]]
    assert not await coord.tasks.queued()


def test_engine_prompt_has_native_mandate_and_private_runner_not_diffusion_brief(tmp_path):
    from hyperloom.orchestrator.prompts.specialist_prompt_builder import SpecialistPromptInputs, build_specialist_prompts

    source = tmp_path / "source with spaces"
    prompt = "\n".join(build_specialist_prompts(SpecialistPromptInputs(
        task_id="engine-prompt", domain=get_domain("engine_specialist"),
        framework="custom", engine_contract=engine_contract(),
        engine_contract_path=str(tmp_path / "session" / "engine_contract.json"),
        engine_model_path=str(tmp_path / "model"), workspace_path=str(source),
        allocated_gpu_ids=(0,), bench=True, mode="patch", task_kind="framework_local_explore",
        baseline_tput=10, current_tput=15,
    )))
    assert "whole native inference engine" in prompt
    assert "hyperloom.inference_optimizer.engine.runner" in prompt
    assert "15.000 tok/s" in prompt
    assert "Reference target (advisory only)" in prompt
    assert "'/" in prompt and "source with spaces'" in prompt
    assert "Do NOT benchmark" not in prompt
    assert "native inference engine" in prompt
