# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Operator contract, resume and reference-comparison regression tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hyperloom.engine.contract import (
    CONTRACT_ENV, CONTRACT_SHA_ENV, load_request, read_sealed, reference_comparison, seal_contract,
)
from hyperloom.engine.io import EngineError, digest_file
from hyperloom.engine.session import configure_engine_session, warm_engine_specialist


@pytest.fixture
def experiment(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "hyperloom.engine.json").write_text("{}")
    model = tmp_path / "weights.gguf"
    model.write_bytes(b'original model bytes')
    evaluator = tmp_path / "eval.sh"
    evaluator.write_text("#!/bin/bash\nexit 0\n")
    config = {
        "schema_version": 1, "runtime_id": "cpu-test-stack", "workload_id": "fixed-test-v1",
        "cache_root": str(tmp_path / "cache"), "benchmark_script": str(evaluator),
        "reference_targets": [{"metric": "prefill", "value": 1250, "unit": "tokens/s"}],
    }
    request = tmp_path / "request.json"
    request.write_text(json.dumps(config))
    return SimpleNamespace(source=source, model=model, evaluator=evaluator, config=config, request=request,
                           sealed=tmp_path / "session/engine/contract.json")


def seal(e):
    return seal_contract(e.request, source=e.source, model=e.model, destination=e.sealed)


def test_sealing_detects_contract_and_evaluator_mutation(experiment):
    e = experiment
    record = seal(e)
    sealed = read_sealed(e.sealed, record["sha256"])
    assert sealed["model"] == str(e.model)
    assert len(sealed["model_digest"]) == 64
    e.evaluator.write_text("exit 1")
    with pytest.raises(EngineError, match="Evaluator changed"):
        read_sealed(e.sealed, record["sha256"])
    e.sealed.write_text("{}")
    with pytest.raises(EngineError, match="digest mismatch"):
        read_sealed(e.sealed, record["sha256"])


@pytest.mark.parametrize("field,value", [
    ("recipe", "../escape.json"), ("recipe", "/absolute.json"), ("recipe", "."),
    ("build_timeout_s", float("nan")), ("build_timeout_s", -1), ("build_timeout_s", True),
    ("runtime_id", ""), ("workload_id", ""), ("toolchain_probes", ["cmake --version"]),
    ("reference_targets", [{"metric": "x", "value": 0, "unit": "t/s"}]),
    ("reference_targets", [{"metric": "x", "value": True, "unit": "t/s"}]),
    ("unknown_key", 42),
])
def test_bad_requests_fail_closed(experiment, field, value):
    e = experiment
    e.config[field] = value
    e.request.write_text(json.dumps(e.config))
    with pytest.raises(EngineError):
        load_request(e.request)


def test_evaluator_cannot_live_in_mutable_source(experiment):
    e = experiment
    e.config["benchmark_script"] = str(e.source / "score.sh")
    (e.source / "score.sh").write_text("exit 0")
    e.request.write_text(json.dumps(e.config))
    with pytest.raises(EngineError, match="outside editable source"):
        seal(e)


def test_cache_cannot_live_inside_source(experiment):
    e = experiment
    e.config["cache_root"] = str(e.source / "build")
    e.request.write_text(json.dumps(e.config))
    with pytest.raises(EngineError, match="cache must be separate"):
        seal(e)


def test_reference_is_advisory_and_unit_workload_scoped(experiment):
    e = experiment
    r = seal(e)
    contract = read_sealed(e.sealed, r["sha256"])
    report = {"workload_id": "fixed-test-v1", "engine_metrics": {"prefill": {"value": 625, "unit": "tokens/s"}}}
    result = reference_comparison(report, contract)
    assert result["advisory_only"] is True
    assert result["metrics"][0]["fraction_of_reference"] == 0.5
    report["engine_metrics"]["prefill"]["unit"] = "requests/s"
    assert reference_comparison(report, contract)["metrics"][0]["status"] == "unavailable"
    report["workload_id"] = "different-workload"
    with pytest.raises(EngineError, match="workload_id"):
        reference_comparison(report, contract)


def state_for(e):
    return SimpleNamespace(framework="custom", benchmark_backend="bypass", nodes=1, engine_contract={},
                           framework_repo_path=str(e.source), model_path=str(e.model), operator_extra_env={})


def test_session_resume_reuses_sealed_contract_and_rejects_changes(experiment, monkeypatch):
    e = experiment
    state = state_for(e)
    for key in (CONTRACT_ENV, CONTRACT_SHA_ENV, "INFERENCE_OPTIMIZER_EXTRA_ENV"):
        monkeypatch.delenv(key, raising=False)
    args = SimpleNamespace(engine_contract=str(e.request), resume_from=None)
    configure_engine_session(args, state, e.sealed.parents[1])
    assert state.operator_extra_env[CONTRACT_ENV] == str(e.sealed)
    assert state.operator_extra_env[CONTRACT_SHA_ENV] == digest_file(e.sealed)
    configure_engine_session(SimpleNamespace(engine_contract=None, resume_from="existing"), state, e.sealed.parents[1])
    e.config["runtime_id"] = "new-driver"
    e.request.write_text(json.dumps(e.config))
    with pytest.raises(EngineError, match="Cannot change an engine contract"):
        configure_engine_session(args, state, e.sealed.parents[1])


@pytest.mark.parametrize("attribute,value", [("framework", "vllm"), ("benchmark_backend", "magpie"), ("nodes", 2)])
def test_unsupported_launch_combinations_rejected(experiment, attribute, value):
    e = experiment
    state = state_for(e)
    setattr(state, attribute, value)
    with pytest.raises(EngineError, match="single node"):
        configure_engine_session(SimpleNamespace(engine_contract=str(e.request)), state, e.sealed.parents[1])


def test_specialist_uses_existing_whole_machine_lease_and_not_diffusion_mandate(experiment):
    from hyperloom.orchestrator.specialists.profile import (
        requires_gpu, specialist_lanes, uses_whole_machine_gpu_lane, holds_serving_slot,
    )
    from hyperloom.orchestrator.specialists.domains import authoring_domain_for_framework, get_domain
    from hyperloom.orchestrator.prompts.specialist_prompt_builder import SpecialistPromptInputs, build_specialist_prompts

    e = experiment
    state = state_for(e)
    state.engine_contract = seal(e)
    assert authoring_domain_for_framework("custom") == "framework_rewrite_specialist"
    assert authoring_domain_for_framework("custom", engine_mode=True) == "engine_specialist"
    assert authoring_domain_for_framework("vllm") == "serving_specialist"
    params = {"domain": "engine_specialist", "task_kind": "framework_local_explore"}
    warm_engine_specialist(params, state)
    assert params["bench"] is True and params["needs_gpu"] is True
    assert requires_gpu(params) and uses_whole_machine_gpu_lane(params) and holds_serving_slot(params)
    assert specialist_lanes(params, ["research_lane"]) == ["gpu_research_lane", "benchmark_lane"]
    system, user = build_specialist_prompts(SpecialistPromptInputs(
        task_id="engine-test", domain=get_domain("engine_specialist"), framework="custom",
        task_kind=params["task_kind"], notes=params["notes"], bench=True, allocated_gpu_ids=(0,),
    ))
    prompt = system + user
    assert "You do not benchmark." not in prompt
    assert "C/C++/HIP" in prompt
    assert "denoising" not in prompt
    assert "Coordinator independently" in prompt
    assert "1250" in prompt


def test_engine_research_does_not_acquire_gpu(experiment):
    e = experiment
    state = state_for(e)
    state.engine_contract = seal(e)
    params = {"domain": "engine_specialist", "mode": "research"}
    warm_engine_specialist(params, state)
    assert not params.get("bench") and not params.get("needs_gpu")


def test_overflowed_json_number_is_rejected(tmp_path):
    from hyperloom.engine.io import read_object

    path = tmp_path / "overflow.json"
    path.write_text("{\"value\": 1e999}")
    with pytest.raises(EngineError, match="Non-finite"):
        read_object(path)


def test_source_must_not_be_nested_in_model(experiment):
    e = experiment
    e.config["cache_root"] = str(e.source.parent.parent / "outside-cache")
    e.request.write_text(json.dumps(e.config))
    with pytest.raises(EngineError, match="outside the editable source"):
        seal_contract(e.request, source=e.source, model=e.source.parent,
                      destination=e.sealed)
