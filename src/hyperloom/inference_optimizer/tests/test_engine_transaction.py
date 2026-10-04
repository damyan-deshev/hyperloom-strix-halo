# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Native candidate receipts through the real source apply/KEEP/REVERT executor."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from .test_engine_runtime import C_SOURCE, execute, result, toy  # noqa: F401 -- shared real compiler fixture
from hyperloom.inference_optimizer.engine import transaction
from hyperloom.inference_optimizer.engine.artifacts import read_json, write_json
from hyperloom.inference_optimizer.engine.contract import EngineContractError
from hyperloom.orchestrator.actions.executors.integrate_patch import IntegratePatchExecutor


def test_reference_receipt_binds_source_and_exact_objective(toy):
    assert execute(toy)[0] == 0
    bench = {"status": "succeeded", "workspace": str(toy["workspace"]), "output_throughput": 10}
    kwargs = {"contract": toy["contract"], "session": toy["session"], "source": toy["source"], "model": toy["model"]}
    receipt = transaction.verify_benchmark(bench, **kwargs)
    assert bench["engine_candidate"] == receipt
    bench["output_throughput"] = 999
    with pytest.raises(EngineContractError, match="not the qualified"):
        transaction.verify_benchmark(bench, **kwargs)
    bench["output_throughput"] = 10
    (toy["source"] / "engine.c").write_text(C_SOURCE + "\n")
    with pytest.raises(EngineContractError, match="source changed"):
        transaction.verify_benchmark(bench, **kwargs)


def test_receipt_cannot_be_reused_in_another_benchmark_workspace(toy):
    assert execute(toy)[0] == 0
    elsewhere = toy["session"] / "another-benchmark"
    elsewhere.mkdir()
    write_json(elsewhere / "inferencex_result.json", result(toy))
    bench = {"status": "succeeded", "workspace": str(elsewhere), "output_throughput": 10}
    with pytest.raises(EngineContractError, match="another benchmark"):
        transaction.verify_benchmark(bench, contract=toy["contract"], session=toy["session"],
                                     source=toy["source"], model=toy["model"])


def test_export_failure_keeps_a_replayable_obligation(toy, monkeypatch):
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    original = transaction.complete_export
    with monkeypatch.context() as scoped:
        scoped.setattr(transaction, "complete_export", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk busy")))
        with pytest.raises(OSError):
            transaction.settle_attempt(session=toy["session"], contract=toy["contract"], receipt=receipt,
                                       status="kept", task_id="one", source_commit="accepted-source")
    assert transaction.complete_export is original
    assert (toy["session"] / transaction.PENDING_EXPORT).is_file()
    recovered = transaction.recover_export(toy["session"], toy["contract"])
    assert recovered["source_commit"] == "accepted-source"
    assert read_json(toy["session"] / "engine_active.json")["receipt"] == receipt
    assert transaction.recover_export(toy["session"], toy["contract"]) is None


def test_control_contract_cannot_be_overridden_by_a_variant():
    from hyperloom.common.env_safety import is_allowed_external_env_key, is_allowed_variant_env_key
    assert not is_allowed_variant_env_key("HYPERLOOM_ENGINE_CONTRACT")
    assert not is_allowed_external_env_key("hyperloom_engine_contract")
    assert is_allowed_variant_env_key("MY_ENGINE_PREFILL_CHUNK")


def _git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()


@pytest.mark.asyncio
@pytest.mark.parametrize("new_value,status", [("20", "kept"), ("5", "reverted"), ("broken", "reverted")])
async def test_real_source_transaction_compiles_candidate_and_keeps_or_reverts(toy, tmp_path, monkeypatch, new_value, status):
    from hyperloom.orchestrator.actions.executors.tests.test_integrate_patch_executor import _make_ctx, _write_specialist_workspace
    from hyperloom.orchestrator.actions.executors import _multi_node_env
    from hyperloom.orchestrator.tests._helpers import patch_integrate_patch_roots

    patch_integrate_patch_roots(monkeypatch, tmp_path)
    monkeypatch.setattr(_multi_node_env, "is_multi_node", lambda: False)
    monkeypatch.delenv("HYPERLOOM_AGENTX", raising=False)
    monkeypatch.delenv("HYPERLOOM_PERF_METRIC", raising=False)
    monkeypatch.setenv("FRAMEWORK", "custom")
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(toy["source"]))
    _git(toy["source"], "config", "user.name", "Engine Test")
    _git(toy["source"], "config", "user.email", "engine@test.invalid")
    _git(toy["source"], "commit", "-qm", "original engine")
    before = _git(toy["source"], "rev-parse", "HEAD")
    assert execute(toy)[0] == 0
    candidate = C_SOURCE.replace('puts("10")', f'puts("{new_value}")')
    if new_value == "broken":
        candidate = "this does not compile\n"
    (toy["source"] / "engine.c").write_text(candidate)
    patch = subprocess.check_output(["git", "-C", str(toy["source"]), "diff"], text=True)
    _git(toy["source"], "restore", "engine.c")
    _write_specialist_workspace(toy["session"], "engine-author", patch_contents=[patch],
                                done_payload_override={"domain": "engine_specialist"})
    state = SimpleNamespace(
        framework="custom", framework_repo_path=str(toy["source"]), model_path=str(toy["model"]),
        benchmark_mode="synthetic", latency_budget_ms=toy.get("latency_budget_ms", 0), engine_contract=toy["contract"],
        current_best={"tput": toy.get("historical_anchor", 10.0)}, baseline_tput=10.0, baseline_accuracy=1.0,
        get_specialist_patch_verdict=lambda _sid: "approve", save=lambda _path: None,
        set_stop_reason=lambda _reason: None,
    )
    executor = IntegratePatchExecutor(session_dir=toy["session"])

    async def real_candidate_bench(**kwargs):
        # Only LLM/serving-grid infrastructure is replaced. Compile, external
        # validation, receipt verification, apply, git commit and restore are real.
        rc, error = execute(toy)
        raw = result(toy)
        bench = {"status": "succeeded" if rc == 0 else "failed", "workspace": str(toy["workspace"]),
                 "output_throughput": raw.get("output_throughput"), "error": error or "", "e2el_mean_ms": 1}
        return bench, {"accuracy_pass": rc == 0, "accuracy": 1.0 if rc == 0 else 0.0, "eval_probe": None}

    monkeypatch.setattr(executor, "_bench_patch", real_candidate_bench)
    monkeypatch.setattr(executor, "_probe_keep_environment", lambda *_a, **_k: ({}, {}))
    ctx = _make_ctx("engine-integrate", {"specialist_task_id": "engine-author", "framework_source_root": str(toy["source"]),
                                        "framework": "custom", "framework_agent_authoring": True,
                                        "require_accuracy_for_keep": True, "accuracy_baseline": 1.0})
    ctx.extra["shared_state"] = state
    outcome = await executor(ctx)
    assert outcome["status"] == status, outcome
    if status == "kept":
        assert _git(toy["source"], "rev-parse", "HEAD") != before
        assert (toy["source"] / "engine.c").read_text() == candidate
        exported = read_json(toy["session"] / "engine_active.json")
        assert exported["source_commit"] == _git(toy["source"], "rev-parse", "HEAD")
        assert outcome["engine_settlement"]["decision"] == "accepted"
    else:
        assert _git(toy["source"], "rev-parse", "HEAD") == before
        assert (toy["source"] / "engine.c").read_text() == C_SOURCE
        assert not (toy["session"] / "engine_active.json").exists()
    assert not _git(toy["source"], "status", "--porcelain")


def test_receipt_does_not_survive_original_model_change_after_benchmark(toy):
    assert execute(toy)[0] == 0
    toy["model"].write_bytes(b"another-model")
    bench = {"status": "succeeded", "workspace": str(toy["workspace"]), "output_throughput": 10}
    with pytest.raises(EngineContractError, match="file changed"):
        transaction.verify_benchmark(bench, contract=toy["contract"], session=toy["session"],
                                     source=toy["source"], model=toy["model"])


def test_hashing_obeys_candidate_deadline(tmp_path):
    import time
    from hyperloom.inference_optimizer.engine.artifacts import file_hash
    path = tmp_path / "bytes"
    path.write_bytes(b"data")
    with pytest.raises(EngineContractError, match="wall budget"):
        file_hash(path, deadline=time.monotonic() - 1)


def test_engine_export_stop_reason_is_in_the_closed_vocabulary():
    from hyperloom.orchestrator.state.shared_state import SharedState
    state = SharedState(session_id="engine")
    assert state.set_stop_reason("engine_artifact_settlement_incomplete", strict=True) == "engine_artifact_settlement_incomplete"
