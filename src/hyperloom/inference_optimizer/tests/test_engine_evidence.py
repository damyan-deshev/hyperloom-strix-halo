# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Strict native contracts reject incomplete numerics and unsupported speedups.

Performance observations in these fixtures are synthetic, not measured GPU gains.
Compilation, numerical oracle evaluation, relocation and source commits are real.
"""

from __future__ import annotations

import copy
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.engine import acceptance, artifacts, evidence, release, transaction
from hyperloom.inference_optimizer.engine.contract import EngineContractError, digest, validate_contract
from .test_engine_runtime import C_SOURCE, DRIVER, execute, result, toy  # noqa: F401 -- real compiler fixture

V2_DRIVER = (
    DRIVER[: DRIVER.index('if mode=="build":')]
    + r"""
import time
contract=json.loads(pathlib.Path(os.environ["ENGINE_CONTRACT"]).read_text())
policy=contract["qualification"]
phase=os.environ["ENGINE_PHASE"]
if phase!=mode: raise RuntimeError("missing stage environment")
if mode=="qualify":
    started=time.perf_counter()
    total=sum(range(100000))
    elapsed=time.perf_counter()-started
    raw=pathlib.Path(os.environ["ENGINE_QUALIFICATION_DIR"])/"cpu.json"
    raw.write_text(json.dumps({"operations":100000,"elapsed_s":elapsed,"sum":total}))
    report={"candidate_id":candidate,"device":{"architecture":"cpu"},
            "toolchain":{"cc":subprocess.check_output(["cc","--version"],text=True).splitlines()[0]},
            "measurements":{"integer_loop":{"value":100000/elapsed,"unit":"ops/s",
                            "method":"Python sum(range(100000))","evidence_file":"cpu.json"}}}
    pathlib.Path(os.environ["ENGINE_QUALIFICATION"]).write_text(json.dumps(report))
elif mode=="build":
    subprocess.run(["cc",str(source/"engine.c"),"-o",str(exe)],check=True)
elif mode=="validate":
    value=float(subprocess.check_output([str(exe),"check"],text=True))
    error=abs(value-42)
    cases={name:{"workload":case,"passed":error==0,"checks":{"absolute_error":error}}
           for name,case in policy["cases"].items()}
    pathlib.Path(os.environ["ENGINE_VALIDATION"]).write_text(json.dumps({"passed":error==0,"candidate_id":candidate,"cases":cases}))
elif mode in ("benchmark","confirm"):
    current=float(subprocess.check_output([str(exe)],text=True))
    previous=float(subprocess.check_output([str(pathlib.Path(os.environ["ENGINE_BASELINE_BUILD"])/"engine")],text=True))
    cases={}
    for name,case in policy["cases"].items():
        pairs=[]
        for i in range(3):
            baseline={"work_units":1,"elapsed_s":1/previous,"metrics":{"prefill_tps":previous,"latency_ms":100}}
            updated={"work_units":1,"elapsed_s":1/current,"metrics":{"prefill_tps":current,"latency_ms":100}}
            pairs.append({"pair_id":f"{phase}-{name}-{i}","order":["baseline","candidate"] if i%2==0 else ["candidate","baseline"],
                          "baseline":baseline,"candidate":updated})
        cases[name]={"workload":case,"pairs":pairs}
    data={"candidate_id":candidate,"workload_id":"toy-fixed","throughput_unit":"tok/s", "decode_tps":3,
          "prefill_tps":current,"phase":phase,"baseline_candidate_id":os.environ["ENGINE_BASELINE_ID"],"cases":cases}
    if os.environ.get("TEST_LATENCY_REGRESSION"):
        for row in cases.values():
            for pair in row["pairs"]: pair["candidate"]["metrics"]["latency_ms"]=111
    pathlib.Path(os.environ["ENGINE_RESULT"]).write_text(json.dumps(data))
"""
)


@pytest.fixture
def strict_toy(toy):
    toy["harness"].write_text(V2_DRIVER)
    toy["contract"]["version"] = 2
    toy["contract"]["qualification"] = {
        "minimum_pairs": 3,
        "minimum_gain_pct": 1,
        "device": {"architecture": "cpu"},
        "capabilities": {"integer_loop": {"unit": "ops/s", "min": 1}},
        "environment_keys": [],
        "cases": {
            "cold": {
                "cache_state": "cold",
                "concurrency": 1,
                "reset_protocol": "fresh child process",
                "oracle_protocol": "fixed independent expected scalar 42",
            },
            "warm": {
                "cache_state": "warm",
                "concurrency": 1,
                "reset_protocol": "toy has no persistent cache",
                "oracle_protocol": "fixed independent expected scalar 42",
            },
        },
        "checks": {"absolute_error": {"max": 0}},
        "metrics": {
            "prefill_tps": {"unit": "tok/s", "direction": "maximize", "max_regression_pct": 0},
            "latency_ms": {"unit": "ms", "direction": "minimize", "max_regression_pct": 10},
        },
    }
    commands = toy["contract"]["commands"]
    commands.pop("prepare")
    for stage in ("qualify", "confirm"):
        commands[stage] = {"argv": [commands["build"]["argv"][0], str(toy["harness"]), stage], "timeout_s": 5}
    artifacts.write_json(toy["contract_path"], toy["contract"])
    return toy


def _measurement(strict_toy):
    assert execute(strict_toy) == (0, None)
    manifest = artifacts.read_json(Path(result(strict_toy)["engine_candidate"]["manifest_path"]))
    return manifest["exploration"]


def _assess(toy, data):
    return evidence.assess(
        toy["contract"]["qualification"],
        data,
        objective="prefill_tps",
        baseline_id=data["baseline_candidate_id"],
        phase="benchmark",
    )


def test_strict_baseline_then_fresh_confirmation_with_real_compiled_candidate(strict_toy):
    baseline = _measurement(strict_toy)
    first = result(strict_toy)
    assert first["engine_performance"]["baseline_only"] is True
    assert first["engine_performance"]["eligible_for_keep"] is False
    (strict_toy["source"] / "engine.c").write_text(C_SOURCE.replace('puts("10")', 'puts("20")'))
    assert execute(strict_toy) == (0, None)
    raw = result(strict_toy)
    assert raw["engine_performance"]["eligible_for_keep"] is True
    assert raw["engine_performance"]["confirmation"]["baseline_candidate_id"] == baseline["candidate_id"]
    bench = {"status": "succeeded", "workspace": str(strict_toy["workspace"]), "output_throughput": 20}
    transaction.verify_benchmark(
        bench,
        contract=strict_toy["contract"],
        session=strict_toy["session"],
        source=strict_toy["source"],
        model=strict_toy["model"],
    )
    assert bench["engine_performance"]["eligible_for_keep"] is True


def test_numerical_failure_cannot_be_hidden_behind_passed_true(strict_toy):
    _measurement(strict_toy)
    (strict_toy["source"] / "engine.c").write_text(C_SOURCE.replace('puts("42")', 'puts("43")'))
    rc, _ = execute(strict_toy)
    assert rc != 0 and result(strict_toy)["quality_gate"]["passed"] is False
    validation = {
        "passed": True,
        "cases": {
            name: {"workload": case, "passed": True, "checks": {"absolute_error": 1}}
            for name, case in strict_toy["contract"]["qualification"]["cases"].items()
        },
    }
    with pytest.raises(EngineContractError, match="numerical check failed"):
        evidence.validate_numerics(strict_toy["contract"]["qualification"], validation)


@pytest.mark.parametrize("problem", ["missing_case", "incomplete_pair", "order", "duplicate", "scalar", "work"])
def test_scalar_cannot_replace_complete_matched_evidence(strict_toy, problem):
    data = _measurement(strict_toy)
    pairs = data["cases"]["cold"]["pairs"]
    if problem == "missing_case":
        del data["cases"]["warm"]
    elif problem == "incomplete_pair":
        pairs.pop()
    elif problem == "order":
        pairs[1]["order"] = ["baseline", "candidate"]
    elif problem == "duplicate":
        pairs[1]["pair_id"] = pairs[0]["pair_id"]
    elif problem == "scalar":
        data["prefill_tps"] = 1000
    else:
        pairs[0]["candidate"]["work_units"] = 2
    with pytest.raises(EngineContractError):
        _assess(strict_toy, data)


def test_minimized_guardrail_uses_baseline_normalized_regression(strict_toy):
    data = _measurement(strict_toy)
    policy = copy.deepcopy(strict_toy["contract"]["qualification"])
    policy["minimum_gain_pct"] = 0
    for case in data["cases"].values():
        for pair in case["pairs"]:
            pair["candidate"]["metrics"]["latency_ms"] = 111
    proof = evidence.assess(
        policy, data, objective="prefill_tps", baseline_id=data["baseline_candidate_id"], phase="benchmark"
    )
    assert proof["eligible_for_keep"] is False
    assert proof["cases"]["cold"]["intervals_pct"]["latency_ms"][0] == pytest.approx(-11)


def test_fresh_confirmation_and_nonfinite_aggregates_are_required(strict_toy):
    data = _measurement(strict_toy)
    proof = _assess(strict_toy, data)
    with pytest.raises(EngineContractError, match="reused exploratory"):
        evidence.confirmed(proof, proof, baseline_exists=True)
    for case in data["cases"].values():
        for pair in case["pairs"]:
            pair["baseline"]["metrics"]["latency_ms"] = 1e308
            pair["candidate"]["metrics"]["latency_ms"] = 1e308
    with pytest.raises(EngineContractError, match="finite"):
        _assess(strict_toy, data)


def test_v2_contract_cannot_disable_confirmation_or_change_oracle(strict_toy):
    contract = copy.deepcopy(strict_toy["contract"])
    del contract["commands"]["confirm"]
    with pytest.raises(EngineContractError, match="qualify and confirm"):
        validate_contract(contract)
    contract = copy.deepcopy(strict_toy["contract"])
    del contract["qualification"]["cases"]["cold"]["oracle_protocol"]
    with pytest.raises(EngineContractError, match="oracle_protocol"):
        validate_contract(contract)


def test_relocated_kit_validates_and_rebuilds_after_original_paths_are_removed(strict_toy, tmp_path):
    _measurement(strict_toy)
    selected = result(strict_toy)["engine_candidate"]
    baseline = artifacts.read_json(strict_toy["session"] / "engine_baseline.json")
    kit = tmp_path / "kit-original"
    release.create_kit(
        session=strict_toy["session"],
        receipt=selected,
        contract_hash=digest(strict_toy["contract"]),
        decision=baseline,
        destination=kit,
    )
    relocated = tmp_path / "moved" / "kit"
    relocated.parent.mkdir()
    kit.rename(relocated)
    shutil.rmtree(strict_toy["source"])
    shutil.rmtree(strict_toy["session"])
    strict_toy["harness"].unlink()
    assert release.verify_kit(relocated, model=strict_toy["model"])["candidate_id"] == selected["candidate_id"]
    for rebuild in (False, True):
        replay = release.replay_kit(
            relocated, model=strict_toy["model"], workspace=tmp_path / "replay", rebuild=rebuild, timeout_s=20
        )
        assert replay["passed"] is True
    assert "baseline" in (relocated / "LAB_NOTEBOOK.md").read_text()
    (relocated / "contract.json").write_text("{}")
    with pytest.raises(EngineContractError, match="payload changed"):
        release.verify_kit(relocated)


@pytest.mark.parametrize("payload", ["harness", "log", "history"])
def test_changed_preserved_evidence_cannot_be_resealed_as_a_release(toy, tmp_path, payload):
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    candidate = Path(receipt["manifest_path"]).parent
    path = (
        next((candidate / "harness").rglob("harness.py"))
        if payload == "harness"
        else candidate / ("build.stdout.log" if payload == "log" else "experiment.json")
    )
    path.write_text("changed after qualification")
    with pytest.raises(EngineContractError, match="changed"):
        release.create_kit(
            session=toy["session"],
            receipt=receipt,
            contract_hash=digest(toy["contract"]),
            decision={"decision": "baseline"},
            destination=tmp_path / "kit",
        )


def test_repeated_settlement_retains_the_previous_release(toy):
    assert execute(toy)[0] == 0
    first = result(toy)["engine_candidate"]
    kwargs = {"session": toy["session"], "contract_hash": digest(toy["contract"]), "status": "kept"}
    one = artifacts.settle_receipt(first, **kwargs, task_id="one", source_commit="one")
    (toy["source"] / "engine.c").write_text(C_SOURCE.replace('puts("10")', 'puts("20")'))
    assert execute(toy)[0] == 0
    second = result(toy)["engine_candidate"]
    two = artifacts.settle_receipt(second, **kwargs, task_id="two", source_commit="two")
    repeated = artifacts.settle_receipt(second, **kwargs, task_id="two", source_commit="two")
    assert repeated == two
    assert repeated["previous_release"] == one["release"]


def test_old_v1_pending_pointer_settlement_still_recovers(toy):
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    path = Path(receipt["manifest_path"])
    manifest = artifacts.read_json(path)
    for key in ("snapshot", "evidence"):
        del manifest[key]
    artifacts.write_json(path, manifest)
    receipt["sha256"] = artifacts.file_hash(path)
    recovered = transaction.settle_attempt(
        session=toy["session"],
        contract=toy["contract"],
        receipt=receipt,
        status="kept",
        task_id="old",
        source_commit="old",
    )
    assert recovered["decision"] == "accepted" and "release" not in recovered


def test_crash_between_intent_and_commit_recovers_only_the_exact_accepted_tree(toy):
    source = toy["source"]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    git("config", "user.name", "Engine Test")
    git("config", "user.email", "engine@test.invalid")
    git("commit", "-qm", "baseline")
    (source / "engine.c").write_text(C_SOURCE.replace('puts("10")', 'puts("20")'))
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    pending = {
        "task_id": "crashed",
        "framework_source_root": str(source),
        "patches": ["engine.c"],
        "recovery": {
            "version": 1,
            "phase": "applied",
            "root": str(toy["session"] / "restore"),
            "git_head": git("rev-parse", "HEAD"),
        },
    }
    state = SimpleNamespace(engine_contract=toy["contract"], pending_integrate=pending, save=lambda _path: None)
    acceptance.prepare(
        state=state,
        session=toy["session"],
        source=source,
        receipt=receipt,
        outcome={"status": "kept", "output_throughput": 20},
        paths=["engine.c"],
    )
    assert acceptance.recover(state, toy["session"]) is None
    assert not (toy["session"] / "engine_active.json").exists()
    git("add", "engine.c")
    git("commit", "-qm", "accepted candidate")
    recovered = acceptance.recover(state, toy["session"])
    assert recovered["engine_settlement"]["decision"] == "accepted"
    assert acceptance.recover(state, toy["session"])["engine_settlement"] == recovered["engine_settlement"]
    (source / "unrelated").write_text("later operator change")
    git("add", "unrelated")
    git("commit", "-qm", "unrelated")
    with pytest.raises(EngineContractError, match="does not match"):
        acceptance.recover(state, toy["session"])


@pytest.mark.asyncio
@pytest.mark.parametrize("new_value,status", [("20", "kept"), ("5", "reverted"), ("broken", "reverted")])
async def test_strict_evidence_reaches_the_authoritative_source_gate(
    strict_toy, tmp_path, monkeypatch, new_value, status
):
    from .test_engine_transaction import test_real_source_transaction_compiles_candidate_and_keeps_or_reverts

    await test_real_source_transaction_compiles_candidate_and_keeps_or_reverts(
        strict_toy, tmp_path, monkeypatch, new_value, status
    )


@pytest.mark.asyncio
async def test_faster_scalar_cannot_bypass_a_failed_strict_guardrail(strict_toy, tmp_path, monkeypatch):
    from .test_engine_transaction import test_real_source_transaction_compiles_candidate_and_keeps_or_reverts

    monkeypatch.setenv("TEST_LATENCY_REGRESSION", "1")
    await test_real_source_transaction_compiles_candidate_and_keeps_or_reverts(
        strict_toy, tmp_path, monkeypatch, "20", "reverted"
    )


def test_imported_harness_helper_and_git_build_recipe_replay_from_working_copy(toy, tmp_path):
    helper = toy["harness"].with_name("oracle_helper.py")
    helper.write_text("EXPECTED = 42\n")
    toy["contract"]["harness_files"].append(str(helper))
    toy["harness"].write_text(
        "from oracle_helper import EXPECTED\n"
        + DRIVER.replace(
            'if os.environ.get("TEST_BUILD_FAIL"): sys.exit(12)',
            'subprocess.run(["git","-C",str(source),"describe","--always"],check=True)',
        )
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(toy["source"]),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@invalid",
            "commit",
            "-qm",
            "baseline",
        ],
        check=True,
    )
    artifacts.write_json(toy["contract_path"], toy["contract"])
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    kit = tmp_path / "kit"
    release.create_kit(
        session=toy["session"],
        receipt=receipt,
        contract_hash=digest(toy["contract"]),
        decision={"decision": "baseline"},
        destination=kit,
    )
    shutil.rmtree(toy["source"])
    shutil.rmtree(toy["session"])
    toy["harness"].unlink()
    helper.unlink()
    assert release.replay_kit(kit, model=toy["model"], workspace=tmp_path / "replay", rebuild=True, timeout_s=20)[
        "passed"
    ]
    assert not list(kit.rglob("__pycache__"))


def test_contained_runtime_symlink_is_materialized_in_the_export(toy, tmp_path):
    toy["harness"].write_text(
        DRIVER.replace(
            'subprocess.run(["cc",str(source/"engine.c"),"-o",str(exe)],check=True)',
            'subprocess.run(["cc",str(source/"engine.c"),"-o",str(exe)],check=True)\n'
            '    (build/"engine.link").symlink_to("engine")',
        )
    )
    toy["contract"]["runtime_files"].append("engine.link")
    artifacts.write_json(toy["contract_path"], toy["contract"])
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    kit = tmp_path / "kit"
    release.create_kit(
        session=toy["session"],
        receipt=receipt,
        contract_hash=digest(toy["contract"]),
        decision={"decision": "baseline"},
        destination=kit,
    )
    document = release.verify_kit(kit)
    linked = kit / document["recipe"]["runtime"] / "engine.link"
    assert linked.is_file() and not linked.is_symlink()
    assert subprocess.check_output([str(linked), "check"], text=True).strip() == "42"


def test_v2_profile_requires_timed_events_and_preserves_external_output(strict_toy, tmp_path):
    argv = strict_toy["contract"]["commands"]["build"]["argv"][0]
    code = 'import json,os,pathlib; (pathlib.Path(os.environ["ENGINE_PROFILE_DIR"])/"trace.json").write_text(json.dumps({"traceEvents":[{"ph":"X","name":"test","pid":1,"tid":1,"ts":1,"dur":2}]}))'
    strict_toy["contract"]["commands"]["profile"] = {"argv": [argv, "-c", code], "timeout_s": 5}
    artifacts.write_json(strict_toy["contract_path"], strict_toy["contract"])
    external = tmp_path / "external-profile"
    assert execute(strict_toy, PROFILE="1", ENGINE_PROFILE_DIR=str(external))[0] == 0
    receipt = result(strict_toy)["engine_candidate"]
    candidate = Path(receipt["manifest_path"]).parent
    assert (candidate / "profile" / "trace.json").is_file()
    assert result(strict_toy)["engine_profile_evidence"]["traces"][0]["timed_events"] == 1
    from hyperloom.inference_optimizer.engine.qualification import qualify_profile

    trace_directory = Path(result(strict_toy)["engine_profile"]["directory"])
    (trace_directory / "trace.json").write_text("{}")
    with pytest.raises(EngineContractError, match="no parseable timed"):
        qualify_profile(trace_directory)


def test_publication_resumes_after_settlement_before_active_pointer(toy, monkeypatch):
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    original = artifacts.write_json

    def interrupted(path, document):
        if path.name == "engine_active.json":
            raise OSError("simulated publication crash")
        return original(path, document)

    with monkeypatch.context() as scoped:
        scoped.setattr(artifacts, "write_json", interrupted)
        with pytest.raises(OSError):
            transaction.settle_attempt(
                session=toy["session"],
                contract=toy["contract"],
                receipt=receipt,
                status="kept",
                task_id="crash",
                source_commit="accepted",
            )
    settled = transaction.recover_export(toy["session"], toy["contract"])
    assert artifacts.read_json(toy["session"] / "engine_active.json") == settled


def test_final_export_preserves_failure_after_last_keep(toy, tmp_path):
    assert execute(toy)[0] == 0
    selected = result(toy)["engine_candidate"]
    artifacts.settle_receipt(
        selected,
        session=toy["session"],
        contract_hash=digest(toy["contract"]),
        status="kept",
        task_id="keep",
        source_commit="accepted",
    )
    assert execute(toy, TEST_BUILD_FAIL="1")[0] != 0
    kit = tmp_path / "final-kit"
    assert release.export_session(toy["session"], kit)
    document = release.verify_kit(kit)
    assert document["candidate_id"] == selected["candidate_id"]
    assert len(list((kit / "experiments").iterdir())) == 2
    assert "failed" in (kit / "LAB_NOTEBOOK.md").read_text()


@pytest.mark.parametrize("key", ["OPENAI_API_KEY", "ENGINE_PHASE", " OMP_NUM_THREADS", "PATH"])
def test_declared_tuning_environment_cannot_capture_secrets_or_controls(strict_toy, key):
    contract = copy.deepcopy(strict_toy["contract"])
    contract["qualification"]["environment_keys"] = [key]
    with pytest.raises(EngineContractError, match="environment_keys"):
        validate_contract(contract)


def test_replay_restores_declared_tuning_environment(strict_toy, tmp_path, monkeypatch):
    strict_toy["contract"]["qualification"]["environment_keys"] = ["OMP_NUM_THREADS"]
    strict_toy["harness"].write_text(
        V2_DRIVER.replace(
            "if phase!=mode:",
            'if os.environ.get("OMP_NUM_THREADS") != "7": raise RuntimeError("tuning env changed")\nif phase!=mode:',
        )
    )
    artifacts.write_json(strict_toy["contract_path"], strict_toy["contract"])
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    _measurement(strict_toy)
    kit = tmp_path / "kit"
    assert release.export_session(strict_toy["session"], kit)
    monkeypatch.setenv("OMP_NUM_THREADS", "123")
    assert release.replay_kit(
        kit, model=strict_toy["model"], workspace=tmp_path / "replay", rebuild=True, timeout_s=20
    )["passed"]


def test_profile_larger_than_four_mib_is_valid_evidence(tmp_path):
    from hyperloom.inference_optimizer.engine.qualification import qualify_profile

    artifacts.write_json(
        tmp_path / "trace.json",
        {
            "traceEvents": [{"ph": "X", "name": "kernel", "pid": 1, "tid": 1, "ts": 0, "dur": 1}],
            "metadata": "x" * (5 * 1024 * 1024),
        },
    )
    assert qualify_profile(tmp_path)["traces"][0]["timed_events"] == 1


@pytest.mark.asyncio
async def test_strict_latency_budget_is_enforced_before_source_commit(strict_toy, tmp_path, monkeypatch):
    from .test_engine_transaction import test_real_source_transaction_compiles_candidate_and_keeps_or_reverts

    strict_toy["historical_anchor"] = 100
    strict_toy["latency_budget_ms"] = 0.5
    await test_real_source_transaction_compiles_candidate_and_keeps_or_reverts(
        strict_toy, tmp_path, monkeypatch, "20", "reverted"
    )


@pytest.mark.parametrize("candidate_value", [90, 80])
def test_accepted_matched_keep_survives_stale_scalar_writeback(strict_toy, monkeypatch, candidate_value):
    from hyperloom.orchestrator.loop.coordinator import Coordinator
    from hyperloom.orchestrator.state.shared_state import SharedState

    monkeypatch.delenv("HYPERLOOM_AGENTX", raising=False)
    monkeypatch.delenv("HYPERLOOM_PERF_METRIC", raising=False)
    source = strict_toy["source"]
    if candidate_value == 80:
        strict_toy["contract"]["qualification"]["minimum_gain_pct"] = 0
        artifacts.write_json(strict_toy["contract_path"], strict_toy["contract"])
    (source / "README.md").write_text("baseline notes")
    subprocess.run(["git", "-C", str(source), "add", "README.md"], check=True)
    (source / "engine.c").write_text(C_SOURCE.replace('puts("10")', 'puts("80")'))
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@invalid",
            "commit",
            "-qam",
            "baseline",
        ],
        check=True,
    )
    _measurement(strict_toy)
    (source / "engine.c").write_text(
        C_SOURCE.replace('puts("10")', f'puts("{candidate_value}")') + "\n// accepted refactor\n"
    )
    assert execute(strict_toy)[0] == 0
    raw = result(strict_toy)
    c = Coordinator.__new__(Coordinator)
    c.session_dir = strict_toy["session"]
    c.shared_state = SharedState(
        session_id="engine",
        framework="custom",
        baseline_tput=100,
        current_best={"tput": 100},
        engine_contract=strict_toy["contract"],
        framework_repo_path=str(source),
    )
    bv = {
        "name": "candidate",
        "task_id": "keep",
        "engine_candidate": raw["engine_candidate"],
        "engine_performance": raw["engine_performance"],
        "e2el_mean_ms": 1,
    }
    assert c._lift_to_current_best("integrate_patch", candidate_value, bv) is False
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@invalid",
            "commit",
            "-qam",
            "candidate",
        ],
        check=True,
    )
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    artifacts.settle_receipt(
        raw["engine_candidate"],
        session=strict_toy["session"],
        contract_hash=digest(strict_toy["contract"]),
        status="kept",
        task_id="keep",
        source_commit=commit,
    )
    # Integration restores unrelated user edits after committing the accepted tree.
    (source / "README.md").write_text("restored operator notes")
    c.shared_state.latency_budget_ms = 0.5
    assert c._lift_to_current_best("integrate_patch", candidate_value, bv) is False
    c.shared_state.latency_budget_ms = 0
    assert c._lift_to_current_best("integrate_patch", candidate_value, bv) is True
    assert c.shared_state.current_best["tput"] == candidate_value
    assert c.shared_state.current_best["engine_candidate"] == raw["engine_candidate"]
    assert c._lift_to_current_best("integrate_patch", candidate_value, bv) is True
    assert len(c.shared_state.optimization_stack) == 1
    recovered = {
        "status": "kept",
        "specialist_task_id": "candidate",
        "output_throughput": candidate_value,
        "bench_result": bv,
    }
    assert c._replay_keep_from_result("integrate_patch", recovered) is False
    assert len(c.shared_state.optimization_stack) == 1


def test_republished_manifest_cannot_replace_the_published_release_identity(toy):
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    kwargs = {
        "session": toy["session"],
        "contract_hash": digest(toy["contract"]),
        "status": "kept",
        "task_id": "keep",
        "source_commit": "accepted",
    }
    settled = artifacts.settle_receipt(receipt, **kwargs)
    kit = Path(settled["release"]["directory"])
    manifest = artifacts.read_json(kit / "release.json", max_bytes=None)
    manifest["scope"] = "changed after publication"
    artifacts.write_json(kit / "release.json", manifest)
    with pytest.raises(EngineContractError, match="published SHA-256"):
        artifacts.settle_receipt(receipt, **kwargs)


def test_successful_source_acceptance_recovery_clears_export_failure_stop(toy, monkeypatch):
    from hyperloom.inference_optimizer.engine.session import bind_session

    source = toy["source"]

    def git(*argv):
        return subprocess.check_output(["git", "-C", str(source), *argv], text=True).strip()

    git("config", "user.name", "Test")
    git("config", "user.email", "test@invalid")
    git("commit", "-qm", "baseline")
    (source / "engine.c").write_text(C_SOURCE.replace('puts("10")', 'puts("20")'))
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    pending = {
        "task_id": "crash",
        "framework_source_root": str(source),
        "patches": ["engine.c"],
        "recovery": {
            "version": 1,
            "phase": "applied",
            "root": str(toy["session"] / "restore"),
            "git_head": git("rev-parse", "HEAD"),
        },
    }
    state = SimpleNamespace(
        engine_contract=toy["contract"],
        framework="custom",
        tp=1,
        framework_repo_path=str(source),
        pending_integrate=pending,
        stop_reason="engine_artifact_settlement_incomplete",
        save=lambda _path: None,
    )
    state.set_stop_reason = lambda reason: setattr(state, "stop_reason", reason)
    acceptance.prepare(
        state=state,
        session=toy["session"],
        source=source,
        receipt=receipt,
        outcome={"status": "kept", "output_throughput": 20},
        paths=["engine.c"],
    )
    git("add", "engine.c")
    git("commit", "-qm", "accepted")
    with monkeypatch.context() as scoped:
        scoped.setattr(
            release, "create_kit", lambda **_kwargs: (_ for _ in ()).throw(OSError("simulated export failure"))
        )
        with pytest.raises(OSError):
            acceptance.recover(state, toy["session"])
    assert state.stop_reason == "engine_artifact_settlement_incomplete"
    bind_session(state, toy["session"])
    assert state.stop_reason == ""
    assert not (toy["session"] / transaction.PENDING_EXPORT).exists()
    assert artifacts.read_json(toy["session"] / "engine_active.json")["receipt"] == receipt
