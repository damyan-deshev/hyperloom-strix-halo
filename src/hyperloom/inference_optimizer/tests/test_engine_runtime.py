# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Real CPU compiler/child-process tests for the native engine transaction.

The C workload and reported objective are synthetic fixtures, not GPU speedups.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.engine.artifacts import (
    file_hash, load_receipt, read_json, settle_receipt, write_json,
)
from hyperloom.inference_optimizer.engine.contract import CONTRACT_ENV, EngineContractError, digest
from hyperloom.inference_optimizer.engine.runner import run_candidate

DRIVER = r'''
import json, os, pathlib, subprocess, sys
mode=sys.argv[1]
source=pathlib.Path(os.environ["ENGINE_SOURCE"])
build=pathlib.Path(os.environ["ENGINE_BUILD"])
model=pathlib.Path(os.environ["ENGINE_MODEL"])
candidate=os.environ["ENGINE_CANDIDATE_ID"]
exe=build/"engine"
if mode=="build":
    if os.environ.get("TEST_BUILD_FAIL"): sys.exit(12)
    if os.environ.get("TEST_NO_RUNTIME"): sys.exit(0)
    subprocess.run(["cc",str(source/"engine.c"),"-o",str(exe)],check=True)
    if os.environ.get("TEST_ESCAPE"):
        (build/"escape").symlink_to(model)
elif mode=="validate":
    value=subprocess.check_output([str(exe),"check"],text=True).strip()
    weights=(pathlib.Path(os.environ["ENGINE_DERIVED"])/"weights.bin").read_bytes()
    passed=value=="42" and weights==model.read_bytes()[::-1]
    if os.environ.get("TEST_VALIDATE_FAIL"): passed=False
    pathlib.Path(os.environ["ENGINE_VALIDATION"]).write_text(json.dumps({"passed":passed,"candidate_id":candidate}))
elif mode=="benchmark":
    value=float(subprocess.check_output([str(exe)],text=True).strip())
    data={"workload_id":"toy-fixed","throughput_unit":"tok/s","prefill_tps":value,"decode_tps":3,"candidate_id":candidate}
    if os.environ.get("TEST_BAD_METRIC"): data["prefill_tps"]=float("nan")
    if os.environ.get("TEST_MISSING_CONSTRAINT"): del data["decode_tps"]
    if os.environ.get("TEST_CONSTRAINT_FAIL"): data["decode_tps"]=0
    if os.environ.get("TEST_REWRITE_VALIDATION"): pathlib.Path(os.environ["ENGINE_VALIDATION"]).write_text(json.dumps({"passed":True,"candidate_id":candidate}))
    if os.environ.get("TEST_MODEL_WRITE"): model.write_bytes(b"changed")
    if os.environ.get("TEST_SOURCE_WRITE"): (source/"engine.c").write_text("changed")
    if os.environ.get("TEST_STALE_ID"): data["candidate_id"]="old-success"
    pathlib.Path(os.environ["ENGINE_RESULT"]).write_text(json.dumps(data))
'''

C_SOURCE = r'''
#include <stdio.h>
int main(int argc, char **argv) {
    if(argc>1) { puts("42"); } else { puts("10"); }
    return 0;
}
'''


@pytest.fixture
def toy(tmp_path, monkeypatch):
    if shutil.which("cc") is None:
        pytest.skip("requires a C compiler for real compiled-candidate tests")
    monkeypatch.setenv(CONTRACT_ENV, "")
    source = tmp_path / "source"
    source.mkdir()
    (source / "engine.c").write_text(C_SOURCE)
    (source / "prepack.py").write_text(
        'import pathlib,sys\np=pathlib.Path(sys.argv[2])/"weights.bin"\np.write_bytes(pathlib.Path(sys.argv[1]).read_bytes()[::-1])\n'
    )
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    model = tmp_path / "weights.bin"
    model.write_bytes(b"original-model-bytes")
    harness = tmp_path / "harness.py"
    harness.write_text(DRIVER)
    session = tmp_path / "session"
    session.mkdir()
    contract = {
        "version": 1, "workload_id": "toy-fixed", "objective": {"metric": "prefill_tps", "unit": "tok/s"},
        "commands": {stage: {"argv": [sys.executable, str(harness), stage], "timeout_s": 5}
                     for stage in ("build", "validate", "benchmark")},
        "runtime_files": ["engine"], "harness_files": [str(harness)],
        "constraints": {"decode_tps": {"min": 2}},
        "reference": {"label": "synthetic", "value": 20, "unit": "tok/s", "workload_id": "toy-fixed"},
    }
    contract["commands"]["prepare"] = {"argv": [sys.executable, "{source}/prepack.py", "{model}", "{derived}"], "timeout_s": 5}
    path = session / "engine_contract.json"
    write_json(path, contract)
    return {"source": source, "model": model, "harness": harness, "session": session,
            "contract": contract, "contract_path": path, "workspace": session / "bench"}


def execute(toy, **env):
    return run_candidate(contract_path=toy["contract_path"], source=toy["source"], model=toy["model"],
                         workspace=toy["workspace"], timeout_s=20, env={**os.environ, **env})


def result(toy):
    return read_json(toy["workspace"] / "inferencex_result.json")


def test_real_compiled_candidate_and_prepacked_model(toy):
    assert execute(toy) == (0, None)
    raw = result(toy)
    assert raw["output_throughput"] == 10
    assert raw["quality_gate"]["passed"] is True
    assert raw["engine_reference"]["fraction_of_reference"] == .5
    manifest = load_receipt(raw["engine_candidate"], session=toy["session"], contract_hash=digest(toy["contract"]))
    assert len(manifest["runtime"]["files"]) == 1
    assert manifest["derived"]["files"]["weights.bin"]["sha256"] == file_hash(Path(manifest["derived"]["root"]) / "weights.bin")
    assert [s["stage"] for s in manifest["stages"]] == ["build", "prepare", "validate", "benchmark"]
    assert toy["model"].read_bytes() == b"original-model-bytes"


def test_edit_build_measure_uses_new_binary_not_previous_candidate(toy):
    assert execute(toy)[0] == 0
    first = result(toy)
    (toy["source"] / "engine.c").write_text(C_SOURCE.replace('puts("10")', 'puts("20")'))
    assert execute(toy)[0] == 0
    second = result(toy)
    assert second["output_throughput"] == 20
    assert second["engine_candidate"]["candidate_id"] != first["engine_candidate"]["candidate_id"]
    one = read_json(Path(first["engine_candidate"]["manifest_path"]))
    two = read_json(Path(second["engine_candidate"]["manifest_path"]))
    assert one["source"]["sha256"] != two["source"]["sha256"]
    assert one["runtime"]["sha256"] != two["runtime"]["sha256"]


@pytest.mark.parametrize("switch,reason", [
    ("TEST_BUILD_FAIL", "build exited"), ("TEST_NO_RUNTIME", "missing or escaping"),
    ("TEST_VALIDATE_FAIL", "validator did not qualify"), ("TEST_ESCAPE", "escapes its owner"),
    ("TEST_BAD_METRIC", "JSON"), ("TEST_CONSTRAINT_FAIL", "constraint failed"),
    ("TEST_MISSING_CONSTRAINT", "finite number"), ("TEST_REWRITE_VALIDATION", "independently written"),
    ("TEST_MODEL_WRITE", "file changed"), ("TEST_SOURCE_WRITE", "file changed"),
    ("TEST_STALE_ID", "different candidate"),
])
def test_fail_closed_never_reuses_a_previous_success(toy, switch, reason):
    assert execute(toy)[0] == 0
    rc, error = execute(toy, **{switch: "1"})
    assert rc != 0
    assert reason in error
    assert result(toy)["quality_gate"]["passed"] is False
    assert "engine_candidate" not in result(toy)


@pytest.mark.parametrize("which", ["model", "harness"])
def test_input_changes_between_invocations_are_rejected(toy, which):
    assert execute(toy)[0] == 0
    with toy[which].open("ab") as stream:
        stream.write(b"\n")
    rc, error = execute(toy)
    assert rc != 0 and "start a new campaign" in error


def test_keep_exports_but_revert_and_inert_leave_active_pointer_alone(toy):
    assert execute(toy)[0] == 0
    first = result(toy)["engine_candidate"]
    kw = {"session": toy["session"], "contract_hash": digest(toy["contract"])}
    accepted = settle_receipt(first, **kw, status="kept", task_id="one", source_commit="commit-one")
    active_path = toy["session"] / "engine_active.json"
    assert read_json(active_path) == accepted
    (toy["source"] / "engine.c").write_text(C_SOURCE.replace('puts("10")', 'puts("20")'))
    assert execute(toy)[0] == 0
    second = result(toy)["engine_candidate"]
    for status in ("reverted", "kept_inert", "applied_no_bench", "cancelled"):
        assert settle_receipt(second, **kw, status=status, task_id="two")["decision"] == "rejected"
        assert read_json(active_path) == accepted
    assert load_receipt(read_json(active_path)["receipt"], **kw)["objective"] == 10


def test_artifact_changed_after_qualification_cannot_activate(toy):
    assert execute(toy)[0] == 0
    receipt = result(toy)["engine_candidate"]
    manifest = read_json(Path(receipt["manifest_path"]))
    (Path(manifest["derived"]["root"]) / "weights.bin").write_bytes(b"wrong")
    with pytest.raises(EngineContractError, match="file changed"):
        settle_receipt(receipt, session=toy["session"], contract_hash=digest(toy["contract"]), status="kept", task_id="x")
    assert not (toy["session"] / "engine_active.json").exists()


def test_timeout_kills_task_processes_and_fails_closed(toy):
    toy["contract"]["commands"]["build"] = {"argv": [sys.executable, "-c", "import time; time.sleep(30)"], "timeout_s": .15}
    write_json(toy["contract_path"], toy["contract"])
    rc, error = execute(toy)
    assert rc != 0 and "timed out" in error
    assert result(toy)["quality_gate"]["passed"] is False


def test_existing_bypass_path_dispatches_the_sealed_contract(toy, monkeypatch):
    from hyperloom.orchestrator.actions.executors.bypass_scriptable import run_scriptable
    monkeypatch.setenv(CONTRACT_ENV, str(toy["contract_path"]))
    write_json(toy["session"] / "state.json", {
        "engine_contract": toy["contract"], "framework": "custom",
        "framework_repo_path": str(toy["source"]), "model_path": str(toy["model"]),
    })
    rc, error = run_scriptable(framework="custom", runner_type="radeon8060s", inferencex_root="/absent",
                              bench={"model": str(toy["model"]), "envs": {CONTRACT_ENV: "/wrong/contract"}},
                              workspace=toy["workspace"], timeout_s=20)
    assert (rc, error) == (0, None)
    assert result(toy)["quality_gate"]["passed"] is True


def test_optional_native_profile_is_separate_from_benchmark(toy):
    # A fake trace fixture proves dispatch/output placement, not profiler support.
    toy["contract"]["commands"]["profile"] = {
        "argv": [sys.executable, "-c", 'import os,pathlib; (pathlib.Path(os.environ["ENGINE_PROFILE_DIR"])/"trace.json").write_text("{}")'],
        "timeout_s": 5,
    }
    write_json(toy["contract_path"], toy["contract"])
    assert execute(toy)[0] == 0
    assert result(toy)["engine_profile"]["output_present"] is False
    assert execute(toy, PROFILE="1")[0] == 0
    raw = result(toy)
    assert raw["output_throughput"] == 10
    assert raw["engine_profile"]["output_present"] is True
    assert (Path(raw["engine_profile"]["directory"]) / "trace.json").is_file()


def test_contract_can_report_profile_unavailable_without_inventing_trace(toy):
    assert execute(toy, PROFILE="1")[0] == 0
    assert result(toy)["engine_profile"] == {
        "requested": True, "configured": False, "command_succeeded": False, "output_present": False,
        "directory": result(toy)["engine_profile"]["directory"],
    }


def test_profile_cannot_rewrite_the_benchmark_measurement(toy):
    toy["contract"]["commands"]["profile"] = {
        "argv": [sys.executable, "-c", 'import os,pathlib; pathlib.Path(os.environ["ENGINE_RESULT"]).write_text("{}")'],
        "timeout_s": 5,
    }
    write_json(toy["contract_path"], toy["contract"])
    rc, error = execute(toy, PROFILE="1")
    assert rc != 0 and "profile stage changed" in error
    assert result(toy)["quality_gate"]["passed"] is False


def test_profile_success_without_output_does_not_claim_trace_collection(toy):
    toy["contract"]["commands"]["profile"] = {"argv": [sys.executable, "-c", "pass"], "timeout_s": 5}
    write_json(toy["contract_path"], toy["contract"])
    assert execute(toy, PROFILE="1")[0] == 0
    assert result(toy)["engine_profile"]["command_succeeded"] is True
    assert result(toy)["engine_profile"]["output_present"] is False


def test_timeout_reaps_a_real_observed_child(toy):
    from hyperloom.common.proctree import running

    program = (
        'import os,pathlib,subprocess,sys,time; '
        'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"]); '
        '(pathlib.Path(os.environ["ENGINE_CANDIDATE"])/"child.pid").write_text(str(p.pid)); '
        'time.sleep(30)'
    )
    toy["contract"]["commands"]["build"] = {"argv": [sys.executable, "-c", program], "timeout_s": .6}
    write_json(toy["contract_path"], toy["contract"])
    rc, error = execute(toy)
    assert rc != 0 and "timed out" in error
    candidates = list((toy["workspace"] / "engine_candidates").iterdir())
    pid = int((candidates[0] / "child.pid").read_text())
    assert not running(pid), "timed-out stage left its observed child executing"
