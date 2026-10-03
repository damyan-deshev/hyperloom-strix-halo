# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Real native builds, independent evaluation and source-driven rollback tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.engine.contract import CONTRACT_ENV, CONTRACT_SHA_ENV, seal_contract
from hyperloom.engine.io import EngineError, read_object
from hyperloom.engine.process import run_logged
from hyperloom.engine.runner import run_engine

CXX = "#include <cstdio>\nint main(){ std::printf(\"%d\\n\", 6 * 7); }\n"
EVALUATOR = '''import json, os, pathlib, subprocess
value = subprocess.check_output([os.environ['ENGINE_EXECUTABLE']], text=True).strip()
model = pathlib.Path(os.environ['ENGINE_MODEL_PATH']).read_bytes()
report = {
    'quality_gate': {'passed': value == '42' and model == b'weights'},
    'output_throughput': 625.0, 'throughput_unit': 'tokens/s',
    'workload_id': os.environ['ENGINE_WORKLOAD_ID'],
    'engine_runtime_key': os.environ['ENGINE_RUNTIME_KEY'],
    'engine_metrics': {'prefill': {'value': 625.0, 'unit': 'tokens/s'}},
}
__MUTATION__
pathlib.Path(os.environ['RESULT_DIR'], 'inferencex_result.json').write_text(json.dumps(report))
'''


@pytest.fixture
def native(tmp_path):
    """A tiny real C++ runtime; no ROCm or model downloads required."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler needed for native runtime integration tests")
    source = tmp_path / "source"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "main.cpp").write_text(CXX)
    model = tmp_path / "model.gguf"
    model.write_bytes(b'weights')
    recipe = {
        "schema_version": 1,
        "build": [[compiler, "{source}/main.cpp", "-o", "{build}/engine"]],
        "runtime": "engine",
    }
    (source / "hyperloom.engine.json").write_text(json.dumps(recipe))
    evaluator = tmp_path / "eval.py"
    evaluator.write_text(EVALUATOR.replace("__MUTATION__", ""))
    script = tmp_path / "eval.sh"
    script.write_text(f'#!/bin/bash\nset -euo pipefail\nexec "{sys.executable}" "{evaluator}"\n')
    request = {
        "schema_version": 1, "runtime_id": "test-cxx-stack", "workload_id": "test-shape-fixed",
        "cache_root": str(tmp_path / "cache"), "benchmark_script": str(script),
        "evaluator_files": [str(evaluator)], "toolchain_probes": [[compiler, "--version"]],
        "reference_targets": [{"metric": "prefill", "unit": "tokens/s", "value": 1250}],
    }
    return SimpleNamespace(root=tmp_path, source=source, model=model, recipe=recipe,
                           request=request, evaluator=evaluator, compiler=compiler, counter=0)


def activate(e, *, reseal=True, source=None):
    """Execute the same entrypoint used by real custom/bypass campaigns."""
    if reseal or not hasattr(e, "env"):
        request_path = e.root / "request.json"
        request_path.write_text(json.dumps(e.request))
        record = seal_contract(request_path, source=e.source, model=e.model, destination=e.root / "sealed.json")
        e.env = {**os.environ, CONTRACT_ENV: record["path"], CONTRACT_SHA_ENV: record["sha256"]}
    e.counter += 1
    workspace = e.root / f'leg-{e.counter}'
    code, error = run_engine(e.env, workspace, timeout_s=20, source=source)
    report = read_object(workspace / "inferencex_result.json") if code == 0 else None
    return code, error, report, workspace


def save_recipe(e):
    (e.source / "hyperloom.engine.json").write_text(json.dumps(e.recipe))


def test_real_build_reuse_candidate_and_source_rollback(native):
    e = native
    code, error, first, _ = activate(e)
    assert code == 0, error
    assert first["quality_gate"]["passed"]
    assert first["engine_runtime"]["cache_reused"] is False
    assert first["engine_reference"]["metrics"][0]["fraction_of_reference"] == 0.5
    first_runtime = first["engine_runtime"]
    code, error, second, _ = activate(e, reseal=False)
    assert code == 0, error
    assert second["engine_runtime"]["cache_reused"] is True
    assert second["engine_runtime"]["runtime_key"] == first_runtime["runtime_key"]
    # Same semantics, different source => newly compiled candidate, not an old binary.
    (e.source / "main.cpp").write_text(CXX.replace("6 * 7", "40 + 2"))
    code, error, changed, _ = activate(e, reseal=False)
    assert code == 0, error
    assert changed["engine_runtime"]["runtime_key"] != first_runtime["runtime_key"]
    assert changed["engine_runtime"]["executable"] != first_runtime["executable"]
    (e.source / "main.cpp").write_text(CXX)
    code, error, reverted, _ = activate(e, reseal=False)
    assert code == 0, error
    assert reverted["engine_runtime"]["runtime_key"] == first_runtime["runtime_key"]
    assert reverted["engine_runtime"]["cache_reused"] is True


def test_derived_weights_are_candidate_owned_and_original_unchanged(native):
    e = native
    e.recipe.update(prepare=[["{python}", "-c",
        "import shutil,sys; shutil.copyfile(sys.argv[1],sys.argv[2])",
        "{input_model}", "{derived}/packed.gguf"]], derived_model="packed.gguf")
    save_recipe(e)
    code, error, report, _ = activate(e)
    assert code == 0, error
    runtime = report["engine_runtime"]
    assert runtime["model"] != str(e.model)
    assert Path(runtime["model"]).read_bytes() == e.model.read_bytes() == b'weights'
    assert Path(runtime["model"]).is_relative_to(e.root / "cache/entries")
    Path(runtime["model"]).write_bytes(b'corrupt')
    code, error, _, workspace = activate(e, reseal=False)
    assert code != 0 and "derived-model bytes changed" in error
    assert not (workspace / "inferencex_result.json").exists()


def test_specialist_worktree_gets_independent_build(native):
    e = native
    code, error, official, _ = activate(e)
    assert code == 0, error
    copy = e.root / "isolated"
    shutil.copytree(e.source, copy)
    code, error, scratch, _ = activate(e, reseal=False, source=copy)
    assert code == 0, error
    assert scratch["engine_runtime"]["runtime_key"] != official["engine_runtime"]["runtime_key"]
    assert scratch["engine_runtime"]["cache_reused"] is False


@pytest.mark.parametrize("change,expected", [
    ("report[\"quality_gate\"][\"passed\"] = False", "correctness"),
    ("report.pop(\"quality_gate\")", "correctness"),
    ("report[\"engine_runtime_key\"] = \"wrong\"", "stale/wrong binary"),
    ("report[\"workload_id\"] = \"changed\"", "workload_id"),
    ("report[\"output_throughput\"] = float(\"nan\")", "JSON"),
    ("report[\"output_throughput\"] = True", "finite and positive"),
])
def test_invalid_evaluation_reports_fail_closed(native, change, expected):
    e = native
    e.evaluator.write_text(EVALUATOR.replace("__MUTATION__", change))
    code, error, _, workspace = activate(e)
    assert code != 0 and expected.lower() in error.lower()
    assert not (workspace / "inferencex_result.json").exists()
    assert (workspace / "engine_failure.json").exists()


def test_source_semantics_regression_does_not_pass(native):
    e = native
    (e.source / "main.cpp").write_text(CXX.replace("6 * 7", "6 * 8"))
    code, error, _, _ = activate(e)
    assert code != 0 and "correctness" in error


def test_changed_build_recipe_invalidates_binary(native):
    e = native
    code, error, first, _ = activate(e)
    assert code == 0, error
    e.recipe["build"][0].insert(1, "-O2")
    save_recipe(e)
    code, error, second, _ = activate(e, reseal=False)
    assert code == 0, error
    assert second["engine_runtime"]["runtime_key"] != first["engine_runtime"]["runtime_key"]


def test_corrupt_cached_runtime_rejected(native):
    e = native
    code, error, first, _ = activate(e)
    assert code == 0, error
    Path(first["engine_runtime"]["executable"]).write_bytes(b'not the built executable')
    code, error, _, _ = activate(e, reseal=False)
    assert code != 0 and "Cached build bytes changed" in error


def test_build_failure_does_not_publish_runtime(native):
    e = native
    (e.source / "main.cpp").write_text("not valid C++")
    code, error, _, workspace = activate(e)
    assert code != 0 and "build failed" in error
    assert not list((e.root / "cache/keys").glob("*.json"))
    assert not (workspace / "inferencex_result.json").exists()


def test_original_model_modified_by_prepare_rejected(native):
    e = native
    e.recipe.update(prepare=[["{python}", "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).write_bytes(b\"oops\")", "{input_model}"]],
        derived_model="packed")
    save_recipe(e)
    code, error, _, _ = activate(e)
    assert code != 0 and "original model" in error
    assert not list((e.root / "cache/keys").glob("*.json"))


def test_source_changed_by_build_rejected(native):
    e = native
    e.recipe["build"].append(["{python}", "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(\"changed\")", "{source}/new.cpp"])
    save_recipe(e)
    code, error, _, _ = activate(e)
    assert code != 0 and "mutated git-visible source" in error


def test_build_timeout_is_bounded_and_has_no_report(native):
    e = native
    e.request["build_timeout_s"] = 0.25
    e.request["toolchain_probes"] = []
    e.recipe["build"] = [["{python}", "-c", "import time; time.sleep(60)"]]
    save_recipe(e)
    start = time.monotonic()
    code, error, _, _ = activate(e)
    assert time.monotonic() - start < 8
    assert code != 0 and "timed out" in error


def test_process_success_and_timeout_cleanup(tmp_path):
    env = dict(os.environ)
    assert run_logged([sys.executable, "-c", "print(\"smoke\")"], cwd=tmp_path, env=env,
                      log=tmp_path / "success.log", deadline=time.monotonic() + 5) == 0
    assert (tmp_path / "success.log").read_text().strip() == "smoke"
    with pytest.raises(EngineError, match="timed out"):
        run_logged([sys.executable, "-c", "import time; time.sleep(20)"], cwd=tmp_path, env=env,
                   log=tmp_path / "timeout.log", deadline=time.monotonic() + 0.3)


def test_actual_custom_bypass_selects_engine_leg(native):
    from hyperloom.orchestrator.actions.executors.bypass_scriptable import run_scriptable

    e = native
    _, _, _, _ = activate(e)
    workspace = e.root / "bypass-leg"
    workspace.mkdir()
    # No ordinary scripts-dir fallback exists: this must execute the engine contract route.
    bench = {"envs": {CONTRACT_ENV: e.env[CONTRACT_ENV], CONTRACT_SHA_ENV: e.env[CONTRACT_SHA_ENV]}}
    code, error = run_scriptable(bench=bench, inferencex_root="", framework="custom", runner_type="radeon8060s",
                                workspace=workspace, timeout_s=20)
    assert code == 0, error
    assert read_object(workspace / "inferencex_result.json")["engine_runtime"]["cache_reused"]


def test_cmake_shared_library_symlinks_and_rpath_survive_activation(native):
    e = native
    cmake = shutil.which("cmake")
    if not cmake:
        pytest.skip("CMake needed for shared-library activation test")
    (e.source / "main.cpp").write_text("#include <cstdio>\nextern int answer();\nint main(){printf(\"%d\\n\", answer());}\n")
    (e.source / "answer.cpp").write_text("int answer(){return 42;}\n")
    (e.source / "CMakeLists.txt").write_text('''cmake_minimum_required(VERSION 3.16)
project(native_activation LANGUAGES CXX)
add_library(answer SHARED answer.cpp)
set_target_properties(answer PROPERTIES VERSION 1.0 SOVERSION 1)
add_executable(engine main.cpp)
target_link_libraries(engine PRIVATE answer)
''')
    e.recipe["build"] = [[cmake, "-S", "{source}", "-B", "{build}"],
                         [cmake, "--build", "{build}", "--parallel", "2"]]
    save_recipe(e)
    code, error, report, _ = activate(e)
    assert code == 0, error
    build = Path(report["engine_runtime"]["executable"]).parent
    assert (build / "libanswer.so").is_symlink()
    code, error, again, _ = activate(e, reseal=False)
    assert code == 0, error
    assert again["engine_runtime"]["cache_reused"] is True


def test_runtime_stack_identity_invalidates_reuse(native):
    e = native
    code, error, first, _ = activate(e)
    assert code == 0, error
    e.request["runtime_id"] = "different-compiler-and-driver-build"
    code, error, second, _ = activate(e)
    assert code == 0, error
    assert first["engine_runtime"]["runtime_key"] != second["engine_runtime"]["runtime_key"]


def test_fixed_workload_environment_overrides_ambient_values(native):
    e = native
    e.request["workload_env"] = {"FIXED_CASES": "13"}
    e.evaluator.write_text(EVALUATOR.replace("__MUTATION__", "assert os.environ[\"FIXED_CASES\"] == \"13\""))
    code, error, _, _ = activate(e)
    assert code == 0, error
    e.env["FIXED_CASES"] = "1"
    code, error, _, _ = activate(e, reseal=False)
    assert code == 0, error


def test_build_cannot_override_fixed_workload_environment(native):
    e = native
    e.request["workload_env"] = {"FIXED_CASES": "13"}
    e.recipe["env"] = {"FIXED_CASES": "1"}
    save_recipe(e)
    code, error, _, _ = activate(e)
    assert code != 0 and "conflicts with fixed workload_env" in error


def test_evaluator_cannot_change_objective_units(native):
    e = native
    e.evaluator.write_text(EVALUATOR.replace("__MUTATION__", "report[\"throughput_unit\"] = \"requests/s\""))
    code, error, _, _ = activate(e)
    assert code != 0 and "objective unit changed" in error


def test_mutating_derived_weights_during_evaluation_is_rejected(native):
    e = native
    e.recipe.update(prepare=[["{python}", "-c",
        "import shutil,sys; shutil.copyfile(sys.argv[1],sys.argv[2])",
        "{input_model}", "{derived}/packed.gguf"]], derived_model="packed.gguf")
    save_recipe(e)
    e.evaluator.write_text(EVALUATOR.replace("__MUTATION__",
        "pathlib.Path(os.environ[\"ENGINE_MODEL_PATH\"]).write_bytes(b\"changed after scoring\")"))
    code, error, _, workspace = activate(e)
    assert code != 0 and "Evaluation modified derived-model" in error
    assert not (workspace / "engine_receipt.json").exists()


def test_malformed_cache_index_is_a_structured_failure(native):
    e = native
    code, error, first, _ = activate(e)
    assert code == 0, error
    key = first["engine_runtime"]["runtime_key"]
    (e.root / "cache/keys" / f'{key}.json').write_text("{}")
    code, error, _, workspace = activate(e, reseal=False)
    assert code != 0 and "Malformed engine cache index" in error
    assert (workspace / "engine_failure.json").exists()
