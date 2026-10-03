# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Exercise native activation on a CPU: real C++ build, prepack, evaluate and reuse.

This is a plumbing demonstration, NOT an LLM benchmark or a performance claim.
Run with this checkout's src on PYTHONPATH and a new, disposable output directory.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from hyperloom.engine.contract import contract_pins, seal_contract
from hyperloom.engine.io import read_object
from hyperloom.engine.runner import run_engine

CPP = r'''
#include <fstream>
#include <iostream>
#include <string>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream input(argv[1]);
    std::string first;
    if (!(input >> first)) return 3;
    long long sum = 0;
    if (first != "PACKED1") sum = std::stoll(first);
    long long value;
    while (input >> value) sum += value;
    std::cout << sum << "\n";
    return 0;
}
'''

EVALUATOR = r'''
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

original = Path(os.environ["ENGINE_INPUT_MODEL"])
values = [int(v) for v in original.read_text().split()]
expected = sum(values)
argv = [os.environ["ENGINE_EXECUTABLE"], os.environ["ENGINE_MODEL_PATH"]]
subprocess.run(argv, capture_output=True, text=True, check=True)  # explicit warm-up
elapsed = []
correct = True
for _ in range(5):
    start = time.perf_counter()
    result = subprocess.run(argv, capture_output=True, text=True, check=True)
    elapsed.append(time.perf_counter() - start)
    correct = correct and int(result.stdout.strip()) == expected
report = {
    "quality_gate": {"passed": correct, "checks": 5},
    "output_throughput": len(values) / statistics.median(elapsed),
    "throughput_unit": "items/s",
    "workload_id": os.environ["ENGINE_WORKLOAD_ID"],
    "engine_runtime_key": os.environ["ENGINE_RUNTIME_KEY"],
    "engine_metrics": {},
    "note": "CPU plumbing smoke; includes process startup, not model inference",
}
Path(os.environ["RESULT_DIR"], "inferencex_result.json").write_text(json.dumps(report))
'''


def write_json(path: Path, value: object) -> None:
    """Write human-readable demo input, before the operator seals it."""
    path.write_text(json.dumps(value, indent=2) + "\n")


def create_experiment(root: Path) -> tuple[Path, Path, Path]:
    """Create only within a new, user-selected disposable directory."""
    root.mkdir(parents=True, exist_ok=False)
    source = root / "source"
    source.mkdir()
    model = root / "weights.txt"
    model.write_text(" ".join(str(n % 97) for n in range(4096)) + "\n")
    (source / "main.cpp").write_text(CPP)
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        "project(native_engine_smoke LANGUAGES CXX)\n"
        "add_executable(native_smoke main.cpp)\n"
    )
    # A different on-disk representation, not a claim of useful inference prepacking.
    (source / "prepack.py").write_text(
        'from pathlib import Path\nimport sys\n'
        'Path(sys.argv[2]).write_bytes(b"PACKED1\\n" + Path(sys.argv[1]).read_bytes())\n'
    )
    write_json(source / "hyperloom.engine.json", {
        "schema_version": 1,
        "build": [
            ["cmake", "-S", "{source}", "-B", "{build}", "-DCMAKE_BUILD_TYPE=Release"],
            ["cmake", "--build", "{build}", "--parallel", "2"],
        ],
        "runtime": "native_smoke",
        "prepare": [["{python}", "{source}/prepack.py", "{input_model}", "{derived}/weights.packed"]],
        "derived_model": "weights.packed",
    })
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=Native engine smoke", "-c", "user.email=smoke@local.invalid",
                  "commit", "-qm", "Create disposable native smoke fixture"]):
        subprocess.run(["git", "-C", str(source), *args], check=True)
    evaluation = root / "evaluator"
    evaluation.mkdir()
    (evaluation / "evaluate.py").write_text(EVALUATOR)
    script = evaluation / "custom_radeon8060s.sh"
    script.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"\n'
        'exec python3 "$script_dir/evaluate.py"\n'
    )
    request = root / "operator.json"
    write_json(request, {
        "schema_version": 1,
        "recipe": "hyperloom.engine.json",
        "cache_root": str(root / "cache"),
        "runtime_id": "cpu-cmake-smoke-v1",
        "workload_id": "sum-4096-int-values-warm-5-runs-v1",
        "throughput_unit": "items/s",
        "benchmark_script": str(script),
        "evaluator_files": [str(evaluation / "evaluate.py")],
        "build_timeout_s": 60,
        "toolchain_probes": [["cmake", "--version"], ["c++", "--version"]],
        "reference_targets": [],
    })
    return source, model, request


def main() -> int:
    """Build and measure twice; the second pass must use the exact cached artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New disposable directory; must not exist")
    args = parser.parse_args()
    missing = [name for name in ("git", "cmake", "c++", "bash", "python3") if not shutil.which(name)]
    if missing:
        parser.error(f"Required local tools are missing: {', '.join(missing)}")
    root = args.output.expanduser().resolve()
    if root.exists():
        parser.error("--output must be a new directory; the demo never overwrites previous work")
    source, model, request = create_experiment(root)
    record = seal_contract(request, source=source, model=model, destination=root / "sealed.json")
    env = dict(os.environ, **contract_pins(record))
    keys = []
    for name in ("first", "reuse"):
        workspace = root / name
        code, error = run_engine(env, workspace, timeout_s=90)
        if code:
            print(error, file=sys.stderr)
            return code
        report = read_object(workspace / "inferencex_result.json")
        keys.append(report["engine_runtime_key"])
        print(json.dumps({
            "pass": name,
            "correct": report["quality_gate"]["passed"],
            "cache_reused": report["engine_runtime"]["cache_reused"],
            "objective": report["output_throughput"],
            "unit": report["throughput_unit"],
        }))
        if name == "reuse" and (keys[0] != keys[1] or not report["engine_runtime"]["cache_reused"]):
            raise RuntimeError("Expected the second evaluation to select the verified cached runtime")
    print("CPU plumbing smoke passed. No LLM, GPU, agent dispatch or KEEP decision was exercised.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
