# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""External checksum oracle and wall-clock benchmark, not a GPU benchmark."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    contract = json.loads(Path(os.environ["ENGINE_CONTRACT"]).read_text())
    build = Path(os.environ["ENGINE_BUILD"])
    executable = build / "engine"
    derived = Path(os.environ["ENGINE_DERIVED"]) / "weights.bin"
    expected = sum(Path(os.environ["ENGINE_MODEL"]).read_bytes())

    def run(binary: Path, weights: Path) -> int:
        return int(subprocess.check_output([str(binary), str(weights)], text=True, timeout=10))

    stage = sys.argv[1]
    if stage == "qualify":
        start = time.perf_counter()
        values = Path(os.environ["ENGINE_MODEL"]).read_bytes()
        elapsed = time.perf_counter() - start
        raw = {"size_bytes": len(values), "elapsed_s": elapsed}
        (Path(os.environ["ENGINE_QUALIFICATION_DIR"]) / "scan.json").write_text(json.dumps(raw))
        report = {
            "candidate_id": os.environ["ENGINE_CANDIDATE_ID"],
            "device": {"architecture": "cpu"},
            "toolchain": {"cc": subprocess.check_output(["cc", "--version"], text=True).splitlines()[0]},
            "measurements": {
                "file_read_bytes_per_second": {
                    "value": len(values) / elapsed,
                    "unit": "bytes/s",
                    "method": "Python read_bytes; existing OS cache state, not a memory bandwidth roof",
                    "evidence_file": "scan.json",
                }
            },
        }
        Path(os.environ["ENGINE_QUALIFICATION"]).write_text(json.dumps(report))
        return
    if stage == "build":
        subprocess.run(
            ["cc", "-O2", str(Path(os.environ["ENGINE_SOURCE"]) / "engine.c"), "-o", str(executable)], check=True
        )
        return
    value = run(executable, derived)
    passed = value == expected
    if stage == "validate":
        target = Path(os.environ["ENGINE_VALIDATION"])
        payload = {
            "candidate_id": os.environ["ENGINE_CANDIDATE_ID"],
            "passed": passed,
            "cases": {
                name: {"workload": case, "passed": passed, "checks": {"absolute_error": abs(value - expected)}}
                for name, case in contract["qualification"]["cases"].items()
            },
        }
    elif stage in ("benchmark", "confirm"):
        baseline = Path(os.environ["ENGINE_BASELINE_BUILD"]) / "engine"
        baseline_weights = Path(os.environ["ENGINE_BASELINE_DERIVED"]) / "weights.bin"
        cases, work, total_seconds = {}, 0, 0.0
        for name, case in contract["qualification"]["cases"].items():
            pairs = []
            for index in range(contract["qualification"]["minimum_pairs"]):
                order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
                pair = {"pair_id": f"{stage}-{name}-{index}", "order": order}
                for side in order:
                    binary, weights = (baseline, baseline_weights) if side == "baseline" else (executable, derived)
                    start = time.perf_counter()
                    value = run(binary, weights)
                    seconds = time.perf_counter() - start
                    if value != expected:
                        raise ValueError("checksum differs from the independent reference")
                    pair[side] = {"work_units": 1, "elapsed_s": seconds, "metrics": {"runs_per_second": 1 / seconds}}
                work += 1
                total_seconds += pair["candidate"]["elapsed_s"]
                pairs.append(pair)
            cases[name] = {"workload": case, "pairs": pairs}
        target = Path(os.environ["ENGINE_RESULT"])
        payload = {
            "candidate_id": os.environ["ENGINE_CANDIDATE_ID"],
            "workload_id": contract["workload_id"],
            "throughput_unit": "runs/s",
            "runs_per_second": work / total_seconds,
            "absolute_error": abs(value - expected),
            "cases": cases,
            "phase": stage,
            "baseline_candidate_id": os.environ["ENGINE_BASELINE_ID"],
        }
    else:
        raise ValueError(f"unknown stage: {stage}")
    target.write_text(json.dumps(payload) + "\n")


if __name__ == "__main__":
    main()
