# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Create a self-contained CPU fixture with source separate from its oracle."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New fixture directory; must not exist")
    destination = parser.parse_args().destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    example = Path(__file__).resolve().parent
    source = destination / "source"
    shutil.copytree(example / "engine", source, ignore=shutil.ignore_patterns("__pycache__"))
    harness = destination / "harness.py"
    shutil.copyfile(example / "harness.py", harness)
    model = destination / "original-weights.bin"
    model.write_bytes(bytes(range(256)) * 4096)
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(source),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "Native engine CPU fixture",
        ],
        check=True,
    )
    contract = {
        "version": 2,
        "workload_id": "cpu-checksum-1MiB-v2",
        "identity": {"purpose": "CPU plumbing only; not LLM inference or GPU performance"},
        "objective": {"metric": "runs_per_second", "unit": "runs/s"},
        "commands": {
            stage: {"argv": [sys.executable, str(harness), stage], "timeout_s": 30}
            for stage in ("qualify", "build", "validate", "benchmark", "confirm")
        },
        "runtime_files": ["engine"],
        "harness_files": [str(harness)],
        "constraints": {"absolute_error": {"max": 0}},
        "qualification": {
            "minimum_pairs": 5,
            "minimum_gain_pct": 1,
            "device": {"architecture": "cpu"},
            "environment_keys": [],
            "capabilities": {"file_read_bytes_per_second": {"unit": "bytes/s"}},
            "cases": {
                "fresh_process": {
                    "cache_state": "fresh process; OS file cache warmed by qualification",
                    "concurrency": 1,
                    "reset_protocol": "new child process per observation; no persistent engine state",
                    "oracle_protocol": "independent Python sum(original bytes), exact uint64 checksum",
                }
            },
            "checks": {"absolute_error": {"max": 0}},
            "metrics": {"runs_per_second": {"unit": "runs/s", "direction": "maximize", "max_regression_pct": 0}},
        },
    }
    contract["commands"]["prepare"] = {"argv": [sys.executable, "{source}/prepare.py"], "timeout_s": 30}
    (destination / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
