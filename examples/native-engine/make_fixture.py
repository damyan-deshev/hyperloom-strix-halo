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
    subprocess.run(["git", "-C", str(source), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "Native engine CPU fixture"], check=True)
    contract = {
        "version": 1, "workload_id": "cpu-checksum-1MiB-v1",
        "identity": {"purpose": "CPU plumbing only; not LLM inference or GPU performance"},
        "workload": {"samples": 5},
        "objective": {"metric": "runs_per_second", "unit": "runs/s"},
        "commands": {stage: {"argv": [sys.executable, str(harness), stage], "timeout_s": 30}
                     for stage in ("build", "validate", "benchmark")},
        "runtime_files": ["engine"], "harness_files": [str(harness)],
        "constraints": {"absolute_error": {"max": 0}},
    }
    contract["commands"]["prepare"] = {"argv": [sys.executable, "{source}/prepare.py"], "timeout_s": 30}
    (destination / "contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
