# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""External checksum oracle and wall-clock benchmark, not a GPU benchmark."""

from __future__ import annotations

import json
import os
import statistics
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

    def run() -> int:
        return int(subprocess.check_output([str(executable), str(derived)], text=True, timeout=10))

    stage = sys.argv[1]
    if stage == "build":
        subprocess.run(["cc", "-O2", str(Path(os.environ["ENGINE_SOURCE"]) / "engine.c"), "-o", str(executable)], check=True)
        return
    value = run()
    passed = value == expected
    if stage == "validate":
        target = Path(os.environ["ENGINE_VALIDATION"])
        payload = {"candidate_id": os.environ["ENGINE_CANDIDATE_ID"], "passed": passed}
    elif stage == "benchmark":
        samples = []
        for _ in range(contract["workload"]["samples"]):
            start = time.perf_counter()
            value = run()
            samples.append(time.perf_counter() - start)
            if value != expected:
                raise ValueError("checksum differs from the independent reference")
        target = Path(os.environ["ENGINE_RESULT"])
        payload = {"candidate_id": os.environ["ENGINE_CANDIDATE_ID"], "workload_id": contract["workload_id"],
                   "throughput_unit": "runs/s", "runs_per_second": 1 / statistics.median(samples),
                   "absolute_error": abs(value - expected), "sample_seconds": samples}
    else:
        raise ValueError(f"unknown stage: {stage}")
    target.write_text(json.dumps(payload) + "\n")


if __name__ == "__main__":
    main()
