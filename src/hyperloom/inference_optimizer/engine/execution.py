# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""The shared command/path environment for candidate execution and kit replay."""

from __future__ import annotations

import sys
from pathlib import Path

from hyperloom.common.env_safety import build_benchmark_env

from .contract import CONTRACT_ENV


def substitutions(contract: Path, source: Path, model: Path, candidate: Path) -> dict[str, str]:
    """Resolve owned native paths, without shell expansion."""
    return {
        "contract": str(contract),
        "source": str(source),
        "model": str(model),
        "candidate": str(candidate),
        "candidate_id": candidate.name,
        "python": sys.executable,
        "build": str(candidate / "build"),
        "derived": str(candidate / "derived"),
        "profile_dir": str(candidate / "profile"),
        "qualification_dir": str(candidate / "qualification"),
        "qualification": str(candidate / "qualification.json"),
        "validation": str(candidate / "validation.json"),
        "result": str(candidate / "measurement.json"),
    }


def for_stage(values: dict[str, str], stage: str) -> dict[str, str]:
    """Confirmation owns a separate result; every command receives its stage name."""
    return {
        **values,
        "phase": stage,
        "result": str(Path(values["candidate"]) / ("confirmation.json" if stage == "confirm" else "measurement.json")),
    }


def environment(base: dict[str, str], values: dict[str, str]) -> dict[str, str]:
    """Apply the existing benchmark secret filter and authoritative native paths."""
    scoped = {f"ENGINE_{key.upper()}": value for key, value in values.items()}
    scoped.update(
        {
            CONTRACT_ENV: values["contract"],
            "MODEL": values["model"],
            "MODEL_PATH": values["model"],
            "RESULT_DIR": values["candidate"],
            "RESULT_FILENAME": Path(values["result"]).stem,
        }
    )
    return build_benchmark_env({}, base, scoped)
