# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Preserve measured input bytes and Git provenance before the source is restored."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from . import artifacts
from .contract import EngineContractError


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise EngineContractError("candidate wall budget exhausted while preserving source")
    return remaining


def copy_inventory(record: dict[str, Any], destination: Path, *, deadline: float | None = None) -> None:
    """Materialize regular-file payloads; verify copied bytes and modes."""
    destination.mkdir(parents=True, exist_ok=True)
    root = Path(record["root"])
    for name, row in record["files"].items():
        origin = root if root.is_file() else root / name
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with origin.open("rb") as incoming, target.open("wb") as outgoing:
            for block in iter(lambda: incoming.read(4 * 1024 * 1024), b""):
                _remaining(deadline)
                outgoing.write(block)
        target.chmod(row["stamp"][-1])
        if artifacts.file_hash(target, deadline=deadline) != row["sha256"]:
            raise EngineContractError(f"snapshot changed while copying: {origin}")


def preserve(
    candidate: Path, inputs: dict[str, Any], contract_path: Path, *, deadline: float | None = None
) -> dict[str, Any]:
    """Keep exact source, dirty patch, harness and sealed contract per experiment."""
    copy_inventory(inputs["source"], candidate / "source", deadline=deadline)
    source = Path(inputs["source"]["root"])
    head = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=_remaining(deadline)
    )
    patch = subprocess.run(
        ["git", "-C", str(source), "diff", "--binary", "HEAD"], capture_output=True, timeout=_remaining(deadline)
    )
    if head.returncode == 0:
        (candidate / "source.patch").write_bytes(patch.stdout)
        subprocess.run(
            ["git", "-C", str(source), "bundle", "create", str(candidate / "source.bundle"), "--all", "HEAD"],
            check=True,
            capture_output=True,
            timeout=_remaining(deadline),
        )
    common = Path(os.path.commonpath(list(inputs["harness"]["files"]))).parent
    mapping = {}
    for raw, row in inputs["harness"]["files"].items():
        target = candidate / "harness" / Path(raw).relative_to(common)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw, target)
        if artifacts.file_hash(target, deadline=deadline) != row["sha256"]:
            raise EngineContractError(f"harness changed while copying: {raw}")
        mapping[raw] = str(target.relative_to(candidate))
    shutil.copy2(contract_path, candidate / "contract.json")
    result = {
        "git_head": head.stdout.strip() if head.returncode == 0 else "",
        "dirty_patch": "source.patch" if head.returncode == 0 else "",
        "source": artifacts.inventory(candidate / "source", deadline=deadline),
        "harness_paths": mapping,
        "harness": artifacts.inventory(candidate / "harness", deadline=deadline),
        "git_bundle": "source.bundle" if head.returncode == 0 else "",
    }
    artifacts.write_json(candidate / "snapshot.json", result)
    return result
