# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Bounded foreground stage execution using Hyperloom's process-tree reaper."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

from hyperloom.common.proctree import Tree, collect_tree, group_members, kill_tree, require_process_support, running

from .contract import EngineContractError

MAX_STAGE_LOG_BYTES = 64 * 1024 * 1024


def expand_argv(argv: list[str], substitutions: dict[str, str]) -> list[str]:
    """Replace only named contract placeholders, without shell evaluation."""
    result = []
    for argument in argv:
        for key, value in substitutions.items():
            argument = argument.replace("{" + key + "}", value)
        result.append(argument)
    return result


def run_stage(
    name: str,
    command: dict[str, Any],
    *,
    substitutions: dict[str, str],
    env: dict[str, str],
    source: Path,
    candidate: Path,
    deadline: float,
) -> dict[str, Any]:
    """Run argv with on-disk logs and clean up all observed task-owned children."""
    remaining = min(float(command["timeout_s"]), deadline - time.monotonic())
    if remaining <= 0:
        raise EngineContractError(f"candidate wall budget exhausted before {name}")
    require_process_support()
    stdout_path, stderr_path = candidate / f"{name}.stdout.log", candidate / f"{name}.stderr.log"
    started = time.monotonic()
    stop = started + remaining
    observed: set[tuple[int, int]] = set()
    groups: set[int] = set()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        proc = subprocess.Popen(
            expand_argv(command["argv"], substitutions),
            cwd=source,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            while True:
                tree = collect_tree([proc.pid])
                observed.update(tree.members)
                groups.update(tree.groups)
                if proc.poll() is not None:
                    break
                if time.monotonic() >= stop:
                    raise EngineContractError(f"{name} timed out after {remaining:.3f}s")
                if stdout_path.stat().st_size + stderr_path.stat().st_size > MAX_STAGE_LOG_BYTES:
                    raise EngineContractError(f"{name} exceeded its stage log budget")
                time.sleep(0.05)
            if proc.returncode != 0:
                raise EngineContractError(f"{name} exited with status {proc.returncode}; see {stderr_path}")
        finally:
            # Snapshot repeatedly while children are still reachable. Include same-group
            # children whose parent exited between the last poll and wait.
            for group in groups:
                observed.update((pid, start) for pid, start, _ in group_members(group))
            leftovers = any(running(pid) for pid, _ in observed if pid != proc.pid)
            reaped = kill_tree(
                Tree(tuple(observed), tuple(groups), frozenset({proc.pid})), grace_sec=0.25, confirm_sec=1
            )
            proc.wait(timeout=2)
            if not reaped:
                raise EngineContractError(f"{name} left task-owned processes that could not be reaped")
    if leftovers:
        raise EngineContractError(f"{name} left background children; stages must be foreground and self-contained")
    return {
        "stage": name,
        "status": "succeeded",
        "duration_s": time.monotonic() - started,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
    }
