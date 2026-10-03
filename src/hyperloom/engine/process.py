# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Bounded, logged process execution using Hyperloom's existing process-tree cleanup."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from hyperloom.common.proctree import Tree, collect_tree, kill_tree

from .io import EngineError


def run_logged(argv: list[str], *, cwd: Path, env: dict[str, str], log: Path, deadline: float) -> int:
    """Run one synchronous build/evaluation process; never leave known descendants running."""
    if os.name != "posix":
        raise EngineError("Native engine campaigns currently require a POSIX host")
    if time.monotonic() >= deadline:
        raise EngineError("Engine process deadline exhausted before launch")
    log.parent.mkdir(parents=True, exist_ok=True)
    known: dict[int, int] = {}
    with log.open("wb") as sink:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
        last_scan = 0.0
        try:
            while proc.poll() is None:
                now = time.monotonic()
                if now - last_scan >= 0.5:
                    known.update(collect_tree([proc.pid]).members)
                    last_scan = now
                remaining = deadline - now
                if remaining <= 0:
                    raise EngineError(f'Engine command timed out: {argv[0]}; log: {log}')
                if log.stat().st_size > 64 * 1024 * 1024:
                    raise EngineError(f'Engine command exceeded the 64 MiB log limit: {log}')
                try:
                    proc.wait(timeout=min(0.2, remaining))
                except subprocess.TimeoutExpired:
                    continue
            if log.stat().st_size > 64 * 1024 * 1024:
                raise EngineError(f'Engine command exceeded the 64 MiB log limit: {log}')
            return int(proc.returncode)
        finally:
            known.update(collect_tree([proc.pid]).members)
            tree = Tree(members=tuple(known.items()), groups=(proc.pid,), roots=frozenset({proc.pid}))
            if not kill_tree(tree, grace_sec=1.0, confirm_sec=1.0):
                raise EngineError(f'Engine command left surviving processes: {argv[0]}')
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired as exc:
                raise EngineError(f'Engine command could not be reaped: {argv[0]}') from exc
