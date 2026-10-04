# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Attach native publication obligations to the source transaction before commit."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Any

from .contract import EngineContractError, digest


def _git(source: Path, *argv: str, env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(["git", "-C", str(source), *argv], env=env, text=True, timeout=30).strip()


def prepare(
    *, state: Any, session: Path, source: Path, receipt: dict[str, Any], outcome: dict[str, Any], paths: list[str]
) -> None:
    """Persist an expected tree/parent and graded outcome before Git can advance."""
    index = session / f".engine-index-{uuid.uuid4().hex}"
    env = {**os.environ, "GIT_INDEX_FILE": str(index)}
    try:
        parent = _git(source, "rev-parse", "HEAD")
        _git(source, "read-tree", parent, env=env)
        if paths:
            _git(source, "add", "-A", "--", *paths, env=env)
        tree = _git(source, "write-tree", env=env)
    finally:
        index.unlink(missing_ok=True)
        index.with_name(index.name + ".lock").unlink(missing_ok=True)
    state.pending_integrate["engine_acceptance"] = {
        "version": 1,
        "phase": "prepared",
        "receipt": receipt,
        "contract_sha256": digest(state.engine_contract),
        "parent_commit": parent,
        "expected_tree": tree,
        "source_root": str(source),
        "outcome": outcome,
    }
    state.save(session)


def committed(state: Any, session: Path) -> None:
    """Record a successful source commit/no-op before later finalization can crash."""
    intent = state.pending_integrate["engine_acceptance"]
    source = Path(intent["source_root"])
    head = _git(source, "rev-parse", "HEAD")
    if _git(source, "rev-parse", "HEAD^{tree}") != intent["expected_tree"]:
        raise EngineContractError("committed source tree differs from native KEEP intent")
    if head != intent["parent_commit"] and _git(source, "rev-parse", "HEAD^") != intent["parent_commit"]:
        raise EngineContractError("committed source parent differs from native KEEP intent")
    intent.update({"phase": "accepted", "source_commit": head})
    state.save(session)


def recover(state: Any, session: Path) -> dict[str, Any] | None:
    """Recognize only the recorded commit, restore obligations, then publish its kit.

    An intent with unchanged HEAD is not acceptance. A different commit/tree is
    ambiguous and remains pending rather than being mislabeled or discarded.
    """
    pending = getattr(state, "pending_integrate", {}) or {}
    intent = pending.get("engine_acceptance")
    if not intent:
        return None
    if intent["contract_sha256"] != digest(state.engine_contract):
        raise EngineContractError("pending source acceptance belongs to another contract")
    source = Path(intent["source_root"])
    head = _git(source, "rev-parse", "HEAD")
    if head == intent["parent_commit"] and intent["phase"] == "prepared":
        return None
    tree = _git(source, "rev-parse", "HEAD^{tree}")
    parent_matches = head == intent["parent_commit"] or _git(source, "rev-parse", "HEAD^") == intent["parent_commit"]
    if tree != intent["expected_tree"] or not parent_matches:
        raise EngineContractError("source HEAD does not match the recorded native KEEP intent")
    from hyperloom.orchestrator.actions.executors.integrate_patch import restore_pending_integrate
    from .transaction import settle_attempt

    summary = restore_pending_integrate(pending, keep=True)
    if summary["failed"]:
        raise EngineContractError(f"native source acceptance still requires restore: {summary['failed']}")
    intent["phase"] = "accepted"
    outcome = {**intent["outcome"], "source_commit": head}
    intent["outcome"] = outcome
    state.save(session)
    outcome["engine_settlement"] = settle_attempt(
        session=session,
        contract=state.engine_contract,
        receipt=intent["receipt"],
        status="kept",
        task_id=str(pending["task_id"]),
        source_commit=head,
    )
    state.save(session)
    return outcome
