# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Seal native-engine contracts outside mutable source and restore them on resume."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .contract import CONTRACT_ENV, EngineContractError, canonical_json, load_contract, validate_contract


def launch_contract() -> dict[str, Any]:
    """Resolve the explicit launch contract, or the ordinary non-engine path."""
    raw = os.environ.get(CONTRACT_ENV, "").strip()
    return load_contract(Path(raw)) if raw else {}


def prepare_launch(args: Any, framework: str) -> None:
    """Resolve --engine-contract before custom-workload entrypoint validation."""
    raw = str(getattr(args, "engine_contract", None) or os.environ.get(CONTRACT_ENV, "")).strip()
    if not raw:
        return
    if framework != "custom":
        raise EngineContractError("--engine-contract currently requires --framework custom")
    if int(getattr(args, "nodes", 1) or 1) != 1 or int(getattr(args, "tp", 1) or 1) != 1:
        raise EngineContractError("native engine campaigns currently require one node and --tp 1")
    path = Path(raw).expanduser().resolve()
    load_contract(path)
    os.environ[CONTRACT_ENV] = str(path)


def bind_session(state: Any, session_dir: Path) -> None:
    """Persist the immutable contract and publish only its session-owned path."""
    contract = getattr(state, "engine_contract", None) or {}
    if not contract:
        os.environ.pop(CONTRACT_ENV, None)
        return
    contract = validate_contract(contract)
    if state.framework != "custom" or int(state.tp or 1) != 1 or int(getattr(state, "nodes", 1) or 1) != 1:
        raise EngineContractError("engine contract requires single-node, single-GPU custom workload")
    source = Path(state.framework_repo_path).resolve()
    destination = Path(session_dir).resolve() / "engine_contract.json"
    if destination.is_relative_to(source):
        raise EngineContractError("session/engine_contract.json must be outside the mutable framework source")
    if destination.exists() and load_contract(destination) != contract:
        raise EngineContractError("session engine contract changed; start a new campaign")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        # Exclusive creation prevents an overlapping launch from replacing the contract.
        with destination.open("x", encoding="utf-8") as stream:
            stream.write(canonical_json(contract) + "\n")
    os.environ[CONTRACT_ENV] = str(destination)
    from .acceptance import recover
    from .transaction import recover_export

    recovered_acceptance = recover(state, Path(session_dir).resolve())
    recovered = recover_export(Path(session_dir).resolve(), contract)
    if (recovered_acceptance is not None or recovered) and getattr(
        state, "stop_reason", ""
    ) == "engine_artifact_settlement_incomplete":
        state.set_stop_reason("")
        state.save(session_dir)


def restore_session(args: Any, state: Any, session_dir: Path) -> None:
    """A resume may not silently change the engine or measurement contract."""
    explicit = str(getattr(args, "engine_contract", None) or "").strip()
    if explicit and load_contract(Path(explicit).expanduser()) != (getattr(state, "engine_contract", None) or {}):
        raise EngineContractError("--engine-contract differs from saved session; start a new campaign")
    bind_session(state, session_dir)
