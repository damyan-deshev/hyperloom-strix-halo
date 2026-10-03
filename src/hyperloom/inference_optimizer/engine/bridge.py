# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Bind the operator's sealed engine contract to the existing custom benchmark path."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hyperloom.inference_optimizer.framework_paths import resolve_framework_tree

from .artifacts import write_json
from .contract import CONTRACT_ENV, EngineContractError, load_contract
from .runner import run_candidate


def run_engine_benchmark(bench: dict[str, Any], *, workspace: Path, timeout_s: float,
                         env: dict[str, str]) -> tuple[int, str | None]:
    """The parent pins the contract/source/model; a variant cannot replace them."""
    try:
        contract_path = Path(os.environ[CONTRACT_ENV]).resolve(strict=True)
        contract = load_contract(contract_path)
        session_state = contract_path.parent / "state.json"
        # The CLI binds the serialized state to the sealed contract. Direct calls
        # outside a session remain available via the explicit runner CLI instead.
        from .contract import read_json

        state = read_json(session_state)
        if state.get("engine_contract") != contract or state.get("framework") != "custom":
            raise EngineContractError("engine benchmark contract does not match the parent session")
        source = Path(str(state.get("framework_repo_path") or resolve_framework_tree("custom") or "")).resolve(strict=True)
        model = Path(str(state.get("model_path") or "")).resolve(strict=True)
        if not state.get("model_path") or not state.get("framework_repo_path"):
            raise EngineContractError("engine session must pin the original model and mutable source checkout")
        if bench.get("model") and Path(str(bench["model"])).resolve() != model:
            raise EngineContractError("benchmark model differs from the sealed session")
        rc, error = run_candidate(contract_path=contract_path, source=source, model=model,
                                  workspace=workspace, timeout_s=timeout_s, env=env)
        return rc, error
    except (EngineContractError, OSError) as exc:
        error = str(exc)
        write_json(workspace / "inferencex_result.json", {
            "framework": "custom", "quality_gate": {"passed": False}, "status": "failed", "error": error,
        })
        return 2, error
