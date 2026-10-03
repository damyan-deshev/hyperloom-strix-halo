# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""CLI/session and specialist-dispatch integration for native engine campaigns."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .contract import contract_pins, load_request, read_sealed, seal_contract
from .io import EngineError


ENGINE_DOMAIN = "engine_specialist"


def configure_engine_session(args: Any, state: Any, session_dir: Path) -> None:
    """Seal once and restore on resume; the old custom path is unchanged unless opted in."""
    requested = getattr(args, "engine_contract", None)
    record = dict(getattr(state, "engine_contract", None) or {})
    if not requested and not record:
        return
    if state.framework != "custom" or state.benchmark_backend != "bypass" or int(state.nodes) != 1:
        raise EngineError("Engine mode currently requires custom + bypass + single node")
    if record:
        sealed = read_sealed(Path(record["path"]), record["sha256"])
        if requested and load_request(Path(requested)) != sealed["request"]:
            raise EngineError("Cannot change an engine contract on resume; start a new session")
        if Path(state.framework_repo_path).resolve() != Path(sealed["source_root"]):
            raise EngineError("Cannot change the engine source root on resume")
        if Path(state.model_path).resolve() != Path(sealed["model"]):
            raise EngineError("Cannot change the engine input model on resume")
    else:
        if getattr(args, "resume_from", None):
            raise EngineError("Cannot enable engine mode in an existing non-engine campaign")
        record = seal_contract(
            Path(requested), source=Path(state.framework_repo_path), model=Path(state.model_path),
            destination=session_dir / "engine" / "contract.json",
        )
    sealed = read_sealed(Path(record["path"]), record["sha256"])
    record.update(throughput_unit=sealed["request"]["throughput_unit"], workload_id=sealed["request"]["workload_id"])
    state.engine_contract = record
    state.operator_extra_env.update(contract_pins(record))
    os.environ["INFERENCE_OPTIMIZER_EXTRA_ENV"] = json.dumps(state.operator_extra_env)
    os.environ.update(contract_pins(record))


def warm_engine_specialist(params: dict[str, Any], state: Any) -> None:
    """Route engine authors through the existing whole-machine GPU benchmark lease."""
    if params.get("domain") != ENGINE_DOMAIN:
        return
    record = getattr(state, "engine_contract", None) or {}
    if not record:
        raise EngineError("engine_specialist requires an operator engine contract")
    sealed = read_sealed(Path(record["path"]), record["sha256"])
    # Research remains read-only. Authoring uses a time-shared whole-machine lease,
    # so a one-GPU host does not need a spare card.
    if params.get("mode", "patch") == "patch":
        params.update(mode="patch", bench=True, needs_gpu=True)
        if params.get("task_kind") in ("framework_local_explore", "framework_authoring", "explore_apply_retry"):
            params["task_kind"] = "engine_authoring"
    notes = (
        "\n\nENGINE EXPERIMENT CONTRACT (operator-owned; do not edit):\n"
        f'Contract path: {record["path"]}\nContract SHA-256: {record["sha256"]}\n'
        f'Editable recipe: {sealed["request"]["recipe"]}\n'
        f'Workload: {sealed["request"]["workload_id"]}\n'
        f'Objective: output_throughput in {sealed["request"]["throughput_unit"]}; maximize, do not invert to latency.\n'
        f'Reference targets (advisory only): {json.dumps(sealed["request"]["reference_targets"])}\n'
        "For exploratory measurement on your leased GPU, use:\n"
        "python -m hyperloom.engine --contract <contract path> --contract-sha <SHA-256> "
        "--source <your isolated worktree> --output <your scratch result directory>\n"
        "Deliver source/recipe diffs, not cache paths. Integration rebuilds the accepted source independently.\n"
    )
    current_best = getattr(state, "current_best", None) or {}
    if isinstance(current_best, dict) and current_best.get("workspace"):
        notes += f'Current accepted measurement workspace: {current_best["workspace"]}\n'
        notes += "Inspect engine_reference.json there for the measured advisory reference gap.\n"
    params["notes"] = str(params.get("notes") or "").split("\n\nENGINE EXPERIMENT CONTRACT", 1)[0] + notes
