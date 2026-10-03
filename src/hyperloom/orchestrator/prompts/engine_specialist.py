# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Native-engine authoring mandate, distinct from serving and diffusion rewrites."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any


def focus(inputs: Any) -> list[str]:
    """Give the engine specialist architectural freedom without changing the test."""
    return [
        "Optimize the **whole native inference engine**, not just launch flags or an individual operator.",
        "The model semantics, hardware, workload and external validation contract are fixed; the source architecture is not.",
        "Read the actual native hot path (C/C++/HIP, graph execution, scheduler, allocator, loader and build system).",
        "Use measured evidence to choose changes: fusion, graph specialization, shape dispatch, persistent buffers,",
        "weight layout/prepacking, kernel implementation, launch amortization and host/device scheduling are all in scope.",
        "Do not assume a diffusion denoising loop, a Python runtime, or that a small kernel speedup improves end-to-end time.",
        "Preserve the required model and workload coverage; a specialized fast path needs a correct fallback outside its domain.",
        "Compile for the actual ISA. On gfx1151 do not import CDNA MFMA/XCD or CK/ASM capability assumptions.",
        "Use supported HIP/Triton/FlyDSL paths only after the installed compiler and a correctness probe demonstrate support.",
        "Never edit the external validator, benchmark driver, sealed contract, original weights, or acceptance thresholds.",
        "Derived layouts belong in candidate-owned storage. No large weights, binaries, or build caches in a source patch.",
        "Return source changes, including build/preparation recipes, as patches_written; the Coordinator rebuilds independently.",
        "A reference implementation is evidence of a measured target, not a design specification or a proven hardware ceiling.",
    ]


def mandate(inputs: Any) -> list[str]:
    """Render the fixed contract and the entrypoint for bounded private experiments."""
    contract = inputs.engine_contract
    rows = ["", "### Native-engine measurement contract", "", json.dumps(contract, sort_keys=True, indent=2)]
    if inputs.allocated_gpu_ids and inputs.bench:
        rows.extend([
            "",
            "You hold the GPU research and benchmark lanes. Within this lease you may build, validate, profile,",
            "and iterate on your isolated worktree. Do not touch any unleased GPU or start persistent services.",
            "Private measurements guide authoring; only the Coordinator's independent run can decide KEEP/REVERT.",
        ])
        if inputs.engine_contract_path:
            root = Path(inputs.engine_contract_path).parent
            scratch = root / "engine_research" / inputs.task_id
            rows.extend([
                "Use the same build/prepare/validate/benchmark contract for each private candidate:",
                shlex.join([
                    "python", "-m", "hyperloom.inference_optimizer.engine.runner",
                    "--contract", str(inputs.engine_contract_path),
                    "--source", inputs.workspace_path, "--model", inputs.engine_model_path,
                    "--workspace", str(scratch),
                ]),
                "The scratch directory is outside your mutable worktree. Each invocation creates a fresh candidate.",
            ])
    else:
        rows.extend(["", "No benchmark GPU lease is attached. Do not run GPU experiments; report the missing lease explicitly."])
    reference = contract.get("reference") or {}
    if reference:
        rows.extend(["", "Reference target (advisory only): " + json.dumps(reference, sort_keys=True)])
        if inputs.current_tput > 0:
            rows.append(f"Current objective/reference ratio: {inputs.current_tput / reference['value']:.4f}.")
        rows.append("Do not relax correctness, change the workload, or stop as 'impossible' merely because progress plateaus.")
    return rows
