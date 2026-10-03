# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Native experiment units without diffusion's reciprocal-throughput assumption."""

from __future__ import annotations

from typing import Any


def format_metric(framework: str | None, throughput: float | int | None, *,
                  engine_contract: dict[str, str] | None = None) -> str:
    """Preserve the old display unless the experiment explicitly selects native mode."""
    if engine_contract:
        unit = engine_contract.get("throughput_unit", "contract units")
        return f"{float(throughput):.1f} {unit}" if throughput is not None else f"n/a {unit}"
    from hyperloom.inference_optimizer.framework_registry import format_primary_metric

    return format_primary_metric(framework, throughput)


def mode_summary(state: Any) -> str:
    """Make native authoring and its immutable experiment visible to Orchestration."""
    record = getattr(state, "engine_contract", None) or {}
    if not record:
        return ""
    return (
        "native_engine_mode=true; internal authoring domain=engine_specialist; "
        f"workload_id={record.get("workload_id", "(see sealed contract)")}; "
        f"objective_unit={record.get("throughput_unit", "(see sealed contract)")}; "
        "custom is only benchmark transport, NOT a diffusion assumption. "
        "Source/build/prepack may change; evaluator, original model and experiment stay fixed. "
        "Reference targets are advisory; independent KEEP/REVERT remains authoritative. "
        f"contract={record["path"]} sha256={record["sha256"]}"
    )
