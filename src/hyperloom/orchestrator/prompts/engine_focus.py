# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Domain mandate for a source-specialized native inference engine author."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .specialist_prompt_builder import SpecialistPromptInputs


def focus_engine_specialist(inp: SpecialistPromptInputs) -> list[str]:
    """Describe engine-level freedom without widening the existing execution boundary."""
    return [
        'The model, hardware, workload and correctness contract are fixed; the engine implementation is mutable.',
        'Work in your isolated SOURCE worktree. You may change native C/C++/HIP, Python, build files,',
        'graph execution, dispatch, scheduler, allocation/residency, fusion, kernels, loading and weight layouts.',
        'Prefer measured bottlenecks over a prescribed implementation. A reference engine is a performance',
        'comparison, not a design specification or a promise that its speed is attainable under this contract.',
        '',
        'When GPU cards are leased to this task, iterate: hypothesize -> edit -> build -> microbenchmark ->',
        'inspect -> validate. On a CPU-only dispatch, author from evidence; do not bypass the GPU lease.',
        'The Coordinator still owns independent end-to-end correctness and KEEP/REVERT. Exploratory timings',
        'are evidence, never permission to self-promote a candidate. Keep the complete workload matrix fixed.',
        '',
        'The editable engine recipe is named in the operator contract. Build outputs belong outside the source',
        'tree in the candidate cache. Every source/recipe identity gets its own binary and optional derived model.',
        'Use the native engine runner for exploratory builds so those outputs have reproducible provenance.',
        'Never change the evaluator, its thresholds/data, the sealed contract or the original model weights.',
        'A larger prepacked representation is allowed only as a separate derived artifact; account for its memory',
        'and preparation cost. Weight storage bits are not automatically the compute instruction precision.',
        '',
        'Deliver a coherent source diff (including new files and the build/prepack recipe where changed).',
        'Do not put model bytes, binaries, absolute cache paths or a benchmark-score override in the patch.',
        'Do not alter system drivers or unrelated running processes. Only use kernels supported and verified',
        f'on the actual target {inp.gpu_type or "GPU"}; do not substitute CDNA assumptions for RDNA capabilities.',
    ]
