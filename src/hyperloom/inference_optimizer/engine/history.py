# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Durable experiment evidence and an evidence-derived campaign lab notebook."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import artifacts
from .contract import read_json


def record(candidate: Path, event: dict[str, Any]) -> None:
    """Persist each stage boundary without silently replacing damaged history."""
    path = candidate / "experiment.json"
    document = (
        read_json(path, max_bytes=None)
        if path.exists()
        else {"version": 1, "candidate_id": candidate.name, "events": []}
    )
    document["events"].append({"timestamp": datetime.now(timezone.utc).isoformat(), **event})
    artifacts.write_json(path, document)


def notebook(session: Path) -> str:
    """Render preserved attempts, failures and authoritative settlements."""
    lines = [
        "# Native engine campaign lab notebook",
        "",
        "Generated from experiment, candidate and settlement records. Missing evidence stays missing.",
        "",
        "The trusted external harness owns oracle and reset execution. This archive does not establish OS isolation.",
        "",
    ]
    journal = session / "reports" / "optimization_journal.json"
    if journal.exists():
        read_json(journal, max_bytes=None)  # A corrupt canonical journal must not be silently omitted.
        lines += ["Coordinator context: `coordinator/optimization_journal.json`.", ""]
    for path in sorted(session.rglob("engine_candidates/*/experiment.json")):
        candidate = path.parent
        experiment = read_json(path, max_bytes=None)
        lines += [f"## Experiment {experiment['candidate_id']}", ""]
        for event in experiment["events"]:
            detail = event.get("error") or event.get("hypothesis") or ""
            lines.append(f"- {event['timestamp']} — {event.get('stage', 'candidate')}: {event['status']} {detail}")
        manifest_path = candidate / "candidate.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path, max_bytes=None)
            lines += [
                "",
                f"Source SHA-256: `{manifest['source']['sha256']}`; model: `{manifest['model']['sha256']}`.",
                f"Measured objective: {manifest['objective']} {manifest['measurement']['throughput_unit']}.",
            ]
            proof = manifest.get("performance", {})
            if proof:
                lines.append(
                    f"Performance qualification: `{proof['level']}`; eligible for KEEP: {proof['eligible_for_keep']}."
                )
                for phase in ("exploration", "confirmation"):
                    lines.append(
                        f"{phase.capitalize()}: {proof[phase]['gain_pct']:.3f}% matched gain; "
                        f"reasons: {proof[phase]['reasons']}."
                    )
        settlement = candidate / "settlement.json"
        if settlement.exists():
            outcome = read_json(settlement)
            lines += [
                "",
                f"Source settlement: **{outcome['integrate_status']}**; commit `{outcome['source_commit']}`.",
                f"Publication: {outcome.get('release', {}).get('directory', 'not published')}.",
            ]
        else:
            lines += [
                "",
                "No official source settlement recorded. A qualified experiment is not an accepted improvement.",
            ]
        lines += [f"Raw evidence: `experiments/{candidate.name}/`.", ""]
    lines += [
        "## Interpretation limits",
        "",
        "Mechanism explanations and hypotheses are not measurements. Bootstrap intervals describe the supplied pairs;",
        "thermal drift, correlated observations and adaptive selection require operator interpretation.",
        "A fresh confirmation phase reduces reuse of exploratory measurements; it is not a multiple-testing correction.",
        "",
    ]
    return "\n".join(lines)
