# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Bind engine artifacts to the existing, independently graded source transaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import artifacts
from .contract import EngineContractError, digest, number, qualify_measurement, read_json

PENDING_EXPORT = "engine_settlement_pending.json"


def verify_benchmark(bench: dict[str, Any], *, contract: dict[str, Any], session: Path,
                     source: Path, model: Path) -> dict[str, Any]:
    """Before KEEP, require evidence for this exact benchmark and patched source."""
    if bench.get("status") != "succeeded":
        raise EngineContractError("engine benchmark did not succeed")
    workspace = Path(str(bench.get("workspace") or "")).resolve(strict=True)
    if not workspace.is_relative_to(session.resolve()):
        raise EngineContractError("engine benchmark workspace is outside the session")
    raw = read_json(workspace / "inferencex_result.json")
    receipt = raw.get("engine_candidate")
    if not isinstance(receipt, dict):
        raise EngineContractError("engine benchmark has no qualified candidate receipt")
    candidate_id = str(receipt.get("candidate_id") or "")
    expected_manifest = workspace / "engine_candidates" / candidate_id / "candidate.json"
    if not candidate_id or Path(str(receipt.get("manifest_path") or "")).resolve() != expected_manifest.resolve():
        raise EngineContractError("receipt belongs to another benchmark workspace")
    manifest = artifacts.load_receipt(receipt, session=session, contract_hash=digest(contract))
    if Path(manifest["source"]["root"]).resolve() != source.resolve():
        raise EngineContractError("candidate was built from another source root")
    if Path(manifest["model"]["root"]).resolve() != model.resolve():
        raise EngineContractError("candidate used another original model")
    if artifacts.inventory(source, source=True)["sha256"] != manifest["source"]["sha256"]:
        raise EngineContractError("source changed after the measured build")
    artifacts.assert_stable(manifest["model"])
    artifacts.assert_harness_stable(manifest["harness"])
    objective = qualify_measurement(contract, manifest["validation"], manifest["measurement"])
    if raw.get("quality_gate", {}).get("passed") is not True:
        raise EngineContractError("raw benchmark quality gate did not pass")
    for value in (bench.get("output_throughput"), raw.get("output_throughput"), manifest.get("objective")):
        if number(value, "engine objective", positive=True) != objective:
            raise EngineContractError("reported objective is not the qualified candidate measurement")
    bench["engine_candidate"] = receipt
    bench["engine_reference"] = manifest.get("reference", {})
    return receipt


def complete_export(session: Path, contract: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """One durable settlement file makes export-pointer publication replayable."""
    if payload.get("contract_sha256") != digest(contract):
        raise EngineContractError("pending engine export belongs to another contract")
    record = artifacts.settle_receipt(
        payload["receipt"], session=session, contract_hash=digest(contract),
        status=payload["status"], task_id=payload["task_id"], source_commit=payload.get("source_commit", ""),
    )
    (session / PENDING_EXPORT).unlink(missing_ok=True)
    return record


def settle_attempt(*, session: Path, contract: dict[str, Any], receipt: dict[str, Any],
                   status: str, task_id: str, source_commit: str) -> dict[str, Any]:
    """Called only after the source KEEP/REVERT and restore obligations finish."""
    payload = {"version": 1, "contract_sha256": digest(contract), "receipt": receipt,
               "status": status, "task_id": task_id, "source_commit": source_commit}
    pending = session / PENDING_EXPORT
    if pending.exists() and read_json(pending) != payload:
        raise EngineContractError("an earlier engine export is still pending; resume it before another integration")
    artifacts.write_json(pending, payload)
    return complete_export(session, contract, payload)


def recover_export(session: Path, contract: dict[str, Any]) -> dict[str, Any] | None:
    """Retry only an explicitly recorded completed source transaction on resume."""
    pending = session / PENDING_EXPORT
    return complete_export(session, contract, read_json(pending)) if pending.exists() else None
