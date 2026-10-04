# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Portable artifact kits, content verification and relocated functional replay.

Original weights, Hyperloom/Python, compilers and platform libraries are explicit
external requirements. Hash verification, packaged-runtime validation and rebuild
validation are distinct operations; a kit does not claim dependency closure.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from . import artifacts, execution, history
from .contract import EngineContractError, digest, read_json, relative_path
from .process import run_stage


def _copy_evidence(session: Path, destination: Path) -> None:
    for experiment in sorted(session.rglob("engine_candidates/*/experiment.json")):
        control = experiment.parent / "candidate.json"
        if not control.exists():
            control = experiment.parent / "failure.json"
        sealed = read_json(control, max_bytes=None).get("evidence") if control.exists() else None
        if sealed:
            artifacts.assert_evidence(experiment.parent, sealed)
        target = destination / "experiments" / experiment.parent.name
        for path in experiment.parent.rglob("*"):
            if path.is_file() and path.resolve().is_relative_to(experiment.parent.resolve()):
                output = target / path.relative_to(experiment.parent)
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, output)
        if sealed:
            artifacts.assert_evidence(experiment.parent, sealed)
    for path in (session / "state.json", session / "reports" / "optimization_journal.json"):
        if path.is_file():
            target = destination / "coordinator" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    (destination / "LAB_NOTEBOOK.md").write_text(history.notebook(session), encoding="utf-8")


def _recipe(manifest: dict[str, Any], contract: dict[str, Any], candidate: Path) -> dict[str, Any]:
    replacements = {
        str(candidate): "{candidate}",
        manifest["source"]["root"]: "{source}",
        manifest["model"]["root"]: "{model}",
        sys.executable: "{python}",
    }
    replacements.update(
        {
            old: "{harness}/" + str(Path(new).relative_to("harness"))
            for old, new in manifest["snapshot"]["harness_paths"].items()
        }
    )
    # Longest paths first keep a parent substitution from consuming a child.
    commands = {}
    for stage, command in contract["commands"].items():
        argv = list(command["argv"])
        for old, new in sorted(replacements.items(), key=lambda item: -len(item[0])):
            argv = [value.replace(old, new) for value in argv]
        commands[stage] = {**command, "argv": argv}
    baseline_id = manifest.get("performance", {}).get("confirmation", {}).get("baseline_candidate_id", candidate.name)
    return {
        "commands": commands,
        "source": f"experiments/{candidate.name}/source",
        "harness": f"experiments/{candidate.name}/harness",
        "git_head": manifest["snapshot"]["git_head"],
        "git_bundle": f"experiments/{candidate.name}/source.bundle" if manifest["snapshot"]["git_bundle"] else "",
        "runtime": f"experiments/{candidate.name}/build",
        "derived": f"experiments/{candidate.name}/derived",
        "baseline_id": baseline_id,
        "baseline_runtime": f"experiments/{baseline_id}/build",
        "baseline_derived": f"experiments/{baseline_id}/derived",
        "environment": manifest.get("launch_environment", {}),
    }


def create_kit(
    *, session: Path, receipt: dict[str, Any], contract_hash: str, decision: dict[str, Any], destination: Path
) -> dict[str, Any]:
    """Publish a complete versioned kit only after every copied payload is sealed."""
    manifest = artifacts.load_receipt(receipt, session=session, contract_hash=contract_hash)
    candidate = Path(receipt["manifest_path"]).parent
    if "snapshot" not in manifest:
        raise EngineContractError("candidate has no preserved source/harness; rerun before portable export")
    if destination.exists():
        existing = verify_kit(destination)
        if existing["candidate_id"] != candidate.name or existing["decision"] != decision:
            raise EngineContractError("release destination already belongs to another settlement")
        return {"directory": str(destination), "manifest_sha256": artifacts.file_hash(destination / "release.json")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    staging.mkdir()
    try:
        _copy_evidence(session, staging)
        with (staging / "LAB_NOTEBOOK.md").open("a", encoding="utf-8") as stream:
            stream.write(f"\nThis kit publishes candidate `{candidate.name}` with decision `{decision['decision']}`.\n")
        contract = read_json(candidate / "contract.json")
        artifacts.write_json(staging / "contract.json", contract)
        document = {
            "version": 1,
            "candidate_id": candidate.name,
            "contract_sha256": contract_hash,
            "decision": decision,
            "model": manifest["model"],
            "machine": manifest["machine"],
            "performance": manifest.get("performance", {}),
            "recipe": _recipe(manifest, contract, candidate),
            "external_requirements": [
                "original model with the recorded content/mode identity",
                "Hyperloom with native engine release support and Python/psutil",
                "recorded compiler, GPU driver and runtime dependencies; declared harness imports",
            ],
            "scope": "portable payload and replay recipes; dependency closure and bit-identical rebuild are unproven",
            "payload": {
                "files": {
                    name: {"sha256": row["sha256"], "size_bytes": row["size_bytes"], "mode": row["stamp"][-1]}
                    for name, row in artifacts.inventory(staging)["files"].items()
                }
            },
        }
        artifacts.write_json(staging / "release.json", document)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return {"directory": str(destination), "manifest_sha256": artifacts.file_hash(destination / "release.json")}


def verify_kit(directory: Path, *, model: Path | None = None, manifest_sha256: str | None = None) -> dict[str, Any]:
    """Rehash all relocated payloads, refusing missing, changed or extra files."""
    directory = directory.resolve(strict=True)
    if manifest_sha256 is not None and artifacts.file_hash(directory / "release.json") != manifest_sha256:
        raise EngineContractError("release manifest differs from its published SHA-256")
    document = read_json(directory / "release.json", max_bytes=None)
    if document.get("version") != 1:
        raise EngineContractError("unsupported release kit version")
    actual = {
        str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file() and p != directory / "release.json"
    }
    expected = document["payload"]["files"]
    if actual != set(expected):
        raise EngineContractError("release payload membership changed")
    for name, row in expected.items():
        path = directory / relative_path(name, "release payload")
        if path.is_symlink() or not path.resolve().is_relative_to(directory):
            raise EngineContractError("release payload must be contained regular files")
        if artifacts.file_hash(path) != row["sha256"] or artifacts.stamp(path)[-1] != row["mode"]:
            raise EngineContractError(f"release payload changed: {name}")
    if digest(read_json(directory / "contract.json")) != document["contract_sha256"]:
        raise EngineContractError("release contract identity changed")
    if (
        model is not None
        and artifacts.inventory(model, allow_external_links=True)["sha256"] != document["model"]["sha256"]
    ):
        raise EngineContractError("external model identity differs from the qualified original")
    return document


def replay_kit(
    directory: Path,
    *,
    model: Path,
    workspace: Path,
    rebuild: bool,
    timeout_s: float,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate packaged runtime, or rebuild/prepare and validate in a fresh workspace."""
    directory, workspace = directory.resolve(strict=True), workspace.resolve()
    model = model.resolve(strict=True)
    if workspace.is_relative_to(directory) or directory.is_relative_to(workspace):
        raise EngineContractError("replay workspace and sealed kit must be disjoint")
    if workspace.is_relative_to(model) or model.is_relative_to(workspace):
        raise EngineContractError("replay workspace and original model must be disjoint")
    document = verify_kit(directory, model=model, manifest_sha256=manifest_sha256)
    recipe = document["recipe"]
    candidate = workspace / uuid.uuid4().hex
    candidate.mkdir(parents=True)
    for name in ("build", "derived", "profile", "qualification"):
        (candidate / name).mkdir()
    source = candidate / "source"
    if recipe["git_bundle"]:
        subprocess.run(
            ["git", "clone", "-q", "--no-checkout", str(directory / recipe["git_bundle"]), str(source)],
            check=True,
            capture_output=True,
            timeout=60,
        )
        subprocess.run(
            ["git", "-C", str(source), "reset", "--mixed", recipe["git_head"]],
            check=True,
            capture_output=True,
            timeout=30,
        )
    shutil.copytree(directory / recipe["source"], source, dirs_exist_ok=True)
    shutil.copytree(directory / recipe["harness"], candidate / "harness")
    substitutions = execution.substitutions(directory / "contract.json", source, model.resolve(), candidate)
    substitutions.update(
        {
            "kit": str(directory),
            "harness": str(candidate / "harness"),
            "baseline_id": recipe["baseline_id"],
            "baseline_build": str(directory / recipe["baseline_runtime"]),
            "baseline_derived": str(directory / recipe["baseline_derived"]),
        }
    )
    if not rebuild:
        substitutions.update(
            {"build": str(directory / recipe["runtime"]), "derived": str(directory / recipe["derived"])}
        )
    stages = ["build", "prepare", "validate"] if rebuild else ["validate"]
    deadline = time.monotonic() + timeout_s
    evidence = []
    for stage in stages:
        if stage not in recipe["commands"]:
            continue
        scoped = execution.for_stage(substitutions, stage)
        base_env = dict(os.environ)
        for name, value in recipe["environment"].items():
            if value is None:
                base_env.pop(name, None)
            else:
                base_env[name] = value
        evidence.append(
            run_stage(
                stage,
                recipe["commands"][stage],
                substitutions=scoped,
                env=execution.environment(base_env, scoped),
                source=source,
                candidate=candidate,
                deadline=deadline,
            )
        )
    validation = read_json(candidate / "validation.json")
    if validation.get("candidate_id") != candidate.name or validation.get("passed") is not True:
        raise EngineContractError("relocated runtime validation failed")
    contract = read_json(directory / "contract.json")
    if contract["version"] == 2:
        from .evidence import validate_numerics

        validate_numerics(contract["qualification"], validation)
    verify_kit(directory, model=model, manifest_sha256=manifest_sha256)
    result = {
        "level": "rebuild_and_numerical_validation" if rebuild else "packaged_runtime_numerical_validation",
        "passed": True,
        "candidate_id": document["candidate_id"],
        "validation": validation,
        "stages": evidence,
        "bit_identical_rebuild": "not asserted",
    }
    artifacts.write_json(candidate / "replay.json", result)
    return result


def export_session(session: Path, destination: Path) -> dict[str, Any] | None:
    """Export the final selected runtime with all attempts, including later failures."""
    session = session.resolve()
    selection = session / "engine_active.json"
    if not selection.exists():
        selection = session / "engine_baseline.json"
    if not selection.exists():
        return None
    decision = read_json(selection)
    manifest = read_json(Path(decision["receipt"]["manifest_path"]), max_bytes=None)
    return create_kit(
        session=session,
        receipt=decision["receipt"],
        contract_hash=manifest["contract_sha256"],
        decision=decision,
        destination=destination,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "verify", "validate", "rebuild"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--timeout-s", type=float, default=3600)
    parser.add_argument("--manifest-sha256", help="Published root manifest identity, kept outside the kit")
    args = parser.parse_args()
    if args.action == "export":
        if args.destination is None:
            parser.error("export requires --destination")
        result = export_session(args.path, args.destination)
        if result is None:
            raise EngineContractError("session has no qualified baseline or accepted runtime to export")
    elif args.action == "verify":
        result = {
            "passed": True,
            "level": "payload_hash_verification",
            "candidate_id": verify_kit(args.path, model=args.model, manifest_sha256=args.manifest_sha256)[
                "candidate_id"
            ],
        }
    else:
        if args.model is None or args.workspace is None:
            parser.error("validate/rebuild require --model and --workspace")
        result = replay_kit(
            args.path,
            model=args.model,
            workspace=args.workspace,
            rebuild=args.action == "rebuild",
            timeout_s=args.timeout_s,
            manifest_sha256=args.manifest_sha256,
        )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
