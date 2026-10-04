# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Candidate-owned build/derived artifacts and content-addressed provenance.

This is an integrity protocol for trusted local engineering, not an OS sandbox.
No large payload is copied into the mutable source tree or a git patch.
"""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from .contract import EngineContractError, canonical_json, digest, read_json, relative_path


def write_json(path: Path, document: dict[str, Any]) -> None:
    """Publish a complete JSON file atomically in its destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(canonical_json(document) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def file_hash(path: Path, *, deadline: float | None = None) -> str:
    """Stream a potentially multi-gigabyte artifact; never read it all into RAM."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            if deadline is not None and time.monotonic() >= deadline:
                raise EngineContractError("candidate wall budget exhausted while hashing artifacts")
            result.update(block)
    return result.hexdigest()


def stamp(path: Path) -> list[int]:
    """Track normal replacement/writes between initial hashing and qualification."""
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise EngineContractError(f"not a regular file: {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_mode & 0o777]


def file_record(path: Path, *, deadline: float | None = None) -> dict[str, Any]:
    """Hash a file only when it is stable across the read."""
    before = stamp(path)
    sha = file_hash(path, deadline=deadline)
    if stamp(path) != before:
        raise EngineContractError(f"file changed while hashing: {path}")
    return {"sha256": sha, "size_bytes": before[2], "stamp": before, "resolved_path": str(path.resolve())}


def _members(root: Path, *, source: bool) -> list[Path]:
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise EngineContractError(f"missing input or output tree: {root}")
    if source:
        proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True,
            capture_output=True,
            timeout=30,
        )
        paths: set[Path] = set()
        for raw in proc.stdout.split(b"\0"):
            if not raw:
                continue
            child = root / os.fsdecode(raw)
            if child.is_dir():  # Materialized submodule, excluding its git metadata.
                paths.update(p for p in child.rglob("*") if ".git" not in p.relative_to(root).parts and p.is_file())
            elif child.exists():
                paths.add(child)
        return sorted(paths)
    result = []
    for child in sorted(root.rglob("*")):
        if child.is_symlink() and child.is_dir():
            raise EngineContractError(f"directory symlinks are not a reproducible artifact tree: {child}")
        if child.is_file():
            result.append(child)
        elif not child.is_dir():
            raise EngineContractError(f"non-regular or broken artifact: {child}")
    return result


def inventory(
    root: Path, *, source: bool = False, allow_external_links: bool = False, deadline: float | None = None
) -> dict[str, Any]:
    """Fingerprint source, model, or a derived tree, including filenames and mode."""
    root = root.resolve()
    files: dict[str, Any] = {}
    for path in _members(root, source=source):
        if not allow_external_links and path.resolve() != root and not path.resolve().is_relative_to(root):
            raise EngineContractError(f"artifact escapes its owner tree: {path}")
        key = path.name if root.is_file() else str(path.relative_to(root))
        files[key] = file_record(path, deadline=deadline)
    content = {name: {k: row[k] for k in ("sha256", "size_bytes")} for name, row in files.items()}
    modes = {name: row["stamp"][-1] for name, row in files.items()}
    return {
        "root": str(root),
        "sha256": digest({"files": content, "modes": modes}),
        "files": files,
        "source": source,
        "method": "sha256_at_start_plus_stat_stability",
    }


def assert_stable(record: dict[str, Any]) -> None:
    """Detect input writes/additions/deletions, without rereading huge weights."""
    root = Path(record["root"])
    members = _members(root, source=bool(record.get("source")))
    names = {p.name if root.is_file() else str(p.relative_to(root)) for p in members}
    if names != set(record["files"]):
        raise EngineContractError(f"tree membership changed during the candidate: {root}")
    for name, row in record["files"].items():
        path = root if root.is_file() else root / name
        if str(path.resolve()) != row["resolved_path"] or stamp(path) != row["stamp"]:
            raise EngineContractError(f"file changed during the candidate: {path}")


def harness_inventory(paths: list[str], source: Path, *, deadline: float | None = None) -> dict[str, Any]:
    """External validators/measurement inputs remain outside patchable source."""
    files: dict[str, Any] = {}
    for raw in paths:
        path = Path(raw).resolve(strict=True)
        if path.is_relative_to(source):
            raise EngineContractError(f"harness input is inside mutable source: {path}")
        files[raw] = file_record(Path(raw), deadline=deadline)
    return {"files": files, "sha256": digest({p: row["sha256"] for p, row in files.items()})}


def assert_harness_stable(record: dict[str, Any]) -> None:
    for raw, row in record["files"].items():
        if str(Path(raw).resolve()) != row["resolved_path"] or stamp(Path(raw)) != row["stamp"]:
            raise EngineContractError(f"external harness changed: {raw}")


def seal_inputs(session: Path, contract_hash: str, model: dict[str, Any], harness: dict[str, Any]) -> None:
    """Pin model and harness bytes on the first run; resumes must use the same."""
    path = session / f"engine-inputs-{contract_hash}.json"
    payload = {"contract_sha256": contract_hash, "model_sha256": model["sha256"], "harness_sha256": harness["sha256"]}
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(canonical_json(payload) + "\n")
    except FileExistsError:
        if read_json(path) != payload:
            raise EngineContractError("original model or external harness changed; start a new campaign") from None


def runtime_inventory(build: Path, names: list[str], *, deadline: float | None = None) -> dict[str, Any]:
    """Require every declared executable/library in this freshly built candidate."""
    for name in names:
        path = build / relative_path(name, "runtime file")
        if not path.resolve().is_relative_to(build.resolve()) or not path.is_file():
            raise EngineContractError(f"missing or escaping runtime file: {name}")
    # Include auxiliary libraries/configuration too, not just the named executable.
    return inventory(build, deadline=deadline)


def candidate_evidence(candidate: Path, *, deadline: float | None = None) -> dict[str, Any]:
    """Seal closed experiment payloads; settlements and receipt are control files."""
    files = {}
    excluded = []
    for path in sorted(candidate.rglob("*")):
        if (
            path in (candidate / "candidate.json", candidate / "settlement.json", candidate / "failure.json")
            or path.is_dir()
        ):
            continue
        name = str(path.relative_to(candidate))
        if not path.is_file() or not path.resolve().is_relative_to(candidate.resolve()):
            excluded.append(name)
            continue
        files[name] = file_record(path, deadline=deadline)
    return {"files": files, "excluded_nonregular": excluded}


def assert_evidence(candidate: Path, record: dict[str, Any]) -> None:
    """Verify original qualification bytes before an exporter may reseal copies."""
    actual = candidate_evidence(candidate)
    if actual != record:
        raise EngineContractError("preserved candidate evidence changed after qualification")


def load_receipt(receipt: dict[str, Any], *, session: Path, contract_hash: str) -> dict[str, Any]:
    """Resolve one exact receipt, never search for a plausible old successful run."""
    path = Path(str(receipt.get("manifest_path") or "")).resolve(strict=True)
    if not path.is_relative_to(session.resolve()) or path.name != "candidate.json":
        raise EngineContractError("candidate manifest must be inside this session")
    if file_hash(path) != receipt.get("sha256"):
        raise EngineContractError("candidate manifest digest mismatch")
    manifest = read_json(path, max_bytes=None)
    if manifest.get("state") != "qualified" or manifest.get("contract_sha256") != contract_hash:
        raise EngineContractError("candidate is unqualified or belongs to another contract")
    if manifest.get("candidate_id") != receipt.get("candidate_id"):
        raise EngineContractError("candidate identity mismatch")
    for name in ("runtime", "derived"):
        record = manifest[name]
        expected = path.parent / ("build" if name == "runtime" else "derived")
        if Path(record["root"]).resolve() != expected.resolve():
            raise EngineContractError(f"{name} does not belong to this candidate")
        assert_stable(record)
    if "snapshot" in manifest:
        assert_stable(manifest["snapshot"]["source"])
        assert_stable(manifest["snapshot"]["harness"])
    if manifest.get("evidence"):
        assert_evidence(path.parent, manifest["evidence"])
    if manifest.get("profile_files"):
        assert_stable(manifest["profile_files"])
    if manifest.get("machine", {}).get("raw"):
        assert_stable(manifest["machine"]["raw"])
    return manifest


def settle_receipt(
    receipt: dict[str, Any], *, session: Path, contract_hash: str, status: str, task_id: str, source_commit: str = ""
) -> dict[str, Any]:
    """Export an accepted candidate; rejected/inert work never changes activation.

    Activation is a resumable *export pointer*, not a deployment or a build cache.
    Every following benchmark still builds its own fresh candidate independently.
    """
    manifest = load_receipt(receipt, session=session, contract_hash=contract_hash)
    decision = "accepted" if status == "kept" else "rejected"
    record = {
        "version": 1,
        "decision": decision,
        "integrate_status": status,
        "task_id": task_id,
        "source_commit": source_commit,
        "receipt": receipt,
        "contract_sha256": contract_hash,
        "source_sha256": manifest["source"]["sha256"],
    }
    path = Path(receipt["manifest_path"]).parent / "settlement.json"
    if path.exists():
        previous_settlement = read_json(path)
        if all(previous_settlement.get(key) == value for key, value in record.items()) and previous_settlement.get(
            "release"
        ):
            from .release import verify_kit

            verify_kit(
                Path(previous_settlement["release"]["directory"]),
                manifest_sha256=previous_settlement["release"]["manifest_sha256"],
            )
            active = session / "engine_active.json"
            current = read_json(active) if active.exists() else {}
            if decision == "accepted" and current.get("receipt") != receipt:
                if current.get("release", {}) != previous_settlement.get("previous_release", {}):
                    raise EngineContractError("a newer active release conflicts with pending publication")
                write_json(active, previous_settlement)
            return previous_settlement
    write_json(path, record)
    if decision == "accepted" and "snapshot" in manifest:
        from .release import create_kit

        previous = session / "engine_active.json"
        record["previous_release"] = read_json(previous).get("release", {}) if previous.exists() else {}
        record["release"] = create_kit(
            session=session,
            receipt=receipt,
            contract_hash=contract_hash,
            decision={k: v for k, v in record.items() if k != "previous_release"},
            destination=session / "engine_releases" / manifest["candidate_id"],
        )
        write_json(path, record)
    if decision == "accepted":
        write_json(session / "engine_active.json", record)
    return record
