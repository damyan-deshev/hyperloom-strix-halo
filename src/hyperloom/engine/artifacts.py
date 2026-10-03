# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Candidate-scoped native binaries and optional derived-model artifacts.

The active source/recipe selects an entry. A REVERT selects the previous entry
without changing a global model/binary pointer. Cache publication means BUILT,
never KEEP: the Coordinator's independent gate still owns acceptance.
"""

from __future__ import annotations

import fcntl
import os
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from hyperloom.common.env_safety import GPU_MASK_ENV_NAMES, scrub_benchmark_process_env

from .io import EngineError, contained_path, content_digest, digest_file, digest_json, read_object, write_json
from .process import run_logged
from .recipe import expand_argv, load_recipe, source_identity


@dataclass(frozen=True)
class RuntimeArtifact:
    """Verified, candidate-owned runtime selection for one measurement leg."""

    key: str
    executable: Path
    model: Path
    build_dir: Path
    manifest: Path
    reused: bool


def _build_env(contract: dict[str, Any], recipe: dict[str, Any], env: dict[str, str]) -> dict[str, str]:
    """Limit builds to declared environment inputs so the cache key covers those inputs."""
    keys = set(contract["request"]["cache_env"]) | set(GPU_MASK_ENV_NAMES) | {"HOME", "LANG", "TMPDIR"}
    result = {key: env[key] for key in keys if key in env}
    result.update(recipe["env"])
    result.update(contract["request"]["workload_env"])
    result["PYTHONDONTWRITEBYTECODE"] = "1"
    return scrub_benchmark_process_env(result)


@contextmanager
def _entry_lock(root: Path, key: str, deadline: float) -> Iterator[None]:
    """Serialize the same artifact key without blocking beyond the measurement budget."""
    locks = root / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    path = locks / f'{key}.lock'
    if path.is_symlink():
        raise EngineError("Engine cache lock must not be a symlink")
    with path.open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise EngineError("Engine cache lock deadline exhausted")
                time.sleep(0.05)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _probe_toolchain(contract: dict[str, Any], source: Path, env: dict[str, str], workspace: Path,
                     deadline: float) -> list[dict[str, Any]]:
    results = []
    for index, argv in enumerate(contract["request"]["toolchain_probes"]):
        log = workspace / f'toolchain-{index}.log'
        code = run_logged(argv, cwd=source, env=env, log=log, deadline=min(deadline, time.monotonic() + 30))
        if code != 0:
            raise EngineError(f'Toolchain probe failed ({code}); see {log}')
        results.append({"argv": argv, "output_sha256": digest_file(log)})
    return results


def _read_entry(root: Path, key: str, model: Path) -> RuntimeArtifact | None:
    pointer = root / "keys" / f'{key}.json'
    if not pointer.exists():
        return None
    ref = read_object(pointer)
    if not all(isinstance(ref.get(field), str) for field in ("manifest", "manifest_sha256")):
        raise EngineError("Malformed engine cache index")
    manifest_path = contained_path(root, ref["manifest"], field="cached manifest")
    if digest_file(manifest_path) != ref["manifest_sha256"]:
        raise EngineError("Engine cache manifest changed; refusing stale/tampered runtime")
    meta = read_object(manifest_path)
    if meta.get("schema") != "hyperloom.engine-artifact/1" or meta.get("key") != key or meta.get("status") != "built":
        raise EngineError("Engine cache key/status mismatch")
    if not all(isinstance(meta.get(field), str) for field in ("runtime", "build_digest")):
        raise EngineError("Malformed engine artifact manifest")
    entry = manifest_path.parent
    build = entry / "build"
    if content_digest(build, allow_internal_symlinks=True) != meta["build_digest"]:
        raise EngineError("Cached build bytes changed; refusing stale/tampered runtime")
    runtime = contained_path(build, meta["runtime"], field="runtime")
    effective_model = model
    if meta.get("derived_model"):
        derived = entry / "derived"
        if content_digest(derived) != meta["derived_digest"]:
            raise EngineError("Cached derived-model bytes changed")
        effective_model = contained_path(derived, meta["derived_model"], field="derived_model")
    if not runtime.is_file() or not os.access(runtime, os.X_OK) or not effective_model.exists():
        raise EngineError("Cached runtime/model is missing or not executable")
    return RuntimeArtifact(key, runtime, effective_model, build, manifest_path, True)


def _build_entry(root: Path, key: str, identity: dict[str, Any], recipe: dict[str, Any], source: Path, model: Path,
                 env: dict[str, str], deadline: float) -> RuntimeArtifact:
    entry = root / "entries" / key / uuid.uuid4().hex
    build, derived = entry / "build", entry / "derived"
    build.mkdir(parents=True)
    derived.mkdir()
    bindings = {"source": str(source), "build": str(build), "derived": str(derived),
                "input_model": str(model), "python": sys.executable}
    env = dict(env, ENGINE_SOURCE_ROOT=str(source), ENGINE_BUILD_DIR=str(build),
               ENGINE_DERIVED_DIR=str(derived), ENGINE_INPUT_MODEL=str(model))
    for phase in ("build", "prepare"):
        for index, command in enumerate(recipe[phase]):
            log = entry / "logs" / f'{phase}-{index}.log'
            code = run_logged(expand_argv(command, bindings), cwd=source, env=env, log=log, deadline=deadline)
            if code != 0:
                write_json(entry / "failure.json", {"status": "failed", "phase": phase, "returncode": code})
                raise EngineError(f'Engine {phase} failed ({code}); see {log}')
    if source_identity(source) != identity["source_digest"]:
        raise EngineError("Build/prepack mutated git-visible source; generate files under the build directory")
    if content_digest(model, allow_input_symlinks=True) != identity["model_digest"]:
        raise EngineError("Build/prepack mutated the original model; no artifact was published")
    runtime = contained_path(build, recipe["runtime"], field="runtime")
    if not runtime.is_file() or not os.access(runtime, os.X_OK):
        raise EngineError("Build did not produce the declared executable runtime")
    effective_model = model
    if recipe.get("derived_model"):
        effective_model = contained_path(derived, recipe["derived_model"], field="derived_model")
        if not effective_model.exists():
            raise EngineError("Prepare did not produce the declared derived model")
    meta = {
        "schema": "hyperloom.engine-artifact/1", "status": "built", "key": key, "identity": identity,
        "runtime": recipe["runtime"], "runtime_sha256": digest_file(runtime),
        "build_digest": content_digest(build, allow_internal_symlinks=True), "derived_model": recipe.get("derived_model"),
        "derived_digest": content_digest(derived) if recipe.get("derived_model") else None,
    }
    manifest = entry / "manifest.json"
    write_json(manifest, meta)
    write_json(root / "keys" / f'{key}.json', {
        "manifest": manifest.relative_to(root).as_posix(), "manifest_sha256": digest_file(manifest),
    })
    return RuntimeArtifact(key, runtime, effective_model, build, manifest, False)


def prepare_runtime(contract: dict[str, Any], source: Path, env: dict[str, str], workspace: Path,
                    deadline: float) -> RuntimeArtifact:
    """Build or verify a source-bound runtime without activating it globally."""
    source = source.resolve()
    root, model = Path(contract["request"]["cache_root"]), Path(contract["model"])
    if root.is_relative_to(source) or source.is_relative_to(root):
        raise EngineError("Candidate worktree and artifact cache must be separate")
    deadline = min(deadline, time.monotonic() + contract["request"]["build_timeout_s"])
    if content_digest(model, allow_input_symlinks=True) != contract["model_digest"]:
        raise EngineError("Input model bytes changed since contract sealing")
    recipe = load_recipe(source, contract["request"]["recipe"])
    for key, value in contract["request"]["workload_env"].items():
        if key in recipe["env"] and recipe["env"][key] != value:
            raise EngineError(f'Build recipe conflicts with fixed workload_env: {key}')
    build_env = _build_env(contract, recipe, env)
    toolchain = _probe_toolchain(contract, source, build_env, workspace, deadline)
    identity = {
        "schema": "hyperloom.engine-build-key/1", "source_root": str(source),
        "source_digest": source_identity(source), "model_digest": contract["model_digest"],
        "runtime_id": contract["request"]["runtime_id"], "recipe": recipe,
        "environment_digest": digest_json({k: v for k, v in build_env.items() if k not in GPU_MASK_ENV_NAMES}),
        "toolchain": toolchain,
    }
    key = digest_json(identity)
    with _entry_lock(root, key, deadline):
        cached = _read_entry(root, key, model)
        if cached is not None:
            return cached
        return _build_entry(root, key, identity, recipe, source, model, build_env, deadline)


def verify_runtime(artifact: RuntimeArtifact) -> None:
    """Ensure evaluation did not rewrite binaries or their derived-model inputs."""
    meta = read_object(artifact.manifest)
    if content_digest(artifact.build_dir, allow_internal_symlinks=True) != meta["build_digest"]:
        raise EngineError("Evaluation modified the compiled runtime artifact")
    if meta.get("derived_model"):
        if content_digest(artifact.manifest.parent / "derived") != meta["derived_digest"]:
            raise EngineError("Evaluation modified derived-model bytes")
