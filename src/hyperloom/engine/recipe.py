# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Candidate-owned build/prepack recipes and the git-visible source they describe."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from hyperloom.common.env_safety import BENCHMARK_SECRET_ENV_NAMES, BLOCKED_UNTRUSTED_ENV_NAMES, GPU_MASK_ENV_NAMES

from .contract import validate_argv
from .io import EngineError, contained_path, digest_file, digest_json, read_object, relative_path


_RECIPE_FIELDS = {"schema_version", "build", "prepare", "runtime", "derived_model", "env"}


def load_recipe(source: Path, recipe_name: str) -> dict[str, Any]:
    """Read a source-controlled recipe, never the operator's immutable evaluator."""
    obj = read_object(contained_path(source, recipe_name, field="recipe"))
    if set(obj) - _RECIPE_FIELDS:
        raise EngineError(f'Unknown engine recipe keys: {sorted(set(obj) - _RECIPE_FIELDS)}')
    if type(obj.get("schema_version")) is not int or obj["schema_version"] != 1:
        raise EngineError("Engine recipe schema_version must be 1")
    for field in ("build", "prepare"):
        commands = obj.get(field, [])
        if not isinstance(commands, list) or (field == "build" and not commands):
            raise EngineError(f'{field} must be an array of argv arrays; build cannot be empty')
        obj[field] = [validate_argv(command, field) for command in commands]
    obj["runtime"] = relative_path(obj.get("runtime"), field="runtime").as_posix()
    derived = obj.get("derived_model")
    if derived is not None:
        obj["derived_model"] = relative_path(derived, field="derived_model").as_posix()
        if not obj["prepare"]:
            raise EngineError("derived_model requires explicit prepare commands")
    elif obj["prepare"]:
        raise EngineError("prepare commands must declare a derived_model output")
    env = obj.get("env", {})
    if not isinstance(env, dict):
        raise EngineError("Recipe env must be a string-to-string object")
    forbidden = BENCHMARK_SECRET_ENV_NAMES | BLOCKED_UNTRUSTED_ENV_NAMES | GPU_MASK_ENV_NAMES
    for key, value in env.items():
        if (not key.isidentifier() or not isinstance(value, str) or "\u0000" in value or key in forbidden
                or key.startswith(("ENGINE_", "HYPERLOOM_ENGINE_")) or key in {"MODEL", "MODEL_PATH", "RESULT_DIR"}):
            raise EngineError(f'Recipe may not override engine/control/credential env key: {key}')
    obj["env"] = env
    return obj


def source_identity(source: Path) -> str:
    """Hash git-visible source bytes/modes, including untracked files and initialized submodules."""
    source = source.resolve()
    try:
        root = subprocess.check_output(["git", "-C", str(source), "rev-parse", "--show-toplevel"], text=True,
                                       stderr=subprocess.PIPE, timeout=30).strip()
        listed = subprocess.check_output(["git", "-C", str(source), "ls-files", "-z", "--cached", "--others",
                                          "--exclude-standard"], stderr=subprocess.PIPE, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise EngineError(f'Engine source must be a git worktree: {source}') from exc
    if Path(root).resolve() != source:
        raise EngineError("Engine source must be the worktree root, not a subdirectory")
    records = []
    for name in sorted(set(os.fsdecode(n) for n in listed.split(b'\0') if n)):
        path = contained_path(source, name, field="source file")
        if not path.exists():
            if path.is_symlink():
                raise EngineError(f'Broken source symlink: {path}')
            continue
        if path.is_dir():
            records.append({"path": name, "submodule": source_identity(path)})
        elif path.is_file():
            records.append({"path": name, "sha256": digest_file(path), "mode": path.lstat().st_mode & 0o177777,
                            "link": os.readlink(path) if path.is_symlink() else ""})
        else:
            raise EngineError(f'Non-regular engine source: {path}')
    if not records:
        raise EngineError("Empty engine source or uninitialized submodule")
    return digest_json(records)


def expand_argv(argv: list[str], bindings: dict[str, str]) -> list[str]:
    """Substitute only known path tokens, leaving code/language braces untouched; no shell."""
    def expand(arg: str) -> str:
        for key, value in bindings.items():
            arg = arg.replace("{" + key + "}", value)
        return arg
    return [expand(arg) for arg in argv]
