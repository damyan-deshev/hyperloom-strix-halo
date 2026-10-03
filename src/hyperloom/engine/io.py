# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Deterministic content identities and atomic metadata for engine artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


class EngineError(ValueError):
    """An invalid contract, unusable candidate, or failed engine qualification."""


def digest_file(path: Path) -> str:
    """Hash complete bytes, streaming even multi-gigabyte model files."""
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical_json(value: Any) -> str:
    """Serialize metadata without non-finite numbers or order-dependent hashes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest_json(value: Any) -> str:
    """Hash a JSON value using the manifest's canonical encoding."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def read_object(path: Path) -> dict[str, Any]:
    """Read a JSON object; reject malformed or ambiguous numeric values."""
    def reject_constant(value: str) -> None:
        raise EngineError(f'Non-finite JSON constant: {value}')

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise EngineError(f'Non-finite JSON number: {value}')
        return number

    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise EngineError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    try:
        obj = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant, parse_float=finite_float, object_pairs_hook=unique_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EngineError(f'Cannot read JSON object at {path}: {exc}') from exc
    if not isinstance(obj, dict):
        raise EngineError(f'Expected a JSON object at {path}')
    return obj


def write_json(path: Path, value: Any) -> None:
    """Publish a complete metadata file atomically, never a partial KEEP marker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(canonical_json(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def content_manifest(root: Path, *, allow_input_symlinks: bool = False, allow_internal_symlinks: bool = False) -> list[dict[str, Any]]:
    """Hash complete content; permit explicitly scoped file links, never directory links."""
    if root.is_symlink() and not allow_input_symlinks:
        raise EngineError(f'Symlink is not an artifact: {root}')
    if root.is_file():
        paths = [root]
    elif root.is_dir():
        paths = sorted(root.rglob("*"))
    else:
        raise EngineError(f'Content path does not exist: {root}')
    records = []
    for path in paths:
        if path.is_symlink():
            internal = allow_internal_symlinks and path.resolve().is_relative_to(root.resolve())
            if not path.is_file() or not (allow_input_symlinks or internal):
                raise EngineError(f'Unsupported symlink in content tree: {path}')
        if path.is_dir():
            continue
        if not path.is_file():
            raise EngineError(f'Non-regular content: {path}')
        records.append({
            "path": path.relative_to(root).as_posix() if path != root else ".",
            "size": path.stat().st_size,
            "executable": bool(path.stat().st_mode & 0o111),
            "sha256": digest_file(path),
            "link": os.readlink(path) if path.is_symlink() else "",
        })
    if not records:
        raise EngineError(f'Empty content tree: {root}')
    return records


def content_digest(root: Path, *, allow_input_symlinks: bool = False, allow_internal_symlinks: bool = False) -> str:
    """Return a portable identity including logical paths, modes and complete bytes."""
    return digest_json(content_manifest(root, allow_input_symlinks=allow_input_symlinks,
                                        allow_internal_symlinks=allow_internal_symlinks))


def relative_path(raw: Any, *, field: str) -> Path:
    """Validate a nonempty portable relative path at the JSON boundary."""
    if not isinstance(raw, str) or not raw.strip() or "\u0000" in raw or "\\" in raw:
        raise EngineError(f'{field} must be a nonempty relative POSIX path')
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts or path == Path("."):
        raise EngineError(f'{field} must stay within its declared root')
    return path


def contained_path(root: Path, relative: Any, *, field: str) -> Path:
    """Resolve a declared relative path without following a link outside its root."""
    path = root / relative_path(relative, field=field)
    if not path.resolve().is_relative_to(root.resolve()):
        raise EngineError(f'{field} escapes its declared root')
    return path
