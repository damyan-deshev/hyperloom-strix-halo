# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Native engine bindings at the common benchmark-materialization boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .contract import CONTRACT_ENV, CONTRACT_SHA_ENV, read_sealed
from .io import EngineError


def validate_engine_benchmark(bench: dict[str, Any], operator_env: dict[str, str]) -> None:
    """A variant cannot unset/replace engine activation or point it at another model/tree."""
    if bench.get('framework') != 'custom' or not operator_env.get(CONTRACT_ENV):
        return
    env = bench.get('envs') or {}
    for name in (CONTRACT_ENV, CONTRACT_SHA_ENV):
        if not operator_env.get(name) or env.get(name) != operator_env[name]:
            raise EngineError(f'Benchmark variant changed or removed an engine contract pin: {name}')
    contract = read_sealed(Path(operator_env[CONTRACT_ENV]), operator_env[CONTRACT_SHA_ENV])
    if Path(str(bench.get('model') or '')).resolve() != Path(contract['model']):
        raise EngineError('Engine benchmark model does not match the sealed input model')
    for name in ('FRAMEWORK_REPO_PATH', 'CUSTOM_REPO_PATH', 'CUSTOM_DIR'):
        if name in env and Path(str(env[name])).resolve() != Path(contract['source_root']):
            raise EngineError(f'Engine benchmark source root changed through {name}')
