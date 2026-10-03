# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT

"""Exploratory engine measurement CLI for an already leased specialist worktree."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

from .contract import CONTRACT_ENV, CONTRACT_SHA_ENV
from .runner import run_engine


def main() -> int:
    """Execute one candidate; printing success is not a Coordinator KEEP decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--contract-sha", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    env = dict(os.environ, **{CONTRACT_ENV: str(args.contract.resolve()), CONTRACT_SHA_ENV: args.contract_sha})
    code, error = run_engine(env, args.output.resolve(), timeout_s=args.timeout, source=args.source)
    print(error or f'Exploratory result: {args.output / "inferencex_result.json"}; not a KEEP decision')
    return code


if __name__ == "__main__":
    raise SystemExit(main())
