#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Hyperloom contributors
# SPDX-License-Identifier: MIT
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
OUT=${1:-$(mktemp -d /tmp/hyperloom-engine-validation.XXXXXX)}
mkdir -p "$OUT"
run() {
    local name=$1
    shift
    python -m pytest -q "$@" --junitxml="$OUT/$name.xml" > "$OUT/$name.log" 2>&1 || {
        cat "$OUT/$name.log"
        return 1
    }
    cat "$OUT/$name.log"
}
TESTS=src/hyperloom/inference_optimizer/tests
run engine "$TESTS/test_engine_mode.py"
run runtime "$TESTS/test_engine_runtime.py"
run transaction "$TESTS/test_engine_transaction.py"
run gpu-lanes "$TESTS/test_framework_whole_machine_gpu.py"
run environment "$TESTS/test_env_safety.py"
# These pre-existing suites are deliberately run in separate processes: the
# rewrite fixtures leave framework environment state that affects custom tests.
run rewrite "$TESTS/test_framework_rewrite_specialist.py"
run custom "$TESTS/test_custom_framework.py"
run integrate src/hyperloom/orchestrator/actions/executors/tests/test_integrate_patch_executor.py \
    src/hyperloom/orchestrator/actions/executors/tests/test_integrate_patch_tree_hygiene.py \
    src/hyperloom/orchestrator/actions/executors/tests/test_integrate_patch_artifacts_unit.py
run gfx1151 src/hyperloom/agents/kernel/tests/test_bypass_roofline.py \
    "$TESTS/test_gpu_board_list_single_source.py" "$TESTS/test_magpie_patcher_unit.py" \
    "$TESTS/test_roofline_ceiling_perfmodel_units.py" src/kernelforge/gemm_tune/tests/test_router.py \
    -k 'radeon or gfx1151'
printf 'Validation logs: %s\n' "$OUT"
