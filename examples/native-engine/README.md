<!-- SPDX-FileCopyrightText: 2026 Hyperloom contributors -->
<!-- SPDX-License-Identifier: MIT -->

# Native engine CPU smoke fixture

This example exercises a real C compiler, an independent checksum oracle, a
candidate-owned prepared file and a measured subprocess workload. It is **not**
an LLM, a GPU benchmark, or evidence that an agent can match a reference engine.
No LLM account or GPU is required for this standalone runner smoke test.

From the Hyperloom checkout, with Python 3.10+, a C compiler and Git installed:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python examples/native-engine/make_fixture.py /tmp/hyperloom-native-demo
python -m hyperloom.inference_optimizer.engine.runner \
  --contract /tmp/hyperloom-native-demo/contract.json \
  --source /tmp/hyperloom-native-demo/source \
  --model /tmp/hyperloom-native-demo/original-weights.bin \
  --workspace /tmp/hyperloom-native-demo/runs/first --timeout-s 120
cat /tmp/hyperloom-native-demo/runs/first/inferencex_result.json
```

The fixture destination must be new. The result contains `quality_gate`, the
measured `runs_per_second`, and an exact candidate manifest receipt. Compilation
and preparation consume the wall budget but are not in the reported throughput.
The timing includes subprocess startup and file reading. It is deliberately not
a microarchitectural measurement.

Modify only `source/` and repeat the runner to create a different candidate. A
broken C file must fail, not reuse the old executable. Standalone success does
not create `engine_active.json`: that pointer requires the Coordinator's source
KEEP transaction. The tests also exercise actual git KEEP/REVERT using this
compiled-candidate route.

For a real model, replace this fixture with your engine build recipe and a
fixed external model-validation/benchmark harness. See
[Native engine optimization](../../docs/how-to/optimize-native-engine.md).
