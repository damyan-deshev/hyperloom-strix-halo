# Optimize a native inference engine

The opt-in `--engine-contract` mode adds a native engine author and a
source-bound build/evaluation path to `custom` workloads. The model, hardware
stack, workload and evaluator are fixed. C/C++/HIP/Python source, build settings,
execution strategy, kernels and a separate prepacked weight representation can
change. This is experimental plumbing, not validated Radeon performance.

The first release supports **Linux, a single node, `custom`, and the `bypass`
benchmark backend**. It uses existing specialist GPU leases, including a
single-GPU machine; a spare GPU is not required. It does not widen the existing
execution permissions or remove Critic/correctness/KEEP gates. Other custom
workloads keep their original authoring and benchmark path.

## Prepare the experiment

Use a dedicated Git worktree as the engine source root, an original local model
outside that worktree, an external evaluator directory, and a separate cache.
Build outputs must be out of tree. Initialize required submodules and commit
an initial `hyperloom.engine.json` recipe. Model/evaluator data must not be
inside the editable source tree.

Example recipe for an engine with a CMake target named `my-engine`:

```json
{
  "schema_version": 1,
  "build": [
    ["cmake", "-S", "{source}", "-B", "{build}", "-DCMAKE_BUILD_TYPE=Release"],
    ["cmake", "--build", "{build}", "--parallel", "8"]
  ],
  "runtime": "bin/my-engine",
  "env": {}
}
```

These are argv arrays, not shell strings. Supported substitutions are
`{source}`, `{build}`, `{derived}`, `{input_model}` and `{python}`. Commands
may explicitly call project scripts. `runtime` is relative to the build
directory and must identify an executable produced by this build.

For a derived representation, add an explicit preparation command and output:

```json
{
  "prepare": [["{build}/bin/my-prepacker", "{input_model}", "{derived}/model.packed"]],
  "derived_model": "model.packed"
}
```

Merge these fields into the complete recipe, retaining `schema_version`,
`build` and `runtime`. This names your own converter; Hyperloom does not provide
a generic GGUF-to-optimized-layout converter. The original weights remain the
reference input. Generated weights live outside the source checkout and are
never included in a source patch.

Create an operator-owned contract outside the source tree, for example:

```json
{
  "schema_version": 1,
  "recipe": "hyperloom.engine.json",
  "cache_root": "/work/engine-cache",
  "runtime_id": "my-gfx1151-host-driver-rocm-compiler-stack-v1",
  "workload_id": "my-fixed-model-prefill-decode-matrix-v1",
  "throughput_unit": "tokens/s",
  "workload_env": {"TEST_CONTEXT": "8192"},
  "benchmark_script": "/work/evaluator/custom_radeon8060s.sh",
  "evaluator_files": ["/work/evaluator/evaluate.py", "/work/evaluator/cases.json"],
  "build_timeout_s": 1800,
  "toolchain_probes": [["cmake", "--version"], ["hipcc", "--version"]],
  "reference_targets": []
}
```

Workload variable names must not start with reserved `ENGINE_` or
`HYPERLOOM_ENGINE_` prefixes. `TEST_CONTEXT` is an illustration, not a universal
inference-engine option. The evaluator must actually consume every relevant
fixed workload setting. `workload_env` overrides ambient benchmark values and
cannot be contradicted by the recipe's build environment.

`runtime_id` is an operator declaration, not automatic hardware discovery.
Record the actual GPU, driver, ROCm, compiler, relevant libraries and memory
configuration. `toolchain_probes` are explicit local argv arrays whose output
hashes enter the cache key. `cache_env` can replace the documented defaults in
`engine/contract.py` to cover additional environment dependencies. Missing
required probes fail rather than silently selecting a different stack.

## Launch

Install/configure Hyperloom's normal agent prerequisites first. Select a
working ROCm environment and use the experimental Radeon bootstrap as needed.
Keep the evaluator shell entrypoint in `--benchmark-scripts-dir` to satisfy
existing custom-framework preflight. Engine mode executes the script pinned
in the contract, not a candidate-supplied substitute.

```bash
export HYPERLOOM_BENCHMARK_BACKEND=bypass
python -m hyperloom.inference_optimizer.cli -v optimize \
  --framework custom \
  --framework-path /work/my-engine \
  --benchmark-scripts-dir /work/evaluator \
  --model /models/my-model.gguf \
  --gpu-type radeon8060s --tp 1 --max-hours 3 \
  --engine-contract /work/operator.json
```

The CLI seals the normalized request, complete original-model content identity,
and benchmark/evaluator file digests into the session's `engine/contract.json`.
Its path/hash are persisted as operator pins. Resume reuses that contract and
refuses a replacement source root, model path, or changed request. A new
workload or stack requires a new session.

## Evaluator interface

The immutable shell script receives `ENGINE_EXECUTABLE`, `ENGINE_BUILD_DIR`,
`ENGINE_SOURCE_ROOT`, `ENGINE_INPUT_MODEL` (original), `ENGINE_MODEL_PATH`
(original or derived), `ENGINE_RUNTIME_KEY`, `ENGINE_RUNTIME_MANIFEST`,
`ENGINE_WORKLOAD_ID`, and `RESULT_DIR`. `MODEL`/`MODEL_PATH` also name the selected
runtime representation. It must launch **that executable with that model**.
The recipe's environment is a build/prepack environment, not arbitrary runtime
benchmark flags. Runtime strategy should be implemented in source or through
an interface the fixed evaluator has explicitly defined.

Write `$RESULT_DIR/inferencex_result.json` containing:

```json
{
  "framework": "custom",
  "workload_kind": "scriptable",
  "workload_id": "the value of ENGINE_WORKLOAD_ID",
  "engine_runtime_key": "the value of ENGINE_RUNTIME_KEY",
  "throughput_unit": "tokens/s",
  "output_throughput": 123.0,
  "quality_gate": {"passed": true},
  "engine_metrics": {"prefill_8k_warm": {"value": 456.0, "unit": "tokens/s"}}
}
```

The numbers above are schema examples, not measurements. Throughput must be
finite and positive, the unit/workload/runtime identity must match, and
`quality_gate.passed` must be the boolean `true`. The evaluator is responsible
for the real numerical/reference tests, tokenization/model equivalence, fixed
shape matrix, latency/memory bounds, repetitions, and cold/warm-cache policy.
A composite objective may be used, but its aggregation rule must remain fixed.
Build, preparation and hash verification are outside the evaluator's timing;
measure and report cold preparation cost separately when it matters.

For profile legs, `PROFILE=1` and the existing
`VLLM_TORCH_PROFILER_DIR`/`SGLANG_TORCH_PROFILER_DIR` output-directory variables
are forwarded. A native evaluator must explicitly capture/export suitable
traces there. There is no universal native-engine profiler adapter in this
release. Without such an adapter, automatic detailed profiling may be absent;
the specialist can use its leased GPU tools to investigate instead.

A reference target is an optional `{metric, value, unit}` object, matched to
`engine_metrics` by exact name/unit in this sealed workload. The runner records
`achieved / reference` in `engine_reference.json`; it is advisory, never a
KEEP decision or termination guarantee. Establish comparable measurements
before adding a Halogen reference. A ratio is not automatically a speedup,
especially for a lower-is-better metric such as latency.

## Build identity, rollback and interruption

The cache key binds Git-visible source content, source-root path, recipe,
original model digest, runtime ID, declared build environment and toolchain
probe outputs. Separate specialist worktrees build independently. Binary and
derived-model bytes are checked before reuse and after evaluation. Build
directories keep their original paths, including internal shared-library
symlinks, so RPATHs are not broken by cache publication.

A cache manifest saying `built` is **not** a KEEP. The active source selects a
runtime. Restoring earlier source/recipe content selects the earlier compatible
cache entry without a global active-model pointer. Dirty/untracked nonignored
source is included; ignored build inputs and arbitrary system dependencies are
not magically tracked. Keep all semantic inputs Git-visible or explicitly
covered by the recipe/probes/runtime ID. Dependency versions and generated Git
version strings can affect builds even when source bytes match.

Before evaluation an `engine_run.json` marker invalidates any previous result.
Only after all checks pass does the runner publish `engine_receipt.json`, bound
to the canonical report bytes. Interrupted, stale or modified reports are not
salvaged as valid measurements by the common benchmark consumer. Independent
Coordinator integration still performs its normal gates.

This is provenance and experimental isolation, **not an operating-system
sandbox**. Use disposable worktrees and read-only mounts for original weights
and evaluators when running source you do not trust. All evaluator imports,
data files and tools that affect correctness need to be covered by the contract
or fixed external environment. Build/preparation side effects outside declared
roots are not prevented by hashing. Cache entries are retained for recovery;
there is no automatic garbage collection or disk-quota enforcement yet.
Whole-model hashing also warms filesystem caches, so a cold-data experiment
must deliberately reestablish its intended state inside its trusted evaluator.

## Local smoke and validation boundary

Run [the CPU smoke](../../examples/native-engine-smoke/README.md) without an
LLM or GPU. The test suite is:

```bash
PYTHONPATH=src python -m pytest src/hyperloom/engine/tests -q
```

The implementation has CPU tests for real C++ and CMake builds, cache
invalidation/reversion, separate derived weights, resume, actual benchmark
consumption, interrupted validation, and Coordinator scheduling with modeled
GPU leases. This does **not** validate an autonomous LLM campaign, ROCm/HIP
compilation, real gfx1151 kernels, end-to-end model correctness or a performance
improvement. Those are the next qualification steps on the target hardware.
