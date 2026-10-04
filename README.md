<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-FileCopyrightText: 2026 Damyan Deshev
SPDX-License-Identifier: MIT
-->

# Hyperloom for Strix Halo

**Autonomous performance engineering for the machine you actually own.**

This is an experimental fork of [AMD's Hyperloom](https://github.com/AMD-AGI/Hyperloom),
starting with **Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`)**. Give the harness a
model, an inference engine's source, real hardware, a fixed correctness contract
and a benchmark target. The agent can then investigate, edit, compile, measure
and KEEP/REVERT its way toward a better implementation.

The useful output is an engine you can run, the changes that made it faster, and
enough evidence to reproduce the result. That includes the failed experiments.
They are often where the interesting engineering happened.

**Current status: a working experimental harness, with lifecycle and Codex
subscription checks on Strix. The first real-model GPU campaign is still ahead.**
There is no measured Qwen inference speedup to announce yet.

## Why this fork exists

Local inference has an irritating gap between “the model loads” and “the model
runs as well as it could on this hardware.” Closing it can mean changing serving
flags, scheduling, allocation, execution graphs, native kernels or weight layouts.
A framework tuner reaches only part of that space.

Upstream Hyperloom already supplies a substantial part of the machinery:
coordinator and specialist roles, profiling, framework and kernel optimization,
benchmark handlers, KEEP/REVERT decisions and accumulated engineering knowledge.
This fork extends that machinery toward **whole-engine source optimization** on
Strix Halo, with stronger evidence and a practical terminal interface.

The question we want a run to answer is:

> What is the fastest correct implementation we can actually demonstrate for
> this model, workload and machine — and what did we change to get there?

A successful run identifies the best qualified candidate it explored. It cannot
prove that nobody could write a faster engine tomorrow.

## What one run looks like

The operator supplies a dedicated engine checkout, original weights and an
external contract. The contract fixes workload cases, numerical tolerances and
acceptance rules. The implementation is what the agent gets to change.

~~~text
Pinned model + workload + correctness contract
                    |
          Qualify the actual machine
                    |
     Profile -> propose -> edit -> build -> optional prepare
                    |
      Validate -> paired measurements -> fresh confirmation
                    |
             Official KEEP / REVERT
                    |
          Next experiment, or campaign CLOSE
                    |
       Selected runtime + evidence + lab notebook
~~~

The specialist can work across C/C++/HIP code, build recipes, scheduling,
allocation and optional derived weights. Original weights remain unchanged.
Correctness is checked separately from the benchmark.

The coordinator rebuilds and grades source changes before acceptance. Only an
official source KEEP publishes a new `engine_active.json`. A successful private
experiment or newly built binary does not promote itself.

## What changed from upstream

| Area | This fork adds |
|---|---|
| Strix Halo | Experimental `radeon8060s` / `gfx1151` identity, runner selection and architecture-reference roofs. |
| Native engines | An engine specialist and external build/prepare/validate/benchmark contract covering the native source tree. |
| Acceptance evidence | Opt-in v2 contracts with numerical cases, observed machine evidence, paired timings, fresh confirmation and per-case guardrails. |
| Publication and recovery | Source-owned KEEP receipts, interrupted-publication recovery, coordinator adoption and preserved artifact kits. |
| Codex subscription | Official CLI/SDK authentication through normal `codex login` and `CODEX_HOME`; explicit `auto`, `gateway` and `subscription` routes. |
| Operator interface | `hyperloom-strix` model selection, command preview, explicit expert review and streaming terminal observation. |

The native path currently targets **one node, `--tp 1`**. Existing upstream
framework paths remain available. Their presence does not qualify every
framework, precision or kernel backend on Radeon 8060S.

## What KEEP means

Use a **version 2 engine contract** for the evidence requirements described
here. Version 1 remains supported with its earlier acceptance semantics.

For v2, acceptance needs more than one attractive throughput number:

- numerical checks pass for every declared workload case;
- actual device/toolchain identity and requested machine measurements are preserved;
- baseline and candidate do equal work in paired, alternating-order measurements;
- a separate confirmation command supplies fresh evidence;
- the primary gain and latency, prefill/decode and memory guardrails hold per case;
- the source receipt, built runtime and evidence identify the same candidate.

The first self-comparison establishes a labeled baseline. It cannot claim an
improvement. Profiles locate work worth investigating; benchmarks decide whether
a change helped.

The engine and external harness are trusted local code. Sealing and hashing
their inputs establishes integrity at declared boundaries; it does not provide
an OS sandbox or make an oracle independent by itself. The adapter must execute
its reset, timing and correctness protocols honestly.

Details: [native engine contracts and replay](docs/reference/native-engine-harness.md).

## What you get at the end

KEEP publishes a versioned artifact kit. Normal campaign CLOSE also exports the
preserved attempts, including failures after the last KEEP. A kit can contain:

- source snapshot, Git history and the accepted changes;
- built runtime and declared derived artifacts;
- sealed contract, external harness and build/preparation recipes;
- numerical results, measurements, profiles and stage logs;
- candidate identities, hashes and the acceptance history;
- a generated **`LAB_NOTEBOOK.md`** connecting experiments to outcomes.

Original model weights remain external and are checked against their recorded
identity. Compiler, GPU/runtime libraries and harness dependencies remain
declared requirements for replay.

~~~bash
python -m hyperloom.inference_optimizer.engine.release verify KIT --model ORIGINAL_MODEL
python -m hyperloom.inference_optimizer.engine.release validate KIT --model ORIGINAL_MODEL --workspace REPLAY
python -m hyperloom.inference_optimizer.engine.release rebuild KIT --model ORIGINAL_MODEL --workspace REBUILD
~~~

`verify` checks packaged bytes. `validate` runs the packaged runtime against its
numerical oracle. `rebuild` creates a fresh workspace, rebuilds/prepares and
validates again. Preserve the published root manifest hash outside the kit and
supply it with `--manifest-sha256`.

Several incremental KEEPs are not a substitute for measuring the original and
final engines together. That final comparison still belongs in the real
campaign's qualification. Kits do not imply bit-identical rebuilds, complete
dependency closure or live service deployment.

## Start with the terminal

The tested development environment uses **Python 3.12**. A real Strix campaign
also needs a gfx1151-capable ROCm/toolchain, the chosen engine's build dependencies
and an independently validated model/workload adapter.

Install Python dependencies in a project virtual environment:

~~~bash
git clone https://github.com/damyan-deshev/hyperloom-strix-halo.git
cd hyperloom-strix-halo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[runtime]"
~~~

Install the [official Codex CLI](https://github.com/openai/codex) if you do not
already use it, then complete its normal ChatGPT login:

~~~bash
codex login
codex login status
hyperloom-strix show
hyperloom-strix models
~~~

Routine Strix roles default to **`gpt-6.1-sol` / `xhigh` (Extra high)**.
`models` queries your login's current catalog; availability is account-dependent.
Choose another routine agent with `--agent-model MODEL --effort LEVEL`. The
inference model being optimized is the separate `--model` argument.

**Astra is explicit expert escalation.** Routine campaigns refuse an Astra model.
For a significant review, supply the full brief and a read-only source tree:

~~~bash
hyperloom-strix review \
  --purpose important-review --brief /reviews/brief.md \
  --source /work/engine --output /reviews/result
~~~

This defaults to `gpt-6-astra` / `xhigh` and preserves the brief, report and
model/effort/usage receipt. `--purpose architecture` selects the other expert
purpose. A routine run never invokes this command automatically.

Subscription mode delegates authentication to the official runtime. Hyperloom
does not copy OAuth credentials, and strips API-routing variables from its
subscription children to prevent a silent API-billing fallback. The general
optimizer retains the explicit gateway route.

### Preview a campaign

These are illustrative paths. The checkout, weights and contract must already
exist; the contract and external harness must be outside the mutable engine tree.

~~~bash
export HYPERLOOM_BENCHMARK_BACKEND=bypass
hyperloom-strix run --dry-run -- \
  --framework custom --framework-path /work/engine \
  --engine-contract /contracts/engine-v2.json \
  --model /models/original-checkpoint \
  --gpu-type radeon8060s --tp 1 \
  --session-dir /runs/first --max-hours 3
~~~

The preview prints role routing and the exact command without a model request,
build or GPU work. Remove `--dry-run` after qualifying the adapter and machine.
A real launch checks the selected agent model/effort against the subscription
catalog. Choose the wall budget for your experiment.

In another terminal:

~~~bash
hyperloom-strix watch /runs/first
~~~

The observer consumes the **official Codex SDK/CLI stream over stdio**: model
message deltas, tool inputs/results, command output, public reasoning summaries
and usage. The viewer follows records with a 0.5-second polling interval.
`--once` replays and exits; `--from-now` skips old records; Ctrl-C stops the viewer
alone. Provider-omitted summaries or shortened outputs cannot be reconstructed.

Start with the [compiled CPU fixture](examples/native-engine/README.md) to check
build/oracle/artifact plumbing without an account or GPU. Then read the
[native launch guide](docs/how-to/optimize-native-engine.md) and
[Strix operator reference](docs/reference/strix-operator.md).

## What has actually been checked

The fork has been built and exercised on a Fedora Strix Halo host and on macOS
for portable CPU paths. Checks establish:

- real Codex subscription requests through the installed SDK;
- Sol 6.1 / Extra high requests with terminal tools and public reasoning-summary deltas;
- 302 affected operator tests passing on each host;
- a genuine gfx1151 HIP device ELF from a compile-only probe;
- a compiled C fixture with an independent oracle, KEEP/REVERT tests, artifact
  relocation, packaged-runtime validation and rebuild/revalidation.

The full regression suites are **not green**: broader failures have reproduced
on preceding/imported baselines. Focused checks qualify affected paths; they do
not certify every inherited feature.

The next gate is measured gfx1151/TraceLens qualification under controlled
competing load, then a fixed-workload real-model campaign. The intended first
model is Qwen3.8-Flash-Next. Its engine adapter, oracle, tokenizer/sampling,
cache/continuation and speculation contract still need qualification. The CPU
fixture and compile-only HIP probe establish neither a complete inference-engine
GPU build nor a Qwen performance result.

Persistent derived-weight formats and prepack caches should follow evidence
that layout/preparation is the next bottleneck. The current runner builds fresh
candidates and preserves their artifacts.

## Reference engines and components

Halogen on Strix and Splash on Mac are external performance references. They can
suggest engineering hypotheses and useful targets. Comparisons require matched
model identity, quality, workload, cache state, hardware/power settings and
metric definitions. Their published numbers do not decide KEEP or prescribe
this harness's architecture.

Important building blocks already exist in the AMD ecosystem:

- [Magpie](https://github.com/AMD-AGI/Magpie) has Radeon 8060S runners.
- [TraceLens](https://github.com/AMD-AGI/TraceLens) has gfx1151 profile/roofline support.
- [AITER](https://github.com/ROCm/aiter) has experimental gfx1151 paths; coverage
  remains operation/backend-dependent.
- [GEAK](https://github.com/AMD-AGI/GEAK) and bundled KernelForge supply upstream
  kernel-engineering machinery.

Architecture-reference roofs remain labeled until replaced by machine
measurements. Owning components should carry their platform fixes.

## Where to go next

| Question | Start here |
|---|---|
| Select models and follow a run? | [Strix terminal interface](docs/reference/strix-operator.md) |
| Connect an engine? | [Native engine guide](docs/how-to/optimize-native-engine.md) |
| Understand acceptance and replay? | [Contract and artifact kits](docs/reference/native-engine-harness.md) |
| Test without a GPU? | [Native CPU fixture](examples/native-engine/README.md) |
| Understand the coordinator? | [Optimization loop](docs/conceptual/optimization-loop.md) |
| Route credentials? | [Authentication](docs/reference/authentication.md) |
| Change this fork? | [AGENTS.md](AGENTS.md) and [contribution guide](CONTRIBUTING.md) |

Fork-specific issues belong in [this repository](https://github.com/damyan-deshev/hyperloom-strix-halo/issues).
The original project and broader documentation are at
[AMD-AGI/Hyperloom](https://github.com/AMD-AGI/Hyperloom).

## Licensing and attribution

This is an **independent experimental fork**, maintained by
[Damyan Deshev](https://github.com/damyan-deshev). AMD supplies the upstream
foundation; this fork does not imply AMD endorsement.

The Hyperloom code is **MIT-licensed**. The original **Copyright (c) 2026
Advanced Micro Devices, Inc.** notice and full permission text remain in
[LICENSE](LICENSE). Fork additions are also MIT unless a file states otherwise.

Bundled reference kernels and source-patch context retain their own licenses,
including **Apache-2.0** and **Apache-2.0 AND MIT**. Origins and exceptions are
documented in [THIRD_PARTY.md](THIRD_PARTY.md), with machine-readable annotations
in [REUSE.toml](REUSE.toml) and full texts in [LICENSES/](LICENSES/). Built wheels
include these notices and texts; their combined license expression is
`MIT AND Apache-2.0`.

Codex, Claude and other external tools have their own terms. The harness's
license does not relicense engines, model weights or dependencies you supply;
their terms continue to apply to exported source, binaries and derived weights.
Hardware and product names identify their respective owners.

---

Maintained by [Damyan Deshev](https://github.com/damyan-deshev) — local-first
software, inspectable model behavior and engineering claims that survive a
second measurement.
