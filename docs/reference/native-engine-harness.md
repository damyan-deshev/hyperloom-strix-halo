<!--
SPDX-FileCopyrightText: 2026 Hyperloom contributors
SPDX-License-Identifier: MIT
-->

# Native performance engineering contracts and artifact kits

An engine campaign edits a native source tree, builds fresh candidate binaries,
checks an external correctness contract and measures a fixed workload. Official
source KEEP is the only operation that changes `engine_active.json`. A qualified
experiment, a profile file or a higher scalar alone is not an accepted improvement.

## Contract versions

Version 1 retains the deployed contract: an external `passed: true` validator,
one maximized scalar and fixed metric bounds. Its profiling output remains
explicitly unvalidated. Existing v1 receipts and pending pointer settlements can
resume; receipts predating source preservation need a fresh run before portable
export is possible. Do not attribute version 2 guarantees to a version 1 campaign.

Version 2 also requires `qualify` and `confirm` commands and a `qualification`
object. Commands remain argv arrays with independent `timeout_s` budgets. The
execution order is qualify, build, optional prepare, validate, benchmark, confirm,
optional profile. Every command receives `ENGINE_PHASE` and the ordinary native
path substitutions; `ENGINE_RESULT` names a separate file during confirmation.

```json
{
  "minimum_pairs": 5,
  "minimum_gain_pct": 1,
  "device": {"architecture": "gfx1151"},
  "environment_keys": ["OMP_NUM_THREADS"],
  "capabilities": {
    "memory_bandwidth_gbps": {"unit": "GB/s", "min": 1}
  },
  "cases": {
    "cold_single_request": {
      "cache_state": "cold",
      "concurrency": 1,
      "reset_protocol": "destroy process/state; start fresh; prohibit prefix reuse",
      "oracle_protocol": "compare fixed token IDs and logits against the pinned independent reference outputs"
    }
  },
  "checks": {
    "logits_max_absolute_error": {"max": 0.001},
    "token_mismatches": {"max": 0}
  },
  "metrics": {
    "decode_tps": {"unit": "tokens/s", "direction": "maximize", "max_regression_pct": 0},
    "prefill_tps": {"unit": "tokens/s", "direction": "maximize", "max_regression_pct": 2},
    "ttft_ms": {"unit": "ms", "direction": "minimize", "max_regression_pct": 2},
    "peak_memory_bytes": {"unit": "bytes", "direction": "minimize", "max_regression_pct": 0}
  }
}
```

This is a schema example, not a qualified Qwen contract. The model adapter must
define real prompts, tokenization/sampling, context lengths, batch/concurrency,
oracle outputs and reset sequences. Include warm prefix reuse, continuation,
branching, cancellation/recurrent rollback and speculative verification when
those features are part of the engine's correctness promise. Numerical tolerances
must be selected for that model/representation; the example tolerance is not a
recommended universal value. Declare all harness code, golden outputs and
transitive non-system inputs in `harness_files` outside the mutable source tree.

## Numerical, machine and performance evidence

`validation.json` needs `candidate_id`, `passed: true` and `cases`. Every case
contains the exact sealed `workload`, `passed: true` and all named numerical
`checks`. A boolean cannot conceal an out-of-bounds numerical result. Qualification
rejects bad numerics before benchmarking.

`qualification.json` needs the candidate ID, the matching `device`, a nonempty
mapping of observed `toolchain` versions and exactly the requested `measurements`.
Each measured capability records `value`, the sealed `unit`, `method` and an
`evidence_file` inside `ENGINE_QUALIFICATION_DIR`. Nonempty raw measurements are
preserved and hashed. The runner records host/OS/Python/physical memory separately;
device/toolchain/host identity must match the owned baseline. Static TraceLens
gfx1151 roofs are labeled architecture references, never machine measurements.
The adapter owns hardware configuration details such as clocks, power policy and
memory layout, and must include them in device identity when they affect matching.

Both benchmark and confirmation JSON retain the normal workload ID, unit and
objective, plus `candidate_id`, `baseline_candidate_id`, `phase` and every sealed
case. A case contains its exact `workload` and `pairs`:

```json
{
  "pair_id": "confirm-cold-0",
  "order": ["baseline", "candidate"],
  "baseline": {
    "work_units": 128,
    "elapsed_s": 2,
    "metrics": {"decode_tps": 64, "prefill_tps": 1000, "ttft_ms": 100, "peak_memory_bytes": 1000000}
  },
  "candidate": {
    "work_units": 128,
    "elapsed_s": 1,
    "metrics": {"decode_tps": 128, "prefill_tps": 1000, "ttft_ms": 100, "peak_memory_bytes": 1000000}
  }
}
```

Pairs alternate baseline/candidate and candidate/baseline order. Both observations
perform equal work. Pair IDs are unique across cases and cannot recur in the
separate confirmation command. Failed/incomplete pairs invalidate the experiment;
they are not silently removed. The harness obtains the exact baseline runtime and
derived payload from `ENGINE_BASELINE_BUILD`, `ENGINE_BASELINE_DERIVED` and
`ENGINE_BASELINE_ID`. A source change or another active baseline invalidates the
old matched comparison rather than substituting a stale scalar anchor.
Declare all non-secret tuning variables consumed by the engine/harness in
`environment_keys`. Their actual values, including absence, are preserved for
replay. `ENGINE_BASELINE_ENV_FILE` supplies the owned baseline's declared launch
environment; the paired driver must apply it to baseline observations. Credentials
and control-plane/workload variables are not exportable tuning variables.

The objective is `sum(work_units) / sum(elapsed_s)` across supplied cases. Primary
speedup is the ratio of total baseline/candidate durations for matched work.
Each case must independently clear its primary gain and auxiliary metric bounds.
Minimized guardrails use baseline-normalized regression, so an 11% memory increase
cannot pass a 10% limit. A deterministic paired percentile bootstrap (2,000 draws,
95%) preserves each supplied pair. Exploratory and fresh confirmation evidence
must both support KEEP, including the coordinator's KEEP threshold.

These intervals are conditional on the observations. They do not correct adaptive
selection, correlated runs or thermal drift. The sealed harness must execute its
reset/order protocols honestly. This is trusted-local engineering with integrity
checks, not an OS sandbox or a proof that an oracle is independent. A first
self-comparison establishes a baseline and cannot claim a performance improvement.

Requested v2 profiles must contain parseable Chrome trace JSON with timed complete
events. Parsing proves usable timed events exist; GPU attribution and TraceLens
interpretation remain explicit adapter work. Profiling does not supply benchmark
timings. Its files are included in sealed evidence.

## Source acceptance, recovery and portable output

Each attempt preserves source bytes/modes, Git history when available, the dirty
patch, external harness, contract, observed machine, stage logs, validation,
measurements, profiles and a stage history. Failures retain partial evidence.
Accepted publication verifies preserved evidence instead of hashing changed files
and calling them original. The notebook derives statements from these records and
includes the coordinator journal when present; absent settlement remains absent.

Before the source commit, the existing integration recovery ledger records the
graded native outcome, receipt, exact mutation paths, expected parent and tree.
Resume can recognize only that commit (or an explicitly completed no-op), discharge
restore/stash obligations and publish its kit. An intent alone is not acceptance.
Unexpected source changes retain the recovery obligation. Repeated publication is
idempotent and preserves the previous release identity for rollback.
Publication recovery finishes a missing active pointer after a completed settlement;
it refuses to overwrite a conflicting newer release. Normal and recovered
coordinator adoption verify the accepted source receipt and retain its matched
comparison even when the historical scalar anchor differs. The explicit latency
budget still applies before the source commit and during adoption.

KEEP exports a versioned directory under `engine_releases/<candidate-id>` before
changing the active pointer. It contains source, runtime, derived artifacts,
declared harness/recipes, all preserved experiments, raw evidence,
`LAB_NOTEBOOK.md` and a payload manifest. Contained file symlinks are materialized.
Original model weights remain external and content/mode checked. Python/Hyperloom,
recorded compilers, platform/GPU libraries and harness package imports are explicit
external requirements. This is a portable artifact kit; dependency closure and
bit-identical rebuild are not asserted. The pointer is a publication, not a service
deployment. Benchmarking still builds a fresh candidate each time.

At normal campaign CLOSE, a separate immutable final kit under
`engine_campaign_releases/` includes every preserved attempt, including failures
after the last KEEP. `engine_campaign_export.json` records publication or its
failure. The selected runtime remains the last official KEEP, or the labeled
baseline if no improvement was accepted. Manual export can retry from the
preserved session. Emergency interruption may require that manual export.

The included performance proof compares the selected candidate with its owned
preceding baseline. With several KEEPs, it is not an independently measured
original-baseline-versus-final result: do not multiply incremental gains or compare
historical scalars to claim that result. A real campaign's final comparative
qualification must run the original and final binaries together under the sealed
workload. Measured capabilities are preserved as evidence; numeric roofline
replacement and model-specific GPU interpretation remain adapter work.

```bash
python -m hyperloom.inference_optimizer.engine.release export SESSION --destination KIT
python -m hyperloom.inference_optimizer.engine.release verify KIT --model ORIGINAL_MODEL
python -m hyperloom.inference_optimizer.engine.release validate KIT --model ORIGINAL_MODEL --workspace REPLAY
python -m hyperloom.inference_optimizer.engine.release rebuild KIT --model ORIGINAL_MODEL --workspace REBUILD
```

Export chooses the officially active candidate, or an explicitly labeled baseline
when no improvement was accepted. Verify rehashes the relocated payload. Validate
runs its packaged runtime against the external numerical oracle. Rebuild creates a
fresh working source/harness checkout, rebuilds/prepares and revalidates its output.
Those are three different verification levels. Output goes outside both kit and
original model. A successful toy replay establishes this lifecycle, not real GPU
or Qwen correctness/performance. Real gfx1151 qualification and model campaigns
remain necessary on the target machine with controlled competing load.

Keep the published `manifest_sha256` outside the kit and supply it with
`--manifest-sha256` for verify/validate/rebuild. This pins the root manifest as
well as its payload. Without an external pin, verification checks internal
consistency under a trusted manifest; it does not establish publisher identity.
Settlement recovery always checks the previously published root hash.
