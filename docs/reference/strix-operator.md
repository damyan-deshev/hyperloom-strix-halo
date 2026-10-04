<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Strix subscription operator interface

The Strix entry point is a terminal interface. It exposes the subscription model
catalog, campaign role settings, a command preview, and explicit expert reviews.
Campaign progress remains in optimizer logs and session reports; there is no
shipped graphical dashboard.

Use the installed virtual environment:

```bash
source .venv/bin/activate
hyperloom-strix show
hyperloom-strix models
```

The same interface is available as a Python module:

```bash
python -m hyperloom.inference_optimizer.tools.strix show
python -m hyperloom.inference_optimizer.tools.strix models
```

`models` asks the official Codex SDK for the catalog associated with the current
login. It makes no inference request. `models --json` preserves the complete SDK
response, including advertised effort levels. Catalog visibility does not prove
that an inference request will succeed. The harness accepts `low`, `medium`,
`high`, `xhigh` (Extra high), and `max`; an advertised `ultra` level is not currently
an accepted harness setting.

## Campaign defaults and selection

The Strix profile defaults to `gpt-6.1-sol` / `xhigh` for coordinator, specialists,
routine critic, KernelForge, and the optional proposal scorer. Proposal scoring
remains off unless requested. This profile is applied by the Strix entry point;
the general optimizer's gateway-compatible defaults and global Codex
configuration are unchanged. Internal operations that deliberately cap effort
retain those caps.

Pass existing `optimize` arguments after `--`. The model being optimized is the
optimizer's `--model`; the agent doing the engineering is `--agent-model`.

```bash
python -m hyperloom.inference_optimizer.tools.strix run --dry-run -- \
  --model /models/inference-model --framework custom \
  --engine-contract /contracts/engine.json --session-dir /runs/first

python -m hyperloom.inference_optimizer.tools.strix run \
  --agent-model gpt-6.1-sol --effort xhigh -- \
  --model /models/inference-model --framework custom \
  --engine-contract /contracts/engine.json --session-dir /runs/first
```

Replace these illustrative paths with an independently validated engine contract
and workload. `--dry-run` prints the routing and exact command without contacting
Codex, building, or touching a GPU. A real launch first verifies that the chosen
model and effort are advertised in the current subscription catalog.

The Strix entry point owns transport and role settings. Select model and effort
before the separator rather than forwarding competing role flags. Its child
environment removes API-routing credentials and competing provider credentials
while retaining the operator's normal `CODEX_HOME` and official `codex login`.
The parent environment is not modified. There is no credential copying or API
fallback.

## Explicit expert escalation

Astra is reserved for a new architecture decision or an important review. The
routine campaign refuses an Astra model; it never invokes the expert command
automatically. An operator must explicitly supply the purpose, full task brief,
source tree, and a new output directory:

```bash
python -m hyperloom.inference_optimizer.tools.strix review \
  --purpose architecture --brief /review-packets/layout-decision.md \
  --source /work/engine --output /reviews/layout-decision
```

Use `--purpose important-review` for a significant review. The expert defaults to
`gpt-6-astra` / `xhigh`; `--model` and `--effort` allow an explicit alternative.
The request runs read-only with a 1,800-second default timeout, configurable via
`--timeout`. Its instructions exclude builds, benchmarks, and GPU workloads.

The output contains the complete `brief.md`, `report.md`, and `review.json` with
purpose, model, effort, brief hash, thread identity, status, and returned token
usage. This usage is not a subscription price estimate. Interrupted requests
retain the started receipt and brief; SDK request failures mark the receipt
failed without inventing a report. A started receipt is not a completed
review. Output must be outside the source tree and must not already exist.

## Existing run reports

```bash
python -m hyperloom.inference_optimizer.tools.read_optimizer_state /runs/first
python -m hyperloom.inference_optimizer.tools.dump_session_report --help
python -m hyperloom.inference_optimizer.tools.dump_session_breakdown --help
```

Engine KEEP/CLOSE artifacts include the release kit and lab notebook described in
[the engine contract](native-engine-harness.md). This model-selection interface does
not replace engine correctness, machine qualification, or benchmark contracts.

## Follow agent activity

In another terminal, follow the session named by `run`:

```bash
python -m hyperloom.inference_optimizer.tools.strix watch /runs/first
```

The viewer replays and follows complete JSONL records: full prompt/completion
messages, exposed Codex reasoning summaries, SDK tool inputs/results and command
output, token usage, and existing harness trajectory events. It discovers new
shards as agents start. `--once` replays and exits; `--from-now` skips existing
records. Ctrl-C stops only the viewer. Messages are not truncated by the viewer.
Recognizable credentials and terminal control characters are redacted/removed.

Strix `run` and `review` set `HYPERLOOM_CODEX_EVENT_DIR` for their child SDK
sessions. This is an output location, not a credential or global Codex setting.
The collector consumes the official public turn stream and asks for `auto`
reasoning summaries. It excludes raw/private reasoning content. Output is limited
to what the runtime exposes: a provider may omit a reasoning summary or shorten
tool output, and the viewer cannot reconstruct that missing content. Source-open
engine stdout/stderr remains in the engine command logs referenced by its receipts.
Older sessions have their existing ledgers but no retroactive Codex event stream.
The watch directory for a one-off review is the review's output directory.
