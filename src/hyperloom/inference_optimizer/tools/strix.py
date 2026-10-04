# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Subscription operator interface for Strix campaigns and explicit expert reviews."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hyperloom.common.codex_auth import CODEX_SUBSCRIPTION_OVERRIDES, scrub_codex_subscription_env
from hyperloom.common.codex_events import CODEX_EVENT_DIR_ENV
from hyperloom.common.codex_session import CodexSessionError, CodexSessionResult, load_codex_sdk, run_codex_turn
from hyperloom.common.env_safety import redact_secret_values
from hyperloom.common.llm_config import ANTHROPIC_CREDENTIAL_ENV_ORDER
from hyperloom.common.reasoning_effort import REASONING_EFFORT_LEVELS
from hyperloom.inference_optimizer.session.session_paths import trace_dir
from hyperloom.inference_optimizer.tools.watch_session import watch

DEFAULT_MODEL = "gpt-6.1-sol"
DEFAULT_EFFORT = "xhigh"
EXPERT_MODEL = "gpt-6-astra"
REVIEW_PURPOSES = ("architecture", "important-review")
_MANAGED_FLAGS = (
    "--codex-auth",
    "--codex-model",
    "--claude-model",
    "--codex-reasoning-effort",
    "--specialist-model",
    "--specialist-reasoning-effort",
    "--critic-protocol",
    "--proposal-scorer-models",
)


def subscription_env(source: Mapping[str, str], *, model: str, effort: str) -> dict[str, str]:
    """Build one Codex-only child environment while preserving the official login home."""
    child = scrub_codex_subscription_env(source)
    for name in (
        *ANTHROPIC_CREDENTIAL_ENV_ORDER,
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_CUSTOM_HEADERS",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
    ):
        child.pop(name, None)
    child.update(
        HYPERLOOM_CODEX_AUTH_MODE="subscription",
        CODEX_MODEL=model,
        CLAUDE_MODEL=model,
        HYPERLOOM_CODEX_REASONING_EFFORT=effort,
        HYPERLOOM_SPECIALIST_REASONING_EFFORT=effort,
        HYPERLOOM_REASONING_EFFORT=effort,
        FORGE_AGENT_REASONING_EFFORT=effort,
        INFERENCE_OPTIMIZER_CLAUDE_FOLLOWS_CODEX="1",
    )
    return child


async def model_catalog(env: dict[str, str]) -> dict[str, Any]:
    """Read the authenticated official catalog; this makes no model inference request."""
    sdk = load_codex_sdk()
    config = sdk.CodexConfig(
        cwd=str(Path.cwd()),
        env=env,
        config_overrides=CODEX_SUBSCRIPTION_OVERRIDES,
        client_name="hyperloom_strix_models",
        client_title="Hyperloom Strix model catalog",
    )
    async with sdk.AsyncCodex(config) as client:
        response = await client.models()
    return response.model_dump(mode="json", by_alias=True)


def validate_selection(catalog: Mapping[str, Any], model: str, effort: str) -> None:
    """Reject an unavailable model or effort before launching a campaign or review."""
    row = next((item for item in catalog["data"] if item["model"] == model and not item.get("hidden")), None)
    if row is None:
        raise ValueError(f"{model!r} is not in this login's visible catalog; use the models command")
    supported = [item["reasoningEffort"] for item in row["supportedReasoningEfforts"]]
    if effort not in supported:
        raise ValueError(f"{model} does not advertise {effort!r}; available: {', '.join(supported)}")


def campaign_command(model: str, effort: str, forwarded: Sequence[str]) -> list[str]:
    """Select all routine roles together; expert inference belongs to explicit review."""
    if "-astra" in model.lower():
        raise ValueError("Astra is reserved for explicit architecture or important-review requests; use review")
    arguments = list(forwarded)
    if arguments[:1] == ["--"]:
        arguments.pop(0)
    if not arguments:
        raise ValueError("run requires optimizer arguments after --; use run --help")
    conflicts = [arg for arg in arguments if arg.split("=", 1)[0] in _MANAGED_FLAGS]
    if conflicts:
        raise ValueError(f"profile owns {', '.join(conflicts)}; select --agent-model and --effort before --")
    selected = ("subscription", model, model, effort, model, effort, "codex", model)
    managed = [value for flag, value in zip(_MANAGED_FLAGS, selected) for value in (flag, value)]
    return [sys.executable, "-m", "hyperloom.inference_optimizer.cli", "optimize", *arguments, *managed]


def profile(model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT) -> dict[str, Any]:
    """Describe operator-visible routing without inspecting credentials."""
    return {
        "auth": "subscription",
        "routine_model": model,
        "routine_effort": effort,
        "roles": ["coordinator", "specialists", "critic", "KernelForge", "optional proposal scorer"],
        "expert_model": EXPERT_MODEL,
        "expert_effort": DEFAULT_EFFORT,
        "expert_policy": "explicit review command only",
        "expert_purposes": list(REVIEW_PURPOSES),
        "proposal_scoring": "off unless requested",
    }


def _print_models(catalog: Mapping[str, Any]) -> None:
    print(f"{'MODEL':<29} {'CATALOG DEFAULT':<16} {'STRIX USE':<12} EFFORTS")
    for row in catalog["data"]:
        if row.get("hidden"):
            continue
        efforts = ", ".join(item["reasoningEffort"] for item in row["supportedReasoningEfforts"])
        use = "review only" if "-astra" in row["model"].lower() else "routine"
        print(f"{row['model']:<29} {str(bool(row.get('isDefault'))):<16} {use:<12} {efforts}")
    print(
        "\nStrix default: gpt-6.1-sol / xhigh (Extra high). Harness effort choices: "
        + ", ".join(REASONING_EFFORT_LEVELS)
    )


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        command = campaign_command(args.agent_model, args.effort, args.optimizer_args)
    except ValueError as exc:
        parser.error(str(exc))
    session_dir = _campaign_session(command)
    print(json.dumps(profile(args.agent_model, args.effort), indent=2), flush=True)
    print("Command: " + shlex.join(command), flush=True)
    print(
        "Watch: "
        + shlex.join([sys.executable, "-m", "hyperloom.inference_optimizer.tools.strix", "watch", str(session_dir)]),
        flush=True,
    )
    if args.dry_run:
        print("Dry run: no catalog request, inference, build, or GPU work.")
        return 0
    env = subscription_env(os.environ, model=args.agent_model, effort=args.effort)
    env[CODEX_EVENT_DIR_ENV] = str(trace_dir(session_dir) / "codex-events")
    validate_selection(asyncio.run(model_catalog(env)), args.agent_model, args.effort)
    return subprocess.call(command, env=env)


def _campaign_session(command: list[str]) -> Path:
    directories = {}
    for index, argument in enumerate(command):
        if argument in ("--session-dir", "--resume-from"):
            directories[argument] = command[index + 1]
        if argument.startswith(("--session-dir=", "--resume-from=")):
            key, value = argument.split("=", 1)
            directories[key] = value
    if selected := directories.get("--resume-from") or directories.get("--session-dir"):
        return Path(selected).expanduser().resolve()
    directory = Path.cwd() / "sessions" / f"strix-{uuid.uuid4().hex}"
    command.extend(["--session-dir", str(directory)])
    return directory


async def _review(args: argparse.Namespace) -> int:
    source = args.source.resolve()
    destination = args.output.resolve()
    if not source.is_dir():
        raise ValueError(f"source directory does not exist: {source}")
    if destination == source or source in destination.parents:
        raise ValueError("review output must be outside the read-only source tree")
    brief = args.brief.read_bytes()
    prompt = brief.decode("utf-8")
    env = subscription_env(os.environ, model=args.model, effort=args.effort)
    validate_selection(await model_catalog(env), args.model, args.effort)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "brief.md").write_bytes(brief)
    receipt = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "purpose": args.purpose,
        "model": args.model,
        "reasoning_effort": args.effort,
        "auth": "subscription",
        "source": str(source),
        "sandbox": "read-only",
        "brief_sha256": hashlib.sha256(brief).hexdigest(),
        "status": "started",
    }
    receipt_path = destination / "review.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    env[CODEX_EVENT_DIR_ENV] = str(trace_dir(destination) / "codex-events")
    try:
        result = await _request_review(args, source, prompt, env)
    except CodexSessionError as exc:
        receipt.update(
            completed_at=datetime.now(timezone.utc).isoformat(), status="failed", error=redact_secret_values(str(exc))
        )
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        raise
    (destination / "report.md").write_text(result.text, encoding="utf-8")
    receipt.update(
        completed_at=datetime.now(timezone.utc).isoformat(),
        status="failed" if result.error or not result.text.strip() else "completed",
        error=redact_secret_values(result.error),
        usage=result.usage,
        thread_id=result.thread_id,
    )
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Review {receipt['status']}: {destination}")
    return 0 if receipt["status"] == "completed" else 1


async def _request_review(
    args: argparse.Namespace, source: Path, prompt: str, env: dict[str, str]
) -> CodexSessionResult:
    return await run_codex_turn(
        prompt=prompt,
        developer_instructions=(
            f"Perform an explicit {args.purpose} review of the supplied brief and read-only source tree. "
            "Ground conclusions in source evidence, distinguish uncertainties, and explain tradeoffs. "
            "Return a review report. Do not change files or launch builds, benchmarks, or GPU workloads."
        ),
        cwd=source,
        model=args.model,
        timeout_sec=args.timeout,
        sandbox_mode="read-only",
        env=env,
        auth_mode="subscription",
        reasoning_effort=args.effort,
        component="strix-expert-review",
        operation=args.purpose,
    )


def _positive_seconds(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite positive number of seconds")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("show", help="Show Strix role defaults and expert policy without a network call.")
    models = commands.add_parser("models", help="List models from the official logged-in Codex runtime.")
    models.add_argument("--json", action="store_true", help="Print the complete official catalog as JSON.")
    viewer = commands.add_parser(
        "watch", help="Replay and follow complete messages, public reasoning summaries, and tools."
    )
    viewer.add_argument("session_dir", type=Path)
    viewer.add_argument("--once", action="store_true", help="Replay existing records and exit.")
    viewer.add_argument("--from-now", action="store_true", help="Follow only newly appended records.")
    run = commands.add_parser(
        "run", help="Launch optimize with the subscription profile; requires -- before optimizer args."
    )
    run.add_argument("--agent-model", default=DEFAULT_MODEL, help=f"Routine role model (default: {DEFAULT_MODEL}).")
    run.add_argument("--effort", choices=REASONING_EFFORT_LEVELS, default=DEFAULT_EFFORT)
    run.add_argument("--dry-run", action="store_true", help="Print routing and command without running anything.")
    run.add_argument("optimizer_args", nargs=argparse.REMAINDER)
    review = commands.add_parser("review", help="Explicit one-off expert review; never called automatically by run.")
    review.add_argument("--purpose", choices=REVIEW_PURPOSES, required=True)
    review.add_argument("--brief", type=Path, required=True, help="Full UTF-8 task brief; retained with the review.")
    review.add_argument("--source", type=Path, required=True, help="Source directory to inspect read-only.")
    review.add_argument("--output", type=Path, required=True, help="New review directory outside the source tree.")
    review.add_argument("--model", default=EXPERT_MODEL, help=f"Expert model (default: {EXPERT_MODEL}).")
    review.add_argument("--effort", choices=REASONING_EFFORT_LEVELS, default=DEFAULT_EFFORT)
    review.add_argument(
        "--timeout", type=_positive_seconds, default=1800.0, help="Per-review timeout in seconds (default: 1800)."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch operator commands; defaults never modify global Codex configuration."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "show":
        print(json.dumps(profile(), indent=2))
        return 0
    if args.command == "run":
        return _run(args, parser)
    if args.command == "review":
        return asyncio.run(_review(args))
    if args.command == "watch":
        return watch(args.session_dir, follow=not args.once, from_now=args.from_now)
    env = subscription_env(os.environ, model=DEFAULT_MODEL, effort=DEFAULT_EFFORT)
    catalog = asyncio.run(model_catalog(env))
    if args.json:
        print(json.dumps(catalog, indent=2))
    else:
        _print_models(catalog)
    return 0


if __name__ == "__main__":
    sys.exit(main())
