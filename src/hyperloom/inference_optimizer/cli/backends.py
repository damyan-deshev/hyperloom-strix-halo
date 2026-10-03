# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-role backend construction for the CLI."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from hyperloom.common import llm_config
from hyperloom.common.codex_auth import resolve_codex_auth_mode
from hyperloom.common.llm_config import has_anthropic_credential
from hyperloom.inference_optimizer.session.session_paths import agent_dir
from hyperloom.orchestrator.roles import (
    ClaudeBackend,
    CodexBackend,
    CriticAgentBackend,
    MockCriticBackend,
)
from hyperloom.orchestrator.roles.agent_role import default_role_registry
from hyperloom.orchestrator.scoring.proposal_scorer import DEFAULT_SCORER_MODELS, ProposalScorer

CRITIC_PROTOCOL_CHOICES: tuple[str, ...] = ("auto", "openai", "anthropic", "codex")


def _any_env_set(names: tuple[str, ...]) -> bool:
    return any((os.environ.get(name) or "").strip() for name in names)


def orchestration_runs_on_codex(*, codex_follows_claude: bool) -> bool:
    """Whether the orchestration role runs on the Codex CLI rather than the Claude CLI."""
    # Both flags mean the caller has already rewritten one model id into the other's, which drops the backend that
    # would be handed the foreign id out of the running; only a launch that rewrote neither has two candidates left to
    # rank.
    return (not codex_follows_claude) and (
        os.environ.get("INFERENCE_OPTIMIZER_CLAUDE_FOLLOWS_CODEX") == "1"
        or llm_config.preferred_agent_backend() == llm_config.AGENT_BACKEND_CODEX
    )


def _resolve_critic_protocol(requested: str, *, orchestration_on_codex: bool) -> str:
    """Pick the critic's review protocol and verify that side is configured."""
    if requested not in CRITIC_PROTOCOL_CHOICES:
        raise ValueError(f"_build_backends: critic_protocol={requested!r} not in {set(CRITIC_PROTOCOL_CHOICES)}")

    if requested == "auto":
        # A Codex-led subscription run must keep review inference on the same
        # official runtime; the OpenAI chat-completions protocol requires an API
        # key and would silently turn a subscription-only launch back into an
        # API-billed one. Gateway-backed Codex keeps the historical OpenAI path.
        if orchestration_on_codex:
            try:
                return "codex" if resolve_codex_auth_mode() == "subscription" else "openai"
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        return "anthropic"

    if requested == "anthropic":
        # Asked through the registry rather than a local list of names, so a newly recognized credential form is
        # accepted here the moment it is registered instead of being rejected by a copy nobody updated.
        if not has_anthropic_credential():
            raise ValueError(
                "--critic-protocol=anthropic requires one of " + " / ".join(llm_config.ANTHROPIC_CREDENTIAL_ENV_ORDER)
            )
        return requested

    if requested == "codex":
        if not llm_config.openai_agent_credentialed():
            raise ValueError("--critic-protocol=codex requires a usable Codex agent credential/login")
        if not llm_config.codex_agent_sdk_installed():
            raise ValueError("--critic-protocol=codex requires the openai_codex SDK")
        return requested

    # Ask the resolver the review client will actually use, rather than re-deriving its key chain here.
    if requested == "openai":
        try:
            resolved = llm_config.resolve_openai_client_config()
        except llm_config.LLMConfigError as exc:
            raise ValueError(f"--critic-protocol=openai requires an OpenAI-capable credential: {exc}") from exc
        # A gateway key is scoped to its gateway.
        if resolved.base_url is None and not _any_env_set(("OPENAI_API_KEY",)):
            raise ValueError(
                "--critic-protocol=openai with only a gateway key requires a base URL "
                "(OPENAI_BASE_URL, or ANTHROPIC_BASE_URL to derive it from); otherwise "
                "the gateway key is sent to the official OpenAI endpoint"
            )
    return requested


def critic_review_target(
    requested: str,
    *,
    orchestration_on_codex: bool,
    claude_model: str,
    codex_model: str,
) -> tuple[str, str]:
    """Return the ``(protocol, model)`` the critic reviews with."""
    protocol = _resolve_critic_protocol(requested, orchestration_on_codex=orchestration_on_codex)
    return protocol, (claude_model if protocol == "anthropic" else codex_model)


def _load_action_verdict_policy() -> dict[str, str]:
    """Return the registry-derived per-action verdict policy (or empty on error)."""
    from ..protocol.action_surfaces import ACTION_CATALOGUE

    return {a.name: a.verdict_class for a in ACTION_CATALOGUE.values()}


def _build_backends(
    *,
    claude_model: str,
    codex_model: str,
    critic_choice: str,
    session_dir: Path,
    critic_agent_root: Path | None = None,
    critic_kb_mode: str = "inmemory",
    codex_follows_claude: bool = False,
    critic_protocol: str = "auto",
    codex_auth_mode: str = "",
    codex_reasoning_effort: str = "",
) -> dict[str, Any]:
    """Construct all per-role backends."""
    if critic_choice not in ("mock", "agent"):
        raise ValueError(f"_build_backends: critic_choice={critic_choice!r} not in {{'mock','agent'}}")

    # Orchestration is an agentic role like any other, so which CLI runs it is the shared rule's answer rather than a
    # second reading of the endpoint shape.
    orchestration_on_codex = orchestration_runs_on_codex(codex_follows_claude=codex_follows_claude)

    if critic_choice == "mock":
        critic_backend: Any = MockCriticBackend()
    else:  # "agent"
        # No degraded critic: dropping the runtime would silently discard KB priors, session memory and
        # reviewed_msg_ids dedupe.
        if critic_agent_root is None:
            raise ValueError("_build_backends: critic_choice='agent' requires critic_agent_root")
        protocol = _resolve_critic_protocol(
            critic_protocol,
            orchestration_on_codex=orchestration_on_codex,
        )
        _policy = _load_action_verdict_policy()
        if protocol == "anthropic":
            critic_backend = CriticAgentBackend(
                critic_agent_root=critic_agent_root,
                session_dir=session_dir,
                protocol="anthropic",
                claude_model=claude_model,
                codex_model=codex_model,
                kb_mode=critic_kb_mode,
                action_verdict_policy=_policy,
            )
        elif protocol == "codex":
            critic_backend = CriticAgentBackend(
                critic_agent_root=critic_agent_root,
                session_dir=session_dir,
                protocol="codex",
                codex_model=codex_model,
                codex_auth_mode=codex_auth_mode,
                codex_reasoning_effort=codex_reasoning_effort,
                kb_mode=critic_kb_mode,
                action_verdict_policy=_policy,
            )
        else:
            critic_backend = CriticAgentBackend(
                critic_agent_root=critic_agent_root,
                session_dir=session_dir,
                protocol="openai",
                codex_model=codex_model,
                kb_mode=critic_kb_mode,
                action_verdict_policy=_policy,
            )

    if orchestration_on_codex:
        orchestration_backend: Any = CodexBackend(
            allowed_intents=default_role_registry()["orchestration"].allowed_intents,
            model=codex_model,
            # Scratch only.
            cwd=agent_dir(session_dir, "orchestration") / "codex_workspace",
            auth_mode=codex_auth_mode,
            reasoning_effort=codex_reasoning_effort,
        )
    else:
        # Orchestration is stateless: every tick opens a fresh session and
        # carries the full state projection, so it needs the agentic turn
        # budget and the orchestration effort tier.
        orchestration_backend = ClaudeBackend(
            model=claude_model,
            effort_role="orchestration",
            capture_turn_diagnostics=True,
            allowed_intents=default_role_registry()["orchestration"].allowed_intents,
        )

    return {
        "orchestration": orchestration_backend,
        "critic": critic_backend,
    }


def _build_proposal_scorer(
    args: argparse.Namespace,
    session_dir: Path | None = None,
) -> ProposalScorer | None:
    """Construct the advisory specialist-proposal scorer, or ``None``."""
    if not getattr(args, "proposal_scoring", False):
        return None
    auth_mode = resolve_codex_auth_mode(str(getattr(args, "codex_auth", "") or "") or None)
    subscription = auth_mode == "subscription"
    if llm_config.is_anthropic_only() and not subscription:
        # The legacy gateway scorer needs an OpenAI-compatible endpoint.  A
        # Codex subscription is a valid OpenAI-side agent route even when an
        # Anthropic credential is also present, so do not suppress it here.
        return None
    raw = getattr(args, "proposal_scorer_models", None)
    if raw is None:
        models = (str(getattr(args, "codex_model", "") or llm_config.DEFAULT_CODEX_MODEL),) if subscription else tuple(DEFAULT_SCORER_MODELS)
    else:
        models = tuple(m for m in (s.strip() for s in str(raw).split(",")) if m)
        # argparse materializes the gateway-oriented default string even when the
        # operator did not touch this flag.  On a subscription route those mixed
        # Claude/Gemini/Kimi slugs are not Codex models, so use the selected
        # Codex model unless the operator supplied a genuinely different list.
        if subscription and models == tuple(DEFAULT_SCORER_MODELS):
            models = (str(getattr(args, "codex_model", "") or llm_config.DEFAULT_CODEX_MODEL),)
    if not models:
        return None
    return ProposalScorer(
        models=models,
        session_dir=session_dir,
        protocol="codex" if subscription else "openai",
        codex_auth_mode=auth_mode if subscription else "",
        codex_reasoning_effort=(
            str(getattr(args, "codex_reasoning_effort", None) or "") if subscription else ""
        ),
    )
