# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Codex authentication policy shared by SDK and CLI-backed agents.

Subscription mode deliberately delegates credential handling to the official
Codex runtime.  Hyperloom never reads, copies, refreshes, or serializes the
contents of ``CODEX_HOME/auth.json``; it only uses the file's presence as a
cheap preflight hint and lets ``codex`` / ``openai_codex`` validate the login.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from hyperloom.common.reasoning_effort import (
    DEFAULT_REASONING_EFFORT,
    REASONING_EFFORT_LEVELS,
    gateway_reasoning_effort,
    normalize_reasoning_effort,
)

CODEX_AUTH_MODE_ENV = "HYPERLOOM_CODEX_AUTH_MODE"
CODEX_REASONING_EFFORT_ENV = "HYPERLOOM_CODEX_REASONING_EFFORT"
CODEX_AUTH_MODES: tuple[str, ...] = ("auto", "gateway", "subscription")
DEFAULT_CODEX_AUTH_MODE = "auto"
CODEX_SUBSCRIPTION_OVERRIDES = ('model_provider="openai"', 'forced_login_method="chatgpt"')

# These variables can make an official Codex subprocess choose an API route
# instead of the operator's ChatGPT login.  Subscription mode removes them from
# the child only; the parent environment is never mutated.
CODEX_SUBSCRIPTION_SHADOW_ENV: tuple[str, ...] = (
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_CUSTOM_HEADERS",
)


def codex_home(env: Mapping[str, str] | None = None) -> Path:
    """Return the Codex CLI home without reading anything inside it."""
    source = env if env is not None else os.environ
    configured = (source.get("CODEX_HOME") or "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".codex"


def codex_subscription_state_present(env: Mapping[str, str] | None = None) -> bool:
    """Whether an official Codex auth store is present.

    This is intentionally only a presence probe.  The official runtime owns the
    token format and refresh lifecycle, so Hyperloom must not parse or copy it.
    """
    try:
        return (codex_home(env) / "auth.json").is_file()
    except OSError:
        return False


def resolve_codex_auth_mode(
    explicit: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve ``auto|gateway|subscription`` with legacy-safe precedence.

    ``auto`` keeps existing gateway deployments on their current path whenever
    an OpenAI API key is present.  Otherwise a normal Codex CLI login selects
    subscription mode.  If neither exists, returning ``gateway`` preserves the
    old, precise missing-credential error instead of inventing a third failure
    path.
    """
    source = env if env is not None else os.environ
    raw = str(explicit if explicit is not None else source.get(CODEX_AUTH_MODE_ENV, DEFAULT_CODEX_AUTH_MODE))
    mode = raw.strip().lower() or DEFAULT_CODEX_AUTH_MODE
    if mode not in CODEX_AUTH_MODES:
        raise ValueError(f"unsupported Codex auth mode {raw!r}; expected one of {', '.join(CODEX_AUTH_MODES)}")
    if mode != "auto":
        return mode
    if (source.get("OPENAI_API_KEY") or "").strip():
        return "gateway"
    if codex_subscription_state_present(source):
        return "subscription"
    return "gateway"


def scrub_codex_subscription_env(env: Mapping[str, str]) -> dict[str, str]:
    """Return a child environment that cannot silently fall onto API billing."""
    child = dict(env)
    for name in CODEX_SUBSCRIPTION_SHADOW_ENV:
        child.pop(name, None)
    return child


def resolve_codex_reasoning_effort(
    explicit: str | None = None,
    *,
    auth_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve reasoning effort for the selected Codex transport.

    The legacy custom gateway accepts at most ``xhigh``, so shared ``max`` is
    projected there exactly as before.  The official Codex subscription route
    receives the full normalized value and lets the runtime clamp/reject it for
    the selected model.
    """
    source = env if env is not None else os.environ
    raw = str(explicit or source.get(CODEX_REASONING_EFFORT_ENV) or DEFAULT_REASONING_EFFORT)
    normalized = normalize_reasoning_effort(raw)
    if not normalized:
        raise ValueError(
            f"unsupported Codex reasoning effort {raw!r}; expected one of {', '.join(REASONING_EFFORT_LEVELS)}"
        )
    mode = resolve_codex_auth_mode(auth_mode, env=source)
    return gateway_reasoning_effort(normalized) if mode == "gateway" else normalized


__all__ = [
    "CODEX_AUTH_MODE_ENV",
    "CODEX_AUTH_MODES",
    "CODEX_REASONING_EFFORT_ENV",
    "CODEX_SUBSCRIPTION_SHADOW_ENV",
    "CODEX_SUBSCRIPTION_OVERRIDES",
    "codex_home",
    "codex_subscription_state_present",
    "resolve_codex_auth_mode",
    "resolve_codex_reasoning_effort",
    "scrub_codex_subscription_env",
]
