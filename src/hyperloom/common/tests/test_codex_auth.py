from pathlib import Path

import pytest

from hyperloom.common.codex_auth import (
    codex_home,
    codex_subscription_state_present,
    resolve_codex_auth_mode,
    resolve_codex_reasoning_effort,
    scrub_codex_subscription_env,
)


def test_auto_prefers_existing_gateway_over_subscription(tmp_path: Path):
    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_text("opaque", encoding="utf-8")
    env = {"CODEX_HOME": str(home), "OPENAI_API_KEY": "api-key"}
    assert resolve_codex_auth_mode(env=env) == "gateway"


def test_auto_uses_subscription_when_codex_login_state_exists(tmp_path: Path):
    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_text("not parsed by hyperloom", encoding="utf-8")
    env = {"CODEX_HOME": str(home)}
    assert codex_home(env) == home
    assert codex_subscription_state_present(env)
    assert resolve_codex_auth_mode(env=env) == "subscription"


def test_subscription_probe_never_requires_parseable_auth(tmp_path: Path):
    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_bytes(b"\x00definitely-not-json")
    assert codex_subscription_state_present({"CODEX_HOME": str(home)})


def test_explicit_auth_mode_wins(tmp_path: Path):
    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_text("opaque", encoding="utf-8")
    env = {"CODEX_HOME": str(home), "OPENAI_API_KEY": "api-key"}
    assert resolve_codex_auth_mode("subscription", env=env) == "subscription"
    assert resolve_codex_auth_mode("gateway", env={"CODEX_HOME": str(home)}) == "gateway"


def test_bad_auth_mode_fails_closed():
    with pytest.raises(ValueError, match="unsupported Codex auth mode"):
        resolve_codex_auth_mode("magic", env={})


def test_subscription_child_scrubs_api_routing_but_keeps_codex_home():
    env = {
        "CODEX_HOME": "/safe/codex",
        "OPENAI_API_KEY": "secret",
        "CODEX_API_KEY": "secret2",
        "OPENAI_BASE_URL": "https://gateway.invalid/v1",
        "OPENAI_CUSTOM_HEADERS": "X-Key: secret",
        "PATH": "/bin",
    }
    child = scrub_codex_subscription_env(env)
    assert child["CODEX_HOME"] == "/safe/codex"
    assert child["PATH"] == "/bin"
    assert not any(name in child for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS"))


def test_reasoning_max_is_native_for_subscription_and_projected_for_gateway():
    assert resolve_codex_reasoning_effort("max", auth_mode="subscription", env={}) == "max"
    assert resolve_codex_reasoning_effort("max", auth_mode="gateway", env={}) == "xhigh"
