# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pin subscription routing, explicit expert use, and review artifact contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.common.codex_session import CodexSessionError, CodexSessionResult
from hyperloom.inference_optimizer.tools import strix


def _catalog(*models: str) -> dict:
    return {
        "data": [
            {
                "model": model,
                "supportedReasoningEfforts": [{"reasoningEffort": value} for value in ("low", "xhigh")],
            }
            for model in models
        ]
    }


def test_subscription_environment_preserves_login_and_parent() -> None:
    parent = {
        "CODEX_HOME": "/operator/login",
        "OPENAI_API_KEY": "api-key",
        "CODEX_API_KEY": "other-key",
        "OPENAI_BASE_URL": "https://gateway.invalid",
        "OPENAI_CUSTOM_HEADERS": "Authorization: gateway",
        "ANTHROPIC_API_KEY": "claude-key",
        "ANTHROPIC_AUTH_TOKEN": "claude-token",
        "CLAUDE_CODE_OAUTH_TOKEN": "oauth-token",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CODE_USE_VERTEX": "1",
        "DEEPSEEK_API_KEY": "legacy-key",
        "DEEPSEEK_BASE_URL": "https://legacy.invalid",
        "FORGE_AGENT_REASONING_EFFORT": "low",
    }
    before = parent.copy()
    child = strix.subscription_env(parent, model="gpt-6.1-sol", effort="xhigh")
    assert parent == before
    assert child["CODEX_HOME"] == parent["CODEX_HOME"]
    assert not any(name in child for name in parent if name not in ("CODEX_HOME", "FORGE_AGENT_REASONING_EFFORT"))
    assert child["HYPERLOOM_CODEX_AUTH_MODE"] == "subscription"
    assert child["CODEX_MODEL"] == "gpt-6.1-sol"
    assert child["FORGE_AGENT_REASONING_EFFORT"] == "xhigh"


def test_run_defaults_reach_every_routine_role_without_inference(monkeypatch, capsys) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run must not call the SDK or start a process")

    monkeypatch.setattr(strix, "model_catalog", forbidden)
    monkeypatch.setattr(strix.subprocess, "call", forbidden)
    assert strix.main(["run", "--dry-run", "--", "--model", "workload-model"]) == 0
    output = capsys.readouterr().out
    assert "gpt-6.1-sol" in output and "xhigh" in output
    assert "--codex-auth subscription" in output
    assert "--critic-protocol codex" in output
    assert "--specialist-model gpt-6.1-sol" in output
    assert "--specialist-reasoning-effort xhigh" in output
    assert "--proposal-scorer-models gpt-6.1-sol" in output
    assert "--proposal-scoring " not in output


@pytest.mark.parametrize("flag", strix._MANAGED_FLAGS)
def test_routine_routing_cannot_be_overridden_after_separator(flag) -> None:
    with pytest.raises(SystemExit) as error:
        strix.main(["run", "--dry-run", "--", "--model", "workload", f"{flag}=other"])
    assert error.value.code == 2


def test_astra_cannot_be_used_for_routine_campaign(monkeypatch) -> None:
    monkeypatch.setattr(strix.subprocess, "call", lambda *args, **kwargs: pytest.fail("must not start"))
    with pytest.raises(SystemExit) as error:
        strix.main(["run", "--agent-model", "gpt-6-astra", "--", "--model", "workload"])
    assert error.value.code == 2


def test_campaign_selection_is_checked_before_launch(monkeypatch) -> None:
    async def models(env):
        return _catalog("gpt-6.1-sol")

    monkeypatch.setattr(strix, "model_catalog", models)
    monkeypatch.setattr(strix.subprocess, "call", lambda *args, **kwargs: pytest.fail("must not start"))
    with pytest.raises(ValueError, match="visible catalog"):
        strix.main(["run", "--agent-model", "unavailable", "--", "--model", "workload"])
    with pytest.raises(ValueError, match="does not advertise"):
        strix.main(["run", "--effort", "max", "--", "--model", "workload"])


def test_valid_campaign_uses_selected_model_and_child_env(monkeypatch) -> None:
    async def models(env):
        return _catalog("gpt-6-luna")

    calls = []
    monkeypatch.setattr(strix, "model_catalog", models)
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key")
    monkeypatch.setattr(strix.subprocess, "call", lambda command, *, env: calls.append((command, env)) or 7)
    assert strix.main(["run", "--agent-model", "gpt-6-luna", "--effort", "low", "--", "--model", "workload"]) == 7
    command, env = calls[0]
    assert command[command.index("--codex-model") + 1] == "gpt-6-luna"
    assert env["FORGE_AGENT_REASONING_EFFORT"] == "low"
    assert "OPENAI_API_KEY" not in env


def test_review_requires_explicit_purpose(tmp_path) -> None:
    with pytest.raises(SystemExit) as error:
        strix.main(
            ["review", "--brief", str(tmp_path / "brief"), "--source", str(tmp_path), "--output", str(tmp_path / "out")]
        )
    assert error.value.code == 2


def _review_args(tmp_path: Path, destination: Path | None = None) -> list[str]:
    source = tmp_path / "source"
    source.mkdir(exist_ok=True)
    brief = tmp_path / "brief.md"
    brief.write_text("Architecture decision packet\n" + "evidence\n" * 10000, encoding="utf-8")
    return [
        "review",
        "--purpose",
        "architecture",
        "--brief",
        str(brief),
        "--source",
        str(source),
        "--output",
        str(destination or tmp_path / "review"),
    ]


@pytest.mark.parametrize("error,text", [("", "Evidence-grounded review."), ("model request failed", ""), ("", "")])
def test_explicit_review_is_readonly_and_preserves_full_brief_and_receipt(tmp_path, monkeypatch, error, text) -> None:
    calls = []

    async def models(env):
        return _catalog("gpt-6-astra")

    async def review(**kwargs):
        calls.append(kwargs)
        return CodexSessionResult(text=text, error=error, thread_id="review-thread", usage={"output_tokens": 123})

    monkeypatch.setattr(strix, "model_catalog", models)
    monkeypatch.setattr(strix, "run_codex_turn", review)
    arguments = _review_args(tmp_path)
    result = strix.main(arguments)
    assert result == (0 if text and not error else 1)
    assert calls[0]["model"] == "gpt-6-astra"
    assert calls[0]["reasoning_effort"] == "xhigh"
    assert calls[0]["sandbox_mode"] == "read-only"
    assert calls[0]["auth_mode"] == "subscription"
    assert calls[0]["component"] == "critic"
    assert calls[0]["cwd"] == tmp_path / "source"
    brief = (tmp_path / "brief.md").read_bytes()
    assert calls[0]["prompt"] == brief.decode("utf-8")
    assert (tmp_path / "review" / "brief.md").read_bytes() == brief
    assert (tmp_path / "review" / "report.md").read_text() == text
    receipt = json.loads((tmp_path / "review" / "review.json").read_text())
    assert receipt["brief_sha256"] == hashlib.sha256(brief).hexdigest()
    assert receipt["status"] == ("completed" if result == 0 else "failed")
    assert receipt["usage"] == {"output_tokens": 123}
    assert receipt["thread_id"] == "review-thread"
    assert not list((tmp_path / "source").iterdir())


def test_review_rejects_output_inside_source_before_request(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(strix, "model_catalog", lambda *args: pytest.fail("must not request catalog"))
    with pytest.raises(ValueError, match="outside"):
        strix.main(_review_args(tmp_path, tmp_path / "source" / "review"))


def test_models_uses_official_sdk_and_exposes_catalog_efforts(monkeypatch, capsys) -> None:
    configs = []
    response = _catalog("gpt-6.1-sol", "gpt-6-astra")

    class Client:
        def __init__(self, config):
            configs.append(config)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def models(self):
            return SimpleNamespace(model_dump=lambda **kwargs: response)

    monkeypatch.setattr(
        strix, "load_codex_sdk", lambda: SimpleNamespace(CodexConfig=SimpleNamespace, AsyncCodex=Client)
    )
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-api")
    assert strix.main(["models"]) == 0
    output = capsys.readouterr().out
    assert "gpt-6.1-sol" in output and "gpt-6-astra" in output and "review only" in output
    assert "low, xhigh" in output
    assert "OPENAI_API_KEY" not in configs[0].env
    assert 'forced_login_method="chatgpt"' in configs[0].config_overrides


def test_show_does_not_query_login(monkeypatch, capsys) -> None:
    monkeypatch.setattr(strix, "model_catalog", lambda *args: pytest.fail("must not request catalog"))
    assert strix.main(["show"]) == 0
    settings = json.loads(capsys.readouterr().out)
    assert settings["routine_model"] == "gpt-6.1-sol"
    assert settings["routine_effort"] == "xhigh"
    assert settings["expert_policy"] == "explicit review command only"


def test_watch_command_points_at_effective_session_and_never_main_module(capsys) -> None:
    assert (
        strix.main(["run", "--dry-run", "--", "--model", "workload", "--session-dir", "/first", "--session-dir=/last"])
        == 0
    )
    output = capsys.readouterr().out
    assert "hyperloom.inference_optimizer.tools.strix watch /last" in output
    assert "-m __main__" not in output


def test_sdk_review_failure_preserves_failed_receipt_and_full_brief(tmp_path, monkeypatch) -> None:
    async def models(env):
        return _catalog("gpt-6-astra")

    async def request(**kwargs):
        raise CodexSessionError("request failed; Bearer abcdefghijklmnop")

    monkeypatch.setattr(strix, "model_catalog", models)
    monkeypatch.setattr(strix, "run_codex_turn", request)
    with pytest.raises(CodexSessionError):
        strix.main(_review_args(tmp_path))
    receipt = json.loads((tmp_path / "review" / "review.json").read_text())
    assert receipt["status"] == "failed"
    assert "abcdefghijklmnop" not in receipt["error"]
    assert "REDACTED" in receipt["error"]
    assert (tmp_path / "review" / "brief.md").read_bytes() == (tmp_path / "brief.md").read_bytes()
    assert not (tmp_path / "review" / "report.md").exists()
