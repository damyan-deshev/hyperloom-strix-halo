# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Public turn stream observations preserve responses while excluding private reasoning."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hyperloom.common.codex_events import CodexEventLog, collect_observed_turn


def _event(method, payload, **attributes):
    return SimpleNamespace(
        method=method,
        payload=SimpleNamespace(model_dump=lambda **kwargs: payload, **attributes),
    )


@pytest.mark.asyncio
async def test_observer_preserves_public_tools_summaries_final_response_and_usage(tmp_path) -> None:
    usage = {"last": {"input_tokens": 123, "output_tokens": 45}}
    events = [
        _event("item/reasoning/textDelta", {"delta": "private content"}),
        _event("item/reasoning/summaryTextDelta", {"delta": "Inspecting the source"}),
        _event(
            "item/completed",
            {"item": {"type": "reasoning", "id": "r1", "content": ["private"], "summary": ["summary"]}},
        ),
        _event("item/started", {"item": {"type": "commandExecution", "command": "read source", "id": "c1"}}),
        _event("item/commandExecution/outputDelta", {"delta": "tool result\n" * 10000}),
        _event("rawResponseItem/completed", {"encryptedContent": "opaque"}),
        _event("item/completed", {"item": {"type": "agentMessage", "phase": None, "text": "fallback"}}),
        _event("item/completed", {"item": {"type": "agentMessage", "phase": "final_answer", "text": "answer"}}),
        _event("item/completed", {"item": {"type": "agentMessage", "phase": "commentary", "text": "commentary"}}),
        _event("thread/tokenUsage/updated", {"turnId": "t1"}, token_usage=usage),
        _event("turn/completed", {"turn": {"id": "t1"}}, turn=SimpleNamespace(status="completed", error=None)),
    ]
    closed = []

    async def stream():
        try:
            for event in events:
                yield event
        finally:
            closed.append(True)

    log = CodexEventLog(tmp_path, model="gpt-6.1-sol", component="specialist", operation="implementation")
    result = await collect_observed_turn(SimpleNamespace(id="t1", stream=stream), log, thread_id="thread")
    assert result.final_response == "answer"
    assert result.usage == usage
    assert closed == [True]
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert len(rows) == len(events) - 2
    assert all(row["model"] == "gpt-6.1-sol" and row["turn_id"] == "t1" for row in rows)
    reasoning = next(
        row["payload"]["item"] for row in rows if row["payload"].get("item", {}).get("type") == "reasoning"
    )
    assert reasoning == {"type": "reasoning", "id": "r1", "summary": ["summary"]}
    assert "private" not in log.path.read_text()
    output = next(row for row in rows if row["method"] == "item/commandExecution/outputDelta")
    assert output["payload"]["delta"] == "tool result\n" * 10000


@pytest.mark.asyncio
@pytest.mark.parametrize("phase,expected", [(None, "answer"), ("commentary", None)])
async def test_observer_keeps_sdk_final_answer_semantics(tmp_path, phase, expected) -> None:
    async def stream():
        yield _event("item/completed", {"item": {"type": "agentMessage", "phase": phase, "text": "answer"}})
        yield _event("turn/completed", {"turn": {"id": "t"}}, turn=SimpleNamespace(status="completed", error=None))

    log = CodexEventLog(tmp_path, model="model", component="critic", operation="review")
    result = await collect_observed_turn(SimpleNamespace(id="t", stream=stream), log, thread_id="thread")
    assert result.final_response == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_observer_missing_completion_and_failure_are_errors(tmp_path, failed) -> None:
    async def stream():
        if failed:
            yield _event(
                "turn/completed",
                {"turn": {"id": "t"}},
                turn=SimpleNamespace(status="failed", error=SimpleNamespace(message="request failed")),
            )
        else:
            yield _event("item/agentMessage/delta", {"delta": "partial"})

    log = CodexEventLog(tmp_path, model="model", component="critic", operation="review")
    with pytest.raises(RuntimeError, match="request failed" if failed else "without"):
        await collect_observed_turn(SimpleNamespace(id="t", stream=stream), log, thread_id="thread")


def test_event_log_redacts_credentials(tmp_path) -> None:
    log = CodexEventLog(tmp_path, model="model", component="specialist", operation="test")
    log.write("item/agentMessage/delta", {"delta": "Authorization: Bearer abcdefghijklmnop"}, thread_id="thread")
    text = log.path.read_text()
    assert "abcdefghijklmnop" not in text
    assert "REDACTED" in text
    json.loads(text)


def test_completed_turn_nested_history_also_excludes_private_reasoning(tmp_path) -> None:
    log = CodexEventLog(tmp_path, model="model", component="critic", operation="review")
    log.write(
        "turn/completed",
        {"turn": {"items": [{"type": "reasoning", "id": "r", "summary": ["public"], "content": ["private"]}]}},
        thread_id="thread",
    )
    row = json.loads(log.path.read_text())
    assert row["payload"]["turn"]["items"] == [{"type": "reasoning", "id": "r", "summary": ["public"]}]
    assert "private" not in log.path.read_text()
