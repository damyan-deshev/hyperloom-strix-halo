# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Session viewing retains complete records across concurrent shard creation and rotation."""

import json
from pathlib import Path

from hyperloom.inference_optimizer.tools.watch_session import TraceReader, render_record, watch


def test_partial_lines_new_shards_and_truncation_are_not_lost(tmp_path) -> None:
    root = tmp_path / "reports" / "trace"
    root.mkdir(parents=True)
    path = root / "conversations.jsonl"
    path.write_bytes(b'{"ts":"1","response":"part')
    reader = TraceReader(tmp_path)
    assert reader.poll() == []
    with path.open("ab") as stream:
        stream.write(b'ial"}\n')
    assert reader.poll()[0][1]["response"] == "partial"
    assert reader.poll() == []
    child = root / "codex-events" / "new-shard.jsonl"
    child.parent.mkdir()
    child.write_text('{"ts":"2","payload":{"delta":"new"}}\n')
    assert reader.poll()[0][1]["payload"]["delta"] == "new"
    path.write_text('{"ts":"3"}\n')
    assert reader.poll()[0][1]["ts"] == "3"


def test_from_now_skips_existing_but_includes_new_files(tmp_path) -> None:
    root = tmp_path / "reports" / "trace"
    root.mkdir(parents=True)
    existing = root / "old.jsonl"
    existing.write_text('{"old":true}\n')
    reader = TraceReader(tmp_path, from_now=True)
    assert reader.poll() == []
    with existing.open("a") as stream:
        stream.write('{"new":true}\n')
    (root / "new.jsonl").write_text('{"new":true}\n')
    assert [row for _, row in reader.poll()] == [{"new": True}, {"new": True}]


def test_watch_replays_complete_text_without_terminal_control_or_secrets(tmp_path, capsys) -> None:
    root = tmp_path / "reports" / "trace"
    root.mkdir(parents=True)
    response = "a" * 100000 + "THE_END"
    (root / "conversations.jsonl").write_text(json.dumps({"component": "specialist", "response": response}) + "\n")
    assert watch(tmp_path, follow=False) == 0
    assert response in capsys.readouterr().out
    rendered = render_record(Path("test.jsonl"), {"component": "\x1b[2J", "prompt": "Bearer abcdefghijklmnop"})
    assert "\x1b" not in rendered
    assert "abcdefghijklmnop" not in rendered
    assert "REDACTED" in rendered


def test_invalid_complete_line_is_visible_and_does_not_block_following_row(tmp_path) -> None:
    root = tmp_path / "reports" / "trace"
    root.mkdir(parents=True)
    (root / "events.jsonl").write_bytes(b'broken\n{"ok":true}\n')
    rows = TraceReader(tmp_path).poll()
    assert rows[0][1]["raw_record"] == "broken\n"
    assert rows[1][1] == {"ok": True}
