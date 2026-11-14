"""Tests for core/context.py: the context techniques ported from Claude Code.

Each function is pure, so these tests need no model and no agent. They pin the
behaviours that are easy to get subtly wrong: what stays inline versus goes to
disk, which end of the history is preserved, and that nothing mutates its input.
"""

import json

import pytest

from core import context as ctx


def tool_msg(text, call_id="c1", name="read_file"):
    return {"role": "tool", "content": text, "tool_call_id": call_id, "name": name}


# ---------------------------------------------------------------------------
# persist_tool_result
# ---------------------------------------------------------------------------


def test_small_result_stays_inline(tmp_path):
    assert ctx.persist_tool_result("short", "read_file", tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_large_result_is_written_and_previewed(tmp_path):
    text = "HEAD" + "x" * 50_000 + "TAIL"
    preview = ctx.persist_tool_result(text, "run_command", tmp_path, call_id="abc")

    assert preview is not None
    files = list(tmp_path.glob("*.txt"))
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8") == text
    assert "HEAD" in preview and "TAIL" in preview
    assert str(files[0]) in preview
    assert len(preview) < len(text)


def test_two_results_with_same_name_do_not_overwrite(tmp_path):
    big = "y" * 50_000
    ctx.persist_tool_result(big, "run_command", tmp_path, call_id="same")
    ctx.persist_tool_result(big + "!", "run_command", tmp_path, call_id="same")
    assert len(list(tmp_path.glob("*.txt"))) == 2


def test_file_name_is_sanitised(tmp_path):
    ctx.persist_tool_result("z" * 50_000, "../evil/name", tmp_path, call_id="a/b")
    (path,) = list(tmp_path.glob("*.txt"))
    assert path.parent == tmp_path, "a hostile tool name must not escape the directory"


# ---------------------------------------------------------------------------
# apply_tool_result_budget
# ---------------------------------------------------------------------------


def test_budget_keeps_newest_results(tmp_path):
    messages = [
        {"role": "system", "content": "s"},
        tool_msg("a" * 600, "old"),
        tool_msg("b" * 600, "mid"),
        tool_msg("c" * 600, "new"),
    ]
    out = ctx.apply_tool_result_budget(messages, tmp_path, budget=1300)

    assert out[3]["content"] == "c" * 600, "newest result must survive"
    assert out[2]["content"] == "b" * 600
    assert "persisted" in out[1]["content"], "oldest result is the one replaced"


def test_budget_does_not_mutate_input(tmp_path):
    messages = [tool_msg("a" * 600, "1"), tool_msg("b" * 600, "2")]
    snapshot = json.dumps(messages)
    ctx.apply_tool_result_budget(messages, tmp_path, budget=700)
    assert json.dumps(messages) == snapshot


def test_budget_returns_same_list_when_everything_fits(tmp_path):
    messages = [tool_msg("tiny")]
    assert ctx.apply_tool_result_budget(messages, tmp_path, budget=10_000) is messages


def test_budget_ignores_non_tool_messages(tmp_path):
    messages = [
        {"role": "user", "content": "u" * 5000},
        tool_msg("a" * 600, "1"),
        tool_msg("b" * 600, "2"),
    ]
    out = ctx.apply_tool_result_budget(messages, tmp_path, budget=700)
    assert out[0]["content"] == "u" * 5000


# ---------------------------------------------------------------------------
# microcompact
# ---------------------------------------------------------------------------


def _long_history(tool_results=8, filler=6):
    messages = [{"role": "system", "content": "s"}]
    for i in range(tool_results):
        messages.append(tool_msg(f"result {i}", f"id{i}"))
    for i in range(filler):
        messages.append({"role": "user", "content": f"u{i}"})
    return messages


def test_microcompact_clears_old_results_only():
    messages = _long_history()
    out = ctx.microcompact(messages, keep_recent=6)

    cleared = [m for m in out if m["role"] == "tool" and "cleared" in m["content"]]
    assert len(cleared) == 8, "all tool results sit before the newest six messages"
    assert out[-1]["content"] == "u5", "recent non-tool messages are untouched"


def test_microcompact_keeps_results_inside_recent_window():
    messages = [{"role": "system", "content": "s"}]
    messages += [{"role": "user", "content": f"u{i}"} for i in range(10)]
    messages.append(tool_msg("fresh", "last"))
    out = ctx.microcompact(messages, keep_recent=6)
    assert out[-1]["content"] == "fresh"


def test_microcompact_skips_short_histories():
    messages = [{"role": "system", "content": "s"}, tool_msg("x")]
    assert ctx.microcompact(messages) is messages


def test_microcompact_returns_same_object_when_nothing_changes():
    messages = [{"role": "system", "content": "s"}]
    messages += [{"role": "user", "content": str(i)} for i in range(20)]
    assert ctx.microcompact(messages) is messages


def test_microcompact_does_not_mutate_input():
    messages = _long_history()
    snapshot = json.dumps(messages)
    ctx.microcompact(messages, keep_recent=6)
    assert json.dumps(messages) == snapshot


# ---------------------------------------------------------------------------
# files restored after a compaction
# ---------------------------------------------------------------------------


def _read_exchange(path, text, call_id):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": path})},
                }
            ],
        },
        {"role": "tool", "content": text, "tool_call_id": call_id},
    ]


def test_restore_returns_newest_reads_first_without_duplicates():
    messages = (
        _read_exchange("a.py", "old a", "1")
        + _read_exchange("b.py", "body b", "2")
        + _read_exchange("a.py", "new a", "3")
    )
    found = ctx.read_files_to_restore(messages)

    assert [f["path"] for f in found] == ["a.py", "b.py"]
    assert found[0]["content"] == "new a"


def test_restore_skips_failed_and_oversized_reads():
    messages = (
        _read_exchange("gone.py", "[Error] file not found", "1")
        + _read_exchange("huge.py", "z" * 20_000, "2")
        + _read_exchange("ok.py", "fine", "3")
    )
    assert [f["path"] for f in ctx.read_files_to_restore(messages)] == ["ok.py"]


def test_restore_respects_the_limit():
    messages = []
    for i in range(8):
        messages += _read_exchange(f"f{i}.py", f"body {i}", str(i))
    assert len(ctx.read_files_to_restore(messages, limit=3)) == 3


def test_restoration_message_is_none_when_nothing_to_restore():
    assert ctx.restoration_message([]) is None


def test_restoration_message_contains_every_file():
    message = ctx.restoration_message(
        [{"path": "a.py", "content": "AAA"}, {"path": "b.py", "content": "BBB"}]
    )
    assert message["role"] == "user"
    assert "a.py" in message["content"] and "BBB" in message["content"]


# ---------------------------------------------------------------------------
# summary parsing, error recognition, delegation checks, memory caps
# ---------------------------------------------------------------------------


def test_parse_summary_drops_the_scratchpad():
    text = "<analysis>thinking out loud</analysis>\n<summary>\nthe summary\n</summary>"
    assert ctx.parse_summary(text) == "the summary"


def test_parse_summary_accepts_untagged_replies():
    assert ctx.parse_summary("just a plain summary") == "just a plain summary"


def test_parse_summary_handles_a_cut_off_reply():
    assert ctx.parse_summary("<analysis>x</analysis><summary>partial") == "partial"


def test_summary_instruction_lists_every_section():
    prompt = ctx.summary_instruction()
    for section in ctx.SUMMARY_SECTIONS:
        assert section in prompt


@pytest.mark.parametrize(
    "text",
    ["[Ollama error] connection refused", "[DeepSeek error] 500", "[Anthropic backend] No API key found."],
)
def test_backend_failures_are_recognised(text):
    assert ctx.is_api_error({"role": "assistant", "content": text})


@pytest.mark.parametrize(
    "text",
    ["Here is the answer.", "The [error] handler lives in app.py", ""],
)
def test_ordinary_replies_are_not_api_errors(text):
    assert not ctx.is_api_error({"role": "assistant", "content": text})


def test_lazy_delegation_is_refused():
    refusal = ctx.check_delegated_task("Based on your findings, fix the auth bug in the login module")
    assert refusal and "stands alone" in refusal


def test_specific_delegation_is_accepted():
    task = "Fix the null check in src/auth/validate.py line 42 and run its tests"
    assert ctx.check_delegated_task(task) is None


def test_trivially_short_delegation_is_refused():
    assert ctx.check_delegated_task("fix it") is not None


def test_memory_cap_drops_oldest_lines_first():
    text = "\n".join(f"line {i}" for i in range(300))
    capped = ctx.cap_memory_text(text, max_lines=50)
    assert "line 299" in capped
    assert "line 0\n" not in capped
    assert capped.splitlines()[0].startswith("[older memory omitted")


def test_memory_cap_leaves_small_text_alone():
    assert ctx.cap_memory_text("a\nb") == "a\nb"


def test_memory_cap_enforces_the_byte_limit():
    text = "\n".join("x" * 100 for _ in range(100))
    assert len(ctx.cap_memory_text(text, max_bytes=2000).encode("utf-8")) < 2200


def test_prune_removes_only_old_files(tmp_path):
    import os
    import time

    old = tmp_path / "old.txt"
    new = tmp_path / "new.txt"
    old.write_text("x")
    new.write_text("y")
    stale = time.time() - 10 * 86400
    os.utime(old, (stale, stale))

    assert ctx.prune_old_results(tmp_path, max_age_days=7) == 1
    assert not old.exists() and new.exists()


def test_prune_tolerates_a_missing_directory(tmp_path):
    assert ctx.prune_old_results(tmp_path / "does-not-exist") == 0
