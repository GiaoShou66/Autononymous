"""Integration tests for the context techniques as the agent loop applies them.

The model is scripted, so nothing here touches the network. What is under test
is the loop's reaction to a finish reason, a rejected request, and a tool
result that is too large to keep in history.
"""

import json

import pytest

from models import mark_retryable


class _Scripted:
    """Returns canned replies in order, then repeats the last one."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        index = min(len(self.seen) - 1, len(self.replies) - 1)
        reply = self.replies[index]
        return reply(messages) if callable(reply) else reply


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    tools = ProjectTools(project_root=tmp_path, command_timeout=5)
    model = ModelClient(model_name="deepseek:deepseek-chat", timeout=5)
    return Agent(model=model, tools=tools, compact_threshold=0)


def _reply(content, finish_reason=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if finish_reason:
        message["finish_reason"] = finish_reason
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


# ---------------------------------------------------------------------------
# output token limit recovery
# ---------------------------------------------------------------------------


def test_truncated_reply_is_resumed(agent):
    agent.model = _Scripted(
        [
            _reply("half an answer", finish_reason="length"),
            _reply("the rest of it"),
        ]
    )

    result = agent.ask_turn("do something long")

    assert result.finished is True
    assert result.text == "the rest of it"
    assert len(agent.model.seen) == 2
    nudge = agent.model.seen[1][-1]["content"]
    assert "cut off" in nudge
    assert "1 of" in nudge


def test_truncated_reply_gives_up_after_the_cap(agent):
    agent.max_output_recoveries = 2
    agent.model = _Scripted([_reply(f"part {i}", finish_reason="length") for i in range(5)])

    result = agent.ask_turn("do something long")

    assert result.finished is True
    # Two resumptions plus the original call, then the third truncation stands.
    assert len(agent.model.seen) == 3
    assert result.text == "part 2"


def test_tool_call_is_not_treated_as_truncated(agent, tmp_path):
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    call = {
        "id": "c1",
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": json.dumps({"path": "note.txt"}),
        },
    }
    agent.model = _Scripted(
        [
            _reply("reading", finish_reason="length", tool_calls=[call]),
            _reply("done"),
        ]
    )

    result = agent.ask_turn("read the note")

    assert result.finished is True
    assert result.text == "done"
    # No recovery nudge was injected between the tool call and the answer.
    assert all("cut off" not in (m.get("content") or "") for m in agent.model.seen[1])


def test_private_finish_reason_never_reaches_history(agent):
    agent.model = _Scripted([_reply("answer", finish_reason="stop")])

    agent.ask_turn("hi")

    assert all("_finish_reason" not in m and "finish_reason" not in m for m in agent.history)


# ---------------------------------------------------------------------------
# prompt-too-long reactive compaction
# ---------------------------------------------------------------------------


def test_prompt_too_long_compacts_and_retries(agent):
    agent.memory = None  # compaction needs memory; give it one below
    from memory import AgentMemory

    agent.memory = AgentMemory(agent.tools.project_root / "mem.json")
    # Enough history that compaction has something to fold.
    for i in range(12):
        agent.history.append({"role": "user", "content": f"earlier turn {i} " * 40})
        agent.history.append({"role": "assistant", "content": f"reply {i}"})

    agent.model = _Scripted(
        [
            mark_retryable({"role": "assistant", "content": "[DeepSeek error] 400 prompt is too long: maximum context length exceeded"}, 413),
            _reply("a summary of everything so far"),
            _reply("recovered answer"),
        ]
    )

    result = agent.ask_turn("continue")

    assert result.finished is True
    assert result.text == "recovered answer"


def test_prompt_too_long_is_reported_when_compaction_cannot_help(agent):
    agent.memory = None
    agent.model = _Scripted(
        [mark_retryable({"role": "assistant", "content": "[DeepSeek error] 400 prompt is too long: maximum context length exceeded"}, 413)]
    )

    result = agent.ask_turn("continue")

    assert result.finished is False
    assert "too long" in result.text.lower()


# ---------------------------------------------------------------------------
# oversized tool results
# ---------------------------------------------------------------------------


def test_large_tool_result_is_spilled_to_disk(agent, tmp_path):
    (tmp_path / "big.txt").write_text("Q" * 60_000, encoding="utf-8")
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "big.txt"})},
    }
    agent.max_tool_result_chars = 1000
    agent.model = _Scripted([_reply("reading", tool_calls=[call]), _reply("done")])

    agent.ask_turn("read the big file")

    tool_messages = [m for m in agent.history if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    stored = tool_messages[0]["content"]
    assert len(stored) < 5000, "the full 60k must not be kept in history"
    assert "persisted" in stored
    assert any((tmp_path / ".agent_results").glob("*.txt"))


def test_small_tool_result_is_kept_inline(agent, tmp_path):
    (tmp_path / "small.txt").write_text("just a line", encoding="utf-8")
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "small.txt"})},
    }
    agent.model = _Scripted([_reply("reading", tool_calls=[call]), _reply("done")])

    agent.ask_turn("read the small file")

    tool_messages = [m for m in agent.history if m.get("role") == "tool"]
    assert "just a line" in tool_messages[0]["content"]
    assert not (tmp_path / ".agent_results").exists()


# ---------------------------------------------------------------------------
# unchanged re-read
# ---------------------------------------------------------------------------


def test_second_read_of_unchanged_file_is_short(agent, tmp_path):
    (tmp_path / "note.txt").write_text("hello world", encoding="utf-8")
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "note.txt"})},
    }
    agent.model = _Scripted(
        [
            _reply("reading", tool_calls=[call]),
            _reply("reading again", tool_calls=[dict(call, id="c2")]),
            _reply("done"),
        ]
    )

    agent.ask_turn("read it twice")

    tool_messages = [m for m in agent.history if m.get("role") == "tool"]
    assert "hello world" in tool_messages[0]["content"]
    assert "unchanged" in tool_messages[1]["content"]
    assert "hello world" not in tool_messages[1]["content"]


def test_changed_file_is_read_again(agent, tmp_path):
    path = tmp_path / "note.txt"
    path.write_text("version one", encoding="utf-8")

    def read_call(call_id):
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": "read_file", "arguments": json.dumps({"path": "note.txt"})},
        }

    def on_second(messages):
        path.write_text("version two", encoding="utf-8")
        return _reply("reading again", tool_calls=[read_call("c2")])

    agent.model = _Scripted(
        [
            _reply("reading", tool_calls=[read_call("c1")]),
            on_second,
            _reply("done"),
        ]
    )

    agent.ask_turn("read it twice")

    tool_messages = [m for m in agent.history if m.get("role") == "tool"]
    assert "version one" in tool_messages[0]["content"]
    assert "version two" in tool_messages[1]["content"]


# ---------------------------------------------------------------------------
# consecutive permission denials
# ---------------------------------------------------------------------------


def test_repeated_denials_stop_the_turn(agent, monkeypatch):
    import agent as agent_module

    def deny(self, name, arguments):
        return "Permission denied for delete_file: not allowed in plan mode."

    monkeypatch.setattr(agent_module.Agent, "_execute_tool", deny)
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "delete_file", "arguments": json.dumps({"path": "x"})},
    }
    agent.max_iterations = 20
    agent.model = _Scripted([_reply("trying", tool_calls=[call])])

    result = agent.ask_turn("delete it")

    assert result.finished is False
    assert "refused" in result.text
    # Three denied rounds, not the full twenty iterations.
    assert len(agent.model.seen) == 3


def test_a_successful_call_resets_the_denial_streak(agent, monkeypatch):
    import agent as agent_module

    calls = {"n": 0}

    def alternating(self, name, arguments):
        calls["n"] += 1
        if calls["n"] % 2:
            return "Permission denied for delete_file: no."
        return "ok"

    monkeypatch.setattr(agent_module.Agent, "_execute_tool", alternating)
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "delete_file", "arguments": json.dumps({"path": "x"})},
    }
    agent.max_iterations = 6
    # Six identical calls is what loop detection exists to catch; this test is
    # about the denial streak, so keep that layer out of the way.
    agent.loop_detection = False
    agent.model = _Scripted([_reply("trying", tool_calls=[call])])

    result = agent.ask_turn("try repeatedly")

    assert result.finished is False
    assert "iterations" in result.text
    assert "refused" not in result.text


# ---------------------------------------------------------------------------
# prompt prefix ordering
# ---------------------------------------------------------------------------


def test_system_prompt_keeps_stable_text_before_changing_text(agent):
    agent.project_instructions = "Always use tabs."
    agent.plan_mode = True

    prompt = agent._build_system_prompt([])

    assert prompt.index("Always use tabs.") < prompt.index("PLAN MODE IS ON")


def test_tool_schemas_are_sorted_and_builtins_come_first(agent):
    agent.tool_discovery = "off"  # the full set; discovery has its own ordering tests
    agent.mcp = type("M", (), {"tool_schemas": [
        {"type": "function", "function": {"name": "aaa_remote"}},
        {"type": "function", "function": {"name": "zzz_remote"}},
    ]})()

    names = [s["function"]["name"] for s in agent._tool_schemas()]

    builtins = [n for n in names if not n.endswith("_remote")]
    remotes = [n for n in names if n.endswith("_remote")]
    assert builtins == sorted(builtins)
    assert remotes == ["aaa_remote", "zzz_remote"]
    assert names.index(builtins[-1]) < names.index(remotes[0])
