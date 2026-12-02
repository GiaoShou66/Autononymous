"""Tests for starting read-only tool calls while the model is still streaming.

The risk is not speed but ordering and approval. These tests pin the rules
first: early starts form a safe prefix of the reply, a writer closes the gate,
the finished reply decides what counts, and nothing that could prompt the user
ever runs from the stream thread.
"""

import json
import threading
import time

import pytest

from core.streaming_executor import StreamingToolExecutor
from core.tool_def import build_tool
from models import _AnthropicBackend, _stream_chat_completions_response


def call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
        },
    }


class FakeStream:
    """Stands in for requests.Response: yields SSE lines."""

    def __init__(self, lines):
        self._lines = lines

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            yield line


def sse(obj):
    return "data: " + json.dumps(obj)


# ---------------------------------------------------------------------------
# Executor rules
# ---------------------------------------------------------------------------


def make_executor(safe=("read_a", "read_b", "read_c"), log=None):
    log = log if log is not None else []

    def run(name, arguments):
        log.append((name, arguments))
        return f"ran {name}"

    return StreamingToolExecutor(run, lambda name, args: name in safe), log


def test_safe_calls_start_as_soon_as_announced():
    executor, log = make_executor()
    executor.on_tool_call_ready(call("1", "read_a", {"path": "a"}))
    claimed = executor.claim([call("1", "read_a", {"path": "a"})])
    assert claimed[0].result(timeout=2) == "ran read_a"
    assert log == [("read_a", {"path": "a"})]
    executor.close()


def test_a_writer_closes_the_gate_for_everything_after_it():
    """A read after a write must not be started ahead of that write."""
    executor, log = make_executor()
    executor.on_tool_call_ready(call("1", "read_a", {}))
    executor.on_tool_call_ready(call("2", "write_x", {}))
    executor.on_tool_call_ready(call("3", "read_b", {}))
    reply = [call("1", "read_a", {}), call("2", "write_x", {}), call("3", "read_b", {})]
    claimed = executor.claim(reply)
    assert set(claimed) == {0}
    claimed[0].result(timeout=2)
    assert [name for name, _ in log] == ["read_a"]
    executor.close()


def test_truncated_arguments_are_never_started():
    executor, log = make_executor()
    executor.on_tool_call_ready(call("1", "read_a", '{"path": "a'))
    assert executor.claim([call("1", "read_a", {"path": "a"})]) == {}
    assert log == []
    executor.close()


def test_early_call_missing_from_final_reply_is_discarded():
    executor, log = make_executor()
    executor.on_tool_call_ready(call("1", "read_a", {"path": "old"}))
    claimed = executor.claim([call("1", "read_a", {"path": "new"})])
    assert claimed == {}
    executor.close()


def test_duplicate_announcement_runs_once():
    executor, log = make_executor()
    executor.on_tool_call_ready(call("1", "read_a", {}))
    executor.on_tool_call_ready(call("1", "read_a", {}))
    executor.claim([call("1", "read_a", {})])[0].result(timeout=2)
    assert len(log) == 1
    executor.close()


def test_can_start_exception_closes_the_gate_instead_of_raising():
    def boom(name, args):
        raise RuntimeError("registry broke")

    executor = StreamingToolExecutor(lambda n, a: "x", boom)
    executor.on_tool_call_ready(call("1", "read_a", {}))
    assert executor.claim([call("1", "read_a", {})]) == {}
    executor.close()


def test_nothing_starts_after_close():
    executor, log = make_executor()
    executor.close()
    executor.on_tool_call_ready(call("1", "read_a", {}))
    assert log == []


# ---------------------------------------------------------------------------
# Parsers announce each call once, when its arguments are complete
# ---------------------------------------------------------------------------


def chat_chunk(tool_index, **function):
    return sse(
        {
            "choices": [
                {"delta": {"tool_calls": [{"index": tool_index, "id": f"c{tool_index}", "function": function}]}}
            ]
        }
    )


def test_chat_completions_announces_only_when_arguments_parse():
    lines = [
        chat_chunk(0, name="read_a", arguments='{"path":'),
        chat_chunk(0, arguments=' "a"}'),
        chat_chunk(1, name="read_b", arguments='{"path": "b"}'),
        sse({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        "data: [DONE]",
    ]
    seen = []
    result = _stream_chat_completions_response(
        FakeStream(lines), lambda t: None, lambda c: seen.append(json.loads(json.dumps(c)))
    )
    assert [c["function"]["name"] for c in seen] == ["read_a", "read_b"]
    assert json.loads(seen[0]["function"]["arguments"]) == {"path": "a"}
    assert len(result["tool_calls"]) == 2


def test_chat_completions_callback_error_does_not_break_the_stream():
    lines = [chat_chunk(0, name="read_a", arguments="{}"), "data: [DONE]"]

    def boom(_):
        raise RuntimeError("callback bug")

    result = _stream_chat_completions_response(FakeStream(lines), lambda t: None, boom)
    assert result["tool_calls"][0]["function"]["name"] == "read_a"


def test_chat_completions_without_callback_is_unchanged():
    lines = [chat_chunk(0, name="read_a", arguments="{}"), "data: [DONE]"]
    result = _stream_chat_completions_response(FakeStream(lines), lambda t: None)
    assert result["tool_calls"][0]["function"]["arguments"] == "{}"


def anthropic_lines():
    return [
        sse({"type": "content_block_start", "content_block": {"type": "text", "text": ""}}),
        sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}}),
        sse({"type": "content_block_stop"}),
        sse({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t1", "name": "read_a"}}),
        sse({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": '{"path":'}}),
        sse({"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": ' "a"}'}}),
        sse({"type": "content_block_stop"}),
        sse({"type": "content_block_start", "content_block": {"type": "tool_use", "id": "t2", "name": "list_files"}}),
        sse({"type": "content_block_stop"}),
        sse({"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
    ]


def test_anthropic_stream_collects_arguments_and_announces_each_call_once():
    backend = _AnthropicBackend(model_name="claude-x")
    seen = []
    result = backend._stream_anthropic_response(
        FakeStream(anthropic_lines()), lambda t: None, lambda c: seen.append(json.loads(json.dumps(c)))
    )
    assert [c["id"] for c in seen] == ["t1", "t2"]
    assert json.loads(seen[0]["function"]["arguments"]) == {"path": "a"}
    # The no-argument tool is normalised to an empty JSON object.
    assert result["tool_calls"][1]["function"]["arguments"] == "{}"
    assert "_closed" not in result["tool_calls"][0]
    assert result["content"] == "hi"


def test_anthropic_text_block_after_a_tool_does_not_reannounce_it():
    lines = anthropic_lines()[:7] + [
        sse({"type": "content_block_start", "content_block": {"type": "text", "text": ""}}),
        sse({"type": "content_block_stop"}),
    ]
    backend = _AnthropicBackend(model_name="claude-x")
    seen = []
    backend._stream_anthropic_response(FakeStream(lines), lambda t: None, seen.append)
    assert len(seen) == 1


# ---------------------------------------------------------------------------
# Agent wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    tools = ProjectTools(project_root=tmp_path, command_timeout=5)
    model = ModelClient(model_name="deepseek:deepseek-chat", timeout=5)
    return Agent(model=model, tools=tools, compact_threshold=0)


def test_only_prompt_free_read_only_tools_may_start_early(agent):
    assert agent._can_start_while_streaming("read_file", {}) is True
    assert agent._can_start_while_streaming("write_file", {}) is False
    assert agent._can_start_while_streaming("run_command", {}) is False
    assert agent._can_start_while_streaming("no_such_tool", {}) is False


def test_approval_gated_read_does_not_start_early(agent):
    agent.tool_registry.add(
        build_tool(
            "gated_read",
            handler=lambda a: "",
            is_read_only=True,
            is_concurrency_safe=True,
            approval="always",
        )
    )
    assert agent._can_start_while_streaming("gated_read", {}) is False


def test_batch_uses_prefetched_result_instead_of_running_again(agent):
    from concurrent.futures import Future

    future = Future()
    future.set_result("from early run")
    ran = []
    agent._execute_tool = lambda name, args: ran.append(name) or "ran now"
    seen = []
    results = agent._execute_tool_batch(
        [("read_file", {"path": "a"}), ("read_file", {"path": "b"})],
        lambda n, a, r: seen.append(r),
        {0: future},
    )
    assert results == ["from early run", "ran now"]
    assert ran == ["read_file"]
    assert sorted(seen) == ["from early run", "ran now"]


def test_ask_overlaps_a_read_with_the_rest_of_the_stream(agent):
    """The read must be running before the model's reply has finished."""
    started = threading.Event()
    finished_stream_after_start = []
    first = {"done": False}

    def fake_execute(name, arguments):
        started.set()
        return "file contents"

    agent._execute_tool = fake_execute

    def chat_stream(messages, tools=None, on_delta=None, on_tool_call_ready=None):
        if first["done"]:
            return {"role": "assistant", "content": "all done"}
        first["done"] = True
        c = call("c1", "read_file", {"path": "a.txt"})
        on_tool_call_ready(c)
        # The rest of the reply is still "streaming"; the tool has to have
        # begun by now.
        finished_stream_after_start.append(started.wait(timeout=2))
        return {"role": "assistant", "content": "", "tool_calls": [c]}

    agent.model.chat_stream = chat_stream
    reply = agent.ask("read a.txt", on_token=lambda t: None)
    assert finished_stream_after_start == [True]
    assert reply == "all done"
    tool_messages = [m for m in agent.history if m.get("role") == "tool"]
    assert tool_messages and tool_messages[0]["content"] == "file contents"
    assert tool_messages[0]["tool_call_id"] == "c1"


def test_ask_discards_early_work_the_final_reply_does_not_contain(agent):
    ran = []
    agent._execute_tool = lambda name, args: ran.append((name, args)) or "ok"
    state = {"n": 0}

    def chat_stream(messages, tools=None, on_delta=None, on_tool_call_ready=None):
        state["n"] += 1
        if state["n"] > 1:
            return {"role": "assistant", "content": "done"}
        on_tool_call_ready(call("c1", "read_file", {"path": "draft"}))
        final = call("c1", "read_file", {"path": "final"})
        return {"role": "assistant", "content": "", "tool_calls": [final]}

    agent.model.chat_stream = chat_stream
    agent.ask("go", on_token=lambda t: None)
    tool_messages = [m for m in agent.history if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    # The call that ran for the reply is the one the reply contains.
    assert ("read_file", {"path": "final"}) in ran
