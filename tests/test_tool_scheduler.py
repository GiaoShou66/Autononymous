"""Tests for P0-3: overlapping tool calls within one model turn.

The original loop ran `for tc in tool_calls:` strictly serially, so a turn that
asked for five independent file reads paid for five round trips of latency and
`is_concurrency_safe` was dead metadata that nothing ever read.

The risk in fixing that is not speed, it is ordering: a scheduler that overlaps
tool calls can silently change what a program *does* if it lets a read observe
an incomplete write, or moves a read ahead of the write it was meant to see.
These tests therefore pin the safety invariants first and the speed second.

    - independent reads must actually overlap
    - a write must never overlap, or be crossed by, another call
    - results must come back in the order the model asked for them
    - one failing tool must not destroy the rest of the batch
"""

import threading
import time

import pytest

from core.tool_def import build_tool


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    tools = ProjectTools(project_root=tmp_path, command_timeout=5)
    model = ModelClient(model_name="deepseek:deepseek-chat", timeout=5)
    return Agent(model=model, tools=tools, compact_threshold=0)


def add_tool(agent, name, *, safe):
    """Register a metadata-only tool so the scheduler can classify it."""
    agent.tool_registry.add(
        build_tool(
            name,
            handler=lambda arguments: "",
            is_read_only=safe,
            is_concurrency_safe=safe,
        )
    )


# ---------------------------------------------------------------------------
# Classification is metadata-driven, never a hard-coded name list
# ---------------------------------------------------------------------------


def test_reads_are_declared_concurrency_safe(agent):
    """The READ profile in core/tools_registry.py opts these in."""
    for name in ("read_file", "list_files", "read_lines", "grep_search"):
        assert agent._is_concurrency_safe(name) is True, name


def test_mutations_are_not_concurrency_safe(agent):
    """A write, a delete, and arbitrary command execution must stay serial."""
    for name in ("write_file", "apply_patch", "add_file", "delete_file", "run_command"):
        assert agent._is_concurrency_safe(name) is False, name


def test_unknown_tool_defaults_to_serial(agent):
    """An unregistered tool (MCP, or a typo) is assumed unsafe, not safe."""
    assert agent._is_concurrency_safe("no_such_tool_at_all") is False


def test_stateful_read_is_not_treated_as_safe(agent):
    """READ_STATEFUL exists precisely for reads that must not overlap."""
    assert agent._is_concurrency_safe("undo_change") is False


# ---------------------------------------------------------------------------
# Parallelism: the actual behaviour change
# ---------------------------------------------------------------------------


def test_independent_reads_overlap(agent):
    """Two 0.2s reads must finish in about 0.2s, not 0.4s."""
    add_tool(agent, "t_read_a", safe=True)
    add_tool(agent, "t_read_b", safe=True)

    def slow_execute(name, arguments):
        time.sleep(0.2)
        return f"done-{name}"

    agent._execute_tool = slow_execute

    started = time.monotonic()
    results = agent._execute_tool_batch([("t_read_a", {}), ("t_read_b", {})])
    elapsed = time.monotonic() - started

    assert results == ["done-t_read_a", "done-t_read_b"]
    assert elapsed < 0.36, f"took {elapsed:.2f}s - the calls did not overlap"


def test_mutations_do_not_overlap(agent):
    """Two writes must still take their time one after the other."""
    add_tool(agent, "t_write_a", safe=False)
    add_tool(agent, "t_write_b", safe=False)

    def slow_execute(name, arguments):
        time.sleep(0.2)
        return f"done-{name}"

    agent._execute_tool = slow_execute

    started = time.monotonic()
    results = agent._execute_tool_batch([("t_write_a", {}), ("t_write_b", {})])
    elapsed = time.monotonic() - started

    assert results == ["done-t_write_a", "done-t_write_b"]
    assert elapsed >= 0.38, f"took {elapsed:.2f}s - writes were overlapped"


# ---------------------------------------------------------------------------
# The invariant that makes overlapping safe at all
# ---------------------------------------------------------------------------


def test_read_never_crosses_a_write_it_must_observe(agent):
    """[read, write, read] must not let the second read start before the write ends.

    This is the one ordering rule the scheduler relies on. If a safe call could
    be hoisted across an unsafe one, a read could observe a half-written file
    and the agent would act on it.
    """
    add_tool(agent, "t_read_one", safe=True)
    add_tool(agent, "t_write_mid", safe=False)
    add_tool(agent, "t_read_two", safe=True)

    events = []
    lock = threading.Lock()

    def recording_execute(name, arguments):
        with lock:
            events.append(("start", name))
        time.sleep(0.05)
        with lock:
            events.append(("end", name))
        return name

    agent._execute_tool = recording_execute
    agent._execute_tool_batch(
        [("t_read_one", {}), ("t_write_mid", {}), ("t_read_two", {})]
    )

    assert events.index(("start", "t_read_two")) > events.index(("end", "t_write_mid"))


def test_write_waits_for_a_preceding_read(agent):
    """A write must not start before the read ahead of it has finished."""
    add_tool(agent, "t_read_first", safe=True)
    add_tool(agent, "t_write_after", safe=False)

    events = []
    lock = threading.Lock()

    def recording_execute(name, arguments):
        with lock:
            events.append(("start", name))
        time.sleep(0.05)
        with lock:
            events.append(("end", name))
        return name

    agent._execute_tool = recording_execute
    agent._execute_tool_batch([("t_read_first", {}), ("t_write_after", {})])

    assert events.index(("start", "t_write_after")) > events.index(("end", "t_read_first"))


def test_results_follow_request_order_not_completion_order(agent):
    """The slow call is first, so completion order would reverse these."""
    add_tool(agent, "t_slow", safe=True)
    add_tool(agent, "t_fast", safe=True)

    def uneven_execute(name, arguments):
        time.sleep(0.25 if name == "t_slow" else 0.01)
        return f"result-for-{name}"

    agent._execute_tool = uneven_execute
    results = agent._execute_tool_batch([("t_slow", {}), ("t_fast", {})])

    assert results == ["result-for-t_slow", "result-for-t_fast"]


def test_results_map_back_to_their_own_tool_call_id(agent):
    """Each result must stay paired with the id the model gave that call."""
    add_tool(agent, "t_safe_x", safe=True)
    add_tool(agent, "t_safe_y", safe=True)

    def execute(name, arguments):
        time.sleep(0.05 if name == "t_safe_x" else 0.01)
        return f"out-{name}"

    agent._execute_tool = execute

    parsed = [("t_safe_x", {}), ("t_safe_y", {})]
    tool_calls = [{"id": "call_1"}, {"id": "call_2"}]
    results = agent._execute_tool_batch(parsed)

    paired = {tc["id"]: r for tc, r in zip(tool_calls, results)}
    assert paired == {"call_1": "out-t_safe_x", "call_2": "out-t_safe_y"}


# ---------------------------------------------------------------------------
# Resilience
# ---------------------------------------------------------------------------


def test_one_failing_tool_does_not_abort_the_batch(agent):
    """An exception in a pooled call must become a per-tool error, not a dead turn."""
    add_tool(agent, "t_raises", safe=True)
    add_tool(agent, "t_fine", safe=True)

    def execute(name, arguments):
        if name == "t_raises":
            raise RuntimeError("handler exploded")
        return "still here"

    agent._execute_tool = execute
    results = agent._execute_tool_batch([("t_raises", {}), ("t_fine", {})])

    assert "handler exploded" in results[0]
    assert results[1] == "still here"


def test_callback_fires_once_per_tool(agent):
    """on_tool_call drives the UI; it must see every result exactly once."""
    add_tool(agent, "t_cb_a", safe=True)
    add_tool(agent, "t_cb_b", safe=True)

    agent._execute_tool = lambda name, arguments: f"r-{name}"
    seen = []
    agent._execute_tool_batch(
        [("t_cb_a", {}), ("t_cb_b", {})],
        lambda name, args, result: seen.append((name, result)),
    )

    assert sorted(seen) == [("t_cb_a", "r-t_cb_a"), ("t_cb_b", "r-t_cb_b")]


def test_empty_batch_is_a_no_op(agent):
    assert agent._execute_tool_batch([]) == []


def test_single_safe_tool_does_not_spawn_a_pool(agent, monkeypatch):
    """The common one-read turn must not pay for a thread pool."""
    add_tool(agent, "t_only", safe=True)

    calls = []
    agent._execute_tool = lambda name, arguments: calls.append(name) or "ok"

    def no_pool(*args, **kwargs):
        raise AssertionError("a single safe call must not create a ThreadPoolExecutor")

    monkeypatch.setattr("agent.ThreadPoolExecutor", no_pool)

    assert agent._execute_tool_batch([("t_only", {})]) == ["ok"]
    assert calls == ["t_only"]
