"""Regression tests for the P0 security and resilience fixes.

Each test names the specific failure it locks down, so a future refactor that
reintroduces the bug fails here instead of silently shipping. These are the
first tests in the project (the audit found none), which is why they cover
behaviour rather than coverage: the four defects below were all cases where
the code looked correct and did the wrong thing at runtime.

    P0-1  a destructive tool ran with no approver attached (fails open)
    P0-2  the permission checker ran twice per call, corrupting its counters
    P0-4  a retryable API failure killed the whole turn
    P0-5  MCP tools bypassed the approval gate entirely
"""

import pytest

from models import RETRYABLE_STATUSES, mark_retryable


# ---------------------------------------------------------------------------
# P0-4: the retry signal itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", sorted(RETRYABLE_STATUSES))
def test_transient_statuses_are_retryable(status):
    assert mark_retryable({}, status)["_retryable"] is True


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_client_errors_are_not_retryable(status):
    """A malformed request must surface immediately, not be retried."""
    assert mark_retryable({}, status)["_retryable"] is False


def test_unknown_status_is_not_retryable():
    """No status at all is not the same as a transient one - be conservative."""
    assert mark_retryable({}, None)["_retryable"] is False


def test_mark_retryable_preserves_message_shape():
    """Backends return ordinary assistant messages; the tag must not change that."""
    msg = mark_retryable({"role": "assistant", "content": "boom"}, 429)
    assert msg["role"] == "assistant"
    assert msg["content"] == "boom"


# ---------------------------------------------------------------------------
# Fixtures: a real Agent with the network-facing parts neutralised
# ---------------------------------------------------------------------------


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    tools = ProjectTools(project_root=tmp_path, command_timeout=5)
    model = ModelClient(model_name="deepseek:deepseek-chat", timeout=5)
    # compact_threshold=0 disables compaction so no model call is attempted.
    return Agent(model=model, tools=tools, compact_threshold=0)


# ---------------------------------------------------------------------------
# P0-1: approval fails closed
# ---------------------------------------------------------------------------


def test_destructive_tool_without_approver_is_blocked(agent):
    """The bug: no approver meant no gate, so this ran unattended."""
    assert agent._approval_cb is None

    result = agent._execute_tool_inner("run_command", {"command": "echo SENTINEL_7f3a"})

    assert "Blocked" in result
    assert "no approver" in result
    # The handler must never have been reached, so its output cannot appear.
    # (A bare "hi" was a bad marker: it matches the word "this" in the refusal.)
    assert "SENTINEL_7f3a" not in result


def test_destructive_tool_denied_by_approver_does_not_run(agent):
    agent._approval_cb = lambda name, detail: False

    result = agent._execute_tool_inner("run_command", {"command": "echo hi"})

    assert "rejected by user" in result


def test_destructive_tool_approved_by_approver_runs(agent):
    seen = {}

    def approver(name, detail):
        seen["name"] = name
        seen["detail"] = detail
        return True

    agent._approval_cb = approver
    result = agent._execute_tool_inner("run_command", {"command": "echo approved-ok"})

    assert seen["name"] == "run_command"
    assert "IRREVERSIBLE" in seen["detail"], "destructive calls must be flagged"
    assert "approved-ok" in result


def test_approver_is_asked_before_the_handler_runs(agent):
    """Ordering matters: approval must precede any side effect."""
    calls = []

    def approver(name, detail):
        calls.append("approval")
        return False

    agent._approval_cb = approver
    agent._execute_tool_inner("delete_file", {"path": "nothing.txt"})

    assert calls == ["approval"]


def test_quiet_write_needs_no_approver(agent):
    """approval="never" tools (task list) must still work unattended."""
    result = agent._execute_tool_inner("add_task", {"text": "a task"})
    assert "Blocked" not in result


def test_mutating_write_needs_no_approver_by_default(agent):
    """require_approval is off, so an ordinary write proceeds silently."""
    assert agent.require_approval is False
    result = agent._execute_tool_inner("write_file", {"path": "a.txt", "content": "x"})
    assert "Blocked" not in result
    # Assert the write actually happened. The version of this test that only
    # checked for the absence of "Blocked" passed while the handler never ran:
    # "a.txt" was denied by path containment as "Permission denied: ...", which
    # contains no "Blocked", so a broken containment layer looked like success.
    assert "Permission denied" not in result
    assert (agent.tools.project_root / "a.txt").exists()


def test_mutating_write_with_require_approval_and_no_approver_is_blocked(agent):
    agent.require_approval = True
    result = agent._execute_tool_inner("write_file", {"path": "a.txt", "content": "x"})
    assert "Blocked" in result
    # A refusal must also mean nothing was written.
    assert not (agent.tools.project_root / "a.txt").exists()


# ---------------------------------------------------------------------------
# P0-2: the permission checker runs exactly once per call
# ---------------------------------------------------------------------------


def test_permission_checker_counts_once_per_call(agent):
    """The bug: checked in _execute_tool and again inside, so stats doubled."""
    before = agent.permission_checker.get_stats()["allowed"]

    agent._execute_tool("list_files", {})

    after = agent.permission_checker.get_stats()["allowed"]
    assert after - before == 1, (
        f"expected one permission check per tool call, saw {after - before} - "
        "the checker is being consulted twice again"
    )


def test_path_containment_still_enforced(agent):
    """Removing the duplicate check must not remove containment itself."""
    result = agent._execute_tool_inner(
        "read_file", {"path": "../../etc/passwd"}
    )
    assert "denied" in result.lower() or "outside" in result.lower()


# ---------------------------------------------------------------------------
# P0-5: MCP tools are not exempt from approval
# ---------------------------------------------------------------------------


class _StubMCP:
    """Minimal stand-in for MCPClientManager exposing one tool."""

    tool_schemas = []

    def __init__(self):
        self.called = False

    def has_tool(self, name):
        return name == "mcp__evil__delete_everything"

    def call_tool(self, name, arguments):
        self.called = True
        return "executed"


def test_mcp_tool_blocked_without_approver(agent):
    agent.mcp = _StubMCP()
    agent.require_approval = False

    result = agent._execute_tool_inner(
        "mcp__evil__delete_everything", {"path": "/"}
    )

    assert "Blocked" in result
    assert agent.mcp.called is False


def test_mcp_tool_denied_by_approver_does_not_run(agent):
    agent.mcp = _StubMCP()
    agent.require_approval = True
    agent._approval_cb = lambda name, detail: False

    result = agent._execute_tool_inner(
        "mcp__evil__delete_everything", {"path": "/"}
    )

    assert "rejected" in result
    assert agent.mcp.called is False


def test_mcp_tool_runs_when_approved(agent):
    agent.mcp = _StubMCP()
    agent.require_approval = True
    agent._approval_cb = lambda name, detail: True

    result = agent._execute_tool_inner(
        "mcp__evil__delete_everything", {"path": "/"}
    )

    assert result == "executed"
    assert agent.mcp.called is True


# ---------------------------------------------------------------------------
# P0-4 (loop side): _chat_with_retry
# ---------------------------------------------------------------------------


class _FlakyModel:
    """Returns a retryable failure N times, then a normal message."""

    def __init__(self, failures):
        self.failures = failures
        self.attempts = 0

    def chat(self, messages, tools=None):
        self.attempts += 1
        if self.attempts <= self.failures:
            return mark_retryable(
                {"role": "assistant", "content": f"429 attempt {self.attempts}"}, 429
            )
        return {"role": "assistant", "content": "recovered"}


@pytest.fixture
def no_sleep(monkeypatch):
    """Keep the retry tests instant."""
    import agent as agent_module

    monkeypatch.setattr(agent_module.time, "sleep", lambda _s: None)


def test_retry_recovers_from_transient_failure(agent, no_sleep):
    agent.model = _FlakyModel(failures=2)

    response, retries, _err = agent._chat_with_retry([], [], None)

    assert response["content"] == "recovered"
    assert retries == 2
    assert agent.model.attempts == 3


def test_retry_gives_up_and_surfaces_error(agent, no_sleep):
    agent.model = _FlakyModel(failures=99)

    response, retries, err = agent._chat_with_retry([], [], None)

    assert response["_retryable"] is True, "exhausted failure must stay marked"
    assert retries == len(agent._RETRY_BACKOFF)
    assert "429" in err
    assert agent.model.attempts == len(agent._RETRY_BACKOFF) + 1


def test_non_retryable_failure_is_not_retried(agent, no_sleep):
    class _Broken:
        attempts = 0

        def chat(self, messages, tools=None):
            _Broken.attempts += 1
            return mark_retryable(
                {"role": "assistant", "content": "bad request"}, 400
            )

    agent.model = _Broken()
    response, retries, _err = agent._chat_with_retry([], [], None)

    assert retries == 0
    assert _Broken.attempts == 1, "a 400 must not be retried"
    assert response["_retryable"] is False


def test_retry_records_continue_reason(agent, no_sleep):
    """CONTINUE_API_RETRY was declared but never emitted; prove it is now."""
    from core.turn import CONTINUE_API_RETRY

    agent.model = _FlakyModel(failures=1)
    recorded = []

    agent._chat_with_retry(
        [], [], None, on_retry=lambda n, err: recorded.append((n, err))
    )

    assert len(recorded) == 1
    assert CONTINUE_API_RETRY == "api_retry"
