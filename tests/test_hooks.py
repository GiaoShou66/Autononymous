"""Tests for the hook system: JSON output mode, new events, and agent wiring.

Hook scripts are tiny ``python -c`` programs so the suite behaves the same on
Windows and POSIX. Nothing here touches the network.
"""

import json
import sys

import pytest

from hooks import HOOK_EVENTS, HookManager


def _py(code: str) -> str:
    """Shell command that runs ``code`` with the current interpreter."""
    quoted = code.replace('"', '\\"')
    return f'"{sys.executable}" -c "{quoted}"'


def _printer(obj) -> str:
    """Hook command that prints ``obj`` as JSON on stdout and exits 0."""
    payload = json.dumps(obj).replace("\\", "\\\\").replace("'", "\\'")
    return _py(f"import sys; sys.stdout.write('{payload}')")


def _manager(tmp_path, event, command, matcher=""):
    return HookManager({event: [{"matcher": matcher, "command": command}]}, tmp_path)


# ---------------------------------------------------------------------------
# events and payload
# ---------------------------------------------------------------------------


def test_event_list_includes_the_new_events():
    for name in (
        "SessionStart",
        "SessionEnd",
        "PreCompact",
        "PostCompact",
        "SubagentStart",
        "SubagentStop",
        "PostToolUseFailure",
        "PermissionDenied",
        "ConfigChange",
    ):
        assert name in HOOK_EVENTS


def _capture(tmp_path, name="payload.json"):
    """Hook command that saves its stdin payload to a file."""
    target = tmp_path / name
    return target, _py(f"import sys; open(r'{target}', 'w').write(sys.stdin.read())")


def test_payload_carries_session_id_and_event_name(tmp_path):
    target, cmd = _capture(tmp_path)
    mgr = _manager(tmp_path, "SessionStart", cmd)
    mgr.run("SessionStart", {"source": "startup"})
    body = json.loads(target.read_text(encoding="utf-8"))
    assert body["hook_event_name"] == "SessionStart"
    assert body["session_id"] == mgr.session_id
    assert body["source"] == "startup"
    assert body["cwd"] == str(tmp_path)


def test_transcript_path_only_sent_when_set(tmp_path):
    target, cmd = _capture(tmp_path)
    mgr = _manager(tmp_path, "SessionStart", cmd)
    mgr.run("SessionStart", {})
    assert "transcript_path" not in json.loads(target.read_text(encoding="utf-8"))
    mgr.transcript_path = "/tmp/t.jsonl"
    mgr.run("SessionStart", {})
    assert json.loads(target.read_text(encoding="utf-8"))["transcript_path"] == "/tmp/t.jsonl"


def test_unknown_event_in_config_is_ignored(tmp_path):
    mgr = HookManager({"NoSuchEvent": [{"command": "echo hi"}]}, tmp_path)
    assert not mgr.has("NoSuchEvent")


# ---------------------------------------------------------------------------
# exit-code behaviour is unchanged
# ---------------------------------------------------------------------------


def test_plain_text_stdout_is_still_context(tmp_path):
    mgr = _manager(tmp_path, "UserPromptSubmit", _py("print('remember the milk')"))
    out = mgr.run("UserPromptSubmit", {"prompt": "x"})
    assert out.context == "remember the milk"
    assert not out.blocked


def test_exit_two_blocks_with_stderr(tmp_path):
    mgr = _manager(
        tmp_path,
        "PreToolUse",
        _py("import sys; sys.stderr.write('nope'); sys.exit(2)"),
    )
    out = mgr.run("PreToolUse", {}, tool_name="run_command")
    assert out.blocked and out.message == "nope"


def test_other_exit_code_is_a_warning_not_a_block(tmp_path):
    mgr = _manager(tmp_path, "PreToolUse", _py("import sys; sys.exit(7)"))
    out = mgr.run("PreToolUse", {}, tool_name="x")
    assert not out.blocked and out.warnings


# ---------------------------------------------------------------------------
# JSON output mode
# ---------------------------------------------------------------------------


def test_json_deny_blocks_with_reason(tmp_path):
    cmd = _printer(
        {
            "hookSpecificOutput": {
                "permissionDecision": "deny",
                "permissionDecisionReason": "no network",
            }
        }
    )
    out = _manager(tmp_path, "PreToolUse", cmd).run("PreToolUse", {}, tool_name="x")
    assert out.blocked
    assert out.permission_decision == "deny"
    assert out.message == "no network"


def test_json_allow_does_not_block(tmp_path):
    cmd = _printer({"hookSpecificOutput": {"permissionDecision": "allow"}})
    out = _manager(tmp_path, "PreToolUse", cmd).run("PreToolUse", {}, tool_name="x")
    assert not out.blocked
    assert out.permission_decision == "allow"


def test_json_decision_block_matches_exit_two(tmp_path):
    cmd = _printer({"decision": "block", "reason": "policy"})
    out = _manager(tmp_path, "PreToolUse", cmd).run("PreToolUse", {}, tool_name="x")
    assert out.blocked and out.message == "policy"


def test_json_approve_maps_to_allow(tmp_path):
    cmd = _printer({"decision": "approve"})
    out = _manager(tmp_path, "PreToolUse", cmd).run("PreToolUse", {}, tool_name="x")
    assert out.permission_decision == "allow" and not out.blocked


def test_json_updated_input_and_additional_context(tmp_path):
    cmd = _printer(
        {
            "hookSpecificOutput": {
                "updatedInput": {"path": "safe.txt"},
                "additionalContext": "rewritten",
            }
        }
    )
    out = _manager(tmp_path, "PreToolUse", cmd).run("PreToolUse", {}, tool_name="x")
    assert out.updated_input == {"path": "safe.txt"}
    assert out.context == "rewritten"


def test_json_continue_false_stops_the_turn(tmp_path):
    cmd = _printer({"continue": False, "stopReason": "enough"})
    out = _manager(tmp_path, "Stop", cmd).run("Stop", {})
    assert out.stop and out.stop_reason == "enough"


def test_json_system_message_is_kept_separate_from_context(tmp_path):
    cmd = _printer({"systemMessage": "heads up"})
    out = _manager(tmp_path, "PostToolUse", cmd).run("PostToolUse", {}, tool_name="x")
    assert out.system_message == "heads up"
    assert out.context == ""


def test_unknown_permission_decision_is_a_warning(tmp_path):
    cmd = _printer({"hookSpecificOutput": {"permissionDecision": "maybe"}})
    out = _manager(tmp_path, "PreToolUse", cmd).run("PreToolUse", {}, tool_name="x")
    assert out.permission_decision == ""
    assert any("maybe" in w for w in out.warnings)


def test_json_that_is_not_an_object_stays_plain_context(tmp_path):
    out = _manager(tmp_path, "UserPromptSubmit", _py("print('[1, 2]')")).run(
        "UserPromptSubmit", {}
    )
    assert out.context == "[1, 2]"


def test_broken_json_stays_plain_context(tmp_path):
    out = _manager(tmp_path, "UserPromptSubmit", _py("print('{not json')")).run(
        "UserPromptSubmit", {}
    )
    assert out.context == "{not json"


def test_a_blocking_hook_stops_later_hooks(tmp_path):
    marker = tmp_path / "ran_second"
    mgr = HookManager(
        {
            "PreToolUse": [
                {"command": _printer({"decision": "block", "reason": "first"})},
                {"command": _py(f"open(r'{marker}', 'w').write('x')")},
            ]
        },
        tmp_path,
    )
    out = mgr.run("PreToolUse", {}, tool_name="x")
    assert out.blocked and not marker.exists()


# ---------------------------------------------------------------------------
# agent wiring
# ---------------------------------------------------------------------------


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    tools = ProjectTools(project_root=tmp_path, command_timeout=5)
    model = ModelClient(model_name="deepseek:deepseek-chat", timeout=5)
    return Agent(model=model, tools=tools, compact_threshold=0)


def test_pretooluse_json_deny_blocks_the_tool(agent, tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    agent.hooks = _manager(
        tmp_path,
        "PreToolUse",
        _printer({"decision": "block", "reason": "frozen"}),
        matcher="read_file",
    )
    result = agent._execute_tool("read_file", {"path": "a.txt"})
    assert result == "Blocked by PreToolUse hook: frozen"


def test_updated_input_replaces_the_arguments(agent, tmp_path):
    (tmp_path / "a.txt").write_text("original", encoding="utf-8")
    (tmp_path / "b.txt").write_text("rewritten", encoding="utf-8")
    agent.hooks = _manager(
        tmp_path,
        "PreToolUse",
        _printer({"hookSpecificOutput": {"updatedInput": {"path": "b.txt"}}}),
        matcher="read_file",
    )
    result = agent._execute_tool("read_file", {"path": "a.txt"})
    assert "rewritten" in result and "original" not in result


def test_hook_allow_does_not_skip_approval(agent, tmp_path):
    """A hook may tighten policy, never loosen it."""
    agent.require_approval = True
    agent._approval_cb = None  # no approver attached: fail-closed refusal
    agent.hooks = _manager(
        tmp_path,
        "PreToolUse",
        _printer({"hookSpecificOutput": {"permissionDecision": "allow"}}),
        matcher="write_file",
    )
    result = agent._execute_tool("write_file", {"path": "x.txt", "content": "y"})
    assert not (tmp_path / "x.txt").exists()
    assert "approv" in result.lower() or result.startswith("Blocked")


def test_pretooluse_context_is_appended_to_the_result(agent, tmp_path):
    (tmp_path / "a.txt").write_text("body", encoding="utf-8")
    agent.hooks = _manager(
        tmp_path,
        "PreToolUse",
        _printer({"hookSpecificOutput": {"additionalContext": "note from hook"}}),
        matcher="read_file",
    )
    result = agent._execute_tool("read_file", {"path": "a.txt"})
    assert "body" in result and "[PreToolUse hook context] note from hook" in result


def test_system_message_reaches_the_notice_queue(agent, tmp_path):
    (tmp_path / "a.txt").write_text("body", encoding="utf-8")
    agent.hooks = _manager(
        tmp_path, "PostToolUse", _printer({"systemMessage": "FYI"}), matcher="read_file"
    )
    agent._execute_tool("read_file", {"path": "a.txt"})
    assert "FYI" in agent._hook_notices


def test_permission_denied_event_fires_on_a_pretooluse_block(agent, tmp_path):
    seen = tmp_path / "denied.json"
    agent.hooks = HookManager(
        {
            "PreToolUse": [{"command": _py("import sys; sys.stderr.write('no'); sys.exit(2)")}],
            "PermissionDenied": [
                {"command": _py(f"import sys; open(r'{seen}', 'w').write(sys.stdin.read())")}
            ],
        },
        tmp_path,
    )
    agent._execute_tool("read_file", {"path": "a.txt"})
    body = json.loads(seen.read_text(encoding="utf-8"))
    assert body["tool_name"] == "read_file" and body["reason"] == "no"


def test_post_tool_use_failure_fires_when_the_tool_errors(agent, tmp_path):
    seen = tmp_path / "failed.json"
    agent.hooks = HookManager(
        {
            "PostToolUseFailure": [
                {"command": _py(f"import sys; open(r'{seen}', 'w').write(sys.stdin.read())")}
            ]
        },
        tmp_path,
    )
    agent._execute_tool("read_file", {"path": "does_not_exist.txt"})
    assert seen.exists()
    assert json.loads(seen.read_text(encoding="utf-8"))["tool_name"] == "read_file"


def test_a_crashing_notification_hook_never_raises(agent, tmp_path):
    agent.hooks = _manager(tmp_path, "SessionEnd", _py("raise SystemExit(9)"))
    assert agent._fire_hook("SessionEnd", {"reason": "exit"}) is not None


def test_fire_hook_without_hooks_is_a_noop(agent):
    agent.hooks = None
    assert agent._fire_hook("SessionStart", {}) is None
