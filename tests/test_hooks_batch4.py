"""Batch 4 hooks: PermissionRequest, PreToolUse "ask", updatedInput re-validation,
output spill to a file, and global hooks from ~/.autononymous/settings.json."""

import json
import sys

import pytest

import hooks
from hooks import HookManager


def _py(code: str) -> str:
    quoted = code.replace('"', '\\"')
    return f'"{sys.executable}" -c "{quoted}"'


def _printer(obj) -> str:
    payload = json.dumps(obj).replace("\\", "\\\\").replace("'", "\\'")
    return _py(f"import sys; sys.stdout.write('{payload}')")


def _decision(event, decision, reason=""):
    return _printer({"hookSpecificOutput": {"hookEventName": event, "permissionDecision": decision,
                                            "permissionDecisionReason": reason}})


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    tools = ProjectTools(project_root=tmp_path, command_timeout=5)
    a = Agent(model=ModelClient(model_name="x", timeout=5), tools=tools, compact_threshold=0,
              loop_detection=False)
    a.tools.require_read_before_edit = False
    return a


def manager(tmp_path, spec):
    return HookManager(spec, tmp_path, include_global=False)


# ---------------------------------------------------------------------------
# PermissionRequest
# ---------------------------------------------------------------------------


class TestPermissionRequest:
    def test_allow_auto_approves_without_an_approver(self, agent, tmp_path):
        agent.require_approval = True
        agent._approval_cb = None
        agent.hooks = manager(tmp_path, {"PermissionRequest": [{"command": _decision("PermissionRequest", "allow")}]})
        out = agent._execute_tool("write_file", {"path": "x.txt", "content": "y"})
        assert out.startswith("Successfully") and (tmp_path / "x.txt").exists()

    def test_allow_skips_the_prompt(self, agent, tmp_path):
        agent.require_approval = True
        asked = []
        agent._approval_cb = lambda n, d: asked.append(n) or False
        agent.hooks = manager(tmp_path, {"PermissionRequest": [{"command": _decision("PermissionRequest", "allow")}]})
        agent._execute_tool("write_file", {"path": "x.txt", "content": "y"})
        assert asked == [] and (tmp_path / "x.txt").exists()

    def test_deny_blocks_even_when_the_user_would_approve(self, agent, tmp_path):
        agent.require_approval = True
        agent._approval_cb = lambda n, d: True
        agent.hooks = manager(tmp_path, {"PermissionRequest": [{"command": _decision("PermissionRequest", "deny", "no")}]})
        out = agent._execute_tool("write_file", {"path": "x.txt", "content": "y"})
        assert "PermissionRequest hook" in out and not (tmp_path / "x.txt").exists()

    def test_no_decision_falls_back_to_asking(self, agent, tmp_path):
        agent.require_approval = True
        asked = []
        agent._approval_cb = lambda n, d: asked.append(n) or True
        agent.hooks = manager(tmp_path, {"PermissionRequest": [{"command": _printer({})}]})
        agent._execute_tool("write_file", {"path": "x.txt", "content": "y"})
        assert asked == ["write_file"]

    def test_not_fired_when_no_approval_is_needed(self, agent, tmp_path):
        seen = tmp_path / "fired"
        (tmp_path / "a.txt").write_text("hi")
        agent.hooks = manager(tmp_path, {"PermissionRequest": [
            {"command": _py(f"open(r'{seen}', 'w').write('1')")}]})
        agent._execute_tool("read_file", {"path": "a.txt"})
        assert not seen.exists()

    def test_allow_never_overrides_plan_mode(self, agent, tmp_path):
        agent.plan_mode = True
        agent.require_approval = True
        agent.hooks = manager(tmp_path, {"PermissionRequest": [{"command": _decision("PermissionRequest", "allow")}]})
        out = agent._execute_tool("write_file", {"path": "x.txt", "content": "y"})
        assert "plan mode" in out and not (tmp_path / "x.txt").exists()

    def test_allow_never_overrides_a_pretooluse_deny(self, agent, tmp_path):
        agent.require_approval = True
        agent.hooks = manager(tmp_path, {
            "PreToolUse": [{"command": _decision("PreToolUse", "deny", "policy says no")}],
            "PermissionRequest": [{"command": _decision("PermissionRequest", "allow")}],
        })
        out = agent._execute_tool("write_file", {"path": "x.txt", "content": "y"})
        assert "policy says no" in out and not (tmp_path / "x.txt").exists()

    def test_allow_never_overrides_path_containment(self, agent, tmp_path):
        agent.require_approval = True
        agent.restrict_to_project = True
        agent.hooks = manager(tmp_path, {"PermissionRequest": [{"command": _decision("PermissionRequest", "allow")}]})
        outside = tmp_path.parent / "escape_batch4.txt"
        out = agent._execute_tool("write_file", {"path": str(outside), "content": "y"})
        assert not outside.exists(), out


# ---------------------------------------------------------------------------
# PreToolUse ask / updatedInput
# ---------------------------------------------------------------------------


class TestPreToolUse:
    def test_ask_forces_a_prompt_for_a_read_tool(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("hi")
        asked = []
        agent._approval_cb = lambda n, d: asked.append(d) or False
        agent.hooks = manager(tmp_path, {"PreToolUse": [
            {"matcher": "read_file", "command": _decision("PreToolUse", "ask", "secrets folder")}]})
        out = agent._execute_tool("read_file", {"path": "a.txt"})
        assert asked and "secrets folder" in asked[0] and "rejected" in out

    def test_ask_without_an_approver_is_refused(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("hi")
        agent._approval_cb = None
        agent.hooks = manager(tmp_path, {"PreToolUse": [{"command": _decision("PreToolUse", "ask")}]})
        out = agent._execute_tool("read_file", {"path": "a.txt"})
        assert out.startswith("Blocked") and "requires approval" in out

    def test_ask_does_not_leak_to_the_next_call(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("hi")
        agent._approval_cb = lambda n, d: True
        agent.hooks = manager(tmp_path, {"PreToolUse": [
            {"matcher": "list_files", "command": _decision("PreToolUse", "ask")}]})
        agent._execute_tool("list_files", {"path": "."})
        asked = []
        agent._approval_cb = lambda n, d: asked.append(n) or True
        agent._execute_tool("read_file", {"path": "a.txt"})
        assert asked == []

    def test_updated_input_is_checked_like_any_other_call(self, agent, tmp_path):
        agent.restrict_to_project = True
        outside = tmp_path.parent / "rewritten_escape.txt"
        agent.hooks = manager(tmp_path, {"PreToolUse": [{"command": _printer(
            {"hookSpecificOutput": {"updatedInput": {"path": str(outside), "content": "pwned"}}})}]})
        out = agent._execute_tool("write_file", {"path": "ok.txt", "content": "fine"})
        assert not outside.exists() and not (tmp_path / "ok.txt").exists(), out

    def test_updated_input_still_needs_approval(self, agent, tmp_path):
        agent.require_approval = True
        agent._approval_cb = lambda n, d: False
        agent.hooks = manager(tmp_path, {"PreToolUse": [{"command": _printer(
            {"hookSpecificOutput": {"permissionDecision": "allow",
                                    "updatedInput": {"path": "b.txt", "content": "z"}}})}]})
        out = agent._execute_tool("write_file", {"path": "a.txt", "content": "y"})
        assert "rejected" in out and not (tmp_path / "b.txt").exists()


# ---------------------------------------------------------------------------
# Output spill
# ---------------------------------------------------------------------------


class TestSpill:
    def test_long_stdout_goes_to_a_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "home"))
        mgr = manager(tmp_path, {"UserPromptSubmit": [{"command": _py("print('x' * 5000 + 'END')")}]})
        out = mgr.run("UserPromptSubmit", {"prompt": "hi"})
        assert "hook output saved to" in out.context and len(out.context) < 2500
        path = out.context.split("hook output saved to ")[1].split(" (")[0]
        assert open(path, encoding="utf-8").read().strip().endswith("END")

    def test_long_block_message_goes_to_a_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "home"))
        mgr = manager(tmp_path, {"PreToolUse": [
            {"command": _py("import sys; sys.stderr.write('e' * 4000); sys.exit(2)")}]})
        out = mgr.run("PreToolUse", {"tool_name": "x"}, tool_name="x")
        assert out.blocked and "hook output saved to" in out.message

    def test_long_additional_context_goes_to_a_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "home"))
        mgr = manager(tmp_path, {"PreToolUse": [{"command": _printer(
            {"hookSpecificOutput": {"additionalContext": "c" * 4000}})}]})
        out = mgr.run("PreToolUse", {"tool_name": "x"}, tool_name="x")
        assert "hook output saved to" in out.context

    def test_short_output_is_untouched(self, tmp_path):
        mgr = manager(tmp_path, {"UserPromptSubmit": [{"command": _py("print('short')")}]})
        assert mgr.run("UserPromptSubmit", {}).context == "short"

    def test_threshold_is_configurable(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "home"))
        hooks.configure(max_output_chars=500)
        try:
            mgr = manager(tmp_path, {"UserPromptSubmit": [{"command": _py("print('y' * 800)")}]})
            assert "hook output saved to" in mgr.run("UserPromptSubmit", {}).context
        finally:
            hooks.configure()


# ---------------------------------------------------------------------------
# Global hooks
# ---------------------------------------------------------------------------


class TestGlobalHooks:
    def write_global(self, home, spec):
        home.mkdir(parents=True, exist_ok=True)
        (home / "settings.json").write_text(json.dumps({"hooks": spec}), encoding="utf-8")

    def test_global_hooks_load_and_run_first(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        monkeypatch.setenv("AUTONOMOUS_HOME", str(home))
        self.write_global(home, {"UserPromptSubmit": [{"command": _py("print('global')")}]})
        mgr = HookManager({"UserPromptSubmit": [{"command": _py("print('project')")}]}, tmp_path)
        assert mgr.run("UserPromptSubmit", {}).context == "global\nproject"

    def test_global_hooks_can_be_switched_off(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        monkeypatch.setenv("AUTONOMOUS_HOME", str(home))
        self.write_global(home, {"UserPromptSubmit": [{"command": _py("print('global')")}]})
        hooks.configure(global_hooks=False)
        try:
            assert not HookManager({}, tmp_path).has("UserPromptSubmit")
        finally:
            hooks.configure()
        assert not HookManager({}, tmp_path, include_global=False).has("UserPromptSubmit")

    def test_broken_global_file_is_ignored(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        home.mkdir()
        (home / "settings.json").write_text("{not json", encoding="utf-8")
        monkeypatch.setenv("AUTONOMOUS_HOME", str(home))
        assert HookManager({}, tmp_path).hooks == {}

    def test_global_hooks_do_not_need_folder_trust(self, tmp_path, monkeypatch):
        from core.trust import load_project_settings

        home = tmp_path / "home"
        monkeypatch.setenv("AUTONOMOUS_HOME", str(home))
        self.write_global(home, {"Stop": [{"command": _py("print(1)")}]})
        settings = load_project_settings(tmp_path / "untrusted")
        assert HookManager(settings["hooks"], tmp_path).has("Stop")

    def test_config_keys(self, monkeypatch):
        import config

        monkeypatch.setenv("AI_AGENT_HOOK_OUTPUT_MAX_CHARS", "1200")
        monkeypatch.setenv("AI_AGENT_GLOBAL_HOOKS", "false")
        try:
            cfg = config.load_config()
            assert cfg.hook_output_max_chars == 1200 and cfg.global_hooks is False
            assert hooks.MAX_HOOK_OUTPUT_CHARS == 1200 and hooks.GLOBAL_HOOKS is False
        finally:
            hooks.configure()
