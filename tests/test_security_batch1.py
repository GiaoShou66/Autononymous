"""Batch 1 security tests: git argv safety and subprocess env scrubbing."""

import subprocess

import pytest

from core.safe_env import sanitized_env, set_passthrough
from tools import ProjectTools


@pytest.fixture(autouse=True)
def reset_passthrough():
    set_passthrough([])
    yield
    set_passthrough([])


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (tmp_path / "a.txt").write_text("one\n")
    git("add", "-A")
    git("commit", "-qm", "init")
    return tmp_path


class TestGitHasNoShell:
    def test_git_diff_path_is_not_executed(self, repo):
        (repo / "a.txt").write_text("two\n")
        tools = ProjectTools(project_root=repo, command_timeout=30)
        tools.git_diff(file_path="x; echo pwned > pwned.txt")
        tools.git_diff(file_path="x && echo pwned > pwned.txt")
        assert not (repo / "pwned.txt").exists()

    def test_git_diff_still_works(self, repo):
        (repo / "a.txt").write_text("two\n")
        tools = ProjectTools(project_root=repo, command_timeout=30)
        assert "+two" in tools.git_diff(file_path="a.txt")

    def test_git_diff_dash_path_is_a_path_not_an_option(self, repo):
        tools = ProjectTools(project_root=repo, command_timeout=30)
        tools.git_diff(file_path="--output=injected.txt")
        assert not (repo / "injected.txt").exists()

    @pytest.mark.parametrize(
        "message",
        ["$(echo pwned > pwned.txt)", "`echo pwned > pwned.txt`", 'x"; echo pwned > pwned.txt; "'],
    )
    def test_git_commit_message_is_literal(self, repo, message):
        (repo / "b.txt").write_text("new\n")
        tools = ProjectTools(project_root=repo, command_timeout=30)
        tools.git_commit(message)
        assert not (repo / "pwned.txt").exists()
        logged = subprocess.run(
            ["git", "log", "-1", "--format=%s"], cwd=repo, capture_output=True, text=True
        ).stdout.strip()
        assert logged == message

    def test_git_status_reports_branch(self, repo):
        assert ProjectTools(project_root=repo, command_timeout=30).git_status().startswith("##")


class TestSanitizedEnv:
    BASE = {
        "PATH": "/bin",
        "HOME": "/home/u",
        "OPENAI_API_KEY": "sk-1",
        "github_token": "ghp_x",
        "DB_PASSWORD": "p",
        "MY_SECRET": "s",
        "AWS_CREDENTIALS": "c",
        "INNOCENT": "-----BEGIN RSA PRIVATE KEY-----\nabc",
    }

    def test_drops_secret_names_case_insensitively_and_key_values(self):
        env = sanitized_env(base=self.BASE)
        assert env == {"PATH": "/bin", "HOME": "/home/u"}

    def test_passthrough_keeps_named_vars_case_insensitively(self):
        set_passthrough(["openai_api_key"])
        assert sanitized_env(base=self.BASE)["OPENAI_API_KEY"] == "sk-1"

    def test_extra_metadata_is_allowlisted_and_secret_shaped_extra_is_filtered(self):
        env = sanitized_env({"AGENT_PROJECT_DIR": "project", "AGENT_TOKEN_FILE": "x"}, base=self.BASE)
        assert env["AGENT_PROJECT_DIR"] == "project"
        assert "AGENT_TOKEN_FILE" not in env

    def test_does_not_mutate_os_environ(self, monkeypatch):
        monkeypatch.setenv("LEAK_TEST_API_KEY", "v")
        assert "LEAK_TEST_API_KEY" not in sanitized_env()
        import os

        assert os.environ["LEAK_TEST_API_KEY"] == "v"


class TestChildrenDoNotInheritSecrets:
    PROBE = 'python -c "import os; print(os.environ.get(\'LEAK_TEST_API_KEY\', \'absent\'))"'

    def test_run_command_foreground(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LEAK_TEST_API_KEY", "super-secret")
        out = ProjectTools(project_root=tmp_path, command_timeout=30).run_command(self.PROBE)
        assert "super-secret" not in out
        assert "absent" in out

    def test_passthrough_allows_it(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LEAK_TEST_API_KEY", "super-secret")
        set_passthrough(["LEAK_TEST_API_KEY"])
        out = ProjectTools(project_root=tmp_path, command_timeout=30).run_command(self.PROBE)
        assert "super-secret" in out


class TestHttpRequestIsClassifiedPerCall:
    """http_request is read-only for GET/HEAD only; any other method writes."""

    @pytest.fixture
    def agent(self, tmp_path):
        from agent import Agent
        from models import ModelClient

        tools = ProjectTools(project_root=tmp_path, command_timeout=5)
        model = ModelClient(model_name="deepseek:deepseek-chat", timeout=5)
        return Agent(model=model, tools=tools, compact_threshold=0)

    @pytest.fixture
    def sent(self, monkeypatch):
        import tools as tools_module

        calls = []

        class FakeResponse:
            text = "ok"
            status_code = 200
            reason = "OK"
            headers = {"Content-Type": "text/plain"}

        def fake_request(method, url, **kwargs):
            calls.append(method)
            return FakeResponse()

        monkeypatch.setattr(tools_module.requests, "request", fake_request)
        monkeypatch.setattr(tools_module.socket, "getaddrinfo", lambda *a, **k: [
            (2, 1, 6, "", ("93.184.216.34", 80))
        ])
        return calls

    @pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS", "post", " delete "])
    def test_writes_are_blocked_in_plan_mode(self, agent, sent, method):
        agent.plan_mode = True
        result = agent._execute_tool_inner("http_request", {"method": method, "url": "http://x.test/"})
        assert result.startswith("Blocked: plan mode")
        assert sent == []

    @pytest.mark.parametrize("method", ["GET", "HEAD", "get", None])
    def test_reads_still_run_in_plan_mode(self, agent, sent, method):
        agent.plan_mode = True
        args = {"url": "http://x.test/"}
        if method is not None:
            args["method"] = method
        result = agent._execute_tool_inner("http_request", args)
        assert "Status: 200" in result
        assert len(sent) == 1

    def test_non_string_method_fails_closed(self, agent, sent):
        agent.plan_mode = True
        result = agent._execute_tool_inner("http_request", {"method": ["GET"], "url": "http://x.test/"})
        assert result.startswith("Blocked: plan mode")

    def test_post_needs_approval_and_is_refused_without_an_approver(self, agent, sent):
        agent.require_approval = True
        result = agent._execute_tool_inner("http_request", {"method": "POST", "url": "http://x.test/"})
        assert result.startswith("Blocked:") and "approv" in result
        assert sent == []

    def test_post_requires_approval_even_in_accept_edits_mode(self, agent, sent):
        agent.require_approval = False
        result = agent._execute_tool_inner("http_request", {"method": "POST", "url": "http://x.test/"})
        assert result.startswith("Blocked:") and "approv" in result
        assert sent == []

    def test_post_runs_when_the_approver_says_yes(self, agent, sent):
        agent.require_approval = True
        agent._approval_cb = lambda name, detail: True
        agent._execute_tool_inner("http_request", {"method": "POST", "url": "http://x.test/"})
        assert sent == ["POST"]

    def test_other_read_only_tools_unaffected(self, agent):
        tool = agent.tool_registry.get("read_file")
        assert tool.plan_mode_allows({"path": "x"}) is True
        assert tool.is_write_call({"path": "x"}) is False


class TestSubagentInheritsPolicy:
    """A spawned child must not be looser than the agent that spawned it."""

    @pytest.fixture
    def parent(self, tmp_path):
        from agent import Agent
        from models import ModelClient

        tools = ProjectTools(project_root=tmp_path, command_timeout=5)
        model = ModelClient(model_name="deepseek:deepseek-chat", timeout=5)
        return Agent(model=model, tools=tools, compact_threshold=0)

    @pytest.fixture
    def seen(self, monkeypatch):
        from agent import Agent

        record = {}

        def fake_ask(self, task, on_tool_call=None, on_approval=None, **kwargs):
            record.update(
                plan_mode=self.plan_mode,
                require_approval=self.require_approval,
                on_approval=on_approval,
            )
            return "child done"

        monkeypatch.setattr(Agent, "ask", fake_ask)
        return record

    def test_plan_mode_and_approval_flags_pass_down(self, parent, seen):
        parent.plan_mode = True
        parent.require_approval = True
        assert parent.spawn_subagent("do a thing") == "child done"
        assert seen["plan_mode"] is True
        assert seen["require_approval"] is True

    def test_defaults_stay_off_when_parent_has_them_off(self, parent, seen):
        parent.spawn_subagent("do a thing")
        assert (seen["plan_mode"], seen["require_approval"]) == (False, False)

    def test_approval_callback_is_passed_to_the_child(self, parent, seen):
        approver = lambda name, detail: False  # noqa: E731
        parent._approval_cb = approver
        parent.spawn_subagent("do a thing")
        assert seen["on_approval"] is approver

    def test_child_without_an_approver_still_fails_closed(self, parent):
        """No approver attached: a destructive tool in the child is refused."""
        from agent import Agent

        parent.require_approval = True
        child = Agent(
            model=parent.model, tools=parent.tools, compact_threshold=0,
            require_approval=parent.require_approval,
        )
        child._approval_cb = None
        out = child._execute_tool_inner("run_command", {"command": "echo hi"})
        assert out.startswith("Blocked:") and "approver" in out

    def test_plan_mode_child_refuses_writes(self, parent):
        from agent import Agent

        child = Agent(model=parent.model, tools=parent.tools, compact_threshold=0, plan_mode=True)
        out = child._execute_tool_inner("write_file", {"path": "x.txt", "content": "hi"})
        assert out.startswith("Blocked: plan mode")
