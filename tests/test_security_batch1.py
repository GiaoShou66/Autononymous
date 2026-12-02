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

    def test_extra_is_merged_unfiltered(self):
        env = sanitized_env({"AGENT_TOKEN_FILE": "x"}, base=self.BASE)
        assert env["AGENT_TOKEN_FILE"] == "x"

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
