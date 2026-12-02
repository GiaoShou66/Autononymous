"""Trusted folders: project hooks load only from folders the user trusted."""

import json
import sys

import pytest

from core import trust
from hooks import HookManager

HOOKS = {"UserPromptSubmit": [{"matcher": "", "hooks": [{
    "type": "command",
    "command": "python -c \"open('ran.txt','w').write('x')\"",
}]}]}


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("AUTONOMOUS_HOME", str(home))
    return home


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / ".agent").mkdir(parents=True)
    (root / ".agent" / "settings.json").write_text(json.dumps({"hooks": HOOKS}), encoding="utf-8")
    return root


class TestTrustList:
    def test_nothing_is_trusted_by_default(self, tmp_path):
        assert trust.is_trusted(tmp_path) is False

    def test_trust_then_trusted(self, tmp_path):
        trust.trust_folder(tmp_path)
        assert trust.is_trusted(tmp_path) is True

    def test_subfolders_inherit_trust(self, tmp_path):
        (tmp_path / "a" / "b").mkdir(parents=True)
        trust.trust_folder(tmp_path / "a")
        assert trust.is_trusted(tmp_path / "a" / "b")

    def test_sibling_with_shared_prefix_is_not_trusted(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "ab").mkdir()
        trust.trust_folder(tmp_path / "a")
        assert trust.is_trusted(tmp_path / "ab") is False

    def test_parent_is_not_trusted_by_a_child(self, tmp_path):
        (tmp_path / "a").mkdir()
        trust.trust_folder(tmp_path / "a")
        assert trust.is_trusted(tmp_path) is False

    def test_trusting_twice_stores_one_entry(self, tmp_path):
        trust.trust_folder(tmp_path)
        trust.trust_folder(tmp_path)
        assert len(trust.trusted_folders()) == 1

    def test_stored_as_a_json_list_of_paths(self, tmp_path):
        path = trust.trust_folder(tmp_path)
        assert json.loads(path.read_text(encoding="utf-8")) == [str(tmp_path.resolve())]

    @pytest.mark.parametrize("content", ["{not json", '{"a": 1}', '"string"', "null"])
    def test_malformed_file_trusts_nothing(self, tmp_path, isolated_home, content):
        isolated_home.mkdir(parents=True)
        (isolated_home / "trusted_folders.json").write_text(content, encoding="utf-8")
        assert trust.is_trusted(tmp_path) is False

    @pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
    def test_symlink_does_not_borrow_trust(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real)
        trust.trust_folder(real)
        assert trust.is_trusted(link) is True  # same place, resolved
        other = tmp_path / "other"
        other.mkdir()
        escape = other / "escape"
        escape.symlink_to(real)
        assert trust.is_trusted(other) is False


class TestLoadProjectSettings:
    def test_no_settings_file_never_asks(self, tmp_path):
        asked = []
        settings = trust.load_project_settings(tmp_path, ask=lambda *a: asked.append(a) or True)
        assert settings["hooks"] == {} and asked == []

    def test_untrusted_folder_loads_no_hooks(self, project):
        settings = trust.load_project_settings(project)
        assert settings["hooks"] == {}
        assert settings["untrusted_hooks"] == HOOKS

    def test_trusted_folder_loads_hooks_without_asking(self, project):
        trust.trust_folder(project)
        asked = []
        settings = trust.load_project_settings(project, ask=lambda *a: asked.append(a) or False)
        assert settings["hooks"] == HOOKS and asked == []

    def test_yes_loads_hooks_and_is_remembered(self, project):
        settings = trust.load_project_settings(project, ask=lambda root, hooks: True)
        assert settings["hooks"] == HOOKS
        assert trust.is_trusted(project)
        assert trust.load_project_settings(project)["hooks"] == HOOKS

    def test_no_loads_nothing_and_is_not_remembered(self, project):
        settings = trust.load_project_settings(project, ask=lambda root, hooks: False)
        assert settings["hooks"] == {}
        assert not trust.is_trusted(project)

    def test_the_prompt_receives_the_folder_and_its_hooks(self, project):
        seen = []
        trust.load_project_settings(project, ask=lambda root, hooks: seen.append((root, hooks)) or False)
        assert seen == [(project, HOOKS)]

    def test_untrusted_hooks_do_not_run(self, project):
        settings = trust.load_project_settings(project)
        HookManager(settings["hooks"], project).run("UserPromptSubmit", {"prompt": "hi"})
        assert not (project / "ran.txt").exists()

    def test_trusted_hooks_do_run(self, project):
        trust.trust_folder(project)
        settings = trust.load_project_settings(project)
        HookManager(settings["hooks"], project).run("UserPromptSubmit", {"prompt": "hi"})
        assert (project / "ran.txt").exists()


class TestTerminalPrompt:
    def test_no_terminal_means_no(self, project, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
        assert trust.prompt_trust(project, HOOKS) is False

    @pytest.mark.parametrize("answer, expected", [("y", True), ("YES", True), ("n", False), ("", False), ("maybe", False)])
    def test_answers(self, project, monkeypatch, answer, expected):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
        monkeypatch.setattr("builtins.input", lambda prompt="": answer)
        assert trust.prompt_trust(project, HOOKS) is expected

    def test_eof_means_no(self, project, monkeypatch):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)

        def eof(prompt=""):
            raise EOFError

        monkeypatch.setattr("builtins.input", eof)
        assert trust.prompt_trust(project, HOOKS) is False

    def test_describe_names_the_commands(self):
        assert "UserPromptSubmit" in trust.describe_hooks(HOOKS)
        assert "open('ran.txt'" in trust.describe_hooks(HOOKS)


class TestAcpAsksOnce:
    def run_case(self, tmp_path, option):
        from test_acp_server import run

        outcome = {}

        def client(h):
            sid = h.new_session()
            agent = h.agents[0]
            agent.untrusted_project_hooks = HOOKS
            request_id = h.prompt(sid, "hello")
            ask = h.next_permission()
            outcome["options"] = {o["optionId"] for o in ask["params"]["options"]}
            outcome["title"] = ask["params"]["toolCall"]["title"]
            h.reply(ask["id"], {"outcome": {"outcome": "selected", "optionId": option}})
            h.result_of(request_id)
            outcome["agent"] = agent
            outcome["cwd"] = h.tmp_path

        run(tmp_path, client)
        return outcome

    def test_accepting_trusts_the_folder_and_loads_hooks(self, tmp_path):
        out = self.run_case(tmp_path, "trust-folder")
        assert out["options"] == {"trust-folder", "no-trust"}
        assert "hooks" in out["title"].lower()
        assert trust.is_trusted(out["cwd"])
        assert out["agent"].hooks is not None
        assert out["agent"].untrusted_project_hooks is None

    def test_declining_loads_nothing_and_remembers_nothing(self, tmp_path):
        out = self.run_case(tmp_path, "no-trust")
        assert not trust.is_trusted(out["cwd"])
        assert getattr(out["agent"], "hooks", None) is None
        assert out["agent"].untrusted_project_hooks is None  # not asked again

    def test_no_question_when_there_are_no_withheld_hooks(self, tmp_path):
        from test_acp_server import run

        def client(h):
            sid = h.new_session()
            request_id = h.prompt(sid, "hello")
            h.result_of(request_id)
            assert not [m for m in h.out.seen if m.get("method") == "session/request_permission"]

        run(tmp_path, client)
