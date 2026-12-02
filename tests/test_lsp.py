"""LSP diagnostics client, against a fake stdio server."""

import sys
from pathlib import Path

import pytest

from core import lsp
from tools import ProjectTools

FAKE = [sys.executable, str(Path(__file__).parent / "fake_lsp_server.py")]


@pytest.fixture(autouse=True)
def fake_server():
    lsp.OVERRIDES[".py"] = FAKE
    yield
    lsp.OVERRIDES.clear()


def test_uri_roundtrip(tmp_path):
    f = tmp_path / "a b.py"
    f.write_text("")
    assert lsp.uri_to_path(lsp.path_to_uri(f)) == Path(f.resolve())
    assert lsp.uri_to_path("http://x/y") is None


def test_framing_roundtrip():
    import io

    framed = lsp._frame({"a": 1})
    assert lsp._read_message(io.BytesIO(framed)) == {"a": 1}


def test_diagnostics_are_collected_and_formatted(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("x = 1\n")
    out = lsp.diagnostics_for(tmp_path, [f], timeout=15)
    assert "m.py:3:5 warning [X1]: bad thing here" in out


def test_diagnostics_outside_the_workspace_are_dropped(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("x = 1\n")
    assert "outside" not in lsp.diagnostics_for(tmp_path, [f], timeout=15)


def test_no_server_explains_what_to_install(tmp_path):
    lsp.OVERRIDES.clear()
    f = tmp_path / "m.rs"
    f.write_text("")
    assert "No language server found" in lsp.diagnostics_for(tmp_path, [f])


def test_missing_binary_is_reported_not_raised(tmp_path):
    lsp.OVERRIDES[".py"] = ["definitely-not-a-real-binary-xyz"]
    f = tmp_path / "m.py"
    f.write_text("")
    assert "Could not start" in lsp.diagnostics_for(tmp_path, [f])


def test_silent_server_times_out_with_no_diagnostics(tmp_path):
    lsp.OVERRIDES[".py"] = [sys.executable, "-c", "import time; time.sleep(30)"]
    f = tmp_path / "m.py"
    f.write_text("")
    assert lsp.diagnostics_for(tmp_path, [f], timeout=1.0) == "No diagnostics."


def test_format_limits_output(tmp_path):
    root = Path(tmp_path.resolve())
    diags = {root / "a.py": [{"range": {"start": {"line": i, "character": 0}}, "message": "m"} for i in range(50)]}
    out = lsp.format_diagnostics(root, diags, limit=10)
    assert out.endswith("...and 40 more") and out.count("\n") == 10


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient

    return Agent(model=ModelClient(model_name="x"), tools=ProjectTools(project_root=tmp_path),
                 compact_threshold=0, loop_detection=False, lsp_timeout=15)


def test_tool_checks_named_paths(agent, tmp_path):
    (tmp_path / "m.py").write_text("x = 1\n")
    assert "bad thing" in agent._execute_tool_inner("get_diagnostics", {"paths": ["m.py"]})


def test_tool_defaults_to_files_changed_this_session(agent, tmp_path):
    assert agent._execute_tool_inner("get_diagnostics", {}) == "No files to check."
    agent.tools.require_read_before_edit = False
    agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = 1\n"})
    assert "m.py:3:5" in agent._execute_tool_inner("get_diagnostics", {})


def test_tool_refuses_paths_outside_the_project(agent):
    assert "Cannot check" in agent._execute_tool_inner("get_diagnostics", {"paths": ["../../etc/passwd"]})


def test_tool_is_read_only_and_allowed_in_plan_mode(agent, tmp_path):
    assert agent.tool_registry.get("get_diagnostics").is_read_only
    agent.plan_mode = True
    (tmp_path / "m.py").write_text("x = 1\n")
    assert "bad thing" in agent._execute_tool_inner("get_diagnostics", {"paths": ["m.py"]})


def _init_repo(root):
    import subprocess

    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_git_commit_milestone_appends_diagnostics_only_when_on(agent, tmp_path):
    import shutil

    if not shutil.which("git"):
        pytest.skip("git missing")
    _init_repo(tmp_path)
    agent.tools.require_read_before_edit = False
    agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = 1\n"})
    off = agent._execute_tool_inner("git_commit", {"message": "one"})
    assert "Language server diagnostics" not in off
    agent.lsp_diagnostics = "on"
    agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = 2\n"})
    on = agent._execute_tool_inner("git_commit", {"message": "two"})
    assert "[Language server diagnostics]" in on and "bad thing" in on


def test_not_run_after_ordinary_edits(agent, tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(lsp, "diagnostics_for", lambda *a, **k: called.append(1) or "x")
    agent.lsp_diagnostics = "on"
    agent.tools.require_read_before_edit = False
    agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = 1\n"})
    assert called == []


def test_config_keys(monkeypatch):
    import config

    monkeypatch.setenv("AI_AGENT_LSP_DIAGNOSTICS", "on")
    assert config.load_config().lsp_diagnostics == "on"
    monkeypatch.setenv("AI_AGENT_LSP_DIAGNOSTICS", "maybe")
    assert config.load_config().lsp_diagnostics == "off"
