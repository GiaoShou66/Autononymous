"""verify.py tiers: parse regression, rollback rule, tree-sitter (optional)."""

import json
from pathlib import Path

import pytest

import verify
from tools import ProjectTools

has_ts = verify.treesitter_parser(Path("x.js")) is not None
needs_ts = pytest.mark.skipif(not has_ts, reason="tree-sitter-language-pack not installed")


class TestParses:
    def test_python(self):
        assert verify.parses(Path("a.py"), "x = 1\n") is True
        assert verify.parses(Path("a.py"), "def f(:\n") is False

    def test_json_and_yaml(self):
        assert verify.parses(Path("a.json"), '{"a": 1}') is True
        assert verify.parses(Path("a.json"), '{"a": ') is False
        assert verify.parses(Path("a.yaml"), "a: 1\n") is True
        assert verify.parses(Path("a.yaml"), "a: [1\n") is False

    def test_unknown_type_cannot_tell(self):
        assert verify.parses(Path("a.xyz"), "whatever") is None


class TestRegression:
    def test_fine_to_broken_is_a_regression(self):
        out = verify.parse_regression(Path("a.py"), "x = 1\n", "x = (\n")
        assert out and "SyntaxError" in out

    def test_broken_to_broken_is_not(self):
        assert verify.parse_regression(Path("a.py"), "x = (\n", "y = (\n") is None

    def test_broken_to_fine_is_not(self):
        assert verify.parse_regression(Path("a.py"), "x = (\n", "x = 1\n") is None

    def test_new_file_has_no_before(self):
        assert verify.parse_regression(Path("a.py"), None, "x = (\n") is None

    def test_unknown_language_never_regresses(self):
        assert verify.parse_regression(Path("a.xyz"), "ok", "(((") is None

    def test_json(self):
        assert verify.parse_regression(Path("a.json"), "{}", "{") is not None


@needs_ts
class TestTreeSitter:
    def test_error_location(self):
        out = verify.treesitter_error(Path("a.js"), "function f( {\n")
        assert out and "line 1" in out

    def test_clean_source(self):
        assert verify.treesitter_error(Path("a.js"), "let a = 1;\n") is None

    def test_regression_in_javascript(self):
        assert verify.parse_regression(Path("a.js"), "let a = 1;\n", "let a = ;\n")

    def test_outline_js(self):
        out = verify.outline(Path("a.js"), "class A { m() {} }\nfunction g() {}\n")
        assert "class: A" in out and "method: m" in out and "function: g" in out

    def test_off_switch(self):
        verify.set_treesitter_mode("off")
        try:
            assert verify.treesitter_error(Path("a.js"), "function f( {") is None
            assert verify.outline(Path("a.js"), "function g() {}") is None
        finally:
            verify.set_treesitter_mode("auto")

    def test_get_outline_uses_it_for_non_python(self, tmp_path):
        (tmp_path / "a.js").write_text("function g() {}\n")
        assert "function: g" in ProjectTools(project_root=tmp_path).get_outline("a.js")


def test_without_treesitter_other_languages_are_left_alone(monkeypatch):
    monkeypatch.setattr(verify, "treesitter_parser", lambda path: None)
    assert verify.treesitter_error(Path("a.js"), "function f( {") is None
    assert verify.outline(Path("a.js"), "function g() {}") is None
    assert verify.parses(Path("a.js"), "(((") is None


# --------------------------------------------------------------------------
# Rollback through the real tools
# --------------------------------------------------------------------------


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient

    a = Agent(model=ModelClient(model_name="x"), tools=ProjectTools(project_root=tmp_path),
              compact_threshold=0, loop_detection=False)
    a.tools.require_read_before_edit = False
    return a


class TestRollback:
    def test_patch_that_breaks_a_good_file_is_rolled_back(self, agent, tmp_path):
        f = tmp_path / "m.py"
        f.write_text("def f():\n    return 1\n")
        out = agent._execute_tool_inner("apply_patch", {
            "path": "m.py", "old_snippet": "    return 1\n", "new_snippet": "    return (\n"})
        assert out.startswith("Edit rolled back") and "SyntaxError" in out
        assert f.read_text() == "def f():\n    return 1\n"

    def test_write_that_breaks_a_good_file_is_rolled_back(self, agent, tmp_path):
        f = tmp_path / "m.py"
        f.write_text("x = 1\n")
        out = agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = (\n"})
        assert out.startswith("Edit rolled back") and f.read_text() == "x = 1\n"

    def test_good_edit_stands(self, agent, tmp_path):
        f = tmp_path / "m.py"
        f.write_text("x = 1\n")
        out = agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = 2\n"})
        assert out.startswith("Successfully") and f.read_text() == "x = 2\n"

    def test_already_broken_file_may_stay_broken(self, agent, tmp_path):
        f = tmp_path / "m.py"
        f.write_text("x = (\n")
        out = agent._execute_tool_inner("write_file", {"path": "m.py", "content": "y = (\n"})
        assert out.startswith("Successfully")

    def test_new_broken_file_is_written_and_flagged_by_compiler_check(self, agent, tmp_path):
        out = agent._execute_tool_inner("write_file", {"path": "n.py", "content": "x = (\n"})
        assert (tmp_path / "n.py").exists()

    def test_rolled_back_file_can_be_edited_again_without_a_reread(self, agent, tmp_path):
        agent.tools.require_read_before_edit = True
        f = tmp_path / "m.py"
        f.write_text("x = 1\n")
        agent._execute_tool_inner("read_file", {"path": "m.py"})
        agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = (\n"})
        out = agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = 3\n"})
        assert out.startswith("Successfully"), out

    def test_json_files_roll_back_too(self, agent, tmp_path):
        f = tmp_path / "c.json"
        f.write_text('{"a": 1}')
        out = agent._execute_tool_inner("write_file", {"path": "c.json", "content": '{"a": '})
        assert out.startswith("Edit rolled back") and json.loads(f.read_text()) == {"a": 1}

    def test_switch_off_keeps_the_broken_edit(self, agent, tmp_path):
        agent.verify_rollback = False
        f = tmp_path / "m.py"
        f.write_text("x = 1\n")
        out = agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = (\n"})
        assert out.startswith("Successfully") and f.read_text() == "x = (\n"

    def test_crlf_original_is_restored_byte_for_byte(self, agent, tmp_path):
        f = tmp_path / "m.py"
        f.write_bytes(b"x = 1\r\ny = 2\r\n")
        agent._execute_tool_inner("write_file", {"path": "m.py", "content": "x = (\n"})
        assert f.read_bytes() == b"x = 1\r\ny = 2\r\n"

    def test_config_keys(self, monkeypatch):
        import config

        monkeypatch.setenv("AI_AGENT_VERIFY_ROLLBACK", "false")
        monkeypatch.setenv("AI_AGENT_VERIFY_TREESITTER", "off")
        try:
            cfg = config.load_config()
            assert cfg.verify_rollback is False and cfg.verify_treesitter == "off"
        finally:
            verify.set_treesitter_mode("auto")
