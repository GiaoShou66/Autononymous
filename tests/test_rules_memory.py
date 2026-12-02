"""Instruction files (home, repo root, nested folders, @imports), path-scoped
rules, and the MEMORY.md index with topic files."""

import json
from pathlib import Path

import pytest

import memory as memory_module
from core.rules import RuleSet, find_imports, glob_to_regex, load_instructions
from memory import AgentMemory


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def layout(tmp_path, monkeypatch):
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    work = repo / "pkg" / "sub"
    work.mkdir(parents=True)
    home.mkdir()
    monkeypatch.setenv("AUTONOMOUS_USER_HOME", str(home))
    monkeypatch.setenv("AUTONOMOUS_HOME", str(home / ".autononymous"))
    return home, repo, work


class TestInstructionFiles:
    def test_order_home_root_then_each_folder_down(self, layout):
        home, repo, work = layout
        write(home / "CLAUDE.md", "home rules")
        write(repo / "AGENTS.md", "root rules")
        write(repo / "pkg" / "GEMINI.md", "pkg rules")
        write(work / "CLAUDE.md", "sub rules")
        text = load_instructions(repo, cwd=work)
        order = [text.index(s) for s in ("home rules", "root rules", "pkg rules", "sub rules")]
        assert order == sorted(order)

    def test_home_can_be_switched_off(self, layout):
        home, repo, _ = layout
        write(home / "CLAUDE.md", "home rules")
        assert "home rules" not in load_instructions(repo, include_home=False)

    def test_folders_above_the_repo_are_not_read(self, layout, tmp_path):
        _, repo, _ = layout
        write(tmp_path / "CLAUDE.md", "parent of repo")
        assert "parent of repo" not in load_instructions(repo)


class TestImports:
    def test_find_imports_skips_emails_and_code(self):
        text = "See @docs/style.md.\nMail me@example.com\n`@not/this.md`\n```\n@nor/this.md\n```"
        assert find_imports(text) == ["docs/style.md"]

    def test_import_relative_to_importing_file(self, layout):
        _, repo, _ = layout
        write(repo / "CLAUDE.md", "root. Also read @docs/style.md")
        write(repo / "docs" / "style.md", "use tabs")
        assert "use tabs" in load_instructions(repo)

    def test_four_hops_and_no_more(self, layout):
        _, repo, _ = layout
        write(repo / "CLAUDE.md", "level0 @l1.md")
        for i in range(1, 7):
            write(repo / f"l{i}.md", f"level{i} @l{i + 1}.md")
        text = load_instructions(repo)
        assert "level4" in text and "level5" not in text

    def test_cycles_are_safe(self, layout):
        _, repo, _ = layout
        write(repo / "CLAUDE.md", "a @b.md")
        write(repo / "b.md", "b @CLAUDE.md")
        text = load_instructions(repo)
        assert text.count("a @b.md") == 1 and text.count("b @CLAUDE.md") == 1


class TestRules:
    @pytest.mark.parametrize("pattern,path,expected", [
        ("src/**/*.py", "src/x/y/a.py", True),
        ("src/**/*.py", "tests/a.py", False),
        ("*.md", "docs/deep/readme.md", True),
        ("src/*.py", "src/x/a.py", False),
    ])
    def test_glob(self, pattern, path, expected):
        assert bool(glob_to_regex(pattern).match(path)) is expected

    def test_ruleset_activation(self, tmp_path):
        write(tmp_path / ".agent" / "rules" / "python.md", "---\npaths: [\"src/**/*.py\"]\n---\nUse type hints.")
        write(tmp_path / ".agent" / "rules" / "always.md", "Never commit secrets.")
        rs = RuleSet.load(tmp_path)
        assert rs.active == ["always"] and "type hints" not in rs.render()
        assert [r.name for r in rs.activate_for("src/pkg/mod.py")] == ["python"]
        assert rs.activate_for("src/pkg/mod.py") == []
        assert "Use type hints." in rs.render()
        assert rs.activate_for(tmp_path.parent / "outside.py") == []


class TestMemoryIndex:
    def test_index_file_and_round_trip(self, tmp_path):
        m = AgentMemory.load(tmp_path / ".agent_memory.json")
        m.add_lesson("Use pnpm, not npm.")
        index = tmp_path / ".agent" / "memory" / "MEMORY.md"
        assert "- Use pnpm, not npm." in index.read_text(encoding="utf-8")
        assert AgentMemory.load(tmp_path / ".agent_memory.json").lessons == ["Use pnpm, not npm."]

    def test_json_lessons_migrate(self, tmp_path):
        (tmp_path / ".agent_memory.json").write_text(json.dumps({"lessons": ["old"]}), encoding="utf-8")
        AgentMemory.load(tmp_path / ".agent_memory.json")
        assert "- old" in (tmp_path / ".agent" / "memory" / "MEMORY.md").read_text(encoding="utf-8")

    def test_summary_save_keeps_hand_edits(self, tmp_path):
        m = AgentMemory.load(tmp_path / ".agent_memory.json")
        m.add_lesson("first")
        index = tmp_path / ".agent" / "memory" / "MEMORY.md"
        index.write_text("# Memory\n\n- first\n- hand edit\n", encoding="utf-8")
        m.set_summary("s")
        assert "hand edit" in index.read_text(encoding="utf-8")

    def test_topics_are_linked_not_inlined(self, tmp_path):
        m = AgentMemory.load(tmp_path / ".agent_memory.json")
        assert m.add_topic_note("Deploy", "Checklist line one.\nStep two.") == "deploy.md"
        prompt = m.render_for_prompt()
        assert "[Deploy](deploy.md)" in prompt and "Step two." not in prompt
        assert "Step two." in m.read_topic("deploy") and m.topics() == ["deploy"]

    def test_index_capped_at_200_lines(self, tmp_path):
        m = AgentMemory.load(tmp_path / ".agent_memory.json")
        m.lessons = [f"lesson {i}" for i in range(260)]
        prompt = m.render_for_prompt()
        assert "lesson 259" in prompt and prompt.count("- lesson") <= 200

    def test_off_switch_keeps_json_memory(self, tmp_path):
        memory_module.configure(index=False)
        try:
            m = AgentMemory.load(tmp_path / ".agent_memory.json")
            m.add_lesson("json only")
            assert m.index_dir is None and not (tmp_path / ".agent").exists()
        finally:
            memory_module.configure()


def test_agent_activates_rule_on_read(tmp_path):
    from agent import Agent
    from models import ModelClient
    from tools import ProjectTools

    write(tmp_path / ".agent" / "rules" / "python.md", "---\npaths: [\"src/**/*.py\"]\n---\nUse type hints.")
    write(tmp_path / "src" / "a.py", "x = 1\n")
    agent = Agent(model=ModelClient(model_name="x", timeout=5), tools=ProjectTools(project_root=tmp_path),
                  compact_threshold=0)
    assert "Use type hints." not in agent._build_system_prompt([])
    out = agent._execute_tool("read_file", {"path": "src/a.py"})
    assert "Project rules now in effect" in out
    assert "Use type hints." in agent._build_system_prompt([])
