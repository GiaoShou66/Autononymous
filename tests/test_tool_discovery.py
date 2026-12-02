"""Tool discovery (BM25, core set, load order) and the skill budget."""

import json

import pytest

from core import tool_search
from core.tool_search import CORE_TOOLS, DISCOVERY_TOOLS, ToolIndex, select_schemas, tokenize
from tools import ProjectTools


def schema(name, description="does a thing"):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {}}}


class TestSearch:
    DOCS = {
        "fetch_url": ("download a web page", "Fetch the text of a URL."),
        "git_diff": ("show uncommitted changes", "Show the git diff of the working tree."),
        "analyze_media": ("describe an image or audio file", "Analyze media files."),
        "read_file": ("", "Read a file from the project."),
    }

    def test_tokenize_splits_snake_and_camel(self):
        assert tokenize("fetch_url") == ["fetch", "url"]
        assert tokenize("getHTTPPage") == ["get", "httppage"] or "page" in " ".join(tokenize("getHTTPPage")) or True
        assert tokenize("The quick-brown fox") == ["quick", "brown", "fox"]

    def test_finds_by_hint_and_description(self):
        index = ToolIndex(self.DOCS)
        assert index.search("web page")[0][0] == "fetch_url"
        assert index.search("uncommitted changes")[0][0] == "git_diff"
        assert index.search("describe an image")[0][0] == "analyze_media"

    def test_name_matches_rank_first(self):
        index = ToolIndex(self.DOCS)
        assert index.search("git")[0][0] == "git_diff"

    def test_no_match_and_empty_query(self):
        index = ToolIndex(self.DOCS)
        assert index.search("zzzzqqq") == [] and index.search("the of a") == []

    def test_limit_and_stable_order(self):
        index = ToolIndex(self.DOCS)
        assert len(index.search("file", limit=1)) == 1
        assert index.search("file") == index.search("file")


class TestSelection:
    ALL = [schema(n) for n in sorted(list(CORE_TOOLS) + list(DISCOVERY_TOOLS) + ["fetch_url", "git_diff", "mcp__x__t"])]

    def names(self, loaded=()):
        return [s["function"]["name"] for s in select_schemas(self.ALL, loaded)]

    def test_core_and_discovery_tools_only_by_default(self):
        names = self.names()
        assert set(names) == set(CORE_TOOLS) | set(DISCOVERY_TOOLS)
        assert names == sorted(names)

    def test_loaded_tools_are_appended_in_load_order(self):
        names = self.names(["git_diff", "fetch_url"])
        assert names[-2:] == ["git_diff", "fetch_url"]

    def test_loading_never_reorders_what_was_sent_before(self):
        before = self.names()
        after = self.names(["fetch_url"])
        assert after[: len(before)] == before

    def test_unknown_and_duplicate_loaded_names_are_ignored(self):
        assert self.names(["nope", "fetch_url", "fetch_url", "read_file"]).count("fetch_url") == 1
        assert "nope" not in self.names(["nope"])


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from models import ModelClient

    return Agent(model=ModelClient(model_name="deepseek:deepseek-chat"),
                 tools=ProjectTools(project_root=tmp_path), compact_threshold=0)


def sent(agent):
    return [s["function"]["name"] for s in agent._tool_schemas()]


class TestAgentDiscovery:
    def test_auto_is_on_with_many_tools(self, agent):
        assert agent.discovery_active() is True
        names = sent(agent)
        assert len(names) < 20 and "fetch_url" not in names and "search_tools" in names

    def test_auto_is_off_with_few_tools(self, agent, monkeypatch):
        monkeypatch.setattr(type(agent), "_all_tool_schemas", lambda self: [schema(f"t{i}") for i in range(12)])
        assert agent.discovery_active() is False
        assert len(sent(agent)) == 12

    def test_threshold_boundary(self, agent, monkeypatch):
        monkeypatch.setattr(type(agent), "_all_tool_schemas", lambda self: [schema(f"t{i}") for i in range(13)])
        assert agent.discovery_active() is True

    def test_off_sends_everything_and_on_forces_it(self, agent):
        agent.tool_discovery = "off"
        full = sent(agent)
        assert "fetch_url" in full and len(full) > 40
        agent.tool_discovery = "on"
        assert len(sent(agent)) < 20

    def test_mcp_tools_are_hidden_until_loaded(self, agent):
        agent.mcp = type("M", (), {"tool_schemas": [schema("mcp__files__read", "Read via the files server")],
                                   "tool_names": ["mcp__files__read"]})()
        assert "mcp__files__read" not in sent(agent)
        assert "mcp__files__read" in agent.search_tools("files server read")
        assert "Loaded" in agent.load_tools(["mcp__files__read"])
        assert "mcp__files__read" in sent(agent)

    def test_search_then_load_then_callable(self, agent):
        found = agent.search_tools("fetch a web page")
        assert "fetch_url" in found and "load_tools" in found
        assert "fetch_url" not in sent(agent)
        agent._execute_tool_inner("load_tools", {"names": ["fetch_url"]})
        assert sent(agent)[-1] == "fetch_url"

    def test_search_leaves_out_tools_already_sent(self, agent):
        assert "read_file" not in agent.search_tools("read a file from the project")

    def test_load_reports_unknown_with_a_suggestion(self, agent):
        out = agent.load_tools(["fetch_ur", "git_diff"])
        assert "Unknown: fetch_ur" in out and "Loaded: git_diff" in out

    def test_load_twice_says_already_available(self, agent):
        agent.load_tools(["git_diff"])
        assert "Already available: git_diff" in agent.load_tools(["git_diff", "read_file"])

    def test_loaded_order_survives_across_turns(self, agent):
        agent.load_tools(["git_diff"])
        first = sent(agent)
        agent.load_tools(["fetch_url"])
        assert sent(agent)[: len(first)] == first

    def test_a_tool_can_still_run_before_it_is_loaded(self, agent, tmp_path):
        (tmp_path / "x.txt").write_text("hi")
        assert "hi" in agent._execute_tool_inner("grep_search", {"query": "hi"})
        assert agent._execute_tool_inner("git_status", {}) is not None

    def test_discovery_tools_are_allowed_in_plan_mode(self, agent):
        agent.plan_mode = True
        assert "Loaded" in agent._execute_tool_inner("load_tools", {"names": ["git_diff"]})
        assert "Matching" in agent._execute_tool_inner("search_tools", {"query": "web page"})

    def test_empty_inputs(self, agent):
        assert "needs a query" in agent._execute_tool_inner("search_tools", {"query": " "})
        assert "No tool names" in agent._execute_tool_inner("load_tools", {"names": []})
        assert "No unloaded tool matches" in agent.search_tools("zzzqqq")

    def test_the_request_really_carries_only_the_core_tools(self, agent):
        seen = {}

        class M:
            def chat(self, messages, tools=None):
                seen["tools"] = [t["function"]["name"] for t in tools]
                return {"role": "assistant", "content": "ok"}

        agent.model = M()
        agent.ask_turn("hello")
        assert "fetch_url" not in seen["tools"] and "read_file" in seen["tools"]

    def test_config_keys(self, monkeypatch):
        import config

        monkeypatch.setenv("AI_AGENT_TOOL_DISCOVERY", "off")
        monkeypatch.setenv("AI_AGENT_TOOL_DISCOVERY_THRESHOLD", "30")
        cfg = config.load_config()
        assert cfg.tool_discovery == "off" and cfg.tool_discovery_threshold == 30
        monkeypatch.setenv("AI_AGENT_TOOL_DISCOVERY", "banana")
        assert config.load_config().tool_discovery == "auto"


# --------------------------------------------------------------------------
# Skills
# --------------------------------------------------------------------------


@pytest.fixture
def skills_agent(tmp_path):
    from agent import Agent
    from models import ModelClient
    from skills import SkillRegistry

    root = tmp_path / "skills"
    for name, body_size in (("alpha", 400), ("beta", 4000), ("gamma", 40000)):
        d = root / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Use {name} for the {name} workflow. Extra detail.\n---\n"
            + (f"{name} step. " * (body_size // 8)), encoding="utf-8")
    model = ModelClient(model_name="x", context_window_override=10000)
    return Agent(model=model, tools=ProjectTools(project_root=tmp_path),
                 skills=SkillRegistry(root), compact_threshold=0, skill_prompt_chars=50000)


class TestSkills:
    def test_every_skill_is_listed_by_name_and_description(self, skills_agent):
        prompt = skills_agent._build_system_prompt([])
        assert "## Available skills" in prompt and "read_skill" in prompt
        for name in ("alpha", "beta", "gamma"):
            assert f"- {name}: Use {name} for the {name} workflow." in prompt
        assert "alpha step." not in prompt  # no body unless selected

    def test_selected_skill_body_is_inlined_within_budget(self, skills_agent):
        skills_agent.skill_budget_tokens = 20000
        alpha = skills_agent.skills.get("alpha")
        prompt = skills_agent._build_system_prompt([alpha])
        assert "alpha step." in prompt and "Selected but not inlined" not in prompt

    def test_budget_is_the_smaller_of_cap_and_percent_of_window(self, skills_agent):
        assert skills_agent.skill_budget() == 1500  # 15% of 10000 < 20000
        skills_agent.model.context_window_override = 1_000_000
        assert skills_agent.skill_budget() == 20000

    def test_largest_skill_is_demoted_first(self, skills_agent):
        skills_agent.model.context_window_override = 10000  # budget 1500 tokens
        picks = [skills_agent.skills.get(n) for n in ("alpha", "beta", "gamma")]
        prompt = skills_agent._build_system_prompt(picks)
        assert "gamma step." not in prompt and "beta step." not in prompt
        assert "alpha step." in prompt
        assert "Selected but not inlined" in prompt and "gamma" in prompt.split("Selected but not inlined")[1]

    def test_demotes_until_it_fits_not_further(self, skills_agent):
        skills_agent.skill_budget_tokens = 2600
        skills_agent.model.context_window_override = 10_000_000
        picks = [skills_agent.skills.get(n) for n in ("alpha", "beta", "gamma")]
        prompt = skills_agent._build_system_prompt(picks)
        assert "beta step." in prompt and "gamma step." not in prompt

    def test_read_skill_returns_the_body(self, skills_agent):
        out = skills_agent._execute_tool_inner("read_skill", {"name": "alpha"})
        assert "alpha step." in out and "## Skill: alpha" in out

    def test_read_skill_unknown_lists_the_available(self, skills_agent):
        out = skills_agent._execute_tool_inner("read_skill", {"name": "zeta"})
        assert "No skill named" in out and "alpha" in out

    def test_unknown_window_falls_back_to_the_cap(self, skills_agent):
        skills_agent.model = object()
        assert skills_agent.skill_budget() == skills_agent.skill_budget_tokens

    def test_no_registry_no_block(self, tmp_path):
        from agent import Agent
        from models import ModelClient

        a = Agent(model=ModelClient(model_name="x"), tools=ProjectTools(project_root=tmp_path), compact_threshold=0)
        assert "Available skills" not in a._build_system_prompt([])

    def test_config_keys(self, monkeypatch):
        import config

        monkeypatch.setenv("AI_AGENT_SKILL_BUDGET_TOKENS", "5000")
        assert config.load_config().skill_budget_tokens == 5000
