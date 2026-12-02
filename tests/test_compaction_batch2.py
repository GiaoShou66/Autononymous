"""Context window, token estimate, and compaction safeguards (Batch 2)."""

import pytest

import models
from core.tokens import estimate_tokens
from models import ModelClient, lookup_context_window


# --------------------------------------------------------------------------
# Token estimate
# --------------------------------------------------------------------------


class TestEstimateTokens:
    def test_empty(self):
        assert estimate_tokens("") == 0
        assert estimate_tokens(None) == 0

    def test_ascii_is_a_third_of_a_token_per_char(self):
        assert estimate_tokens("a" * 300) == 99
        assert estimate_tokens("a" * 100) == 33

    def test_non_ascii_costs_one_and_a_half(self):
        assert estimate_tokens("你" * 10) == 15

    def test_mixed_text_adds_both(self):
        # 6 ascii * .33 = 1.98 ; 2 CJK * 1.5 = 3 -> 4.98 -> 5
        assert estimate_tokens("abcdef你好") == 5

    def test_rounds_up_so_short_text_is_never_free(self):
        assert estimate_tokens("a") == 1

    def test_agent_and_agentic_use_the_same_estimate(self, tmp_path):
        from agent import Agent
        from agentic import estimate_tokens as agentic_estimate
        from tools import ProjectTools

        agent = Agent(model=ModelClient(model_name="deepseek:deepseek-chat"),
                      tools=ProjectTools(project_root=tmp_path), compact_threshold=0)
        text = "def f():\n    return '你好'\n" * 20
        assert agent._estimate_tokens(text) == estimate_tokens(text)
        assert agentic_estimate(text) == estimate_tokens(text)


# --------------------------------------------------------------------------
# Context window
# --------------------------------------------------------------------------


class TestContextWindow:
    def test_override_wins(self):
        client = ModelClient(model_name="deepseek:deepseek-chat", context_window_override=4096)
        assert client.context_window() == 4096

    def test_known_hosted_model_comes_from_the_table(self):
        assert ModelClient(model_name="deepseek:deepseek-chat").context_window() == 128_000
        assert ModelClient(model_name="gemini:gemini-2.5-flash-lite").context_window() == 1_000_000

    def test_unknown_hosted_model_gets_a_hosted_default(self):
        client = ModelClient(model_name="groq:totally-new-model")
        assert client.context_window() == models.DEFAULT_HOSTED_WINDOW

    def test_unknown_local_model_gets_a_small_default(self):
        assert ModelClient(model_name="mystery:1b").context_window() == models.DEFAULT_LOCAL_WINDOW

    def test_ollama_table_value_is_capped_to_protect_memory(self):
        window = ModelClient(model_name="gpt-oss:20b").context_window()
        assert window == models.OLLAMA_DEFAULT_NUM_CTX_CAP

    def test_override_lifts_the_ollama_cap(self):
        client = ModelClient(model_name="gpt-oss:20b", context_window_override=131_072)
        assert client.context_window() == 131_072

    def test_follows_the_routed_model(self):
        client = ModelClient(model_name="deepseek:deepseek-chat")
        client.last_routed_model = "mystery:1b"
        assert client.context_window() == models.DEFAULT_LOCAL_WINDOW

    def test_lookup_returns_none_for_unknown(self):
        assert lookup_context_window("zzz-unknown") is None

    def test_llamacpp_reads_n_ctx_from_the_server(self, monkeypatch):
        models._SERVER_CTX_CACHE.clear()

        class Resp:
            status_code = 200

            def json(self):
                return {"default_generation_settings": {"n_ctx": 16384}}

        seen = []
        monkeypatch.setattr(models.requests, "get", lambda url, timeout=0: (seen.append(url), Resp())[1])
        client = ModelClient(model_name="llamacpp:local")
        assert client.context_window() == 16384
        assert seen and seen[0].endswith("/props") and "/v1/" not in seen[0]
        models._SERVER_CTX_CACHE.clear()

    def test_llamacpp_falls_back_when_server_is_down(self, monkeypatch):
        models._SERVER_CTX_CACHE.clear()

        def boom(*a, **k):
            raise models.requests.ConnectionError("down")

        monkeypatch.setattr(models.requests, "get", boom)
        assert ModelClient(model_name="llamacpp:local").context_window() == models.DEFAULT_LOCAL_WINDOW
        models._SERVER_CTX_CACHE.clear()

    def test_ollama_receives_the_same_value_as_num_ctx(self, monkeypatch):
        sent = {}

        class Resp:
            status_code = 200
            text = ""

            def raise_for_status(self):
                pass

            def json(self):
                return {"message": {"role": "assistant", "content": "ok"}}

        def fake_post(url, data=None, **kwargs):
            import json as _json
            sent.update(_json.loads(data))
            return Resp()

        monkeypatch.setattr(models.requests, "post", fake_post)
        monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: [])
        client = ModelClient(model_name="qwen2.5:7b", context_window_override=12000)
        client.chat([{"role": "user", "content": "hi"}])
        assert sent["options"]["num_ctx"] == 12000

    def test_config_key_reaches_the_client(self, tmp_path, monkeypatch):
        import config

        monkeypatch.setenv("AI_AGENT_CONTEXT_WINDOW", "24000")
        assert config.load_config().context_window == 24000


# --------------------------------------------------------------------------
# Compaction
# --------------------------------------------------------------------------


class _Summariser:
    """Model whose summary request returns a fixed reply."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    context_window = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        return {"role": "assistant", "content": self.reply}


def make_agent(tmp_path, reply="Goal: ship it. Done: A, B.", memory=False, window=0):
    from agent import Agent
    from tools import ProjectTools

    model = _Summariser(reply)
    model.context_window = window
    agent = Agent(model=model, tools=ProjectTools(project_root=tmp_path), compact_threshold=0)
    if memory:
        from memory import AgentMemory

        agent.memory = AgentMemory(tmp_path / "mem.json")
    return agent


def fill(agent, turns=12, size=400):
    for i in range(turns):
        agent.history.append({"role": "user", "content": f"turn {i} " + "x" * size})
        agent.history.append({"role": "assistant", "content": f"reply {i} " + "y" * size})


class TestCompactionWithoutMemory:
    def test_compaction_no_longer_requires_memory(self, tmp_path):
        agent = make_agent(tmp_path)
        assert agent.memory is None
        fill(agent)
        out = agent.compact(keep_recent=4)
        assert out.startswith("Compacted")
        assert len(agent.history) < 25

    def test_summary_is_kept_on_the_agent_and_reaches_the_prompt(self, tmp_path):
        agent = make_agent(tmp_path)
        fill(agent)
        agent.compact(keep_recent=4)
        assert agent.session_summary.startswith("Goal: ship it")
        prompt = agent._build_system_prompt([])
        assert "Earlier in this conversation" in prompt and "ship it" in prompt

    def test_with_memory_the_summary_goes_to_memory(self, tmp_path):
        agent = make_agent(tmp_path, memory=True)
        fill(agent)
        agent.compact(keep_recent=4)
        assert agent.memory.rolling_summary.startswith("Goal: ship it")
        assert agent.session_summary == ""

    def test_clear_history_drops_the_session_summary(self, tmp_path):
        agent = make_agent(tmp_path)
        fill(agent)
        agent.compact(keep_recent=4)
        agent.clear_history()
        assert agent.session_summary == ""

    def test_second_compaction_feeds_the_first_summary_back(self, tmp_path):
        agent = make_agent(tmp_path)
        seen = []
        original = agent._summarize_messages
        agent._summarize_messages = lambda old, prior, fallback_to_prior=True: (
            seen.append(prior), original(old, prior, fallback_to_prior))[1]
        fill(agent)
        agent.compact(keep_recent=4)
        fill(agent)
        agent.compact(keep_recent=4)
        assert seen[0] == "" and seen[1].startswith("Goal: ship it")


class TestCleanSplit:
    def user(self, text="q"):
        return {"role": "user", "content": text}

    def test_lands_on_a_plain_user_message(self):
        from agent import Agent

        msgs = [self.user(), {"role": "assistant", "content": "a"}, self.user(),
                {"role": "assistant", "content": "b"}]
        assert Agent._clean_split(msgs, 3) == 2

    def test_never_cuts_between_a_tool_call_and_its_result(self):
        from agent import Agent

        msgs = [self.user("one"),
                {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
                {"role": "tool", "tool_call_id": "1", "content": "r"},
                self.user("two"),
                {"role": "assistant", "content": "", "tool_calls": [{"id": "2"}]},
                {"role": "tool", "tool_call_id": "2", "content": "r"},
                {"role": "assistant", "content": "done"}]
        for target in (1, 2, 4, 5, 6):
            cut = Agent._clean_split(msgs, target)
            assert msgs[cut]["role"] == "user" or cut == 0

    def test_user_message_with_structured_tool_results_is_not_a_split_point(self):
        from agent import Agent

        msgs = [self.user("one"), {"role": "assistant", "content": "a"},
                {"role": "user", "content": [{"type": "tool_result", "content": "r"}]},
                {"role": "assistant", "content": "b"}]
        assert Agent._clean_split(msgs, 3) == 0

    def test_one_unbroken_turn_has_no_clean_split(self, tmp_path):
        agent = make_agent(tmp_path)
        agent.history.append(self.user("go"))
        for i in range(15):
            agent.history.append({"role": "assistant", "content": "", "tool_calls": [{"id": str(i)}]})
            agent.history.append({"role": "tool", "tool_call_id": str(i), "content": "r" * 300})
        before = list(agent.history)
        out = agent.compact(keep_recent=4)
        assert "No clean point" in out and agent.history == before
        assert agent.model.calls == 0


class TestCompactionSafeguards:
    def test_empty_summary_keeps_history_and_stops_auto_compaction(self, tmp_path):
        agent = make_agent(tmp_path, reply="")
        fill(agent)
        before = list(agent.history)
        out = agent.compact(keep_recent=4)
        assert "empty summary" in out
        assert agent.history == before
        assert agent._compact_compaction_disabled is True
        assert agent.session_summary == ""

    def test_empty_summary_never_overwrites_the_memory_summary(self, tmp_path):
        agent = make_agent(tmp_path, reply="", memory=True)
        agent.memory.set_summary("old but valuable")
        fill(agent)
        agent.compact(keep_recent=4)
        assert agent.memory.rolling_summary == "old but valuable"

    def test_growing_context_is_rolled_back(self, tmp_path):
        agent = make_agent(tmp_path, reply="word " * 5000)
        fill(agent, turns=8, size=50)
        before = list(agent.history)
        out = agent.compact(keep_recent=4)
        assert "would not shrink" in out
        assert agent.history == before and agent._compact_compaction_disabled is True

    def test_auto_compaction_does_nothing_once_latched(self, tmp_path):
        agent = make_agent(tmp_path, reply="", window=2000)
        fill(agent)
        agent._maybe_compact()
        calls = agent.model.calls
        agent._maybe_compact()
        agent._maybe_compact()
        assert agent.model.calls == calls

    def test_manual_compact_still_works_after_the_latch(self, tmp_path):
        agent = make_agent(tmp_path, reply="")
        fill(agent)
        agent.compact(keep_recent=4)
        agent.model.reply = "Goal: ship it."
        assert agent.compact(keep_recent=4).startswith("Compacted")


class TestTokenBasedTrigger:
    def test_fires_without_memory_when_the_window_fills(self, tmp_path):
        agent = make_agent(tmp_path, window=1500)  # known window, no memory
        fill(agent, turns=12, size=400)
        assert agent.context_percent() >= agent.compact_at_percent
        agent._maybe_compact()
        assert agent.model.calls == 1
        assert agent.session_summary

    def test_quiet_when_there_is_plenty_of_room(self, tmp_path):
        agent = make_agent(tmp_path, window=1_000_000)
        fill(agent)
        agent._maybe_compact()
        assert agent.model.calls == 0

    def test_a_real_model_client_supplies_the_window_the_agent_reads(self, tmp_path):
        from agent import Agent
        from tools import ProjectTools

        agent = Agent(model=ModelClient(model_name="deepseek:deepseek-chat"),
                      tools=ProjectTools(project_root=tmp_path), compact_threshold=0)
        assert agent._context_window_tokens() == 128_000
