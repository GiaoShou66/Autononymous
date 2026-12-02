"""Loop detection (three layers), its reaction in the agent, and bad tool JSON."""

import json

import pytest

from core.loop_detection import (
    LoopDetector,
    StreamLoopDetected,
    canonical_args,
    make_llm_check,
    parse_verdict,
)
from core.turn import BadToolArguments, parse_tool_arguments_checked


# --------------------------------------------------------------------------
# Layer 1: repeated tool calls
# --------------------------------------------------------------------------


class TestToolRepeat:
    def test_fires_on_the_fifth_identical_call(self):
        d = LoopDetector()
        results = [d.record_tool_call("read_file", {"path": "a.py"}) for _ in range(5)]
        assert results[:4] == [None] * 4
        assert results[4] is not None and results[4].layer == "tool"
        assert "5 times in a row" in results[4].reason

    def test_key_order_does_not_matter(self):
        d = LoopDetector()
        for i in range(5):
            sig = d.record_tool_call("t", {"a": 1, "b": 2} if i % 2 else {"b": 2, "a": 1})
        assert sig is not None

    def test_different_arguments_break_the_streak(self):
        d = LoopDetector()
        for i in range(10):
            assert d.record_tool_call("read_file", {"path": f"f{i}.py"}) is None

    def test_a_different_call_in_between_resets_the_count(self):
        d = LoopDetector()
        for _ in range(4):
            d.record_tool_call("a", {})
        d.record_tool_call("b", {})
        assert d.record_tool_call("a", {}) is None

    def test_threshold_is_configurable(self):
        d = LoopDetector(tool_repeat=3)
        d.record_tool_call("a", {})
        d.record_tool_call("a", {})
        assert d.record_tool_call("a", {}) is not None

    def test_canonical_args_is_stable_and_compact(self):
        assert canonical_args({"b": 1, "a": [1, 2]}) == '{"a":[1,2],"b":1}'

    def test_reset_clears_the_streak(self):
        d = LoopDetector()
        for _ in range(4):
            d.record_tool_call("a", {})
        d.reset()
        assert d.record_tool_call("a", {}) is None


# --------------------------------------------------------------------------
# Layer 2: repeated text
# --------------------------------------------------------------------------

SENTENCE = "I will now try the same approach once more to fix it. "  # 54 chars


class TestTextRepeat:
    def feed(self, d, text, size=7):
        signal = None
        for i in range(0, len(text), size):
            signal = d.feed_text(text[i:i + size]) or signal
        return signal

    def test_ten_repeats_of_a_passage_fire(self):
        d = LoopDetector()
        signal = self.feed(d, SENTENCE * 12)
        assert signal is not None and signal.layer == "text"

    def test_nine_repeats_do_not(self):
        d = LoopDetector()
        assert self.feed(d, SENTENCE * 8) is None

    def test_normal_prose_does_not_fire(self):
        d = LoopDetector()
        text = " ".join(f"Sentence number {i} says something new about topic {i * 7}." for i in range(80))
        assert self.feed(d, text) is None

    def test_repeated_code_inside_a_fence_is_ignored(self):
        d = LoopDetector()
        block = "```python\n" + "x = compute_the_value_again(alpha, beta, gamma)\n" * 30 + "```\n"
        assert self.feed(d, block) is None

    def test_text_outside_fences_still_counts_around_a_fence(self):
        d = LoopDetector()
        text = "```\ncode\n```\n" + SENTENCE * 12
        assert self.feed(d, text) is not None

    def test_a_fence_split_across_deltas_is_still_a_fence(self):
        d = LoopDetector()
        code = "y = run_the_identical_statement_over_and_over(a, b, c)\n" * 30
        text = "``" + "`py\n" + code + "``" + "`\n"
        assert self.feed(d, text, size=1) is None

    def test_separator_lines_are_not_prose(self):
        d = LoopDetector()
        assert self.feed(d, "-" * 2000) is None
        assert self.feed(d, ("| --- " * 400)) is None

    def test_begin_response_forgets_earlier_text(self):
        d = LoopDetector()
        self.feed(d, SENTENCE * 6)
        d.begin_response()
        assert self.feed(d, SENTENCE * 6) is None

    def test_stream_exception_is_not_an_Exception_so_backends_cannot_swallow_it(self):
        assert not issubclass(StreamLoopDetected, Exception)


# --------------------------------------------------------------------------
# Layer 3: optional judgement check
# --------------------------------------------------------------------------


class TestLlmCheck:
    def history(self):
        return [{"role": "user", "content": "x"}]

    def test_nothing_runs_before_turn_30(self):
        calls = []
        d = LoopDetector(llm_check=lambda h: (calls.append(1), (1.0, "loop"))[1])
        for _ in range(29):
            assert d.end_turn(self.history()) is None
        assert calls == []

    def test_confident_verdict_halts(self):
        d = LoopDetector(llm_check=lambda h: (0.95, "same edits again"))
        signal = None
        for _ in range(30):
            signal = d.end_turn(self.history())
        assert signal is not None and signal.layer == "llm" and "same edits" in signal.reason

    def test_exactly_point_nine_is_not_enough(self):
        d = LoopDetector(llm_check=lambda h: (0.9, "maybe"))
        assert all(d.end_turn(self.history()) is None for _ in range(40))

    def test_interval_grows_to_fifteen_after_clear_no(self):
        calls = []
        d = LoopDetector(llm_check=lambda h: (calls.append(1), (0.0, ""))[1])
        for _ in range(200):
            d.end_turn(self.history())
        turns = len(calls)
        # first at 30, then +10 (5->10), then +15 forever: far fewer than every 5
        assert 8 <= turns <= 14

    def test_near_miss_keeps_the_short_interval(self):
        calls = []
        d = LoopDetector(llm_check=lambda h: (calls.append(1), (0.6, "hm"))[1])
        for _ in range(60):
            d.end_turn(self.history())
        assert len(calls) >= 6

    def test_a_crashing_checker_is_harmless(self):
        def boom(h):
            raise RuntimeError("model down")

        d = LoopDetector(llm_check=boom)
        assert all(d.end_turn(self.history()) is None for _ in range(35))

    def test_off_without_a_checker(self):
        d = LoopDetector()
        assert all(d.end_turn(self.history()) is None for _ in range(100))

    def test_parse_verdict(self):
        assert parse_verdict('{"looping": true, "confidence": 0.95, "reason": "r"}') == (0.95, "r")
        assert parse_verdict('noise {"looping": false, "confidence": 0.99} noise')[0] == 0.0
        assert parse_verdict("not json")[0] == 0.0
        assert parse_verdict('{"looping": true, "confidence": "high"}')[0] == 0.0
        assert parse_verdict('{"looping": true, "confidence": 7}')[0] == 1.0

    def test_make_llm_check_sends_recent_history(self):
        seen = {}

        def chat(messages):
            seen["messages"] = messages
            return {"content": '{"looping": true, "confidence": 0.99, "reason": "yes"}'}

        confidence, reason = make_llm_check(chat)([{"role": "assistant", "content": "tried it"}])
        assert confidence == 0.99 and reason == "yes"
        assert "tried it" in seen["messages"][1]["content"]


# --------------------------------------------------------------------------
# Malformed tool-call JSON
# --------------------------------------------------------------------------


class TestBadArguments:
    def test_valid_json_object_passes(self):
        assert parse_tool_arguments_checked("t", '{"a": 1}') == {"a": 1}

    def test_dict_and_empty_pass_through(self):
        assert parse_tool_arguments_checked("t", {"a": 1}) == {"a": 1}
        assert parse_tool_arguments_checked("t", "") == {}
        assert parse_tool_arguments_checked("t", None) == {}

    def test_garbage_is_reported_with_the_parser_message(self):
        bad = parse_tool_arguments_checked("write_file", '{"path": "a.py", "content": "x')
        assert isinstance(bad, BadToolArguments)
        assert bad.message.startswith("Arguments for write_file were not valid JSON: ")
        assert "Unterminated string" in bad.message

    def test_non_object_json_is_reported(self):
        bad = parse_tool_arguments_checked("t", "[1, 2]")
        assert isinstance(bad, BadToolArguments) and "expected an object" in bad.message


# --------------------------------------------------------------------------
# The agent loop
# --------------------------------------------------------------------------


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        reply = self.replies[min(len(self.seen) - 1, len(self.replies) - 1)]
        return reply(messages) if callable(reply) else reply


def call(name="read_file", args=None, raw=None, cid="c1"):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": raw if raw is not None else json.dumps(args or {"path": "a.txt"})}}


def reply(content="", tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


@pytest.fixture
def agent(tmp_path):
    from agent import Agent
    from tools import ProjectTools

    (tmp_path / "a.txt").write_text("hello\n")
    return Agent(model=Scripted([reply("ok")]), tools=ProjectTools(project_root=tmp_path),
                 compact_threshold=0, max_iterations=40)


class TestAgentReaction:
    def test_bad_json_reaches_the_model_and_runs_nothing(self, agent, tmp_path):
        bad = call("write_file", raw='{"path": "x.txt", "content": "oops', cid="b1")
        agent.model = Scripted([reply("", [bad]), reply("fixed")])
        result = agent.ask_turn("write it")
        tool_msgs = [m for m in agent.history if m.get("role") == "tool"]
        assert tool_msgs and tool_msgs[0]["content"].startswith(
            "Arguments for write_file were not valid JSON:")
        assert not (tmp_path / "x.txt").exists()
        assert result.text == "fixed"

    def test_interactive_loop_asks_the_user_and_stops_on_stop(self, agent):
        agent.model = Scripted([reply("again", [call()])])
        asked = []

        def ask(questions):
            asked.append(questions[0]["question"])
            return "Q: x\nA: Stop"

        result = agent.ask_turn("go", on_ask_question=ask)
        assert asked and "stuck" in asked[0]
        assert result.finished is False and "going in circles" in result.text

    def test_interactive_without_a_way_to_ask_stops(self, agent):
        agent.model = Scripted([reply("again", [call()])])
        result = agent.ask_turn("go")
        assert result.finished is False and "going in circles" in result.text

    def test_interactive_keep_going_continues(self, agent):
        script = [reply("again", [call()])] * 6 + [reply("finally done")]
        agent.model = Scripted(script)
        result = agent.ask_turn("go", on_ask_question=lambda q: "Q: x\nA: Keep going")
        assert result.text == "finally done"

    def test_change_strategy_injects_a_message(self, agent):
        script = [reply("again", [call()])] * 6 + [reply("new approach worked")]
        agent.model = Scripted(script)
        agent.ask_turn("go", on_ask_question=lambda q: "Q: x\nA: Change strategy")
        assert any("[Loop detected]" in str(m.get("content")) for m in agent.history
                   if m.get("role") == "user")

    def test_unattended_gets_a_nudge_not_a_question(self, agent):
        agent.unattended = True
        script = [reply("again", [call()])] * 6 + [reply("changed course")]
        agent.model = Scripted(script)
        asked = []
        result = agent.ask_turn("go", on_ask_question=lambda q: asked.append(q) or "A: Stop")
        assert not asked and result.text == "changed course"
        nudges = [m["content"] for m in agent.history
                  if m.get("role") == "user" and "[Loop detected]" in str(m.get("content"))]
        assert nudges and "Change strategy" in nudges[0]

    def test_unattended_gives_up_after_the_nudge_cap(self, agent):
        agent.unattended = True
        agent.max_loop_nudges = 2
        agent.model = Scripted([reply("again", [call()])])
        result = agent.ask_turn("go")
        assert result.finished is False and "going in circles" in result.text
        nudges = [m for m in agent.history
                  if m.get("role") == "user" and "[Loop detected]" in str(m.get("content"))]
        assert len(nudges) == 2

    def test_tool_results_stay_paired_when_a_loop_is_flagged(self, agent):
        agent.unattended = True
        script = [reply("again", [call()])] * 6 + [reply("done")]
        agent.model = Scripted(script)
        agent.ask_turn("go")
        for i, m in enumerate(agent.history):
            if m.get("role") == "assistant" and m.get("tool_calls"):
                assert agent.history[i + 1]["role"] == "tool"

    def test_varied_work_is_never_flagged(self, agent, tmp_path):
        for i in range(8):
            (tmp_path / f"f{i}.txt").write_text(str(i))
        script = [reply("r", [call(args={"path": f"f{i}.txt"})]) for i in range(8)] + [reply("done")]
        agent.model = Scripted(script)
        result = agent.ask_turn("read them all")
        assert result.text == "done"

    def test_disabled_detection_lets_repeats_through(self, agent):
        agent.loop_detection = False
        agent.model = Scripted([reply("again", [call()])] * 8 + [reply("done")])
        assert agent.ask_turn("go").text == "done"

    def test_new_interactive_message_starts_clean(self, agent):
        agent.model = Scripted([reply("r", [call()])] * 4 + [reply("done")])
        agent.ask_turn("one")
        agent.model = Scripted([reply("r", [call()])] * 4 + [reply("done again")])
        assert agent.ask_turn("two").text == "done again"

    def test_looping_stream_is_cut_off(self, agent):
        class Streaming:
            def chat(self, messages, tools=None):
                return reply("fallback")

            def chat_stream(self, messages, tools=None, on_delta=None, on_tool_call_ready=None):
                for _ in range(200):
                    on_delta(SENTENCE)
                return reply("never reached")

        agent.model = Streaming()
        shown = []
        result = agent.ask_turn("talk", on_token=shown.append)
        assert result.finished is False and "going in circles" in result.text
        assert len(shown) < 60  # cut off early, not 200 chunks
        assert all(m.get("content") != "never reached" for m in agent.history)

    def test_goal_loop_marks_the_agent_unattended(self, agent):
        seen = []
        agent.model = Scripted([lambda msgs: (seen.append(agent.unattended), reply("GOAL_COMPLETE done"))[1]])
        agent.run_goal_loop("do it", max_cycles=2)
        assert seen == [True] and agent.unattended is False

    def test_autonomous_entry_points_mark_unattended(self, agent):
        from autonomous import AutonomousAgent

        flags = []
        agent.ask = lambda *a, **k: (flags.append(agent.unattended), "ok")[1]
        auto = AutonomousAgent(agent)
        auto.execute_loop("goal", condition=None)
        assert flags and all(flags) and agent.unattended is False

    def test_layer_three_is_wired_when_enabled(self, agent):
        agent.loop_llm_check = True
        agent.unattended = True
        verdicts = []

        def judge(messages):
            verdicts.append(1)
            return {"content": '{"looping": true, "confidence": 0.97, "reason": "same again"}'}

        agent._loop_check_chat = judge
        calls = [call(args={"path": f"f{i}.txt"}) for i in range(40)]
        agent.model = Scripted([reply("r", [c]) for c in calls] + [reply("done")])
        agent.max_loop_nudges = 1
        agent.ask_turn("go")
        assert verdicts
