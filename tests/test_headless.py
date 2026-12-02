"""Headless mode: cli.py -p, --output-format, --json-schema (core/headless.py)."""

from __future__ import annotations

import io
import json
from typing import Any, List

import pytest

from core import headless
from core.turn import TurnResult


class FakeAgent:
    """Stands in for Agent: replays scripted replies and records the callbacks."""

    def __init__(self, replies: List[Any], tools_calls: List[tuple] | None = None) -> None:
        self.replies = list(replies)
        self.prompts: List[str] = []
        self.tool_script = tools_calls or []
        self.unattended = False
        self.approval_answers: List[bool] = []
        self.question_answers: List[str] = []
        self.model = type("M", (), {"model_name": "fake-model"})()
        self.tools = type("T", (), {"project_root": "/proj"})()

    def ask_turn(self, text, on_tool_call=None, on_approval=None, on_token=None, on_ask_question=None):
        self.prompts.append(text)
        for name, args in self.tool_script:
            on_tool_call(name, args, "")
        if on_approval is not None:
            self.approval_answers.append(on_approval("write_file", "x.py"))
        if on_ask_question is not None:
            self.question_answers.append(on_ask_question([{"question": "which?"}]))
        reply = self.replies.pop(0)
        if isinstance(reply, TurnResult):
            return reply
        if on_token is not None:
            for chunk in (reply[:3], reply[3:]):
                on_token(chunk)
        return TurnResult(text=reply, turns=1, tool_calls=len(self.tool_script))


SCHEMA = {
    "type": "object",
    "required": ["answer", "score"],
    "properties": {"answer": {"type": "string"}, "score": {"type": "integer"}},
}


# ---------------------------------------------------------------- output formats


def test_text_format_prints_answer_and_exits_zero():
    agent, out = FakeAgent(["hello world"]), io.StringIO()
    code = headless.run_headless(agent, "hi", "text", out=out)
    assert code == 0
    assert out.getvalue() == "hello world\n"
    assert agent.unattended is True


def test_json_format_is_one_result_object():
    agent, out = FakeAgent(["done"]), io.StringIO()
    code = headless.run_headless(agent, "hi", "json", out=out, session_id="abc")
    payload = json.loads(out.getvalue())
    assert code == 0
    assert payload["type"] == "result"
    assert payload["result"] == "done"
    assert payload["is_error"] is False
    assert payload["stop_reason"] == "final"
    assert payload["session_id"] == "abc"
    assert "structured_output" not in payload


def test_stream_json_emits_init_tokens_tools_and_result():
    agent = FakeAgent(["streamed"], tools_calls=[("read_file", {"path": "a.py"})])
    out = io.StringIO()
    headless.run_headless(agent, "hi", "stream-json", out=out, session_id="s1")
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert events[0] == {"type": "system", "subtype": "init", "session_id": "s1", "model": "fake-model", "cwd": "/proj"}
    assert {"type": "tool_use", "name": "read_file", "input": {"path": "a.py"}} in events
    assert "".join(e["text"] for e in events if e["type"] == "text") == "streamed"
    assert events[-1]["type"] == "result" and events[-1]["result"] == "streamed"
    assert events[-1]["tool_calls"] == 1


def test_unknown_format_is_usage_error():
    with pytest.raises(headless.HeadlessUsageError):
        headless.run_headless(FakeAgent(["x"]), "hi", "yaml", out=io.StringIO())


def test_unfinished_turn_exits_one():
    agent, out = FakeAgent([TurnResult(text="ran out", stop_reason="max_iterations", turns=60)]), io.StringIO()
    code = headless.run_headless(agent, "hi", "json", out=out)
    payload = json.loads(out.getvalue())
    assert code == 1
    assert payload["is_error"] is True
    assert payload["stop_reason"] == "max_iterations"


def test_no_human_approvals_refused_and_questions_answered():
    agent = FakeAgent(["ok"])
    headless.run_headless(agent, "hi", "text", out=io.StringIO())
    assert agent.approval_answers == [False]
    assert agent.question_answers == [headless.NO_USER_ANSWER]


def test_on_finish_runs_and_errors_are_swallowed():
    calls = []

    def boom():
        calls.append(1)
        raise RuntimeError("disk full")

    code = headless.run_headless(FakeAgent(["ok"]), "hi", "text", out=io.StringIO(), on_finish=boom)
    assert code == 0 and calls == [1]


# ---------------------------------------------------------------- json schema


def test_schema_valid_reply_returns_structured_output():
    agent, out = FakeAgent(['{"answer": "yes", "score": 3}']), io.StringIO()
    code = headless.run_headless(agent, "rate it", "json", schema=SCHEMA, out=out)
    payload = json.loads(out.getvalue())
    assert code == 0
    assert payload["structured_output"] == {"answer": "yes", "score": 3}
    assert "JSON Schema" in agent.prompts[0]
    assert len(agent.prompts) == 1


def test_schema_mismatch_retries_once_with_error():
    agent = FakeAgent(['{"answer": "yes"}', '```json\n{"answer": "yes", "score": 4}\n```'])
    out = io.StringIO()
    code = headless.run_headless(agent, "rate it", "stream-json", schema=SCHEMA, out=out)
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert code == 0
    assert len(agent.prompts) == 2
    assert "score" in agent.prompts[1]
    assert any(e["type"] == "schema_retry" for e in events)
    assert events[-1]["structured_output"] == {"answer": "yes", "score": 4}


def test_schema_second_miss_is_error():
    agent, out = FakeAgent(["no json here", '{"answer": 1, "score": 2}']), io.StringIO()
    code = headless.run_headless(agent, "rate it", "json", schema=SCHEMA, out=out)
    payload = json.loads(out.getvalue())
    assert code == 1
    assert payload["is_error"] is True
    assert payload["structured_output"] is None
    assert payload["schema_errors"]
    assert len(agent.prompts) == 2


def test_schema_text_format_prints_compact_json():
    out = io.StringIO()
    headless.run_headless(FakeAgent(['Here: {"answer": "a", "score": 1} done']), "x", "text", schema=SCHEMA, out=out)
    assert json.loads(out.getvalue()) == {"answer": "a", "score": 1}


def test_load_schema_errors(tmp_path):
    with pytest.raises(headless.HeadlessUsageError):
        headless.load_schema(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    with pytest.raises(headless.HeadlessUsageError):
        headless.load_schema(bad)
    arr = tmp_path / "arr.json"
    arr.write_text("[1]", encoding="utf-8")
    with pytest.raises(headless.HeadlessUsageError):
        headless.load_schema(arr)
    good = tmp_path / "good.json"
    good.write_text(json.dumps(SCHEMA), encoding="utf-8-sig")
    assert headless.load_schema(good) == SCHEMA


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 2}\n```', {"a": 2}),
        ('Sure! {"a": 3} hope that helps', {"a": 3}),
        ("[1, 2]", [1, 2]),
    ],
)
def test_extract_json(text, expected):
    assert headless.extract_json(text) == expected


def test_extract_json_rejects_prose():
    with pytest.raises(ValueError):
        headless.extract_json("no json at all")


def test_basic_validator_without_jsonschema():
    schema = {
        "type": "object",
        "required": ["n", "tags"],
        "additionalProperties": False,
        "properties": {
            "n": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}},
        },
    }
    assert headless._basic_errors({"n": 1, "tags": ["a"]}, schema) == []
    errors = headless._basic_errors({"n": True, "tags": ["c"], "x": 1}, schema)
    assert any("$.n" in e for e in errors)
    assert any("$.tags[0]" in e for e in errors)
    assert any("unexpected property 'x'" in e for e in errors)
    assert headless._basic_errors({}, schema) == [
        "$: missing required property 'n'",
        "$: missing required property 'tags'",
    ]
    assert headless._basic_errors(2.0, {"type": "integer"}) == []
    assert headless._basic_errors("x", {"type": ["string", "null"]}) == []


def test_validate_falls_back_when_jsonschema_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "jsonschema":
            raise ImportError("no jsonschema")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert headless.validate({"answer": "x"}, SCHEMA) == ["$: missing required property 'score'"]


# ---------------------------------------------------------------- prompt


class _Stdin(io.StringIO):
    def __init__(self, text: str, tty: bool) -> None:
        super().__init__(text)
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_build_prompt_combines_arg_and_piped_stdin():
    assert headless.build_prompt("explain", _Stdin("code here\n", tty=False)) == "explain\n\ncode here"


def test_build_prompt_ignores_terminal_stdin():
    assert headless.build_prompt("explain", _Stdin("never read", tty=True)) == "explain"


def test_build_prompt_dash_reads_stdin_only():
    assert headless.build_prompt("-", _Stdin("from pipe", tty=False)) == "from pipe"


def test_build_prompt_empty_is_usage_error():
    with pytest.raises(headless.HeadlessUsageError):
        headless.build_prompt("  ", _Stdin("", tty=False))


# ---------------------------------------------------------------- cli flags


def test_cli_usage_errors_exit_two(tmp_path):
    from typer.testing import CliRunner

    import cli

    runner = CliRunner()
    result = runner.invoke(cli.app, ["-C", str(tmp_path), "--output-format", "json"])
    assert result.exit_code == 2
    result = runner.invoke(cli.app, ["-C", str(tmp_path), "-p", "hi", "--output-format", "xml"])
    assert result.exit_code == 2
    result = runner.invoke(cli.app, ["-C", str(tmp_path), "-p", "hi", "--json-schema", str(tmp_path / "none.json")])
    assert result.exit_code == 2
    result = runner.invoke(cli.app, ["-C", str(tmp_path), "-p", ""], input="")
    assert result.exit_code == 2


def test_cli_help_lists_headless_flags():
    from typer.testing import CliRunner

    import cli

    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for flag in ("--print", "--output-format", "--json-schema", "--project-path"):
        assert flag in result.output
