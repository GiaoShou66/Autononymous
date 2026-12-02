"""Headless (non-interactive) runs: ``cli.py -p "prompt"``.

One prompt in, one answer out, no REPL and no questions. Three output formats:

``text``
    The final answer (or, with ``--json-schema``, the validated JSON) on stdout.
``json``
    One JSON object: ``{"type": "result", "result", "is_error", "stop_reason",
    "turns", "tool_calls", "session_id", "structured_output"?}``.
``stream-json``
    Newline-delimited JSON events as they happen: ``system/init``, ``text``
    (each streamed token), ``tool_use``, then the same ``result`` object.

Nobody is there to approve anything, so approval prompts are refused (use
``permission_mode: accept-edits`` in config.yaml to let edits through) and
``ask_user_question`` tells the model to decide on its own. The run counts as
unattended, so ``sandbox_mode: auto`` sandboxes commands.

``--json-schema FILE`` asks for a JSON reply matching the schema. It is checked
with ``jsonschema`` when that package is installed, otherwise with a small
built-in checker (type, required, properties, items, enum). A reply that does
not match is sent back once with the error; a second miss is an error.

Exit codes: 0 answered, 1 the turn did not finish or the reply did not match
the schema, 2 bad arguments (unknown format, unreadable schema, empty prompt).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TextIO, Tuple

OUTPUT_FORMATS = ("text", "json", "stream-json")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

NO_USER_ANSWER = (
    "No user is available (headless run). Decide on your own, state the "
    "assumption you made, and continue."
)


class HeadlessUsageError(ValueError):
    """Bad headless arguments; maps to exit code 2."""


# ------------------------------------------------------------------ schema


def load_schema(path: Path | str) -> Dict[str, Any]:
    try:
        schema = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise HeadlessUsageError(f"cannot read JSON schema {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise HeadlessUsageError(f"JSON schema {path} is not valid JSON: {exc}") from exc
    if not isinstance(schema, dict):
        raise HeadlessUsageError(f"JSON schema {path} must be a JSON object")
    return schema


_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n\s*```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> Any:
    """The JSON value in a reply: the whole text, a fenced block, or the first {...}/[...]."""
    stripped = (text or "").strip()
    candidates: List[str] = [stripped]
    candidates.extend(match.group(1).strip() for match in _FENCE.finditer(stripped))
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = stripped.find(opener), stripped.rfind(closer)
        if 0 <= start < end:
            candidates.append(stripped[start : end + 1])
    last_error: Optional[json.JSONDecodeError] = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
    raise ValueError(f"reply is not JSON ({last_error})" if last_error else "reply is empty")


_TYPES: Dict[str, Tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "null": (type(None),),
}


def _type_ok(value: Any, expected: str) -> bool:
    if expected in ("integer", "number") and isinstance(value, bool):
        return False
    if expected == "integer" and isinstance(value, float):
        return value.is_integer()
    kinds = _TYPES.get(expected)
    return True if kinds is None else isinstance(value, kinds)


def _basic_errors(value: Any, schema: Dict[str, Any], where: str = "$") -> List[str]:
    """Minimal JSON Schema check used when the jsonschema package is missing."""
    errors: List[str] = []
    expected = schema.get("type")
    if expected is not None:
        options = expected if isinstance(expected, list) else [expected]
        if not any(_type_ok(value, str(option)) for option in options):
            return [f"{where}: expected {' or '.join(map(str, options))}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} is not one of {schema['enum']!r}")
    if isinstance(value, dict):
        for key in schema.get("required", []) or []:
            if key not in value:
                errors.append(f"{where}: missing required property '{key}'")
        properties = schema.get("properties") or {}
        for key, sub in properties.items():
            if key in value and isinstance(sub, dict):
                errors.extend(_basic_errors(value[key], sub, f"{where}.{key}"))
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{where}: unexpected property '{key}'")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            errors.extend(_basic_errors(item, schema["items"], f"{where}[{index}]"))
    return errors


def validate(value: Any, schema: Dict[str, Any]) -> List[str]:
    """Schema errors for ``value`` (empty when it matches)."""
    try:
        import jsonschema  # type: ignore
    except ImportError:
        return _basic_errors(value, schema)
    validator_cls = jsonschema.validators.validator_for(schema)
    validator = validator_cls(schema)
    return [
        f"{'$' + ''.join(f'[{p!r}]' for p in error.absolute_path)}: {error.message}"
        for error in sorted(validator.iter_errors(value), key=lambda e: list(e.absolute_path))
    ]


def schema_instruction(schema: Dict[str, Any]) -> str:
    return (
        "\n\nReply with only one JSON value (no prose, no code fence) that matches "
        "this JSON Schema:\n" + json.dumps(schema, indent=2)
    )


def check_reply(text: str, schema: Dict[str, Any]) -> Tuple[Any, List[str]]:
    try:
        value = extract_json(text)
    except ValueError as exc:
        return None, [str(exc)]
    return value, validate(value, schema)


# ------------------------------------------------------------------ prompt


def build_prompt(print_arg: str, stdin: Optional[TextIO]) -> str:
    """The prompt from ``-p`` plus piped stdin. ``-p -`` means stdin only."""
    piped = ""
    if stdin is not None and not _isatty(stdin):
        try:
            piped = stdin.read()
        except (OSError, ValueError):
            piped = ""
    arg = "" if print_arg == "-" else (print_arg or "")
    prompt = "\n\n".join(part for part in (arg.strip(), piped.strip()) if part)
    if not prompt:
        raise HeadlessUsageError("no prompt: pass text to -p/--print or pipe it on stdin")
    return prompt


def _isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


# ------------------------------------------------------------------ run


class _Emitter:
    def __init__(self, out: TextIO, output_format: str) -> None:
        self.out = out
        self.format = output_format

    def event(self, payload: Dict[str, Any]) -> None:
        if self.format != "stream-json":
            return
        self.out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.out.flush()


def run_headless(
    agent: Any,
    prompt: str,
    output_format: str = "text",
    schema: Optional[Dict[str, Any]] = None,
    out: Optional[TextIO] = None,
    session_id: str = "",
    on_finish: Optional[Callable[[], None]] = None,
) -> int:
    """Run one prompt on ``agent`` and write the result to ``out``. Returns the exit code."""
    out = out or sys.stdout
    if output_format not in OUTPUT_FORMATS:
        raise HeadlessUsageError(
            f"unknown --output-format '{output_format}'; use one of {', '.join(OUTPUT_FORMATS)}"
        )
    emit = _Emitter(out, output_format)
    agent.unattended = True
    model = getattr(agent, "model", None)
    emit.event(
        {
            "type": "system",
            "subtype": "init",
            "session_id": session_id,
            "model": str(getattr(model, "model_name", "") or ""),
            "cwd": str(getattr(getattr(agent, "tools", None), "project_root", "") or ""),
        }
    )

    def on_token(token: str) -> None:
        if token:
            emit.event({"type": "text", "text": token})

    def on_tool_call(name: str, arguments: dict, _detail: str = "") -> None:
        emit.event({"type": "tool_use", "name": name, "input": arguments})

    def ask(text: str) -> Any:
        return agent.ask_turn(
            text,
            on_tool_call=on_tool_call,
            on_approval=lambda _action, _detail: False,
            on_token=on_token,
            on_ask_question=lambda _questions: NO_USER_ANSWER,
        )

    turns = tool_calls = 0
    structured: Any = None
    schema_errors: List[str] = []
    result = ask(prompt + (schema_instruction(schema) if schema else ""))
    turns += getattr(result, "turns", 0)
    tool_calls += getattr(result, "tool_calls", 0)
    finished = getattr(result, "stop_reason", "final") == "final"
    if schema is not None and finished:
        structured, schema_errors = check_reply(result.text, schema)
        if schema_errors:
            emit.event({"type": "schema_retry", "errors": schema_errors})
            result = ask(
                "Your reply did not match the JSON Schema:\n- "
                + "\n- ".join(schema_errors[:20])
                + "\nReply again with only the corrected JSON value."
            )
            turns += getattr(result, "turns", 0)
            tool_calls += getattr(result, "tool_calls", 0)
            finished = getattr(result, "stop_reason", "final") == "final"
            structured, schema_errors = check_reply(result.text, schema) if finished else (None, [])
    agent.last_turn = result
    if on_finish is not None:
        try:
            on_finish()
        except Exception:  # saving the session must not change the answer
            pass

    stop_reason = getattr(result, "stop_reason", "final")
    is_error = not finished or bool(schema_errors)
    text = result.text or ""
    if schema is not None and finished and not schema_errors:
        text = json.dumps(structured, ensure_ascii=False)
    payload: Dict[str, Any] = {
        "type": "result",
        "result": text,
        "is_error": is_error,
        "stop_reason": stop_reason,
        "turns": turns,
        "tool_calls": tool_calls,
        "session_id": session_id,
    }
    if schema is not None:
        payload["structured_output"] = structured if finished and not schema_errors else None
        if schema_errors:
            payload["schema_errors"] = schema_errors
    if output_format == "text":
        out.write(text.rstrip("\n") + "\n")
        if schema_errors:
            sys.stderr.write("Reply did not match the JSON schema:\n- " + "\n- ".join(schema_errors) + "\n")
    else:
        out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()
    return EXIT_ERROR if is_error else EXIT_OK
