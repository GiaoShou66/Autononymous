"""Turn lifecycle: explicit state for one agent request.

``Agent.ask()`` used to be a bare ``for _ in range(max_iterations)`` loop with
a local ``stop_continues`` counter. That made three things impossible to do
well:

- **Audit.** Nothing recorded *why* the loop went round again. Was it a normal
  tool call, a text-mode tool call, a nudge for a missed tool call, a Stop hook
  refusing the answer, or an API retry? Reading the transcript afterwards could
  not tell you.
- **Recovery.** An interrupted turn had to be repaired after the fact by
  sniffing the last message (``recover_from_interruption``). With no state to
  resume from, that was guesswork.
- **Termination.** Every exit path returned a bare string, so a caller could
  not distinguish "the model answered" from "we ran out of iterations".

This module gives the loop named state and named exits. :class:`TurnState`
carries what the loop mutates; :class:`Continue` records the reason each
iteration continued; :class:`TurnResult` reports how the turn ended.

The reason taxonomy is deliberately small and closed. A new reason means a new
control-flow branch, which deserves a deliberate addition rather than a string
literal buried in the loop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Why the loop continued
# ---------------------------------------------------------------------------

#: Normal tool calls returned by the API as structured ``tool_calls``.
CONTINUE_TOOL_CALLS = "tool_calls"
#: The model emitted a tool call inside plain text (models without native tools).
CONTINUE_TEXT_TOOL_CALL = "text_tool_call"
#: The model talked about a tool but did not call one; it was nudged.
CONTINUE_MISSED_TOOL_CALL = "missed_tool_call"
#: A Stop hook refused to let the agent finish.
CONTINUE_STOP_HOOK = "stop_hook"
#: Reserved for a retried API call after a retryable error.
CONTINUE_API_RETRY = "api_retry"
#: A reply was cut off by the output limit and the model was told to resume.
CONTINUE_OUTPUT_LIMIT = "output_limit"
#: The request was too long, history was compacted, and the call was repeated.
CONTINUE_PROMPT_TOO_LONG = "prompt_too_long"
#: A loop was detected and the model was told to change strategy.
CONTINUE_LOOP_DETECTED = "loop_detected"

CONTINUE_REASONS = (
    CONTINUE_TOOL_CALLS,
    CONTINUE_TEXT_TOOL_CALL,
    CONTINUE_MISSED_TOOL_CALL,
    CONTINUE_STOP_HOOK,
    CONTINUE_API_RETRY,
    CONTINUE_OUTPUT_LIMIT,
    CONTINUE_PROMPT_TOO_LONG,
    CONTINUE_LOOP_DETECTED,
)


@dataclass(frozen=True)
class Continue:
    """One recorded reason the loop went round again.

    ``detail`` is free text for logs and tests - e.g. the tool names called,
    or the hook's message. It is never parsed for control flow.
    """

    turn: int
    reason: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.reason not in CONTINUE_REASONS:
            raise ValueError(
                f"unknown continue reason '{self.reason}'; "
                f"expected one of {', '.join(CONTINUE_REASONS)}"
            )

    def __str__(self) -> str:
        return f"turn {self.turn}: {self.reason}" + (f" ({self.detail})" if self.detail else "")


# ---------------------------------------------------------------------------
# How the turn ended
# ---------------------------------------------------------------------------

#: The model produced a final answer.
STOP_FINAL = "final"
#: The iteration budget ran out.
STOP_MAX_ITERATIONS = "max_iterations"
#: The caller aborted (Ctrl-C, a cancelling tool, ...).
STOP_ABORTED = "aborted"
#: Hooks blocked the prompt before the loop started.
STOP_BLOCKED = "blocked"

STOP_REASONS = (STOP_FINAL, STOP_MAX_ITERATIONS, STOP_ABORTED, STOP_BLOCKED)


@dataclass
class TurnResult:
    """Outcome of one :meth:`Agent.ask` call.

    ``text`` is what the caller should show. ``stop_reason`` says how it ended,
    which matters for callers that retry on truncation but not on abort.
    """

    text: str = ""
    stop_reason: str = STOP_FINAL
    turns: int = 0
    continues: List[Continue] = field(default_factory=list)
    tool_calls: int = 0

    def __post_init__(self) -> None:
        if self.stop_reason not in STOP_REASONS:
            raise ValueError(
                f"unknown stop reason '{self.stop_reason}'; "
                f"expected one of {', '.join(STOP_REASONS)}"
            )

    @property
    def finished(self) -> bool:
        """True only when the model actually answered (not truncated/aborted)."""
        return self.stop_reason == STOP_FINAL

    def reasons(self) -> List[str]:
        return [item.reason for item in self.continues]

    def summary(self) -> str:
        parts = [f"{self.stop_reason} after {self.turns} turn(s)"]
        if self.tool_calls:
            parts.append(f"{self.tool_calls} tool call(s)")
        if self.continues:
            counts: Dict[str, int] = {}
            for item in self.continues:
                counts[item.reason] = counts.get(item.reason, 0) + 1
            rendered = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
            parts.append(f"continues: {rendered}")
        return "; ".join(parts)


# ---------------------------------------------------------------------------
# Mutable loop state
# ---------------------------------------------------------------------------


@dataclass
class TurnState:
    """What the loop mutates between iterations.

    Mutable on purpose: the loop body reads these by name and writes them at
    the continue sites, rather than threading a long parameter list around.
    """

    max_iterations: int = 60
    turn: int = 0
    stop_continues: int = 0
    tool_calls: int = 0
    continues: List[Continue] = field(default_factory=list)
    #: Set by a caller that wants the loop to stop before the next iteration.
    abort_requested: bool = False
    abort_reason: str = ""

    def next_turn(self) -> int:
        """Advance and return the 1-based turn number."""
        self.turn += 1
        return self.turn

    def exhausted(self) -> bool:
        return self.turn >= self.max_iterations

    def request_abort(self, reason: str = "aborted by caller") -> None:
        self.abort_requested = True
        self.abort_reason = reason

    def record(self, reason: str, detail: str = "") -> Continue:
        """Note why this iteration continues, and return the record."""
        item = Continue(self.turn, reason, detail)
        self.continues.append(item)
        return item

    def count_tool_calls(self, calls: Any) -> int:
        """Add to the running tool-call count; returns the new total."""
        try:
            self.tool_calls += len(calls or ())
        except TypeError:
            self.tool_calls += 1
        return self.tool_calls


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_tool_arguments(raw: Any) -> Dict[str, Any]:
    """Normalise tool-call arguments to a dict.

    Some backends send a JSON string instead of an object, and a malformed
    string must become ``{}`` rather than raise - a bad call should reach the
    tool and fail there with a readable message, not kill the turn.
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


class BadToolArguments(dict):
    """An empty argument dict that remembers why the real arguments were refused.

    It is passed down the normal call path in place of the arguments, so the
    existing batch and ordering logic needs no special case; the agent returns
    ``message`` to the model instead of running the tool.
    """

    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message


def parse_tool_arguments_checked(name: str, raw: Any) -> Dict[str, Any]:
    """Like :func:`parse_tool_arguments`, but a malformed string is reported.

    Turning garbage into ``{}`` hides the real problem from the model: the tool
    then fails with "missing argument" and the model retries the same broken
    JSON. Returning the parser's message lets it fix the call.
    """
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return BadToolArguments(f"Arguments for {name} were not valid JSON: {exc}")
        if not isinstance(parsed, dict):
            return BadToolArguments(
                f"Arguments for {name} were not valid JSON: expected an object "
                f"like {{\"key\": value}}, got {type(parsed).__name__}"
            )
        return parsed
    return parse_tool_arguments(raw)


def describe_tool_calls(tool_calls: Any) -> str:
    """Short comma-joined listing of the tool names in a ``tool_calls`` array."""
    names: List[str] = []
    for call in tool_calls or ():
        if isinstance(call, dict):
            function = call.get("function") or {}
            if isinstance(function, dict) and function.get("name"):
                names.append(str(function["name"]))
    return ",".join(names) or "unnamed"


def result_from_state(state: TurnState, text: str, final: bool = True) -> TurnResult:
    """Build the :class:`TurnResult` for a loop that stopped at ``text``.

    ``final`` must be passed explicitly by the exit path. Inferring it from
    ``text`` would be wrong: the loop's budget-exhausted path also has text to
    show ("reached the maximum number of iterations"), and reporting that as a
    final answer would hide truncation from the caller.
    """
    if state.abort_requested:
        stop = STOP_ABORTED
    elif final:
        stop = STOP_FINAL
    else:
        stop = STOP_MAX_ITERATIONS
    return TurnResult(
        text=text,
        stop_reason=stop,
        turns=state.turn,
        continues=list(state.continues),
        tool_calls=state.tool_calls,
    )


def blocked_result(message: str) -> TurnResult:
    """A turn that never started because hooks refused the prompt."""
    return TurnResult(text=message, stop_reason=STOP_BLOCKED, turns=0)


class TurnAborted(Exception):
    """Raised to end a turn early from inside a tool or hook."""


def abort(reason: Optional[str] = None) -> None:
    """Raise :class:`TurnAborted` from inside a tool to end the turn."""
    raise TurnAborted(reason or "aborted")
