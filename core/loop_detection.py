"""Spot an agent that is going in circles, in three layers.

1. **Repeated tool call.** The same tool with the same arguments (compared as
   canonical JSON, so key order does not matter) ``tool_repeat`` times in a row.
2. **Repeated text.** A 50-character chunk of streamed prose that shows up 10
   times close together. Fenced code is ignored (code legitimately repeats),
   and so are chunks with almost no variety (a rule of dashes).
3. **Judgement call.** Past turn 30, optionally ask a cheap model whether the
   recent history is a loop, every 5-15 turns, and halt only when it is more
   than 90% sure.

Layers 1 and 2 are cheap string work and cost no model calls. Layer 3 is off
unless the caller supplies ``llm_check``.

The detector only reports; what to do about a loop (nudge the model, or ask the
person) is the agent's decision, see ``Agent._handle_loop``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

TOOL_REPEAT = 5
TEXT_CHUNK = 50
TEXT_REPEATS = 10
#: How far back (in characters of prose) the repeats must fall to be "close".
TEXT_WINDOW = TEXT_CHUNK * TEXT_REPEATS * 4
#: A chunk with fewer distinct characters than this is a separator, not prose.
MIN_CHUNK_VARIETY = 6
LLM_START_TURN = 30
LLM_MIN_INTERVAL = 5
LLM_MAX_INTERVAL = 15
LLM_CONFIDENCE = 0.9


@dataclass(frozen=True)
class LoopSignal:
    layer: str  # "tool" | "text" | "llm"
    reason: str


class StreamLoopDetected(BaseException):
    """Raised from a streaming callback to stop reading a looping reply.

    A BaseException on purpose: model backends catch ``Exception`` around their
    stream loop, and this must get through to the agent.
    """

    def __init__(self, signal: LoopSignal) -> None:
        super().__init__(signal.reason)
        self.signal = signal


def canonical_args(arguments: Any) -> str:
    """Stable text for a call's arguments (sorted keys, no whitespace)."""
    try:
        return json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return repr(arguments)


LlmCheck = Callable[[List[Dict[str, Any]]], Tuple[float, str]]


class LoopDetector:
    def __init__(
        self,
        tool_repeat: int = TOOL_REPEAT,
        llm_check: Optional[LlmCheck] = None,
        llm_start_turn: int = LLM_START_TURN,
        llm_confidence: float = LLM_CONFIDENCE,
    ) -> None:
        self.tool_repeat = max(2, int(tool_repeat))
        self.llm_check = llm_check
        self.llm_start_turn = llm_start_turn
        self.llm_confidence = llm_confidence
        self.reset()

    def reset(self) -> None:
        """Forget everything (a new conversation, or after acting on a signal)."""
        self._last_call: Optional[Tuple[str, str]] = None
        self._streak = 0
        self._turns = 0
        self._next_llm_turn = self.llm_start_turn
        self._llm_interval = LLM_MIN_INTERVAL
        self.begin_response()

    # -- layer 1 ------------------------------------------------------------

    def record_tool_call(self, name: str, arguments: Any) -> Optional[LoopSignal]:
        key = (name, canonical_args(arguments))
        if key == self._last_call:
            self._streak += 1
        else:
            self._last_call = key
            self._streak = 1
        if self._streak >= self.tool_repeat:
            return LoopSignal(
                "tool",
                f"{name} was called {self._streak} times in a row with identical arguments.",
            )
        return None

    # -- layer 2 ------------------------------------------------------------

    def begin_response(self) -> None:
        """Start tracking a new streamed reply."""
        self._prose = ""
        self._in_fence = False
        self._carry = ""

    def feed_text(self, delta: str) -> Optional[LoopSignal]:
        data = self._carry + (delta or "")
        out: List[str] = []
        i = 0
        while True:
            j = data.find("```", i)
            if j == -1:
                break
            if not self._in_fence:
                out.append(data[i:j])
            self._in_fence = not self._in_fence
            i = j + 3
        rest = data[i:]
        keep = len(rest) - len(rest.rstrip("`"))
        keep = min(keep, 2)  # a lone "``" may be the start of a fence
        self._carry = rest[len(rest) - keep:] if keep else ""
        body = rest[: len(rest) - keep] if keep else rest
        if not self._in_fence:
            out.append(body)
        text = "".join(out)
        if not text:
            return None
        self._prose = (self._prose + text)[-TEXT_WINDOW:]
        return self._check_text()

    def _check_text(self) -> Optional[LoopSignal]:
        prose = self._prose
        if len(prose) < TEXT_CHUNK * 2:
            return None
        chunk = prose[-TEXT_CHUNK:]
        if len(set(chunk)) < MIN_CHUNK_VARIETY or not chunk.strip():
            return None
        if prose.count(chunk) >= TEXT_REPEATS:
            shown = " ".join(chunk.split())[:60]
            return LoopSignal(
                "text",
                f"The same {TEXT_CHUNK}-character passage ({shown!r}) was repeated "
                f"{TEXT_REPEATS} times.",
            )
        return None

    # -- layer 3 ------------------------------------------------------------

    def end_turn(self, history: List[Dict[str, Any]]) -> Optional[LoopSignal]:
        """Count a model turn; maybe run the optional judgement check."""
        self._turns += 1
        if self.llm_check is None or self._turns < self._next_llm_turn:
            return None
        try:
            confidence, reason = self.llm_check(history)
        except Exception:
            confidence, reason = 0.0, ""
        if confidence > self.llm_confidence:
            return LoopSignal("llm", reason or "A reviewer judged the recent turns to be a loop.")
        # Look again sooner after a near miss, later after a clear "no".
        if confidence >= 0.5:
            self._llm_interval = LLM_MIN_INTERVAL
        else:
            self._llm_interval = min(LLM_MAX_INTERVAL, self._llm_interval + 5)
        self._next_llm_turn = self._turns + self._llm_interval
        return None


# ---------------------------------------------------------------------------
# Layer 3 helpers
# ---------------------------------------------------------------------------

LLM_PROMPT = (
    "You are watching a coding agent work. Below are its most recent messages. "
    "Decide whether it is stuck in a loop: repeating the same actions or the "
    "same reasoning without making progress toward its goal. Steady progress "
    "through many similar steps (for example editing many files) is NOT a loop.\n"
    'Reply with only JSON: {"looping": true|false, "confidence": 0.0-1.0, '
    '"reason": "one sentence"}'
)


def render_for_check(history: List[Dict[str, Any]], limit: int = 14, per_message: int = 600) -> str:
    lines: List[str] = []
    for message in history[-limit:]:
        role = message.get("role", "?")
        content = message.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        for call in message.get("tool_calls") or ():
            function = (call or {}).get("function") or {}
            content += f" [call {function.get('name')}({function.get('arguments')})]"
        lines.append(f"{role}: {content[:per_message]}")
    return "\n".join(lines)


def parse_verdict(text: str) -> Tuple[float, str]:
    """(confidence, reason) from a reviewer reply; (0, "") if it is not a clear yes."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return 0.0, ""
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return 0.0, ""
    if not isinstance(data, dict) or data.get("looping") is not True:
        return 0.0, str(data.get("reason") or "") if isinstance(data, dict) else ""
    try:
        confidence = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    return max(0.0, min(1.0, confidence)), str(data.get("reason") or "")


def make_llm_check(chat: Callable[[List[Dict[str, Any]]], Dict[str, Any]]) -> LlmCheck:
    """Build an ``llm_check`` from a ``chat(messages) -> message`` callable."""

    def check(history: List[Dict[str, Any]]) -> Tuple[float, str]:
        reply = chat(
            [
                {"role": "system", "content": LLM_PROMPT},
                {"role": "user", "content": render_for_check(history)},
            ]
        )
        return parse_verdict(str((reply or {}).get("content") or ""))

    return check
