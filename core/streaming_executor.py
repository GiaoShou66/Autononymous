"""Start read-only tool calls while the model is still streaming its reply.

A model turn that asks for several reads normally pays for the whole stream
first and the tool latency second. The stream parsers announce each tool call
the moment its arguments are complete (``on_tool_call_ready``); this executor
starts the safe ones right then, so the reads overlap the rest of the stream.

Correctness rules, in order of importance:

* **Ordering is never changed.** A call may start early only if every call
  before it in the same reply also started early. The first call that cannot
  (a writer, an unregistered tool, one that needs approval, unparseable
  arguments) closes the gate for everything after it. The batch scheduler's
  rule "a safe call is never moved across an unsafe one" therefore still
  holds: early starts are always a prefix of the reply made only of safe,
  prompt-free reads.
* **The final message is the source of truth.** Early work is claimed by the
  calls in the finished reply, matched on (id, name, arguments). An early call
  the reply does not contain (a stream that was retried, for instance) is
  discarded; a call it contains but that never started early simply runs the
  normal way.
* **No approval prompts from a background thread.** ``can_start`` must refuse
  any tool that could ask the user for approval.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.turn import parse_tool_arguments

CallKey = Tuple[str, str, str]


def _strict_arguments(raw: Any) -> Optional[dict]:
    """Arguments as a dict, or None when they are not a complete JSON object.

    Stricter than ``parse_tool_arguments``, which turns garbage into ``{}``.
    Starting a tool early on a truncated argument string would run it with the
    wrong input, so anything doubtful is left for the normal path.
    """
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _key(call_id: Any, name: str, arguments: dict) -> CallKey:
    return (
        str(call_id or ""),
        name,
        json.dumps(arguments, sort_keys=True, default=str),
    )


class StreamingToolExecutor:
    """Runs a reply's leading read-only tool calls as they finish streaming."""

    def __init__(
        self,
        run_tool: Callable[[str, dict], str],
        can_start: Callable[[str, dict], bool],
        max_workers: int = 8,
    ) -> None:
        self._run_tool = run_tool
        self._can_start = can_start
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="stream-tool"
        )
        self._lock = threading.Lock()
        self._started: List[Tuple[CallKey, Future]] = []
        self._gate_closed = False
        self._closed = False

    # -- called from the stream parser thread ------------------------------

    def on_tool_call_ready(self, call: Dict[str, Any]) -> None:
        """A tool call's arguments are complete. Start it if it is safe to."""
        with self._lock:
            if self._closed or self._gate_closed:
                return
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            arguments = _strict_arguments(function.get("arguments"))
            if not name or arguments is None or not self._startable(name, arguments):
                # This call will run in the normal batch, so nothing after it
                # may jump ahead of it.
                self._gate_closed = True
                return
            key = _key(call.get("id"), name, arguments)
            if any(existing == key for existing, _ in self._started):
                return  # the parser announced the same call twice
            future = self._pool.submit(self._run_tool, name, arguments)
            self._started.append((key, future))

    def _startable(self, name: str, arguments: dict) -> bool:
        try:
            return bool(self._can_start(name, arguments))
        except Exception:
            return False

    # -- called from the agent loop ----------------------------------------

    def claim(self, tool_calls: List[Dict[str, Any]]) -> Dict[int, Future]:
        """Match the finished reply's calls to early work, by position.

        Each early call is handed out at most once. Whatever is left over was
        started for a call the final reply does not contain; it is cancelled
        (or, if already running, left to finish and be ignored - it is
        read-only by construction).
        """
        with self._lock:
            pending = list(self._started)
            self._started = []
        claimed: Dict[int, Future] = {}
        for index, call in enumerate(tool_calls or []):
            function = (call or {}).get("function") or {}
            name = str(function.get("name") or "")
            arguments = parse_tool_arguments(function.get("arguments", {}))
            wanted = _key((call or {}).get("id"), name, arguments)
            for slot, (key, future) in enumerate(pending):
                if key == wanted:
                    claimed[index] = future
                    del pending[slot]
                    break
        for _, future in pending:
            future.cancel()
        return claimed

    def close(self) -> None:
        """Stop accepting work and drop anything not yet running."""
        with self._lock:
            self._closed = True
            leftovers = [future for _, future in self._started]
            self._started = []
        for future in leftovers:
            future.cancel()
        # Not cancel_futures: work already claimed by the agent loop may still
        # be queued behind the worker limit and must run to completion.
        self._pool.shutdown(wait=False)
