"""Clients of the agent daemon (core/daemon.py).

:class:`RemoteAgent` stands in for :class:`agent.Agent` where a front end only
needs to run turns and read or change session settings: the web panel and the
ACP server (``daemon_connect: true``) and ``cli.py -p --connect``. A turn is a
``session/send`` follow-up; its events are long-polled with
``session/events`` and turned back into the usual callbacks (``on_token``,
``on_tool_call``, ``on_approval``). Several clients can attach to one session
by id, so a conversation started in one front end continues in another.

What a remote agent cannot do: anything that needs the agent object in this
process (its tools, memory, skills, MCP servers, wrapping ``_execute_tool``,
``model.chat_stream`` / ``describe_image``). Those attributes are absent or raise.

:func:`run_remote_repl` is the plain-terminal client behind ``cli.py --connect``:
a line typed while a turn runs steers it, a line typed while idle is the next
message, ``/yes`` / ``/no`` answer the pending approval.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from core.daemon import DaemonClient, RpcError
from core.turn import STOP_REASONS, TurnResult

POLL_WAIT = 10.0


class RemoteModel:
    """The ``agent.model`` of a remote session: names and routing, switched over RPC."""

    def __init__(self, owner: "RemoteAgent") -> None:
        object.__setattr__(self, "_owner", owner)

    def _info(self) -> Dict[str, Any]:
        return self._owner._state.get("model") or {}

    @property
    def model_name(self) -> str:
        return str(self._info().get("model_name") or "")

    @property
    def routing_mode(self) -> str:
        return str(self._info().get("routing_mode") or "")

    @property
    def fast_model(self) -> str:
        return str(self._info().get("fast_model") or "")

    @property
    def reasoning_model(self) -> str:
        return str(self._info().get("reasoning_model") or "")

    def __setattr__(self, name: str, value: Any) -> None:
        keys = {"routing_mode": "routingMode", "fast_model": "fastModel", "reasoning_model": "reasoningModel"}
        if name in keys:
            self._owner._update(**{keys[name]: value})
        elif name == "model_name":
            self.select_model(value)
        else:
            raise AttributeError(f"cannot set {name} on a remote model")

    def select_model(self, name: str) -> None:
        self._owner._update(model=str(name))

    def list_available_models(self) -> List[Any]:
        return self._owner._command("models") or []

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(f"model.{name} is not available through the daemon")


class RemoteAgent:
    """A daemon session used like an Agent (see the module docstring for the subset)."""

    remote = True

    def __init__(self, client: DaemonClient, session_id: str, poll_wait: float = POLL_WAIT) -> None:
        self.client = client
        self.session_id = session_id
        self.poll_wait = poll_wait
        self._state: Dict[str, Any] = {}
        self.last_turn: Optional[TurnResult] = None
        self.unattended = False
        self.untrusted_project_hooks = None
        self.hooks = None
        self.skills = None
        self.memory = None
        self.mcp = None
        self.model = RemoteModel(self)
        self.refresh()
        self.tools = SimpleNamespace(project_root=Path(self._state.get("cwd") or "."), changes=None)

    # -- connecting
    @classmethod
    def connect(cls, cwd: Path | str, session_id: str = "", client: Optional[DaemonClient] = None) -> "RemoteAgent":
        """Attach to ``session_id`` or start a new daemon session in ``cwd``."""
        client = client or DaemonClient()
        if not session_id:
            session_id = client.call("session/new", cwd=str(cwd))["sessionId"]
        return cls(client, session_id)

    # -- state
    def refresh(self) -> Dict[str, Any]:
        self._state = self.client.call("session/state", sessionId=self.session_id)
        return self._state

    def _update(self, **params: Any) -> None:
        self._state = self.client.call("session/update", sessionId=self.session_id, **params)

    def _command(self, name: str) -> Any:
        result = self.client.call("session/command", sessionId=self.session_id, name=name)["result"]
        self.refresh()
        return result

    @property
    def history(self) -> List[Dict[str, Any]]:
        return self._state.get("history") or []

    @history.setter
    def history(self, value: List[Dict[str, Any]]) -> None:
        self._update(history=list(value))

    @property
    def tasks(self) -> List[Any]:
        return self._state.get("tasks") or []

    @tasks.setter
    def tasks(self, value: List[Any]) -> None:
        self._update(tasks=list(value or []))

    @property
    def mode(self) -> str:
        return str(self._state.get("mode") or "")

    @mode.setter
    def mode(self, value: str) -> None:
        self._update(mode=value)

    def set_mode(self, mode: str) -> None:
        self._update(mode=mode)

    def available_modes(self) -> List[str]:
        return list(self._state.get("availableModes") or [])

    @property
    def plan_mode(self) -> bool:
        return bool(self._state.get("planMode"))

    @plan_mode.setter
    def plan_mode(self, value: bool) -> None:
        self._update(planMode=bool(value))

    @property
    def require_approval(self) -> bool:
        return bool(self._state.get("requireApproval"))

    @require_approval.setter
    def require_approval(self, value: bool) -> None:
        self._update(requireApproval=bool(value))

    @property
    def auto_use_skills(self) -> bool:
        return True

    @auto_use_skills.setter
    def auto_use_skills(self, _value: bool) -> None:
        pass  # decided by the daemon's config

    def clear_history(self) -> Any:
        return self._command("clear")

    def compact(self) -> Any:
        return self._command("compact")

    def render_tasks(self) -> str:
        return str(self._command("tasks") or "")

    def recover_from_interruption(self, _partial: str = "") -> None:
        self.refresh()  # the daemon keeps its own history well formed

    def steer(self, text: str) -> None:
        self.client.call("session/send", sessionId=self.session_id, text=text, mode="steer")

    def pop_steering(self) -> List[str]:
        return []

    # -- turns
    def ask(self, user_content: str, on_tool_call=None, on_approval=None, on_token=None, on_ask_question=None) -> str:
        result = self.ask_turn(user_content, on_tool_call=on_tool_call, on_approval=on_approval,
                               on_token=on_token, on_ask_question=on_ask_question)
        self.last_turn = result
        return result.text

    def ask_turn(
        self,
        user_content: str,
        on_tool_call: Optional[Callable[[str, dict, str], None]] = None,
        on_approval: Optional[Callable[[str, str], bool]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        on_ask_question: Optional[Callable[[List[Dict[str, Any]]], str]] = None,
    ) -> TurnResult:
        """Queue the message as a follow-up and relay its turn's events until it ends."""
        sent = self.client.call("session/send", sessionId=self.session_id, text=user_content, mode="followup")
        message_id, since = sent["messageId"], int(sent["seq"]) + 1
        mine = False
        while True:
            events = self.client.call("session/events", sessionId=self.session_id, since=since,
                                      wait=self.poll_wait)["events"]
            for event in events:
                since = event["seq"] + 1
                kind = event.get("type")
                if kind == "turn_start":
                    mine = event.get("messageId") == message_id
                elif not mine:
                    continue
                elif kind == "text" and on_token is not None:
                    on_token(event.get("text", ""))
                elif kind == "tool_use" and on_tool_call is not None:
                    on_tool_call(event.get("name", ""), event.get("input") or {}, "")
                elif kind == "approval_request":
                    allow = bool(on_approval(event.get("action", ""), event.get("detail", ""))) if on_approval else False
                    try:
                        self.client.call("session/approve", sessionId=self.session_id,
                                         requestId=event["requestId"], allow=allow)
                    except RpcError:
                        pass  # another client answered first, or it timed out
                elif kind == "turn_end" and event.get("messageId") == message_id:
                    stop = str(event.get("stopReason") or "final")
                    result = TurnResult(
                        text=str(event.get("text") or ""),
                        stop_reason=stop if stop in STOP_REASONS else "aborted",
                        turns=int(event.get("turns") or 0),
                        tool_calls=int(event.get("toolCalls") or 0),
                    )
                    self.last_turn = result
                    self.refresh()
                    return result


# ------------------------------------------------------------------ terminal client


def run_remote_repl(
    client: DaemonClient,
    session_id: str,
    read_line: Callable[[], Optional[str]],
    write: Callable[[str], None],
    poll_wait: float = POLL_WAIT,
) -> None:
    """Plain-terminal session client for ``cli.py --connect``.

    Events are printed from a background thread. Input: ``/quit`` leaves (the
    session keeps running in the daemon), ``/yes`` / ``/no`` answer the
    pending approval, ``/session`` prints the id; any other line steers the
    running turn, or becomes the next message when the session is idle.
    """
    state = {"running": False, "pending": [], "stop": False}
    lock = threading.Lock()
    since = int(client.call("session/state", sessionId=session_id).get("nextSeq") or 0)

    def pump() -> None:
        nonlocal since
        while not state["stop"]:
            try:
                events = client.call("session/events", sessionId=session_id, since=since, wait=poll_wait)["events"]
            except Exception as exc:  # daemon gone
                write(f"\n[daemon] connection lost: {exc}\n")
                state["stop"] = True
                return
            for event in events:
                since = event["seq"] + 1
                kind = event.get("type")
                if kind == "turn_start":
                    with lock:
                        state["running"] = True
                elif kind == "text":
                    write(event.get("text", ""))
                elif kind == "tool_use":
                    write(f"\n[tool] {event.get('name')}\n")
                elif kind == "approval_request":
                    with lock:
                        state["pending"].append(event["requestId"])
                    write(f"\n[approval] {event.get('action')}: {event.get('detail')}  (/yes or /no)\n")
                elif kind == "turn_end":
                    write(f"\n[turn end: {event.get('stopReason')}]\n")
                elif kind == "idle":
                    with lock:
                        state["running"] = False
                    write("\n> ")

    thread = threading.Thread(target=pump, name="remote-repl-events", daemon=True)
    thread.start()
    write(f"Connected to daemon session {session_id}. /quit leaves it running.\n> ")
    try:
        while not state["stop"]:
            line = read_line()
            if line is None:
                break
            line = line.strip()
            if not line:
                continue
            if line == "/quit":
                break
            if line == "/session":
                write(f"{session_id}\n> ")
                continue
            if line in ("/yes", "/no"):
                with lock:
                    request = state["pending"].pop(0) if state["pending"] else None
                if request is None:
                    write("No approval is pending.\n> ")
                    continue
                try:
                    client.call("session/approve", sessionId=session_id, requestId=request, allow=line == "/yes")
                except RpcError as exc:
                    write(f"[approval] {exc.message}\n")
                continue
            with lock:
                running = state["running"]
            sent = client.call("session/send", sessionId=session_id, text=line,
                               mode="steer" if running else "followup")
            if sent["accepted"] == "steer":
                write("[steering: the agent sees this after its current tool calls]\n")
    finally:
        state["stop"] = True
