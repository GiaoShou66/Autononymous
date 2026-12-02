"""Agent daemon: long-lived sessions that several clients can share.

One process holds the agents; clients talk to it over

* **stdio**: newline-delimited JSON-RPC 2.0 on stdin/stdout. Session events are
  pushed as ``session/event`` notifications.
* **HTTP** on ``daemon_host`` (``127.0.0.1``) / ``daemon_port``: ``POST /rpc``
  takes the same JSON-RPC requests; ``GET /events?session=ID&since=N`` is a
  Server-Sent Events stream. Every request needs the daemon token
  (``X-Agent-Token`` header or ``Authorization: Bearer``), and a ``Host`` header
  that names this machine (DNS-rebinding guard), as with the web panel.

The token, host, port and pid are written to ``~/.autononymous/daemon.json`` so
local clients (:class:`DaemonClient`) can find the daemon.

Methods: ``initialize``, ``session/new {cwd}``, ``session/list``,
``session/send {sessionId, text, mode}``, ``session/approve {sessionId,
requestId, allow}``, ``session/events {sessionId, since}``, ``session/close``.

Messages and steering. ``mode: "followup"`` (default) queues the message; it
runs when the current turn ends. ``mode: "steer"`` while a turn runs hands the
message to the agent, which adds it to the conversation after the current tool
batch, so the model sees it before its next step. Steering that arrives too
late for the turn (it ended without another tool batch) runs as a follow-up.

Approvals: when the agent needs one, an ``approval_request`` event is sent and
the turn waits up to ``daemon_approval_timeout`` seconds for
``session/approve``; no answer means refused.
"""

from __future__ import annotations

import hmac
import json
import os
import queue
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, TextIO, Tuple
from urllib.parse import parse_qs, urlparse

PROTOCOL_VERSION = 1
TOKEN_HEADER = "X-Agent-Token"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
WILDCARD_HOSTS = {"0.0.0.0", "::", ""}
EVENT_BACKLOG = 2000
NO_QUESTIONS = "ask_user_question is not available through the daemon. Ask in your reply instead."

# JSON-RPC error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def home_dir() -> Path:
    return Path(os.environ.get("AUTONOMOUS_HOME") or Path.home() / ".autononymous")


def info_path() -> Path:
    return home_dir() / "daemon.json"


# ------------------------------------------------------------------ sessions


class DaemonSession:
    """One agent, its follow-up queue, worker thread and event log."""

    def __init__(self, session_id: str, agent: Any, cwd: str, approval_timeout: float = 300.0) -> None:
        self.id = session_id
        self.agent = agent
        self.cwd = cwd
        self.approval_timeout = approval_timeout
        self.status = "idle"
        self.events: List[Dict[str, Any]] = []
        self._first_seq = 0
        self._cond = threading.Condition()
        self._inbox: "queue.Queue[Optional[Tuple[str, str]]]" = queue.Queue()
        self._approvals: Dict[str, Dict[str, Any]] = {}
        self._closed = False
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []
        self._worker = threading.Thread(target=self._run, name=f"daemon-session-{session_id}", daemon=True)
        self._worker.start()

    # -- events
    def emit(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._cond:
            seq = self._first_seq + len(self.events)
            event = {"seq": seq, "sessionId": self.id, "time": time.time(), **payload}
            self.events.append(event)
            if len(self.events) > EVENT_BACKLOG:
                drop = len(self.events) - EVENT_BACKLOG
                del self.events[:drop]
                self._first_seq += drop
            self._cond.notify_all()
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                pass
        return event

    def events_since(self, since: int) -> List[Dict[str, Any]]:
        with self._cond:
            start = max(0, since - self._first_seq)
            return list(self.events[start:])

    def wait_events(self, since: int, timeout: float) -> List[Dict[str, Any]]:
        with self._cond:
            if self._first_seq + len(self.events) <= since and not self._closed:
                self._cond.wait(timeout)
        return self.events_since(since)

    def add_listener(self, listener: Callable[[Dict[str, Any]], None]) -> None:
        with self._cond:
            self._listeners.append(listener)

    # -- messages
    def send(self, text: str, mode: str = "followup") -> str:
        """Queue ``text``; returns how it was taken: "steer" or "followup"."""
        return self.submit(text, mode)["accepted"]

    def submit(self, text: str, mode: str = "followup") -> Dict[str, Any]:
        """Queue ``text``: ``{"accepted": "steer"|"followup", "messageId", "seq"}``.

        ``turn_start`` / ``turn_end`` events of a follow-up carry its
        ``messageId``, so a client can follow its own turn among others.
        """
        if self._closed:
            raise RpcError(INVALID_REQUEST, f"session {self.id} is closed")
        if mode not in ("followup", "steer"):
            raise RpcError(INVALID_PARAMS, "mode must be 'followup' or 'steer'")
        message_id = uuid.uuid4().hex[:12]
        if mode == "steer" and self.status == "running":
            self.agent.steer(text)
            event = self.emit({"type": "steer_queued", "text": text, "messageId": message_id})
            return {"accepted": "steer", "messageId": message_id, "seq": event["seq"]}
        self._inbox.put((message_id, text))
        event = self.emit({"type": "followup_queued", "text": text, "messageId": message_id})
        return {"accepted": "followup", "messageId": message_id, "seq": event["seq"]}

    # -- state shared with remote clients (core/remote.py)
    def state(self) -> Dict[str, Any]:
        agent = self.agent
        model = getattr(agent, "model", None)
        modes = agent.available_modes() if hasattr(agent, "available_modes") else []
        return {
            **self.describe(),
            "history": list(getattr(agent, "history", []) or []),
            "tasks": list(getattr(agent, "tasks", []) or []),
            "mode": getattr(agent, "mode", ""),
            "availableModes": list(modes),
            "planMode": bool(getattr(agent, "plan_mode", False)),
            "requireApproval": bool(getattr(agent, "require_approval", False)),
            "model": {
                key: getattr(model, key, "") or ""
                for key in ("model_name", "routing_mode", "fast_model", "reasoning_model")
            },
        }

    def update(self, params: Dict[str, Any]) -> Dict[str, Any]:
        agent = self.agent
        if ("history" in params or "tasks" in params) and self.status == "running":
            raise RpcError(INVALID_REQUEST, "session is busy; history and tasks change only between turns")
        if "history" in params:
            if not isinstance(params["history"], list):
                raise RpcError(INVALID_PARAMS, "history must be a list")
            agent.history = list(params["history"])
        if "tasks" in params:
            agent.tasks = list(params["tasks"] or [])
        if "mode" in params:
            if hasattr(agent, "set_mode"):
                agent.set_mode(str(params["mode"]))
            else:
                agent.mode = str(params["mode"])
        if "planMode" in params:
            agent.plan_mode = bool(params["planMode"])
        if "requireApproval" in params:
            agent.require_approval = bool(params["requireApproval"])
        model = getattr(agent, "model", None)
        if model is not None:
            if params.get("model"):
                model.select_model(str(params["model"]))
            for key, attr in (("routingMode", "routing_mode"), ("fastModel", "fast_model"),
                              ("reasoningModel", "reasoning_model")):
                if key in params:
                    setattr(model, attr, params[key])
        return self.state()

    def command(self, name: str) -> Any:
        if name in ("clear", "compact") and self.status == "running":
            raise RpcError(INVALID_REQUEST, "session is busy")
        if name == "clear":
            return self.agent.clear_history()
        if name == "compact":
            return str(self.agent.compact())
        if name == "tasks":
            return self.agent.render_tasks()
        if name == "models":
            model = getattr(self.agent, "model", None)
            lister = getattr(model, "list_available_models", None)
            return lister() if callable(lister) else []
        raise RpcError(INVALID_PARAMS, f"unknown command: {name}")

    def approve(self, request_id: str, allow: bool) -> bool:
        with self._cond:
            pending = self._approvals.get(request_id)
            if pending is None:
                return False
            pending["allow"] = bool(allow)
            pending["event"].set()
        return True

    def close(self) -> None:
        self._closed = True
        with self._cond:
            for pending in self._approvals.values():
                pending["event"].set()
            self._cond.notify_all()
        self._inbox.put(None)

    # -- worker
    def _ask_approval(self, action: str, detail: str) -> bool:
        request_id = uuid.uuid4().hex[:12]
        pending = {"event": threading.Event(), "allow": False}
        with self._cond:
            self._approvals[request_id] = pending
        self.emit({"type": "approval_request", "requestId": request_id, "action": action, "detail": detail})
        answered = pending["event"].wait(self.approval_timeout)
        with self._cond:
            self._approvals.pop(request_id, None)
        allow = bool(answered and pending["allow"] and not self._closed)
        self.emit({"type": "approval_result", "requestId": request_id, "allow": allow, "timedOut": not answered})
        return allow

    def _run(self) -> None:
        while True:
            item = self._inbox.get()
            if item is None or self._closed:
                return
            message_id, text = item
            self.status = "running"
            self.emit({"type": "turn_start", "text": text, "messageId": message_id})
            try:
                result = self.agent.ask_turn(
                    text,
                    on_tool_call=lambda name, args, _detail="": self.emit(
                        {"type": "tool_use", "name": name, "input": args}
                    ),
                    on_approval=self._ask_approval,
                    on_token=lambda token: token and self.emit({"type": "text", "text": token}),
                    on_ask_question=lambda _questions: NO_QUESTIONS,
                )
                self.agent.last_turn = result
                self.emit({
                    "type": "turn_end",
                    "messageId": message_id,
                    "text": getattr(result, "text", ""),
                    "stopReason": getattr(result, "stop_reason", "final"),
                    "turns": getattr(result, "turns", 0),
                    "toolCalls": getattr(result, "tool_calls", 0),
                })
            except Exception as exc:  # a crashed turn must not kill the session
                self.emit({"type": "turn_end", "messageId": message_id, "text": f"Error: {exc}",
                           "stopReason": "error"})
            # Steering that came after the last tool batch was never seen.
            for late in self.agent.pop_steering():
                late_id = uuid.uuid4().hex[:12]
                self._inbox.put((late_id, late))
                self.emit({"type": "followup_queued", "text": late, "messageId": late_id, "fromSteer": True})
            if self._inbox.empty():
                self.status = "idle"
                self.emit({"type": "idle"})

    def describe(self) -> Dict[str, Any]:
        return {"sessionId": self.id, "cwd": self.cwd, "status": self.status,
                "nextSeq": self._first_seq + len(self.events)}


class SessionManager:
    def __init__(self, factory: Callable[[Path], Any], max_sessions: int = 8,
                 approval_timeout: float = 300.0) -> None:
        self.factory = factory
        self.max_sessions = max(1, int(max_sessions))
        self.approval_timeout = approval_timeout
        self.sessions: Dict[str, DaemonSession] = {}
        self._lock = threading.Lock()
        self._listeners: List[Callable[[Dict[str, Any]], None]] = []

    def add_listener(self, listener: Callable[[Dict[str, Any]], None]) -> None:
        self._listeners.append(listener)
        for session in list(self.sessions.values()):
            session.add_listener(listener)

    def create(self, cwd: str) -> DaemonSession:
        path = Path(cwd or os.getcwd()).expanduser().resolve()
        if not path.is_dir():
            raise RpcError(INVALID_PARAMS, f"cwd is not a folder: {path}")
        with self._lock:
            if len(self.sessions) >= self.max_sessions:
                raise RpcError(INVALID_REQUEST, f"too many sessions (daemon_max_sessions={self.max_sessions})")
        agent = self.factory(path)
        session = DaemonSession(uuid.uuid4().hex[:12], agent, str(path), self.approval_timeout)
        for listener in self._listeners:
            session.add_listener(listener)
        with self._lock:
            self.sessions[session.id] = session
        return session

    def get(self, session_id: Any) -> DaemonSession:
        session = self.sessions.get(str(session_id or ""))
        if session is None:
            raise RpcError(INVALID_PARAMS, f"unknown session: {session_id}")
        return session

    def close(self, session_id: str) -> None:
        session = self.get(session_id)
        with self._lock:
            self.sessions.pop(session.id, None)
        session.close()
        mcp = getattr(session.agent, "mcp", None)
        if mcp is not None:
            try:
                mcp.close()
            except Exception:
                pass

    def close_all(self) -> None:
        for session_id in list(self.sessions):
            self.close(session_id)


# ------------------------------------------------------------------ JSON-RPC


class Dispatcher:
    def __init__(self, manager: SessionManager) -> None:
        self.manager = manager

    def call(self, method: str, params: Dict[str, Any]) -> Any:
        m = self.manager
        if method == "initialize":
            return {"protocolVersion": PROTOCOL_VERSION, "sessions": [s.describe() for s in m.sessions.values()]}
        if method == "session/new":
            return m.create(str(params.get("cwd") or "")).describe()
        if method == "session/list":
            return {"sessions": [s.describe() for s in m.sessions.values()]}
        if method == "session/send":
            text = params.get("text")
            if not isinstance(text, str) or not text.strip():
                raise RpcError(INVALID_PARAMS, "text must be a non-empty string")
            return m.get(params.get("sessionId")).submit(text, str(params.get("mode") or "followup"))
        if method == "session/approve":
            ok = m.get(params.get("sessionId")).approve(str(params.get("requestId") or ""), bool(params.get("allow")))
            if not ok:
                raise RpcError(INVALID_PARAMS, "no pending approval with that requestId")
            return {"ok": True}
        if method == "session/events":
            # "wait" > 0 long-polls: block up to that many seconds (max 30) for a new event.
            session = m.get(params.get("sessionId"))
            since = int(params.get("since") or 0)
            wait = min(30.0, max(0.0, float(params.get("wait") or 0)))
            events = session.wait_events(since, wait) if wait else session.events_since(since)
            return {"events": events}
        if method == "session/state":
            return m.get(params.get("sessionId")).state()
        if method == "session/update":
            return m.get(params.get("sessionId")).update(params)
        if method == "session/command":
            return {"result": m.get(params.get("sessionId")).command(str(params.get("name") or ""))}
        if method == "session/close":
            m.close(str(params.get("sessionId") or ""))
            return {"ok": True}
        raise RpcError(METHOD_NOT_FOUND, f"unknown method: {method}")

    def handle(self, message: Any) -> Optional[Dict[str, Any]]:
        """One JSON-RPC message in, the response out (None for a notification)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return _error(message.get("id") if isinstance(message, dict) else None, INVALID_REQUEST, "invalid request")
        request_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _error(request_id, INVALID_PARAMS, "params must be an object")
        try:
            result = self.call(message["method"], params)
        except RpcError as exc:
            return None if request_id is None else _error(request_id, exc.code, exc.message)
        except Exception as exc:
            return None if request_id is None else _error(request_id, INTERNAL_ERROR, str(exc))
        return None if request_id is None else {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


# ------------------------------------------------------------------ stdio


def serve_stdio(dispatcher: Dispatcher, stdin: TextIO, stdout: TextIO) -> None:
    """Newline-delimited JSON-RPC on stdin/stdout until stdin closes."""
    lock = threading.Lock()

    def write(payload: Dict[str, Any]) -> None:
        with lock:
            stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
            stdout.flush()

    dispatcher.manager.add_listener(
        lambda event: write({"jsonrpc": "2.0", "method": "session/event", "params": event})
    )
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            write(_error(None, PARSE_ERROR, f"parse error: {exc}"))
            continue
        response = dispatcher.handle(message)
        if response is not None:
            write(response)


# ------------------------------------------------------------------ HTTP


def _hostname(host_header: str) -> str:
    host = (host_header or "").strip().lower()
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    if host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host


class DaemonHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, dispatcher: Dispatcher, token: str, keepalive: float = 15.0) -> None:
        self.dispatcher = dispatcher
        self.token = token
        self.keepalive = keepalive
        self.bind_host = address[0]
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: DaemonHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args: Any) -> None:  # quiet
        pass

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        bind = self.server.bind_host.lower()
        if bind not in WILDCARD_HOSTS and _hostname(self.headers.get("Host", "")) not in (LOOPBACK_HOSTS | {bind}):
            self._send_json(403, {"error": "host not allowed"})
            return False
        auth = self.headers.get("Authorization", "")
        presented = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get(TOKEN_HEADER, "")
        if not presented or not hmac.compare_digest(presented.encode(), self.server.token.encode()):
            self._send_json(401, {"error": "missing or wrong token"})
            return False
        return True

    def do_POST(self) -> None:
        if not self._authorized():
            return
        if urlparse(self.path).path != "/rpc":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            message = json.loads(self.rfile.read(length).decode("utf-8") or "null")
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(200, _error(None, PARSE_ERROR, f"parse error: {exc}"))
            return
        response = self.server.dispatcher.handle(message)
        self._send_json(200, response if response is not None else {})

    def do_GET(self) -> None:
        if not self._authorized():
            return
        url = urlparse(self.path)
        if url.path != "/events":
            self._send_json(404, {"error": "not found"})
            return
        query = parse_qs(url.query)
        try:
            session = self.server.dispatcher.manager.get((query.get("session") or [""])[0])
            since = int((query.get("since") or ["0"])[0])
        except (RpcError, ValueError) as exc:
            self._send_json(400, {"error": str(exc)})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            while not session._closed:
                events = session.wait_events(since, self.server.keepalive)
                if not events:
                    self.wfile.write(b": keepalive\n\n")
                for event in events:
                    data = json.dumps(event, ensure_ascii=False)
                    self.wfile.write(f"id: {event['seq']}\nevent: {event['type']}\ndata: {data}\n\n".encode("utf-8"))
                    since = event["seq"] + 1
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


def write_info(host: str, port: int, token: str) -> Path:
    path = info_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"host": host, "port": port, "token": token, "pid": os.getpid()}), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    return path


def make_token() -> str:
    return os.environ.get("AUTONOMOUS_DAEMON_TOKEN") or secrets.token_urlsafe(32)


# ------------------------------------------------------------------ client


class DaemonClient:
    """Minimal HTTP client; reads host/port/token from daemon.json unless given."""

    def __init__(self, host: str = "", port: int = 0, token: str = "", timeout: float = 30.0) -> None:
        if not (host and port and token):
            info = json.loads(info_path().read_text(encoding="utf-8"))
            host, port, token = host or info["host"], port or int(info["port"]), token or info["token"]
        if host in WILDCARD_HOSTS:
            host = "127.0.0.1"
        self.base = f"http://{'[' + host + ']' if ':' in host else host}:{port}"
        self.token = token
        self.timeout = timeout
        self._ids = 0

    def _request(self, path: str, body: Optional[bytes] = None, timeout: Optional[float] = None) -> Any:
        import urllib.request

        request = urllib.request.Request(self.base + path, data=body, method="POST" if body is not None else "GET")
        request.add_header(TOKEN_HEADER, self.token)
        if body is not None:
            request.add_header("Content-Type", "application/json")
        return urllib.request.urlopen(request, timeout=timeout or self.timeout)

    def call(self, method: str, **params: Any) -> Any:
        self._ids += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self._ids, "method": method, "params": params}).encode()
        with self._request("/rpc", body) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if "error" in payload:
            raise RpcError(payload["error"]["code"], payload["error"]["message"])
        return payload["result"]

    def events(self, session_id: str, since: int = 0, timeout: float = 60.0) -> Iterator[Dict[str, Any]]:
        """Yield events from the SSE stream (blocks; stop iterating to disconnect)."""
        with self._request(f"/events?session={session_id}&since={since}", timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data: "):
                    yield json.loads(line[6:])


# ------------------------------------------------------------------ entry


def default_factory(cwd: Path) -> Any:
    from acp_server import build_agent

    agent = build_agent(cwd, {})
    agent.untrusted_project_hooks = None  # nobody to ask; untrusted hooks stay off
    return agent


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Autononymous agent daemon")
    parser.add_argument("--stdio", action="store_true", help="JSON-RPC on stdin/stdout instead of HTTP")
    parser.add_argument("--host", default=None, help="HTTP bind address (config: daemon_host)")
    parser.add_argument("--port", type=int, default=None, help="HTTP port (config: daemon_port, 0 = any)")
    args = parser.parse_args(argv)

    from config import load_config

    cfg = load_config()
    manager = SessionManager(default_factory, max_sessions=cfg.daemon_max_sessions,
                             approval_timeout=cfg.daemon_approval_timeout)
    dispatcher = Dispatcher(manager)
    try:
        if args.stdio:
            real_stdout = sys.stdout
            sys.stdout = sys.stderr  # stray prints must not corrupt the protocol
            serve_stdio(dispatcher, sys.stdin, real_stdout)
            return 0
        host = args.host or cfg.daemon_host
        port = cfg.daemon_port if args.port is None else args.port
        token = make_token()
        server = DaemonHTTPServer((host, port), dispatcher, token)
        bound = server.server_address[1]
        path = write_info(host, bound, token)
        print(f"Autononymous daemon on http://{host}:{bound} (token in {path})", file=sys.stderr)
        if host in WILDCARD_HOSTS:
            print("Warning: listening on all interfaces over plain HTTP; the token is the only protection.",
                  file=sys.stderr)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            try:
                info_path().unlink()
            except OSError:
                pass
        return 0
    finally:
        manager.close_all()


if __name__ == "__main__":
    sys.exit(main())
