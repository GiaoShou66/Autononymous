"""Daemon: shared sessions, steering queue, approvals, JSON-RPC over stdio and HTTP/SSE."""

from __future__ import annotations

import http.client
import io
import json
import threading
import time

import pytest

from core import daemon
from core.turn import TurnResult


def wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class GateAgent:
    """Fake agent whose turn blocks on a gate, then checks steering like a tool batch end."""

    def __init__(self, pop_in_turn=True, need_approval=False):
        self.prompts = []
        self.injected = []
        self.approved = []
        self.steered = []
        self.gate = threading.Event()
        self.started = threading.Event()
        self.pop_in_turn = pop_in_turn
        self.need_approval = need_approval
        self.lock = threading.Lock()

    def steer(self, text):
        with self.lock:
            self.steered.append(text)

    def pop_steering(self):
        with self.lock:
            taken, self.steered = self.steered, []
        return taken

    def ask_turn(self, text, on_tool_call=None, on_approval=None, on_token=None, on_ask_question=None):
        self.prompts.append(text)
        on_tool_call("read_file", {"path": "a.py"}, "")
        self.started.set()
        self.gate.wait(5)
        if self.pop_in_turn:
            self.injected.append(self.pop_steering())
        if self.need_approval:
            self.approved.append(on_approval("write_file", "x.py"))
        on_token("ok")
        return TurnResult(text=f"done:{text}", turns=1, tool_calls=1)


def open_gate_agent(**kw):
    agent = GateAgent(**kw)
    agent.gate.set()
    return agent


@pytest.fixture
def manager(tmp_path):
    made = []

    def factory(_cwd):
        agent = made.pop(0) if made else open_gate_agent()
        return agent

    m = daemon.SessionManager(factory, max_sessions=3, approval_timeout=5)
    m.queue_agents = made
    yield m
    m.close_all()


def types(session):
    return [e["type"] for e in session.events_since(0)]


# ---------------------------------------------------------------- sessions


def test_followups_run_in_order_after_the_current_turn(manager, tmp_path):
    agent = GateAgent()
    manager.queue_agents.append(agent)
    session = manager.create(str(tmp_path))
    session.send("first")
    assert agent.started.wait(5)
    assert session.send("second") == "followup"
    time.sleep(0.05)
    assert agent.prompts == ["first"]  # the follow-up waits for the turn to end
    agent.gate.set()
    assert wait_for(lambda: session.status == "idle" and len(agent.prompts) == 2)
    assert agent.prompts == ["first", "second"]
    ends = [e for e in session.events_since(0) if e["type"] == "turn_end"]
    assert [e["text"] for e in ends] == ["done:first", "done:second"]


def test_steer_mid_turn_reaches_the_running_turn(manager, tmp_path):
    agent = GateAgent()
    manager.queue_agents.append(agent)
    session = manager.create(str(tmp_path))
    session.send("work")
    assert agent.started.wait(5)
    assert session.send("use tabs", mode="steer") == "steer"
    agent.gate.set()
    assert wait_for(lambda: session.status == "idle")
    assert agent.injected == [["use tabs"]]
    assert agent.prompts == ["work"]  # no extra turn
    assert "steer_queued" in types(session)


def test_steer_while_idle_is_a_followup(manager, tmp_path):
    session = manager.create(str(tmp_path))
    assert session.send("hello", mode="steer") == "followup"
    assert wait_for(lambda: "turn_end" in types(session))


def test_steering_too_late_for_the_turn_runs_next(manager, tmp_path):
    agent = GateAgent(pop_in_turn=False)
    manager.queue_agents.append(agent)
    session = manager.create(str(tmp_path))
    session.send("work")
    assert agent.started.wait(5)
    session.send("late note", mode="steer")
    agent.gate.set()
    assert wait_for(lambda: len(agent.prompts) == 2 and session.status == "idle")
    assert agent.prompts == ["work", "late note"]
    assert any(e.get("fromSteer") for e in session.events_since(0))


def test_approval_round_trip_through_dispatcher(manager, tmp_path):
    agent = open_gate_agent(need_approval=True)
    manager.queue_agents.append(agent)
    dispatcher = daemon.Dispatcher(manager)
    session = manager.create(str(tmp_path))
    session.send("edit")
    assert wait_for(lambda: "approval_request" in types(session))
    request = next(e for e in session.events_since(0) if e["type"] == "approval_request")
    assert request["action"] == "write_file"
    reply = dispatcher.handle({"jsonrpc": "2.0", "id": 1, "method": "session/approve",
                               "params": {"sessionId": session.id, "requestId": request["requestId"], "allow": True}})
    assert reply["result"] == {"ok": True}
    assert wait_for(lambda: agent.approved == [True])


def test_unanswered_approval_is_refused_after_timeout(tmp_path):
    agent = open_gate_agent(need_approval=True)
    m = daemon.SessionManager(lambda _cwd: agent, approval_timeout=0.1)
    try:
        session = m.create(str(tmp_path))
        session.send("edit")
        assert wait_for(lambda: agent.approved == [False])
        result = next(e for e in session.events_since(0) if e["type"] == "approval_result")
        assert result["timedOut"] is True and result["allow"] is False
    finally:
        m.close_all()


def test_crashing_turn_keeps_session_alive(tmp_path):
    class Boom(GateAgent):
        def ask_turn(self, text, **kw):
            if text == "crash":
                raise RuntimeError("model down")
            return super().ask_turn(text, **kw)

    agent = Boom()
    agent.gate.set()
    m = daemon.SessionManager(lambda _cwd: agent)
    try:
        session = m.create(str(tmp_path))
        session.send("crash")
        session.send("again")
        assert wait_for(lambda: agent.prompts == ["again"] and session.status == "idle")
        ends = [e for e in session.events_since(0) if e["type"] == "turn_end"]
        assert ends[0]["stopReason"] == "error" and "model down" in ends[0]["text"]
    finally:
        m.close_all()


def test_event_backlog_is_capped(monkeypatch, tmp_path):
    monkeypatch.setattr(daemon, "EVENT_BACKLOG", 5)
    m = daemon.SessionManager(lambda _cwd: open_gate_agent())
    try:
        session = m.create(str(tmp_path))
        for i in range(12):
            session.emit({"type": "note", "n": i})
        kept = session.events_since(0)
        assert len(kept) == 5
        assert kept[-1]["seq"] == 11 and kept[0]["seq"] == 7
        assert session.events_since(10)[0]["n"] == 10
    finally:
        m.close_all()


# ---------------------------------------------------------------- dispatcher


def rpc(dispatcher, method, request_id=1, **params):
    return dispatcher.handle({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})


def test_dispatcher_session_lifecycle(manager, tmp_path):
    d = daemon.Dispatcher(manager)
    assert rpc(d, "initialize")["result"]["protocolVersion"] == daemon.PROTOCOL_VERSION
    created = rpc(d, "session/new", cwd=str(tmp_path))["result"]
    sid = created["sessionId"]
    assert created["cwd"] == str(tmp_path.resolve())
    sent = rpc(d, "session/send", sessionId=sid, text="hi")["result"]
    assert sent["accepted"] == "followup" and sent["messageId"] and sent["seq"] == 0
    session = manager.get(sid)
    assert wait_for(lambda: "idle" in types(session))
    events = rpc(d, "session/events", sessionId=sid, since=0)["result"]["events"]
    assert events[0]["type"] == "followup_queued"
    assert [s["sessionId"] for s in rpc(d, "session/list")["result"]["sessions"]] == [sid]
    assert rpc(d, "session/close", sessionId=sid)["result"] == {"ok": True}
    assert rpc(d, "session/list")["result"]["sessions"] == []


def test_dispatcher_errors(manager, tmp_path):
    d = daemon.Dispatcher(manager)
    assert rpc(d, "nope")["error"]["code"] == daemon.METHOD_NOT_FOUND
    assert d.handle({"id": 1, "method": "initialize"})["error"]["code"] == daemon.INVALID_REQUEST
    assert d.handle([1, 2])["error"]["code"] == daemon.INVALID_REQUEST
    assert d.handle({"jsonrpc": "2.0", "id": 2, "method": "session/list", "params": [1]})["error"]["code"] == daemon.INVALID_PARAMS
    assert rpc(d, "session/send", sessionId="missing", text="x")["error"]["code"] == daemon.INVALID_PARAMS
    sid = rpc(d, "session/new", cwd=str(tmp_path))["result"]["sessionId"]
    assert rpc(d, "session/send", sessionId=sid, text="  ")["error"]["code"] == daemon.INVALID_PARAMS
    assert rpc(d, "session/send", sessionId=sid, text="x", mode="shout")["error"]["code"] == daemon.INVALID_PARAMS
    assert rpc(d, "session/approve", sessionId=sid, requestId="zzz", allow=True)["error"]["code"] == daemon.INVALID_PARAMS
    assert rpc(d, "session/new", cwd=str(tmp_path / "missing"))["error"]["code"] == daemon.INVALID_PARAMS
    # notifications (no id) get no response, even on error
    assert d.handle({"jsonrpc": "2.0", "method": "nope"}) is None


def test_session_cap(manager, tmp_path):
    for _ in range(3):
        manager.create(str(tmp_path))
    with pytest.raises(daemon.RpcError):
        manager.create(str(tmp_path))


# ---------------------------------------------------------------- stdio


def test_stdio_transport_answers_and_pushes_events(manager, tmp_path):
    d = daemon.Dispatcher(manager)
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        "not json",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": str(tmp_path)}}),
    ]
    out = io.StringIO()
    daemon.serve_stdio(d, io.StringIO("\n".join(lines) + "\n"), out)
    messages = [json.loads(line) for line in out.getvalue().splitlines()]
    assert messages[0]["result"]["protocolVersion"] == daemon.PROTOCOL_VERSION
    assert messages[1]["error"]["code"] == daemon.PARSE_ERROR
    sid = messages[2]["result"]["sessionId"]
    manager.get(sid).send("hi")
    assert wait_for(lambda: '"type": "idle"' in out.getvalue())
    pushed = [json.loads(line) for line in out.getvalue().splitlines()[3:]]
    assert all(p["method"] == "session/event" for p in pushed)
    assert "turn_end" in [p["params"]["type"] for p in pushed]


# ---------------------------------------------------------------- HTTP


@pytest.fixture
def http_daemon(manager):
    server = daemon.DaemonHTTPServer(("127.0.0.1", 0), daemon.Dispatcher(manager), "secret-token", keepalive=0.2)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def raw_post(port, headers, body=b"{}"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("POST", "/rpc", body=body, headers=headers)
    response = conn.getresponse()
    status = response.status
    response.read()
    conn.close()
    return status


def test_http_requires_token_and_local_host(http_daemon):
    port = http_daemon.server_address[1]
    assert raw_post(port, {}) == 401
    assert raw_post(port, {daemon.TOKEN_HEADER: "wrong"}) == 401
    assert raw_post(port, {daemon.TOKEN_HEADER: "secret-token", "Host": "evil.example:80"}) == 403
    assert raw_post(port, {"Authorization": "Bearer secret-token"}) == 200


def test_http_client_rpc_and_sse_events(http_daemon, tmp_path):
    port = http_daemon.server_address[1]
    client = daemon.DaemonClient("127.0.0.1", port, "secret-token", timeout=5)
    sid = client.call("session/new", cwd=str(tmp_path))["sessionId"]
    assert client.call("session/send", sessionId=sid, text="hi")["accepted"] == "followup"
    seen = []
    for event in client.events(sid, since=0, timeout=5):
        seen.append(event["type"])
        if event["type"] == "idle":
            break
    assert seen[0] == "followup_queued"
    assert {"turn_start", "tool_use", "text", "turn_end"} <= set(seen)
    with pytest.raises(daemon.RpcError):
        client.call("session/send", sessionId="missing", text="x")


def test_client_reads_daemon_info_file(monkeypatch, tmp_path, http_daemon):
    monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "home"))
    port = http_daemon.server_address[1]
    path = daemon.write_info("127.0.0.1", port, "secret-token")
    assert json.loads(path.read_text(encoding="utf-8"))["port"] == port
    assert daemon.DaemonClient().call("initialize")["protocolVersion"] == daemon.PROTOCOL_VERSION


def test_config_keys(monkeypatch, tmp_path):
    from config import load_config

    cfg = load_config(project_root=tmp_path)
    assert cfg.daemon_host == "127.0.0.1"
    assert cfg.daemon_port == 8766
    assert cfg.daemon_max_sessions == 8
    assert cfg.daemon_approval_timeout == 300
    monkeypatch.setenv("AI_AGENT_DAEMON_PORT", "9999")
    monkeypatch.setenv("AI_AGENT_DAEMON_HOST", "localhost")
    cfg = load_config(project_root=tmp_path)
    assert cfg.daemon_port == 9999 and cfg.daemon_host == "localhost"


def test_make_token_honours_env(monkeypatch):
    monkeypatch.setenv("AUTONOMOUS_DAEMON_TOKEN", "fixed")
    assert daemon.make_token() == "fixed"
    monkeypatch.delenv("AUTONOMOUS_DAEMON_TOKEN")
    assert len(daemon.make_token()) >= 32


# ---------------------------------------------------------------- real agent steering


def test_agent_injects_steering_after_tool_batch(tmp_path):
    from agent import Agent
    from tools import ProjectTools

    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")

    class Scripted:
        def __init__(self):
            self.seen = []

        def chat(self, messages, tools=None):
            self.seen.append([dict(m) for m in messages])
            if len(self.seen) == 1:
                return {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function",
                     "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})}}]}
            return {"role": "assistant", "content": "finished"}

    model = Scripted()
    agent = Agent(model=model, tools=ProjectTools(project_root=tmp_path), compact_threshold=0, loop_detection=False)
    agent.steer("also check b.txt")
    agent.steer("   ")  # blank steering is ignored
    result = agent.ask_turn("read a.txt")
    assert result.text == "finished"
    second_call = model.seen[1]
    steering = [m for m in second_call if m.get("role") == "user" and "while you were working" in str(m.get("content"))]
    assert len(steering) == 1 and "also check b.txt" in steering[0]["content"]
    # the steering message comes after the tool result it followed
    roles = [m.get("role") for m in second_call]
    assert roles.index("tool") < second_call.index(steering[0])
    assert agent.pop_steering() == []
