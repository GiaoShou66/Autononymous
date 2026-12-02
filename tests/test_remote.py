"""Front ends as daemon clients: RemoteAgent, cli.py --connect, ACP/web daemon_connect."""

from __future__ import annotations

import json
import queue
import threading
import time

import pytest

from core import daemon
from core.remote import RemoteAgent, run_remote_repl
from core.turn import TurnResult


def wait_for(predicate, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class FakeModel:
    def __init__(self):
        self.model_name = "m1"
        self.routing_mode = "single"
        self.fast_model = ""
        self.reasoning_model = ""

    def select_model(self, name):
        self.model_name = name

    def list_available_models(self):
        return ["m1", "m2"]


class SessionAgent:
    """Daemon-side fake: enough Agent surface for session/state, update, command."""

    def __init__(self):
        self.history = []
        self.tasks = []
        self.mode = "code"
        self.plan_mode = False
        self.require_approval = False
        self.model = FakeModel()
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()
        self.steered = []
        self.injected = []
        self.approvals = []
        self.need_approval = False
        self.stop_reason = "final"

    def available_modes(self):
        return ["code", "ask"]

    def set_mode(self, mode):
        self.mode = mode

    def clear_history(self):
        dropped = len(self.history)
        self.history = []
        return dropped

    def compact(self):
        return "compacted"

    def render_tasks(self):
        return "1. [ ] task"

    def steer(self, text):
        self.steered.append(text)

    def pop_steering(self):
        taken, self.steered = self.steered, []
        return taken

    def ask_turn(self, text, on_tool_call=None, on_approval=None, on_token=None, on_ask_question=None):
        self.history.append({"role": "user", "content": text})
        on_tool_call("read_file", {"path": "a.py"}, "")
        self.started.set()
        self.gate.wait(5)
        self.injected.append(self.pop_steering())
        if self.need_approval:
            self.approvals.append(on_approval("write_file", "a.py"))
        on_token("he")
        on_token("llo")
        self.history.append({"role": "assistant", "content": f"answer:{text}"})
        return TurnResult(text=f"answer:{text}", stop_reason=self.stop_reason, turns=1, tool_calls=1)


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A real HTTP daemon on a free port with daemon.json in a temp home."""
    monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "home"))
    agents = []

    def factory(_cwd):
        agent = SessionAgent()
        agents.append(agent)
        return agent

    manager = daemon.SessionManager(factory, approval_timeout=5)
    server = daemon.DaemonHTTPServer(("127.0.0.1", 0), daemon.Dispatcher(manager), "tok", keepalive=0.2)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    daemon.write_info("127.0.0.1", server.server_address[1], "tok")
    yield {"manager": manager, "agents": agents, "server": server, "cwd": tmp_path}
    server.shutdown()
    server.server_close()
    manager.close_all()


def remote(live, session_id=""):
    agent = RemoteAgent.connect(live["cwd"], session_id=session_id)
    agent.poll_wait = 1.0
    return agent


# ---------------------------------------------------------------- RemoteAgent


def test_state_and_settings_round_trip(live):
    agent = remote(live)
    inner = live["agents"][0]
    assert agent.mode == "code" and agent.available_modes() == ["code", "ask"]
    assert agent.tools.project_root == live["cwd"].resolve()
    agent.set_mode("ask")
    agent.plan_mode = True
    agent.require_approval = True
    agent.model.select_model("m2")
    agent.model.fast_model = "tiny"
    assert (inner.mode, inner.plan_mode, inner.require_approval) == ("ask", True, True)
    assert inner.model.model_name == "m2" and inner.model.fast_model == "tiny"
    assert agent.model.model_name == "m2" and agent.plan_mode is True
    assert agent.model.list_available_models() == ["m1", "m2"]
    agent.tasks = [{"title": "x"}]
    assert inner.tasks == [{"title": "x"}]
    with pytest.raises(AttributeError):
        agent.model.chat_stream([])


def test_ask_relays_tokens_tools_and_result(live):
    agent = remote(live)
    tokens, tools = [], []
    text = agent.ask("hi", on_token=tokens.append, on_tool_call=lambda n, a, d: tools.append((n, a)))
    assert text == "answer:hi"
    assert "".join(tokens) == "hello"
    assert tools == [("read_file", {"path": "a.py"})]
    assert agent.last_turn.stop_reason == "final"
    assert [m["role"] for m in agent.history] == ["user", "assistant"]


def test_approval_answered_by_the_asking_client(live):
    agent = remote(live)
    inner = live["agents"][0]
    inner.need_approval = True
    agent.ask("edit", on_approval=lambda action, detail: action == "write_file")
    assert inner.approvals == [True]
    agent.ask("edit again")  # no approver: refused
    assert inner.approvals == [True, False]


def test_two_clients_share_one_session(live):
    first = remote(live)
    second = remote(live, session_id=first.session_id)
    assert len(live["agents"]) == 1
    first.ask("from the web panel")
    second.refresh()
    assert second.history[-1]["content"] == "answer:from the web panel"
    assert second.ask("from the terminal") == "answer:from the terminal"
    first.refresh()
    assert len(first.history) == 4


def test_each_client_follows_its_own_turn(live):
    first = remote(live)
    second = remote(live, session_id=first.session_id)
    inner = live["agents"][0]
    inner.gate.clear()
    results = {}
    t1 = threading.Thread(target=lambda: results.__setitem__("a", first.ask("A")))
    t1.start()
    assert inner.started.wait(5)
    t2 = threading.Thread(target=lambda: results.__setitem__("b", second.ask("B")))
    t2.start()
    time.sleep(0.1)
    inner.gate.set()
    t1.join(10)
    t2.join(10)
    assert results == {"a": "answer:A", "b": "answer:B"}


def test_steer_from_another_client_reaches_the_running_turn(live):
    first = remote(live)
    other = remote(live, session_id=first.session_id)
    inner = live["agents"][0]
    inner.gate.clear()
    t = threading.Thread(target=lambda: first.ask("long job"))
    t.start()
    assert inner.started.wait(5)
    other.steer("stop after a.py")
    inner.gate.set()
    t.join(10)
    assert inner.injected == [["stop after a.py"]]


def test_history_cannot_change_mid_turn(live):
    agent = remote(live)
    inner = live["agents"][0]
    inner.gate.clear()
    t = threading.Thread(target=lambda: agent.ask("busy"))
    t.start()
    assert inner.started.wait(5)
    other = remote(live, session_id=agent.session_id)
    with pytest.raises(daemon.RpcError):
        other.history = []
    with pytest.raises(daemon.RpcError):
        other.clear_history()
    inner.gate.set()
    t.join(10)
    other.history = [{"role": "user", "content": "restored"}]
    assert inner.history == [{"role": "user", "content": "restored"}]


def test_commands(live):
    agent = remote(live)
    agent.ask("one")
    assert agent.render_tasks() == "1. [ ] task"
    assert agent.compact() == "compacted"
    assert agent.clear_history() == 2
    assert agent.history == []


def test_unknown_stop_reason_becomes_aborted(live):
    agent = remote(live)
    live["agents"][0].ask_turn = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    result = agent.ask_turn("x")
    assert result.stop_reason == "aborted" and "boom" in result.text


# ---------------------------------------------------------------- terminal client


def test_remote_repl_messages_steering_and_approval(live):
    agent = remote(live)
    inner = live["agents"][0]
    inner.need_approval = True
    lines: "queue.Queue" = queue.Queue()
    out = []
    lock = threading.Lock()

    def write(text):
        with lock:
            out.append(text)

    def output():
        with lock:
            return "".join(out)

    repl = threading.Thread(
        target=run_remote_repl,
        args=(agent.client, agent.session_id, lambda: lines.get(timeout=10), write, 0.5),
    )
    repl.start()
    lines.put("/session")
    assert wait_for(lambda: agent.session_id in output())
    lines.put("/yes")
    assert wait_for(lambda: "No approval is pending" in output())
    inner.gate.clear()
    lines.put("first message")
    assert inner.started.wait(5)
    assert wait_for(lambda: "[tool] read_file" in output())
    lines.put("steer this")
    assert wait_for(lambda: "[steering" in output())
    inner.gate.set()
    assert wait_for(lambda: "[approval] write_file" in output())
    lines.put("/yes")
    assert wait_for(lambda: "[turn end: final]" in output())
    assert inner.injected[0] == ["steer this"]
    assert inner.approvals == [True]
    assert "hello" in output()
    lines.put("/quit")
    repl.join(5)
    assert not repl.is_alive()


# ---------------------------------------------------------------- front ends


def test_cli_connect_without_daemon_fails_cleanly(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import cli

    monkeypatch.setenv("AUTONOMOUS_HOME", str(tmp_path / "empty-home"))
    result = CliRunner().invoke(cli.app, ["-C", str(tmp_path), "--connect", "-p", "hi"])
    assert result.exit_code == 1
    assert "python daemon.py" in result.output


def test_cli_headless_through_daemon(live):
    from typer.testing import CliRunner

    import cli

    result = CliRunner().invoke(
        cli.app, ["-C", str(live["cwd"]), "--connect", "-p", "hi", "--output-format", "json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads([line for line in result.output.splitlines() if line.startswith("{")][-1])
    assert payload["result"] == "answer:hi"
    assert payload["session_id"] == next(iter(live["manager"].sessions))


def test_acp_build_agent_uses_daemon_when_configured(live, monkeypatch):
    import acp_server

    monkeypatch.setenv("AI_AGENT_DAEMON_CONNECT", "true")
    monkeypatch.chdir(live["cwd"])
    agent = acp_server.build_agent(live["cwd"], {})
    assert isinstance(agent, RemoteAgent)
    assert agent.session_id in live["manager"].sessions


def test_web_panel_new_agent_uses_daemon_when_configured(live, monkeypatch):
    import web.server as server

    fake_cfg = type("C", (), {"daemon_connect": True, "permission_mode": "plan", "project_root": live["cwd"]})()
    monkeypatch.setattr(server, "cfg", fake_cfg)
    agent = server._new_agent()
    assert isinstance(agent, RemoteAgent)
    inner = live["agents"][-1]
    assert inner.plan_mode is True and inner.require_approval is False


def test_config_key_daemon_connect(monkeypatch, tmp_path):
    from config import load_config

    assert load_config(project_root=tmp_path).daemon_connect is False
    monkeypatch.setenv("AI_AGENT_DAEMON_CONNECT", "1")
    assert load_config(project_root=tmp_path).daemon_connect is True
