"""ACP server: JSON-RPC behaviour against a fake agent (no model calls)."""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from acp_server import AcpServer, mcp_servers_from_acp, prompt_to_text, tool_title
from sessions import SessionStore
from tools import ChangeTracker

ROOT = Path(__file__).resolve().parents[1]


class Pipe:
    """Line-based stand-in for stdin: iterate to read, put() to feed."""

    def __init__(self):
        self.lines: "queue.Queue" = queue.Queue()

    def put(self, message):
        self.lines.put((json.dumps(message) + "\n").encode("utf-8"))

    def close(self):
        self.lines.put(None)

    def __iter__(self):
        while True:
            line = self.lines.get()
            if line is None:
                return
            yield line


class Sink:
    """Stand-in for stdout: collects parsed messages."""

    def __init__(self):
        self.messages: "queue.Queue" = queue.Queue()
        self.seen = []

    def write(self, data: bytes):
        for line in data.decode("utf-8").splitlines():
            message = json.loads(line)
            self.seen.append(message)
            self.messages.put(message)

    def flush(self):
        pass

    def next(self, predicate=lambda m: True, timeout=5.0):
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise AssertionError("timed out waiting for a message")
            message = self.messages.get(timeout=remaining)
            if predicate(message):
                return message


class FakeAgent:
    """Just enough of Agent: ask_turn drives a scripted turn."""

    def __init__(self, script=None):
        self.script = script or (lambda agent, text, on_token: on_token("hello ") or on_token("world"))
        self.history = []
        self.tasks = []
        self.plan_mode = False
        self.require_approval = True
        self.mode = "unrestricted"
        self.tools = SimpleNamespace(changes=ChangeTracker(), jobs=None)
        self.model = SimpleNamespace(model_name="fake-model", select_model=self._select)
        self._approval_cb = None
        self.recovered = None
        self.last_turn = None

    def _select(self, name):
        self.model.model_name = name

    def _execute_tool(self, name, arguments):
        if self._approval_cb and not self._approval_cb(name, f"{name} {arguments}"):
            return f"Change rejected by user: {name} was not executed."
        if name == "write_file":
            self.tools.changes.record(
                "write", arguments["path"], pre_text="old\n", post_text=arguments["content"]
            )
            return f"Wrote {arguments['path']}"
        if name == "add_task":
            self.tasks.append({"id": len(self.tasks) + 1, "text": arguments["text"], "status": "pending"})
            return "added"
        return "ok"

    def ask_turn(self, text, on_tool_call=None, on_approval=None, on_token=None, on_ask_question=None):
        self._approval_cb = on_approval
        self.history.append({"role": "user", "content": text})
        reply = self.script(self, text, on_token) or ""
        self.history.append({"role": "assistant", "content": reply or "hello world"})
        return SimpleNamespace(text=reply or "hello world", stop_reason="final")

    def recover_from_interruption(self, partial):
        self.recovered = partial

    def clear_history(self):
        dropped = len(self.history)
        self.history = []
        return dropped

    def compact(self):
        return "compacted"

    def render_tasks(self):
        return "\n".join(t["text"] for t in self.tasks) or "No tasks."


class Harness:
    def __init__(self, tmp_path, script=None):
        self.tmp_path = tmp_path
        self.inp = Pipe()
        self.out = Sink()
        self.agents = []
        self.ids = iter(range(1, 1000))

        def factory(cwd, mcp):
            agent = FakeAgent(script)
            agent.mcp_servers = mcp
            self.agents.append(agent)
            return agent

        self.server = AcpServer(
            self.inp,
            self.out,
            agent_factory=factory,
            store_factory=lambda cwd: SessionStore(cwd / ".agent_sessions"),
        )

    def send_request(self, method, params=None):
        request_id = next(self.ids)
        self.inp.put({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
        return request_id

    def result_of(self, request_id, timeout=5.0):
        return self.out.next(lambda m: m.get("id") == request_id and "method" not in m, timeout)

    def call(self, method, params=None, timeout=5.0):
        return self.result_of(self.send_request(method, params), timeout)

    def notify(self, method, params):
        self.inp.put({"jsonrpc": "2.0", "method": method, "params": params})

    def reply(self, request_id, result):
        self.inp.put({"jsonrpc": "2.0", "id": request_id, "result": result})

    def next_permission(self):
        return self.out.next(lambda m: m.get("method") == "session/request_permission")

    def updates(self, kind):
        return [
            m["params"]["update"]
            for m in self.out.seen
            if m.get("method") == "session/update" and m["params"]["update"]["sessionUpdate"] == kind
        ]

    def new_session(self):
        result = self.call("session/new", {"cwd": str(self.tmp_path), "mcpServers": []})["result"]
        self.out.next(
            lambda m: m.get("params", {}).get("update", {}).get("sessionUpdate") == "available_commands_update"
        )
        return result["sessionId"]

    def prompt(self, sid, text):
        return self.send_request("session/prompt", {"sessionId": sid, "prompt": [{"type": "text", "text": text}]})


def run(tmp_path, client, script=None):
    """Serve on this (main) thread, as main() does; the client runs alongside."""
    harness = Harness(tmp_path, script)
    errors = []

    def drive():
        try:
            client(harness)
        except BaseException as exc:  # surface client failures in the test
            errors.append(exc)
        finally:
            harness.inp.close()

    thread = threading.Thread(target=drive, daemon=True)
    thread.start()
    harness.server.serve()
    thread.join(5)
    if errors:
        raise errors[0]
    return harness


def test_initialize_reports_v1_and_capabilities(tmp_path):
    def client(h):
        result = h.call("initialize", {"protocolVersion": 1, "clientCapabilities": {}})["result"]
        assert result["protocolVersion"] == 1
        assert result["agentCapabilities"]["loadSession"] is True
        assert result["agentCapabilities"]["promptCapabilities"]["embeddedContext"] is True
        assert result["authMethods"] == []

    run(tmp_path, client)


def test_new_session_returns_modes_and_sorted_commands(tmp_path):
    (tmp_path / ".commands").mkdir()
    (tmp_path / ".commands" / "Review.md").write_text("Review $ARGUMENTS", encoding="utf-8")

    def client(h):
        result = h.call("session/new", {"cwd": str(tmp_path), "mcpServers": []})["result"]
        assert result["modes"]["currentModeId"] == "default"
        assert [m["id"] for m in result["modes"]["availableModes"]] == ["default", "accept-edits", "plan"]
        update = h.out.next(lambda m: m.get("method") == "session/update")["params"]
        assert update["sessionId"] == result["sessionId"]
        names = [c["name"] for c in update["update"]["availableCommands"]]
        assert names == sorted(names)
        assert "review" in names and "clear" in names

    run(tmp_path, client)


def test_unknown_method_and_bad_params_are_errors(tmp_path):
    def client(h):
        assert h.call("does/not_exist")["error"]["code"] == -32601
        error = h.call("session/new", {"cwd": str(tmp_path / "missing"), "mcpServers": []})["error"]
        assert error["code"] == -32602
        assert h.call("session/prompt", {"sessionId": "nope", "prompt": []})["error"]["code"] == -32002

    run(tmp_path, client)


def test_prompt_streams_chunks_and_saves_session(tmp_path):
    def client(h):
        sid = h.new_session()
        assert h.result_of(h.prompt(sid, "hi there"))["result"] == {"stopReason": "end_turn"}
        chunks = [u["content"]["text"] for u in h.updates("agent_message_chunk")]
        assert chunks == ["hello ", "world"]
        saved = SessionStore(tmp_path / ".agent_sessions").load(sid)
        assert saved["title"] == "hi there"
        assert saved["history"][0]["content"] == "hi there"

    run(tmp_path, client)


def test_non_streaming_reply_is_sent_once(tmp_path):
    def client(h):
        sid = h.new_session()
        h.result_of(h.prompt(sid, "x"))
        assert [u["content"]["text"] for u in h.updates("agent_message_chunk")] == ["full answer"]

    run(tmp_path, client, script=lambda agent, text, on_token: "full answer")


def test_tool_call_permission_allow_always_and_diff(tmp_path):
    def script(agent, text, on_token):
        agent._execute_tool("write_file", {"path": "a.txt", "content": "new\n"})
        agent._execute_tool("write_file", {"path": "b.txt", "content": "two\n"})
        return "done"

    def client(h):
        sid = h.new_session()
        request_id = h.prompt(sid, "edit")
        ask = h.next_permission()
        params = ask["params"]
        assert params["toolCall"]["kind"] == "edit"
        assert {o["kind"] for o in params["options"]} == {"allow_once", "allow_always", "reject_once"}
        h.reply(ask["id"], {"outcome": {"outcome": "selected", "optionId": "allow-always"}})
        assert h.result_of(request_id)["result"]["stopReason"] == "end_turn"
        # The second write ran without asking again.
        assert len([m for m in h.out.seen if m.get("method") == "session/request_permission"]) == 1
        calls = h.updates("tool_call")
        assert [c["title"] for c in calls] == ["Edit a.txt", "Edit b.txt"]
        assert calls[0]["status"] == "in_progress"
        assert calls[0]["locations"][0]["path"] == str((tmp_path / "a.txt").resolve())
        done = h.updates("tool_call_update")[0]
        assert done["status"] == "completed"
        assert done["content"][0] == {
            "type": "diff",
            "path": str((tmp_path / "a.txt").resolve()),
            "oldText": "old\n",
            "newText": "new\n",
        }

    run(tmp_path, client, script)


def test_rejected_tool_call_is_marked_failed(tmp_path):
    def script(agent, text, on_token):
        return agent._execute_tool("write_file", {"path": "a.txt", "content": "x"})

    def client(h):
        sid = h.new_session()
        request_id = h.prompt(sid, "edit")
        ask = h.next_permission()
        h.reply(ask["id"], {"outcome": {"outcome": "selected", "optionId": "reject-once"}})
        h.result_of(request_id)
        assert h.updates("tool_call_update")[0]["status"] == "failed"

    run(tmp_path, client, script)


def test_irreversible_action_never_offers_always(tmp_path):
    def script(agent, text, on_token):
        agent._approval_cb("delete_file", "IRREVERSIBLE. delete a.txt")
        return "done"

    def client(h):
        sid = h.new_session()
        request_id = h.prompt(sid, "rm")
        ask = h.next_permission()
        assert "allow_always" not in {o["kind"] for o in ask["params"]["options"]}
        h.reply(ask["id"], {"outcome": {"outcome": "cancelled"}})
        h.result_of(request_id)

    run(tmp_path, client, script)


def test_set_mode_changes_agent_flags(tmp_path):
    def client(h):
        sid = h.new_session()
        assert h.call("session/set_mode", {"sessionId": sid, "modeId": "plan"})["result"] == {}
        agent = h.agents[0]
        assert agent.plan_mode is True
        h.call("session/set_mode", {"sessionId": sid, "modeId": "accept-edits"})
        assert (agent.plan_mode, agent.require_approval) == (False, False)
        assert h.call("session/set_mode", {"sessionId": sid, "modeId": "yolo"})["error"]["code"] == -32602

    run(tmp_path, client)


def test_cancel_interrupts_turn_and_returns_cancelled(tmp_path):
    started = threading.Event()

    def script(agent, text, on_token):
        on_token("partial")
        started.set()
        for _ in range(500):  # interrupted long before this ends
            time.sleep(0.01)
        return "never"

    def client(h):
        sid = h.new_session()
        request_id = h.prompt(sid, "long")
        assert started.wait(5)
        h.notify("session/cancel", {"sessionId": sid})
        assert h.result_of(request_id)["result"]["stopReason"] == "cancelled"
        assert h.agents[0].recovered == "partial"
        # The server is still usable afterwards.
        h.agents[0].script = lambda agent, text, on_token: "again"
        assert h.result_of(h.prompt(sid, "x"))["result"]["stopReason"] == "end_turn"

    run(tmp_path, client, script)


def test_cancel_while_waiting_for_permission(tmp_path):
    def script(agent, text, on_token):
        agent._execute_tool("write_file", {"path": "a.txt", "content": "x"})
        return "done"

    def client(h):
        sid = h.new_session()
        request_id = h.prompt(sid, "edit")
        h.next_permission()
        h.notify("session/cancel", {"sessionId": sid})
        assert h.result_of(request_id)["result"]["stopReason"] == "cancelled"

    run(tmp_path, client, script)


def test_plan_updates_follow_task_tools(tmp_path):
    def script(agent, text, on_token):
        agent._approval_cb = None
        agent._execute_tool("add_task", {"text": "write tests"})
        return "planned"

    def client(h):
        sid = h.new_session()
        h.result_of(h.prompt(sid, "plan"))
        assert h.updates("plan")[-1]["entries"] == [
            {"content": "write tests", "priority": "medium", "status": "pending"}
        ]

    run(tmp_path, client, script)


def test_load_session_replays_history(tmp_path):
    state = {}

    def first(h):
        sid = h.new_session()
        h.result_of(h.prompt(sid, "remember me"))
        state["sid"] = sid

    run(tmp_path, first)

    def second(h):
        result = h.call("session/load", {"sessionId": state["sid"], "cwd": str(tmp_path), "mcpServers": []})
        assert result["result"]["modes"]["currentModeId"] == "default"
        assert [u["content"]["text"] for u in h.updates("user_message_chunk")] == ["remember me"]
        assert [u["content"]["text"] for u in h.updates("agent_message_chunk")] == ["hello world"]
        # The replay comes before the reply.
        reply_index = next(i for i, m in enumerate(h.out.seen) if "result" in m)
        assert all(m.get("method") == "session/update" for m in h.out.seen[:reply_index])
        missing = h.call("session/load", {"sessionId": "nope", "cwd": str(tmp_path), "mcpServers": []})
        assert missing["error"]["code"] == -32002

    run(tmp_path, second)


def test_builtin_and_custom_slash_commands(tmp_path):
    (tmp_path / ".commands").mkdir()
    (tmp_path / ".commands" / "review.md").write_text("Please review $ARGUMENTS", encoding="utf-8")
    seen = []

    def script(agent, text, on_token):
        seen.append(text)
        return "ok"

    def client(h):
        sid = h.new_session()
        h.result_of(h.prompt(sid, "/model other"))
        assert h.agents[0].model.model_name == "other"
        h.result_of(h.prompt(sid, "/review cli.py"))
        assert seen == ["Please review cli.py"]

    run(tmp_path, client, script)


def test_prompt_to_text_inlines_resources(tmp_path):
    source = tmp_path / "a.py"
    source.write_text("print(1)\n", encoding="utf-8")
    text = prompt_to_text([
        {"type": "text", "text": "look"},
        {"type": "resource_link", "uri": source.as_uri(), "name": "a.py"},
        {"type": "resource", "resource": {"uri": "file:///b.py", "text": "x = 2"}},
    ])
    assert "look" in text and "print(1)" in text and "x = 2" in text


def test_mcp_servers_from_acp():
    servers = mcp_servers_from_acp([
        {"name": "fs", "command": "npx", "args": ["-y", "server"], "env": [{"name": "A", "value": "1"}]},
        {"type": "http", "name": "web", "url": "https://x", "headers": [{"name": "H", "value": "v"}]},
    ])
    assert servers["fs"] == {"command": "npx", "args": ["-y", "server"], "env": {"A": "1"}}
    assert servers["web"]["transport"] == "streamable_http"
    assert servers["web"]["headers"] == {"H": "v"}


def test_tool_title():
    assert tool_title("run_command", {"command": "pytest -q"}) == "Run pytest -q"
    assert tool_title("remember", {"text": "x"}) == "remember x"


def test_real_process_keeps_stdout_for_protocol():
    """End to end: stray prints go to stderr, stdout carries only JSON-RPC."""
    code = (
        "import acp_server\n"
        "orig = acp_server.AcpServer.on_initialize\n"
        "def noisy(self, params):\n"
        "    print('stray')\n"
        "    return orig(self, params)\n"
        "acp_server.AcpServer.on_initialize = noisy\n"
        "acp_server.main([])\n"
    )
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=request + "\n",
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=30,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 1, (proc.stdout, proc.stderr)
    assert json.loads(lines[0])["result"]["protocolVersion"] == 1
    assert "stray" in proc.stderr


# --- regressions from review --------------------------------------------------


def test_cancel_for_a_queued_prompt_is_kept(tmp_path):
    release = threading.Event()
    started = threading.Event()
    ran = []

    def script(agent, text, on_token):
        ran.append(text)
        if text == "first":
            started.set()
            release.wait(5)
        return "ok"

    def client(h):
        sid_a = h.new_session()
        sid_b = h.new_session()
        first = h.prompt(sid_a, "first")
        assert started.wait(5)
        second = h.prompt(sid_b, "second")
        time.sleep(0.1)  # let the reader thread queue it
        h.notify("session/cancel", {"sessionId": sid_b})
        release.set()
        assert h.result_of(first)["result"]["stopReason"] == "end_turn"
        assert h.result_of(second)["result"]["stopReason"] == "cancelled"
        assert ran == ["first"]

    run(tmp_path, client, script)


def test_interrupt_after_reply_is_recorded_does_not_duplicate_it(tmp_path):
    def script(agent, text, on_token):
        on_token("answer")
        agent.history.append({"role": "assistant", "content": "answer"})
        raise KeyboardInterrupt  # e.g. a cancel landing during the Stop hook

    def client(h):
        sid = h.new_session()
        assert h.result_of(h.prompt(sid, "q"))["result"]["stopReason"] == "cancelled"
        agent = h.agents[0]
        assert agent.recovered is None
        assert [m["role"] for m in agent.history] == ["user", "assistant"]

    run(tmp_path, client, script)


def test_permission_denied_result_is_failed(tmp_path):
    def script(agent, text, on_token):
        agent._approval_cb = None
        return agent._execute_tool("read_file", {"path": "../outside"})

    def client(h):
        h.result_of(h.prompt(h.new_session(), "go"))

    # agent.py's policy refusal text, under the instrumentation.
    class Denying(FakeAgent):
        def _execute_tool(self, name, arguments):
            return f"Permission denied for {name}: path is outside the project"

    harness = Harness(tmp_path, script)
    harness.server.agent_factory = lambda cwd, mcp: harness.agents.append(Denying(script)) or harness.agents[-1]
    thread = threading.Thread(target=lambda: (client(harness), harness.inp.close()), daemon=True)
    thread.start()
    harness.server.serve()
    thread.join(5)
    assert harness.updates("tool_call_update")[0]["status"] == "failed"


def test_always_allow_for_commands_is_per_command(tmp_path):
    def script(agent, text, on_token):
        agent._execute_tool("run_command", {"command": "pytest -q"})
        agent._execute_tool("run_command", {"command": "pytest -q"})
        agent._execute_tool("run_command", {"command": "rm -rf build"})
        return "done"

    def client(h):
        sid = h.new_session()
        request_id = h.prompt(sid, "go")
        ask = h.next_permission()
        always = [o for o in ask["params"]["options"] if o["kind"] == "allow_always"][0]
        assert "pytest -q" in always["name"]
        h.reply(ask["id"], {"outcome": {"outcome": "selected", "optionId": "allow-always"}})
        ask2 = h.next_permission()  # a different command asks again
        assert ask2["params"]["toolCall"]["title"] == "Run rm -rf build"
        h.reply(ask2["id"], {"outcome": {"outcome": "selected", "optionId": "reject-once"}})
        h.result_of(request_id)
        assert len([m for m in h.out.seen if m.get("method") == "session/request_permission"]) == 2

    run(tmp_path, client, script)


def test_error_stop_is_not_max_turn_requests_and_is_shown(tmp_path):
    def script(agent, text, on_token):
        on_token("thinking...")
        return None

    def client(h):
        sid = h.new_session()
        agent = h.agents[0]
        agent.max_iterations = 10
        original = agent.ask_turn

        def ask_turn(*args, **kwargs):
            original(*args, **kwargs)
            return SimpleNamespace(text="Model call failed after 3 attempts", stop_reason="max_iterations", turns=1)

        agent.ask_turn = ask_turn
        assert h.result_of(h.prompt(sid, "q"))["result"]["stopReason"] == "end_turn"
        texts = [u["content"]["text"] for u in h.updates("agent_message_chunk")]
        assert texts[-1] == "\n\nModel call failed after 3 attempts"

        def spent(*args, **kwargs):
            original(*args, **kwargs)
            return SimpleNamespace(text="(Agent reached the maximum number of iterations.)",
                                   stop_reason="max_iterations", turns=10)

        agent.ask_turn = spent
        assert h.result_of(h.prompt(sid, "q"))["result"]["stopReason"] == "max_turn_requests"

    run(tmp_path, client, script)


def test_load_restores_model(tmp_path):
    state = {}

    def first(h):
        sid = h.new_session()
        h.result_of(h.prompt(sid, "/model special"))
        h.result_of(h.prompt(sid, "hello"))
        state["sid"] = sid

    run(tmp_path, first)

    def second(h):
        h.call("session/load", {"sessionId": state["sid"], "cwd": str(tmp_path), "mcpServers": []})
        assert h.agents[0].model.model_name == "special"

    run(tmp_path, second)


def test_worker_thread_tool_finishes_before_the_reply(tmp_path):
    def script(agent, text, on_token):
        worker = threading.Thread(
            target=lambda: (time.sleep(0.3), agent._execute_tool("read_file", {"path": "x"}))
        )
        worker.start()
        time.sleep(0.05)
        return "done"  # the turn ends while the worker is still busy

    def client(h):
        sid = h.new_session()
        h.agents[0]._approval_cb = None
        request_id = h.prompt(sid, "go")
        reply = h.result_of(request_id)
        index = h.out.seen.index(reply)
        updates = [m for m in h.out.seen[index + 1:] if m.get("method") == "session/update"]
        assert updates == [], "no session/update may follow the prompt reply"

    run(tmp_path, client, script)


def test_unc_paths_are_never_read():
    assert prompt_to_text([{"type": "resource_link", "uri": "file://evil-host/share/x.txt", "name": "x"}]) \
        == "[Referenced file: file://evil-host/share/x.txt]"
    assert "Referenced file" in prompt_to_text([{"type": "resource_link", "uri": r"\\host\share\x", "name": "x"}])


def test_large_files_are_not_inlined(tmp_path):
    big = tmp_path / "big.log"
    big.write_bytes(b"x" * 200_000)
    text = prompt_to_text([{"type": "resource_link", "uri": big.as_uri(), "name": "big.log"}])
    assert text.startswith("[Referenced file:") and len(text) < 500


def test_session_start_hook_context_is_added_once_and_not_replayed(tmp_path):
    def client(h):
        sid = h.new_session()
        h.result_of(h.prompt(sid, "hi"))
        return sid

    state = {}

    class Hooked(FakeAgent):
        def _fire_hook(self, event, payload):
            return SimpleNamespace(context="rules here") if event == "SessionStart" else None

    def first(h):
        h.server.agent_factory = lambda cwd, mcp: h.agents.append(Hooked()) or h.agents[-1]
        state["sid"] = client(h)
        assert h.agents[0].history[0]["content"].startswith("[SessionStart hook context]")

    run(tmp_path, first)

    def second(h):
        h.server.agent_factory = lambda cwd, mcp: h.agents.append(Hooked()) or h.agents[-1]
        h.call("session/load", {"sessionId": state["sid"], "cwd": str(tmp_path), "mcpServers": []})
        history = h.agents[0].history
        assert sum(str(m["content"]).startswith("[SessionStart hook context]") for m in history) == 1
        assert [u["content"]["text"] for u in h.updates("user_message_chunk")] == ["hi"]

    run(tmp_path, second)
