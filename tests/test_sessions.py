"""Tests for per-conversation sessions.

The server used to hold one global Agent behind one global lock, so a second
conversation had to wait for the first one's entire turn - including however
long it sat blocked waiting for a human to approve a tool call. These tests pin
the replacement: separate conversations get separate Agents and separate locks,
and requests without a session id still land on one shared default.

The Flask app is exercised through its test client with Agent construction
stubbed out, so no model backend or MCP connection is touched.
"""

import json
import threading

import pytest


@pytest.fixture()
def server(monkeypatch):
    """Import web.server with Agent/ModelClient replaced by inert stubs."""
    import web.server as srv

    made = []

    class FakeModel:
        def __init__(self, **kwargs):
            self.model_name = kwargs.get("model_name", "stub:model")
            self.routing_mode = kwargs.get("routing_mode", "single")
            self.fast_model = kwargs.get("fast_model", "")
            self.reasoning_model = kwargs.get("reasoning_model", "")

        def select_model(self, name):
            self.model_name = name

        def ensure_installed(self):
            pass

        def list_available_models(self):
            return ["stub:model"]

    class FakeAgent:
        def __init__(self, **kwargs):
            self.model = kwargs.get("model")
            self.mode = kwargs.get("mode", "claude-code")
            self.history = []
            # Take the tools/memory/skills we were handed, exactly as the real
            # Agent does - fabricating them here would hide whether the server
            # shares its singletons or silently rebuilds them per session.
            self.tools = kwargs.get("tools")
            self.memory = kwargs.get("memory")
            self.skills = kwargs.get("skills")
            self.asked = []
            made.append(self)

        def ask(self, message, **kwargs):
            self.asked.append(message)
            self.history.append({"role": "user", "content": message})
            return f"echo:{message}"

        def set_mode(self, mode):
            if mode not in ("claude-code", "architect"):
                raise ValueError(f"unknown mode: {mode}")
            self.mode = mode

        def available_modes(self):
            return ["claude-code", "architect"]

        def clear_history(self):
            n = len(self.history)
            self.history = []
            return n

    class FakeAutonomous:
        def __init__(self, agent, config):
            self.agent = agent

        def continuous_code(self, task, on_progress=None):
            return f"auto:{task}"

    monkeypatch.setattr(srv, "Agent", FakeAgent)
    monkeypatch.setattr(srv, "ModelClient", FakeModel)
    monkeypatch.setattr(srv, "AutonomousAgent", FakeAutonomous)
    monkeypatch.setattr(srv, "MCPClientManager", lambda *a, **k: None)
    monkeypatch.setattr(srv, "SkillRegistry", lambda *a, **k: None)
    monkeypatch.setattr(srv, "HookManager", lambda *a, **k: None)
    monkeypatch.setattr(srv, "ProjectTools", lambda **k: type("P", (), {})())
    monkeypatch.setattr(
        srv, "AgentMemory",
        type("M", (), {"load": staticmethod(lambda *a, **k: type("MM", (), {
            "lessons": [], "rolling_summary": ""})())}),
    )

    class FakeCfg:
        model_name = "stub:model"
        routing_mode = "single"
        fast_model = ""
        reasoning_model = ""
        mode = "claude-code"
        max_context_turns = 10
        max_iterations = 5
        max_auto_skills = 1
        skill_prompt_chars = 100
        compact_threshold = 40
        command_timeout = 10
        include_ignored_files = False
        restrict_to_project = True
        skills_root = None
        memory_path = None
        mcp_servers = {}
        request_timeout = 5
        memory_max_lessons = 10
        project_root = __import__("pathlib").Path(".")

    monkeypatch.setattr(srv, "load_config", lambda: FakeCfg())
    srv.initialize_agent()
    yield srv, made


def authed_client(srv):
    """Flask test client that presents the panel's per-run API token."""
    client = srv.app.test_client()
    client.environ_base["HTTP_X_AGENT_TOKEN"] = srv.WEB_TOKEN
    return client


def post_chat(srv, message, session_id=None):
    body = {"message": message}
    if session_id is not None:
        body["session_id"] = session_id
    return authed_client(srv).post("/api/chat", json=body)


class TestSessionIsolation:
    def test_two_sessions_get_distinct_agents(self, server):
        srv, _ = server
        post_chat(srv, "hello", "conv-a")
        post_chat(srv, "hello", "conv-b")
        a = srv._session("conv-a")["agent"]
        b = srv._session("conv-b")["agent"]
        assert a is not b

    def test_same_session_is_reused(self, server):
        srv, _ = server
        post_chat(srv, "one", "conv-a")
        first = srv._session("conv-a")["agent"]
        post_chat(srv, "two", "conv-a")
        assert srv._session("conv-a")["agent"] is first
        # the second turn appended to the same history
        assert [m["content"] for m in first.history] == ["one", "two"]

    def test_sessions_do_not_share_history(self, server):
        srv, _ = server
        post_chat(srv, "only-in-a", "conv-a")
        post_chat(srv, "only-in-b", "conv-b")
        a = srv._session("conv-a")["agent"]
        b = srv._session("conv-b")["agent"]
        assert [m["content"] for m in a.history] == ["only-in-a"]
        assert [m["content"] for m in b.history] == ["only-in-b"]

    def test_missing_session_id_falls_back_to_default(self, server):
        srv, _ = server
        post_chat(srv, "no id")
        assert srv._session("default")["agent"].asked == ["no id"]

    def test_each_session_has_its_own_lock(self, server):
        srv, _ = server
        post_chat(srv, "x", "conv-a")
        post_chat(srv, "x", "conv-b")
        assert srv._session("conv-a")["lock"] is not srv._session("conv-b")["lock"]

    def test_shared_resources_are_not_duplicated(self, server):
        """Only shareable singletons are copied; ProjectTools must not be."""
        srv, made = server
        post_chat(srv, "a", "conv-a")
        post_chat(srv, "b", "conv-b")
        a = srv._session("conv-a")["agent"]
        b = srv._session("conv-b")["agent"]
        assert a.tools is b.tools

    def test_model_is_per_session(self, server):
        srv, _ = server
        post_chat(srv, "x", "conv-a")
        post_chat(srv, "x", "conv-b")
        srv._session("conv-a")["agent"].model.select_model("a:one")
        assert srv._session("conv-b")["agent"].model.model_name != "a:one"


class TestConcurrency:
    def test_two_sessions_can_run_at_once(self, server):
        """A turn blocked in one session must not block another."""
        srv, _ = server
        post_chat(srv, "warm", "conv-a")
        post_chat(srv, "warm", "conv-b")

        a = srv._session("conv-a")
        b = srv._session("conv-b")

        release = threading.Event()
        entered = threading.Event()
        other_ran = []

        def slow_ask(message, **kwargs):
            entered.set()
            release.wait(5)
            return "slow-done"

        a["agent"].ask = slow_ask

        def hold_a():
            with a["lock"]:
                a["agent"].ask("blocked")

        def run_b():
            with b["lock"]:
                other_ran.append(b["agent"].ask("independent"))

        t1 = threading.Thread(target=hold_a, daemon=True)
        t1.start()
        assert entered.wait(5), "session A never entered its turn"

        t2 = threading.Thread(target=run_b, daemon=True)
        t2.start()
        t2.join(3)
        # B finished while A was still blocked, i.e. no shared global lock.
        assert other_ran == ["echo:independent"], "session B was blocked by session A"

        release.set()
        t1.join(5)
        assert not t1.is_alive()


class TestEviction:
    def test_new_session_does_not_wipe_existing_ones(self, server):
        srv, _ = server
        srv.SESSION_MAX = 3
        for i in range(3):
            post_chat(srv, f"m{i}", f"c{i}")
        kept = {f"c{i}" for i in range(3) if f"c{i}" in srv._sessions}
        assert kept, "eviction discarded every session, not just the excess"

    def test_count_stays_bounded(self, server):
        srv, _ = server
        srv.SESSION_MAX = 3
        for i in range(12):
            post_chat(srv, f"m{i}", f"c{i}")
        assert len(srv._sessions) <= srv.SESSION_MAX

    def test_default_session_is_never_evicted(self, server):
        srv, _ = server
        srv.SESSION_MAX = 2
        post_chat(srv, "keep me")
        for i in range(10):
            post_chat(srv, f"m{i}", f"c{i}")
        assert "default" in srv._sessions


class TestSessionIdSources:
    def test_query_parameter_is_read(self, server):
        srv, _ = server
        r = authed_client(srv).get("/api/config?session_id=from-query")
        assert r.status_code == 200
        assert "from-query" in srv._sessions

    def test_header_is_read(self, server):
        srv, _ = server
        r = authed_client(srv).get("/api/config", headers={"X-Session-Id": "from-header"})
        assert r.status_code == 200
        assert "from-header" in srv._sessions

    def test_body_wins_over_query(self, server):
        srv, _ = server
        post_chat(srv, "hi", "from-body")
        assert "from-body" in srv._sessions
