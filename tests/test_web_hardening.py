"""Web panel hardening: loopback bind, API token, Host guard, CORS, permission_mode."""

import pytest

import web.server as srv


@pytest.fixture(autouse=True)
def default_host(monkeypatch):
    """Other tests leave a stub cfg behind; start each test from loopback."""
    monkeypatch.setattr(srv, "cfg", None)


@pytest.fixture
def client():
    return srv.app.test_client()


def cfg_with(**attrs):
    """Minimal stand-in for Config; /api/health reads model_name."""
    return type("C", (), {"model_name": "stub:model", **attrs})()


def with_token(headers=None):
    merged = {srv.TOKEN_HEADER: srv.WEB_TOKEN}
    merged.update(headers or {})
    return merged


class TestToken:
    def test_token_is_random_and_long(self):
        assert len(srv.WEB_TOKEN) >= 32

    def test_api_without_token_is_401(self, client):
        assert client.get("/api/health").status_code == 401

    def test_every_api_route_is_guarded(self, client):
        paths = sorted(
            rule.rule for rule in srv.app.url_map.iter_rules()
            if rule.rule.startswith("/api/") and "<" not in rule.rule
        )
        assert paths, "no /api routes found"
        for path in paths:
            assert client.open(path, method="POST").status_code == 401, path
            assert client.get(path).status_code in (401, 405), path

    def test_wrong_token_is_401(self, client):
        r = client.get("/api/health", headers={srv.TOKEN_HEADER: "nope"})
        assert r.status_code == 401

    def test_header_token_works(self, client):
        assert client.get("/api/health", headers=with_token()).status_code == 200

    def test_bearer_token_works(self, client):
        r = client.get("/api/health", headers={"Authorization": f"Bearer {srv.WEB_TOKEN}"})
        assert r.status_code == 200

    def test_cookie_token_works(self, client):
        client.set_cookie(srv.TOKEN_COOKIE, srv.WEB_TOKEN)
        assert client.get("/api/health").status_code == 200

    def test_startup_url_sets_cookie_and_hides_token(self, client):
        r = client.get(f"/?token={srv.WEB_TOKEN}")
        assert r.status_code == 302
        assert r.headers["Location"].endswith("/")
        assert "token=" not in r.headers["Location"]
        cookie = r.headers["Set-Cookie"]
        assert f"{srv.TOKEN_COOKIE}={srv.WEB_TOKEN}" in cookie
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert client.get("/api/health").status_code == 200

    def test_wrong_token_in_url_sets_no_cookie(self, client):
        r = client.get("/?token=wrong")
        assert "Set-Cookie" not in r.headers

    def test_error_body_is_json(self, client):
        assert "token" in client.get("/api/health").get_json()["error"].lower()


class TestHostGuard:
    @pytest.mark.parametrize(
        "host", ["localhost:5000", "127.0.0.1:5000", "LOCALHOST", "[::1]:5000", "127.0.0.1"]
    )
    def test_loopback_hosts_pass(self, client, host):
        assert client.get("/api/health", headers=with_token({"Host": host})).status_code == 200

    @pytest.mark.parametrize(
        "host",
        ["evil.example", "evil.example:5000", "localhost.evil.example", "127.0.0.1.evil.example", "10.0.0.5"],
    )
    def test_other_hosts_are_rejected_even_with_a_valid_token(self, client, host):
        r = client.get("/api/health", headers=with_token({"Host": host}))
        assert r.status_code == 403

    def test_static_pages_are_guarded_too(self, client):
        assert client.get("/", headers={"Host": "evil.example"}).status_code == 403

    def test_configured_host_is_allowed(self, monkeypatch, client):
        monkeypatch.setattr(srv, "cfg", cfg_with(web_host="192.168.1.20"))
        assert client.get("/api/health", headers=with_token({"Host": "192.168.1.20:5000"})).status_code == 200
        assert client.get("/api/health", headers=with_token({"Host": "evil.example"})).status_code == 403

    def test_wildcard_bind_skips_host_check_but_not_token(self, monkeypatch, client):
        monkeypatch.setattr(srv, "cfg", cfg_with(web_host="0.0.0.0"))
        assert client.get("/api/health", headers={"Host": "anything.lan"}).status_code == 401
        assert client.get("/api/health", headers=with_token({"Host": "anything.lan"})).status_code == 200


class TestCors:
    def test_own_origin_is_allowed(self, client):
        origin = f"http://localhost:{srv.PORT}"
        r = client.get("/api/health", headers=with_token({"Origin": origin}))
        assert r.headers.get("Access-Control-Allow-Origin") == origin

    def test_foreign_origin_gets_no_cors_headers(self, client):
        r = client.get("/api/health", headers=with_token({"Origin": "https://evil.example"}))
        assert "Access-Control-Allow-Origin" not in r.headers

    def test_wildcard_is_never_sent(self, client):
        r = client.get("/api/health", headers=with_token({"Origin": "https://evil.example"}))
        assert r.headers.get("Access-Control-Allow-Origin") != "*"

    def test_preflight_from_foreign_origin_is_not_granted(self, client):
        r = client.options(
            "/api/chat",
            headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
        )
        assert "Access-Control-Allow-Origin" not in r.headers


class TestBindDefault:
    def test_default_host_is_loopback(self):
        from config import Config

        assert Config().web_host == "127.0.0.1"

    def test_configured_host_helper_defaults_to_loopback(self):
        assert srv._configured_host() == "127.0.0.1"


class TestPermissionMode:
    @pytest.fixture
    def fake_agents(self, monkeypatch):
        class Fake:
            plan_mode = False
            require_approval = False

        monkeypatch.setattr(srv, "_build_agent", lambda: Fake())
        return Fake

    @pytest.mark.parametrize(
        "mode, plan, approval",
        [("plan", True, False), ("default", False, True), ("accept-edits", False, False)],
    )
    def test_mode_maps_onto_agent_flags(self, monkeypatch, fake_agents, mode, plan, approval):
        monkeypatch.setattr(srv, "cfg", type("C", (), {"permission_mode": mode})())
        built = srv._new_agent()
        assert (built.plan_mode, built.require_approval) == (plan, approval)
