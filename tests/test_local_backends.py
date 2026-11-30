"""Tests for the local llama.cpp and Strata backends.

Both are OpenAI-compatible servers the user runs themselves, usually with no
API key. These pin the routing prefixes, the keyless request path, and that
hosted backends still refuse to send anonymous requests.
"""

from unittest.mock import MagicMock, patch

import pytest

import models
from models import (
    ModelClient,
    _GroqBackend,
    _LlamaCppBackend,
    _StrataBackend,
    _list_local_server_models,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("LLAMACPP_BASE_URL", "LLAMACPP_API_KEY", "STRATA_BASE_URL", "STRATA_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def fake_response(json_body, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_body
    resp.raise_for_status.return_value = None
    return resp


COMPLETION = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}


class TestRouting:
    @pytest.mark.parametrize("name", ["llamacpp:qwen", "llama.cpp:qwen", "llama-cpp:qwen", "LlamaCpp:qwen"])
    def test_llamacpp_prefixes(self, name):
        backend = ModelClient(model_name=name)._get_backend()
        assert isinstance(backend, _LlamaCppBackend)
        assert backend.model_name == "qwen"

    def test_strata_prefix(self):
        backend = ModelClient(model_name="strata:qwen3.8-flash-next")._get_backend()
        assert isinstance(backend, _StrataBackend)
        assert backend.model_name == "qwen3.8-flash-next"

    @pytest.mark.parametrize("name", ["llamacpp:", "strata:"])
    def test_empty_model_id_gets_placeholder(self, name):
        assert ModelClient(model_name=name)._get_backend().model_name == "local"

    def test_ollama_llama_models_untouched(self):
        backend = ModelClient(model_name="llama3.1:8b")._get_backend()
        assert isinstance(backend, models._OllamaBackend)

    def test_base_url_env_override(self, monkeypatch):
        monkeypatch.setenv("LLAMACPP_BASE_URL", "http://127.0.0.1:9000/v1")
        monkeypatch.setenv("STRATA_BASE_URL", "http://127.0.0.1:9001/v1")
        assert ModelClient(model_name="llamacpp:x")._get_backend().base_url == "http://127.0.0.1:9000/v1"
        assert ModelClient(model_name="strata:x")._get_backend().base_url == "http://127.0.0.1:9001/v1"

    def test_default_url(self):
        backend = ModelClient(model_name="strata:x")._get_backend()
        assert backend._chat_endpoint() == "http://127.0.0.1:8080/v1/chat/completions"


class TestKeylessChat:
    @pytest.mark.parametrize("backend_cls", [_LlamaCppBackend, _StrataBackend])
    def test_sends_without_key_and_without_auth_header(self, backend_cls):
        with patch.object(models.requests, "post", return_value=fake_response(COMPLETION)) as post:
            result = backend_cls(model_name="m").chat([{"role": "user", "content": "hello"}])
        assert result["content"] == "hi"
        headers = post.call_args.kwargs["headers"]
        assert "Authorization" not in headers

    def test_key_sent_as_bearer_when_set(self, monkeypatch):
        monkeypatch.setenv("STRATA_API_KEY", "secret")
        with patch.object(models.requests, "post", return_value=fake_response(COMPLETION)) as post:
            _StrataBackend(model_name="m").chat([{"role": "user", "content": "hello"}])
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer secret"

    def test_hosted_backend_still_requires_key(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with patch.object(models.requests, "post") as post:
            result = _GroqBackend(model_name="m").chat([{"role": "user", "content": "hello"}])
        post.assert_not_called()
        assert "No API key" in result["content"]

    def test_vision_works_keyless(self):
        client = ModelClient(model_name="llamacpp:vlm")
        backend = client._get_backend()
        with patch.object(models.requests, "post", return_value=fake_response(COMPLETION)) as post:
            text = client._describe_chat_completions_images(backend, ["AAAA"], "what?", "", "image/png")
        assert text == "hi"
        assert "Authorization" not in post.call_args.kwargs["headers"]


class TestModelListing:
    def test_lists_prefixed_ids(self):
        body = {"data": [{"id": "qwen.gguf"}, {"id": ""}, "junk"]}
        with patch.object(models.requests, "get", return_value=fake_response(body)):
            assert _list_local_server_models(_LlamaCppBackend(model_name="list"), "llamacpp:") == [
                "llamacpp:qwen.gguf"
            ]

    def test_server_down_returns_empty(self):
        with patch.object(models.requests, "get", side_effect=ConnectionError("refused")):
            assert _list_local_server_models(_StrataBackend(model_name="list"), "strata:") == []

    def test_non_200_returns_empty(self):
        with patch.object(models.requests, "get", return_value=fake_response({}, status=404)):
            assert _list_local_server_models(_StrataBackend(model_name="list"), "strata:") == []
