"""First-run help: say how to get a model when the configured Ollama one cannot answer."""

import models
from models import ModelClient, startup_model_hint


def _unreachable(self):
    raise ConnectionError("refused")


def test_ollama_down_explains_both_routes(monkeypatch):
    monkeypatch.setattr(models._OllamaBackend, "_installed_models", _unreachable)
    hint = startup_model_hint(ModelClient(model_name="qwen3:8b"))
    assert "not reachable" in hint
    assert "ollama pull qwen3:8b" in hint and "DEEPSEEK_API_KEY" in hint


def test_no_chat_model_installed(monkeypatch):
    monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: ["nomic-embed-text:latest"])
    assert "no chat model" in startup_model_hint(ModelClient(model_name="qwen3:8b"))


def test_silent_when_a_chat_model_is_installed(monkeypatch):
    monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: ["llama3:latest"])
    assert startup_model_hint(ModelClient(model_name="qwen3:8b")) is None


def test_silent_for_hosted_models(monkeypatch):
    monkeypatch.setattr(models._OllamaBackend, "_installed_models", _unreachable)
    assert startup_model_hint(ModelClient(model_name="deepseek:deepseek-chat")) is None
