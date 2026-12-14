"""A model deleted from Ollama must not keep failing every turn.

When Ollama reports "model not found", ModelClient switches to a model that
still exists, retries the same request, and rewrites every setting that named
the deleted model so later turns (and saved sessions) never try it again.
"""

import pytest

import models
from models import ModelClient

GONE = "treyleo16/claude-mythos-5-1:latest"
KEPT = "thirdeyeai/DeepSeek-R1-Distill-Qwen-7B-uncensored:latest"
OTHER = "llama3.1:8b"


@pytest.fixture
def ollama(monkeypatch):
    """Fake local Ollama: `installed` is mutable, `calls` records each model asked."""
    state = {"installed": [KEPT], "calls": []}

    def installed_models(self):
        return list(state["installed"])

    def chat(self, messages, tools=None, on_delta=None, on_tool_call_ready=None):
        state["calls"].append(self.model_name)
        if self.model_name not in state["installed"]:
            return {
                "role": "assistant",
                "content": f"[Ollama error] 404 Client Error: Not Found\n"
                           f"Backend response: {{\"error\":\"model '{self.model_name}' not found\"}}",
            }
        return {"role": "assistant", "content": f"from {self.model_name}"}

    monkeypatch.setattr(models._OllamaBackend, "_installed_models", installed_models)
    monkeypatch.setattr(models._OllamaBackend, "chat", chat)
    return state


MSGS = [{"role": "user", "content": "hi"}]


def test_single_mode_switches_and_retries(ollama):
    client = ModelClient(model_name=GONE)
    reply = client.chat(MSGS)
    assert reply["content"] == f"from {KEPT}"
    assert client.model_name == KEPT
    assert ollama["calls"] == [GONE, KEPT]


def test_later_turns_skip_the_deleted_model(ollama):
    client = ModelClient(model_name=GONE)
    client.chat(MSGS)
    ollama["calls"].clear()
    client.chat(MSGS)
    assert ollama["calls"] == [KEPT]


def test_model_deleted_mid_session(ollama):
    ollama["installed"] = [GONE, KEPT]
    client = ModelClient(model_name=GONE)
    assert client.chat(MSGS)["content"] == f"from {GONE}"
    ollama["installed"] = [KEPT]
    assert client.chat(MSGS)["content"] == f"from {KEPT}"


def test_notice_is_reported_once(ollama):
    client = ModelClient(model_name=GONE)
    client.chat(MSGS)
    notices = client.pop_model_switch_notices()
    assert len(notices) == 1 and GONE in notices[0] and KEPT in notices[0]
    assert client.pop_model_switch_notices() == []


@pytest.mark.parametrize("mode", ["hybrid", "relay"])
def test_routed_fast_model_is_replaced(ollama, mode):
    client = ModelClient(model_name="commandcode:x", routing_mode=mode,
                         fast_model=GONE, reasoning_model="commandcode:y")
    reply = client.chat_stream(MSGS, on_delta=lambda _: None)
    assert reply["content"] == f"from {KEPT}"
    assert client.fast_model == KEPT
    assert client.model_name == "commandcode:x"


def test_prefers_another_configured_local_model(ollama):
    ollama["installed"] = [KEPT, OTHER]
    client = ModelClient(model_name=OTHER, routing_mode="hybrid",
                         fast_model=GONE, reasoning_model="commandcode:y")
    client.chat(MSGS)
    assert client.fast_model == OTHER


def test_every_slot_naming_the_deleted_model_is_rewritten(ollama):
    client = ModelClient(model_name=GONE, routing_mode="hybrid",
                         fast_model=GONE, reasoning_model="commandcode:y")
    client.chat(MSGS)
    assert client.model_name == KEPT and client.fast_model == KEPT


def test_nothing_installed_keeps_the_original_error(ollama):
    ollama["installed"] = []
    client = ModelClient(model_name=GONE)
    reply = client.chat(MSGS)
    assert "not found" in reply["content"]
    assert client.model_name == GONE
    assert client.pop_model_switch_notices() == []
