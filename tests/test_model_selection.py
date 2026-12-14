"""Tests for explicit model selection.

Pins the rule that makes model switching work: naming a model must make that
model answer. Under hybrid/relay routing ``_route_model`` never consults
``model_name``, so a bare assignment silently leaves the configured
fast_model answering every turn - which is exactly the bug this covers.
"""

import pytest

from models import ModelClient


def make_client(**kwargs):
    """A ModelClient with no environment dependence for the asserted fields."""
    defaults = dict(model_name="a:one", routing_mode="single")
    defaults.update(kwargs)
    return ModelClient(**defaults)


class TestSelectModel:
    def test_sets_model_name(self):
        client = make_client()
        client.select_model("b:two")
        assert client.model_name == "b:two"

    @pytest.mark.parametrize("mode", ["hybrid", "relay", "HYBRID", " Relay "])
    def test_collapses_routing_to_single(self, mode):
        """Naming one model must not leave a router that ignores it."""
        client = make_client(routing_mode=mode, fast_model="f:fast",
                             reasoning_model="r:reason")
        client.select_model("b:two")
        assert client.routing_mode == "single"

    def test_preserves_an_already_single_mode(self):
        client = make_client(routing_mode="single")
        client.select_model("b:two")
        assert client.routing_mode == "single"

    @pytest.mark.parametrize("empty", ["", "   ", "\n", None])
    def test_ignores_empty_selection(self, empty):
        """A blank value must not wipe a working config."""
        client = make_client(routing_mode="hybrid", fast_model="f:fast")
        client.select_model(empty)
        assert client.model_name == "a:one"
        assert client.routing_mode == "hybrid"

    def test_refreshes_last_routed_model(self):
        """routing_context()/status report last_routed_model; it must not lie."""
        client = make_client(routing_mode="hybrid", fast_model="f:fast")
        client.select_model("b:two")
        assert client.last_routed_model == "b:two"

    def test_strips_surrounding_whitespace(self):
        client = make_client()
        client.select_model("  b:two  ")
        assert client.model_name == "b:two"

    def test_selected_model_is_the_one_that_routes(self):
        """End state: after selecting, routing resolves to the chosen model."""
        client = make_client(routing_mode="relay", fast_model="f:fast",
                             reasoning_model="r:reason")
        client.select_model("b:two")
        assert client._route_model([{"role": "user", "content": "hello"}]) == "b:two"


class TestRouteModel:
    def test_single_mode_returns_model_name(self):
        client = make_client(model_name="a:one", routing_mode="single")
        assert client._route_model([{"role": "user", "content": "hi"}]) == "a:one"

    def test_single_mode_records_last_routed(self):
        client = make_client(model_name="a:one", routing_mode="single")
        client._route_model([{"role": "user", "content": "hi"}])
        assert client.last_routed_model == "a:one"

    @pytest.mark.parametrize("mode", ["hybrid", "relay"])
    def test_routing_with_nothing_to_route_between_falls_back(self, mode):
        """Neither fast nor reasoning set: model_name is the only model there
        is, so routing must not hand a backend an empty name."""
        client = make_client(model_name="a:one", routing_mode=mode,
                             fast_model="", reasoning_model="")
        assert client._route_model([{"role": "user", "content": "hi"}]) == "a:one"

    def test_complex_prompt_prefers_reasoning_model(self):
        client = make_client(routing_mode="hybrid", fast_model="f:fast",
                             reasoning_model="r:reason")
        result = client._route_model([
            {"role": "user", "content": "analyze and debug this architecture"}
        ])
        assert result == "r:reason"

    def test_simple_prompt_prefers_fast_model(self):
        client = make_client(routing_mode="hybrid", fast_model="f:fast",
                             reasoning_model="r:reason")
        assert client._route_model([{"role": "user", "content": "hi"}]) == "f:fast"


class TestMissingOllamaModelFallback:
    """A deleted Ollama model (e.g. named by a restored session) must not 404."""

    def resolve(self, monkeypatch, name, installed):
        import models
        monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: installed)
        return models._OllamaBackend(model_name=name)._resolve_model_name()

    def test_deleted_model_falls_back_to_installed_chat_model(self, monkeypatch):
        installed = ["nomic-embed-text:latest", "thirdeyeai/deepseek:latest"]
        assert self.resolve(monkeypatch, "treyleo16/claude-mythos-5-1:latest", installed) == "thirdeyeai/deepseek:latest"

    def test_installed_model_is_kept(self, monkeypatch):
        installed = ["a/one:latest", "b/two:latest"]
        assert self.resolve(monkeypatch, "b/two", installed) == "b/two:latest"

    def test_only_embedding_models_keeps_name(self, monkeypatch):
        assert self.resolve(monkeypatch, "gone:latest", ["nomic-embed-text:latest"]) == "gone:latest"

class TestEnsureInstalled:
    """The client's own model_name (status bar, saved session) follows the fallback."""

    def test_switches_name_to_installed_model(self, monkeypatch):
        import models
        monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: ["x/real:latest"])
        client = make_client(model_name="y/deleted:latest")
        client.ensure_installed()
        assert client.model_name == "x/real:latest"

    def test_leaves_hosted_models_alone(self, monkeypatch):
        import models
        monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: ["x/real:latest"])
        client = make_client(model_name="groq:llama-3.3-70b-versatile")
        client.ensure_installed()
        assert client.model_name == "groq:llama-3.3-70b-versatile"

    def test_select_model_switches_away_from_deleted_model(self, monkeypatch):
        # Every client (CLI, web UI, ACP, daemon) restores sessions and switches models via select_model.
        import models
        monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: ["x/real:latest"])
        client = make_client(routing_mode="relay", fast_model="f:fast")
        client.select_model("y/deleted:latest")
        assert (client.model_name, client.routing_mode, client.last_routed_model) == ("x/real:latest", "single", "x/real:latest")