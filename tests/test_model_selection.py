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
