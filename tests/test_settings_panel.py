"""/config: settings panel keys, value parsing, and config.yaml write-back."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from settings_panel import (
    Setting,
    apply_change,
    find_setting,
    format_value,
    next_choice,
    parse_value,
    save_config_value,
)

YAML = (
    "# My agent config\n"
    'model_name: "llama3"   # default model\n'
    "max_iterations: 20     # old autonomous value\n"
    "reasoning_enabled: true\n"
    "mcp_servers:\n"
    "  filesystem:\n"
    "    command: npx\n"
    "max_iterations: 1000\n"
)


@pytest.fixture
def cfg_file(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(YAML, encoding="utf-8")
    return path


def make_settings(state):
    return [
        Setting("reasoning_enabled", "Thinking", "bool", "think", get=lambda: state["think"],
                apply=lambda v: state.__setitem__("think", v)),
        Setting("routing_mode", "Model routing", "choice", "route", get=lambda: state["route"],
                apply=lambda v: state.__setitem__("route", v), choices=lambda: ("single", "hybrid", "relay")),
        Setting("max_iterations", "Max tool iterations", "int", "rounds", get=lambda: state["iters"],
                apply=lambda v: state.__setitem__("iters", v), minimum=1),
        Setting("model_name", "Model", "text", "model", get=lambda: state["model"],
                apply=lambda v: state.__setitem__("model", v)),
        Setting("restrict_to_project", "Restrict to project", "bool", "restart one",
                get=lambda: state["restrict"]),
    ]


@pytest.fixture
def state():
    return {"think": True, "route": "single", "iters": 20, "model": "llama3", "restrict": False}


# -- values -----------------------------------------------------------------

def test_parse_value_per_kind(state):
    s = {x.key: x for x in make_settings(state)}
    assert parse_value(s["reasoning_enabled"], "off") is False
    assert parse_value(s["reasoning_enabled"], " YES ") is True
    assert parse_value(s["routing_mode"], "Relay") == "relay"
    assert parse_value(s["max_iterations"], "42") == 42
    assert parse_value(s["model_name"], '"qwen3:8b"') == "qwen3:8b"
    with pytest.raises(ValueError, match="true or false"):
        parse_value(s["reasoning_enabled"], "maybe")
    with pytest.raises(ValueError, match="one of: single, hybrid, relay"):
        parse_value(s["routing_mode"], "fast")
    with pytest.raises(ValueError, match="at least 1"):
        parse_value(s["max_iterations"], "0")
    with pytest.raises(ValueError, match="whole number"):
        parse_value(s["max_iterations"], "1.5")


def test_next_choice_and_format(state):
    s = {x.key: x for x in make_settings(state)}
    assert next_choice(s["reasoning_enabled"]) is False
    assert next_choice(s["routing_mode"]) == "hybrid"
    state["route"] = "relay"
    assert next_choice(s["routing_mode"]) == "single"  # wraps
    assert format_value(s["model_name"], "") == "(not set)"
    assert format_value(s["reasoning_enabled"], False) == "false"


def test_find_setting_by_key_or_label(state):
    settings = make_settings(state)
    assert find_setting(settings, "MAX_ITERATIONS").key == "max_iterations"
    assert find_setting(settings, "thinking").key == "reasoning_enabled"
    assert find_setting(settings, "nope") is None


# -- config.yaml write-back ---------------------------------------------------

def test_save_keeps_comments_and_replaces_the_effective_duplicate(cfg_file):
    save_config_value(cfg_file, "max_iterations", 77)
    text = cfg_file.read_text(encoding="utf-8")
    assert "max_iterations: 20     # old autonomous value" in text  # untouched
    assert text.rstrip().endswith("max_iterations: 77")
    assert "# My agent config" in text and "    command: npx" in text
    assert yaml.safe_load(text)["max_iterations"] == 77


def test_save_keeps_trailing_comment_and_quotes_strings(cfg_file):
    save_config_value(cfg_file, "model_name", "commandcode:deepseek/deepseek-v4-pro")
    text = cfg_file.read_text(encoding="utf-8")
    assert 'model_name: "commandcode:deepseek/deepseek-v4-pro"   # default model' in text
    assert yaml.safe_load(text)["model_name"] == "commandcode:deepseek/deepseek-v4-pro"


def test_save_appends_missing_key_and_keeps_crlf(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes(b"mode: \"coder\"\r\nrouting_mode: single\r\n")
    save_config_value(path, "typing_cps", 300)
    save_config_value(path, "reasoning_enabled", False)
    raw = path.read_bytes()
    assert b"\r\ntyping_cps: 300\r\nreasoning_enabled: false\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")
    data = yaml.safe_load(raw)
    assert data == {"mode": "coder", "routing_mode": "single", "typing_cps": 300, "reasoning_enabled": False}


def test_rejected_value_is_neither_applied_nor_saved(cfg_file):
    def refuse(value):
        raise ValueError("Unknown mode: wizard")

    setting = Setting("mode", "Agent mode", "text", "", get=lambda: "coder", apply=refuse)
    before = cfg_file.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="wizard"):
        apply_change(setting, "wizard", cfg_file)
    assert cfg_file.read_text(encoding="utf-8") == before


def test_apply_change_status_lines(cfg_file, state, monkeypatch):
    s = {x.key: x for x in make_settings(state)}
    line = apply_change(s["max_iterations"], 5, cfg_file)
    assert state["iters"] == 5 and "saved to config.yaml" in line
    line = apply_change(s["restrict_to_project"], True, cfg_file)
    assert "restart to apply" in line and state["restrict"] is False
    assert yaml.safe_load(cfg_file.read_text(encoding="utf-8"))["restrict_to_project"] is True
    monkeypatch.setenv("AI_AGENT_MODEL", "x")
    s["model_name"].env = "AI_AGENT_MODEL"
    assert "$AI_AGENT_MODEL overrides it" in apply_change(s["model_name"], "qwen3", cfg_file)


def test_new_config_keys_load(tmp_path, monkeypatch):
    from config import load_config

    for name in ("AI_AGENT_PERMISSION_MODE", "AI_AGENT_TYPING", "AI_AGENT_TYPING_CPS", "AI_AGENT_AUTO_SKILLS"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "config.yaml"
    path.write_text("permission_mode: plan\ntyping_animation: false\ntyping_cps: 400\nauto_use_skills: false\n")
    cfg = load_config(config_path=path, project_root=tmp_path)
    assert (cfg.permission_mode, cfg.typing_animation, cfg.typing_cps, cfg.auto_use_skills) == (
        "plan", False, 400, False
    )
    assert cfg.config_path == path.resolve()
    path.write_text("permission_mode: yolo\n")
    assert load_config(config_path=path, project_root=tmp_path).permission_mode == "accept-edits"


# -- the interactive panel ----------------------------------------------------

pytest.importorskip("prompt_toolkit")
from prompt_toolkit.input import create_pipe_input  # noqa: E402
from prompt_toolkit.output import DummyOutput  # noqa: E402

from settings_panel import SettingsPanel  # noqa: E402

DOWN = "\x1b[B"


def run_panel(settings, cfg_file, keys):
    with create_pipe_input() as pipe:
        panel = SettingsPanel(settings, cfg_file, input=pipe, output=DummyOutput())
        # Sent after the app starts: a lone Esc must not merge with what follows.
        threading.Timer(0.2, pipe.send_text, [keys]).start()
        return panel, panel.run()


def test_space_toggles_and_cycles_then_enter_closes(cfg_file, state):
    # Space on Thinking; j, Space twice on Model routing; Enter closes.
    _, changes = run_panel(make_settings(state), cfg_file, " j  \r")
    assert state["think"] is False and state["route"] == "relay"
    assert len(changes) == 3
    data = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    assert data["reasoning_enabled"] is False and data["routing_mode"] == "relay"


def test_space_on_number_opens_editor(cfg_file, state):
    # Down twice (arrow + Ctrl+N) to max_iterations, Space edits, replace text, Enter saves, q closes.
    keys = DOWN + "\x0e" + " " + "\x08" * 5 + "64\r" + "q"
    _, changes = run_panel(make_settings(state), cfg_file, keys)
    assert state["iters"] == 64
    assert changes and "Max tool iterations → 64" in changes[0]


def test_invalid_edit_keeps_editor_open(cfg_file, state):
    keys = "jj " + "\x08" * 5 + "0\r" + "\x03" + "q"  # bad value, Ctrl+C cancels edit, q closes
    panel, changes = run_panel(make_settings(state), cfg_file, keys)
    assert changes == [] and state["iters"] == 20


def test_search_then_edit_match(cfg_file, state):
    keys = "/max_iter\r " + "\x08" * 5 + "9\rq"
    panel, changes = run_panel(make_settings(state), cfg_file, keys)
    assert state["iters"] == 9 and len(changes) == 1
    assert [s.key for s in panel.visible()] == ["max_iterations"]


def test_q_closes_without_changes(cfg_file, state):
    before = cfg_file.read_text(encoding="utf-8")
    _, changes = run_panel(make_settings(state), cfg_file, "q")
    assert changes == [] and cfg_file.read_text(encoding="utf-8") == before
