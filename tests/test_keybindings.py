"""Claude Code shortcuts in keybindings.py, driven with real keystrokes."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("prompt_toolkit")

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

import keybindings
from keybindings import (
    ClaudeKeys,
    EscapeInterrupt,
    KeyAction,
    PERMISSION_LABELS,
    ShortcutHooks,
    cycle_permission_mode,
    permission_mode,
)

SHIFT_TAB = "\x1b[Z"
ESC = "\x1b"


def make_keys(tmp_path, agent=None):
    agent = agent or SimpleNamespace(plan_mode=False, require_approval=False)
    calls = []

    def record(name, value=""):
        def fn():
            calls.append(name)
            return value
        return fn

    hooks = ShortcutHooks(
        mode_label=lambda: PERMISSION_LABELS[permission_mode(agent)],
        cycle_mode=lambda: cycle_permission_mode(agent),
        toggle_thinking=record("thinking", "Thinking on"),
        toggle_fast=record("fast", "Fast mode on"),
        todos=lambda: "[ ] 1. write tests",
        show_shortcuts=record("shortcuts"),
    )
    return agent, calls, hooks


def run_prompt(tmp_path, keystrokes, hooks, **kwargs):
    with create_pipe_input() as pipe:
        keys = ClaudeKeys(
            hooks=hooks,
            commands=lambda: {"/model": "switch model", "/mode": "switch mode"},
            project_root=tmp_path,
            input=pipe,
            output=DummyOutput(),
            **kwargs,
        )
        pipe.send_text(keystrokes)
        return keys, keys.prompt()


def test_enter_submits(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    _, result = run_prompt(tmp_path, "hello\r", hooks)
    assert result == "hello"


def test_newline_shortcuts(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    # backslash+Enter, Ctrl+J and Alt+Enter all insert a newline.
    _, result = run_prompt(tmp_path, "a\\\rb\nc\x1b\rd\r", hooks)
    assert result == "a\nb\nc\nd"


def test_shift_tab_cycles_permission_modes(tmp_path):
    agent, _, hooks = make_keys(tmp_path)
    assert permission_mode(agent) == "accept-edits"
    run_prompt(tmp_path, SHIFT_TAB + "x\r", hooks)
    assert permission_mode(agent) == "plan" and agent.plan_mode
    run_prompt(tmp_path, SHIFT_TAB + "x\r", hooks)
    assert permission_mode(agent) == "default" and agent.require_approval and not agent.plan_mode
    run_prompt(tmp_path, ESC + "m" + "x\r", hooks)  # Alt+M fallback
    assert permission_mode(agent) == "accept-edits"


def test_alt_t_and_alt_o_toggle_in_place(tmp_path):
    _, calls, hooks = make_keys(tmp_path)
    _, result = run_prompt(tmp_path, ESC + "t" + ESC + "o" + "go\r", hooks)
    assert result == "go"
    assert calls == ["thinking", "fast"]


@pytest.mark.parametrize(
    "keystrokes, action",
    [
        ("draft" + ESC + "p", KeyAction("model_picker", "draft")),
        ("draft\x0f", KeyAction("transcript", "draft")),  # Ctrl+O
        (ESC + ESC, KeyAction("rewind", "")),  # Esc Esc on empty input
        ("\x03\x03", KeyAction("exit", "")),  # Ctrl+C twice
        ("\x04\x04", KeyAction("exit", "")),  # Ctrl+D twice
    ],
)
def test_prompt_ending_shortcuts(tmp_path, keystrokes, action):
    _, _, hooks = make_keys(tmp_path)
    _, result = run_prompt(tmp_path, keystrokes, hooks)
    assert result == action


def test_paste_shortcut(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    key = ESC + "v" if keybindings.IS_WINDOWS else "\x16"
    _, result = run_prompt(tmp_path, "what is this" + key, hooks)
    assert result == KeyAction("paste", "what is this")


def test_ctrl_c_and_esc_esc_clear_text_first(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    _, result = run_prompt(tmp_path, "junk\x03kept\r", hooks)
    assert result == "kept"
    _, result = run_prompt(tmp_path, "junk" + ESC + ESC + "kept\r", hooks)
    assert result == "kept"


def test_ctrl_s_stash_is_restored_after_next_submit(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    keys, result = run_prompt(tmp_path, "long draft\x13quick question\r", hooks)
    assert result == "quick question"
    assert keys._next_default == "long draft" and keys.stash == ""


def test_ctrl_t_toggles_task_list(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    keys, _ = run_prompt(tmp_path, "\x14x\r", hooks)
    assert keys.show_todos
    toolbar = "".join(text for _, text in keys._toolbar())
    assert "write tests" in toolbar


def test_question_mark_shows_shortcuts_only_on_empty_input(tmp_path):
    _, calls, hooks = make_keys(tmp_path)
    _, result = run_prompt(tmp_path, "?why?\r", hooks)
    assert result == "why?"
    assert calls == ["shortcuts"]


def test_ctrl_r_searches_history(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    with create_pipe_input() as pipe:
        keys = ClaudeKeys(
            hooks=hooks, commands=dict, project_root=tmp_path,
            history_file=tmp_path / "hist", input=pipe, output=DummyOutput(),
        )
        for line in ("first prompt\r", "second\r"):
            pipe.send_text(line)
            keys.prompt()
        # Ctrl+R, type, accept match, submit. Sent after a pause: prompt_toolkit
        # loads history asynchronously, and a human never types that fast.
        import threading

        threading.Timer(0.3, pipe.send_text, ["\x12first\r\r"]).start()
        assert keys.prompt() == "first prompt"
    assert "+first prompt" in (tmp_path / "hist").read_text(encoding="utf-8")


def test_queue_default_prefills_next_prompt(tmp_path):
    _, _, hooks = make_keys(tmp_path)
    with create_pipe_input() as pipe:
        keys = ClaudeKeys(hooks=hooks, commands=dict, project_root=tmp_path, input=pipe, output=DummyOutput())
        keys.queue_default("typed ahead")
        pipe.send_text(" more\r")
        assert keys.prompt() == "typed ahead more"


def test_completer_offers_commands_and_files(tmp_path):
    from prompt_toolkit.document import Document

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("")
    (tmp_path / ".git").mkdir()
    completer = keybindings.AgentCompleter(lambda: {"/model": "m", "/mode": "x", "/help": "h"}, tmp_path)

    def complete(text):
        return [c.text for c in completer.get_completions(Document(text), None)]

    assert complete("/mo") == ["/mode", "/model"]
    assert complete("look at @s") == ["@src/"]
    assert complete("look at @src/m") == ["@src/main.py"]
    assert complete("@") == ["@src/"]  # hidden dirs skipped
    assert complete("@../") == []  # never escapes the project


def test_external_editor_round_trip(tmp_path, monkeypatch):
    script = tmp_path / "fake_editor.py"
    script.write_text(
        "import sys\np = sys.argv[1]\ntext = open(p, encoding='utf-8').read()\n"
        "open(p, 'w', encoding='utf-8').write(text + ' edited\\n')\n"
    )
    monkeypatch.setenv("VISUAL", f'"{sys.executable}" "{script}"')
    assert keybindings.edit_text_externally("draft") == "draft edited"


def test_escape_interrupt_keeps_typeahead_and_interrupts():
    listener = EscapeInterrupt(enabled=False)
    for ch in "fix\x08x it":
        listener._handle_key(ch)
    assert listener.typeahead() == "fix it"
    with pytest.raises(KeyboardInterrupt):
        listener._handle_key(ESC)
        for _ in range(100000):  # interrupt_main lands at a bytecode boundary
            pass
    assert listener.fired
