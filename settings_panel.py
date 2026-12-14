"""
Claude Code style ``/config`` settings panel.

Like Claude Code's config panel (Settings keybinding context in
``src/keybindings/defaultBindings.ts``):

    Up/Down · k/j · Ctrl+P/N   move
    Space                      toggle a switch, cycle a choice, edit a value
    /                          search settings
    Enter · Esc · q            close

Every change applies to the running session at once and is written back to
``config.yaml``. Only the edited line changes, so comments and layout survive.
Settings that cannot change mid-session are saved and marked "restart".

Non-interactive form, used by ``/config <key> <value>`` and when there is no
real terminal: :func:`apply_change`.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import yaml

try:
    from prompt_toolkit.application import Application
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
    from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
    from prompt_toolkit.styles import Style

    HAVE_PROMPT_TOOLKIT = True
except ImportError:  # pragma: no cover
    HAVE_PROMPT_TOOLKIT = False

KINDS = ("bool", "choice", "int", "float", "text")
_TRUE = {"true", "on", "yes", "1"}
_FALSE = {"false", "off", "no", "0"}


@dataclass
class Setting:
    key: str  # config.yaml key
    label: str
    kind: str  # one of KINDS
    description: str
    get: Callable[[], Any]
    #: Applies a parsed value to the live session. None = needs a restart.
    apply: Optional[Callable[[Any], None]] = None
    choices: Optional[Callable[[], Sequence[str]]] = None
    persist: bool = True
    #: Environment variable that overrides config.yaml at startup.
    env: str = ""
    minimum: Optional[float] = None

    def current(self) -> Any:
        try:
            return self.get()
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def parse_value(setting: Setting, raw: str) -> Any:
    """Turn typed text into a value for ``setting``; ValueError if invalid."""
    text = raw.strip()
    kind = setting.kind
    if kind == "bool":
        lowered = text.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(f"{setting.key} takes true or false")
    if kind == "choice":
        options = list(setting.choices() if setting.choices else [])
        for option in options:
            if option.lower() == text.lower():
                return option
        raise ValueError(f"{setting.key} must be one of: {', '.join(options)}")
    if kind in ("int", "float"):
        try:
            value = int(text) if kind == "int" else float(text)
        except ValueError:
            noun = "whole number" if kind == "int" else "number"
            raise ValueError(f"{setting.key} takes a {noun}") from None
        if setting.minimum is not None and value < setting.minimum:
            raise ValueError(f"{setting.key} must be at least {setting.minimum:g}")
        return value
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1]
    return text


def format_value(setting: Setting, value: Any) -> str:
    if value is None or value == "":
        return "(not set)"
    if setting.kind == "bool":
        return "true" if value else "false"
    if setting.kind == "float":
        return f"{value:g}"
    return str(value)


def next_choice(setting: Setting) -> Any:
    """Space on a switch or a choice: the value it moves to."""
    current = setting.current()
    if setting.kind == "bool":
        return not bool(current)
    options = list(setting.choices() if setting.choices else [])
    if not options:
        raise ValueError(f"{setting.key} has no choices")
    try:
        return options[(options.index(current) + 1) % len(options)]
    except ValueError:
        return options[0]


# ---------------------------------------------------------------------------
# config.yaml write-back
# ---------------------------------------------------------------------------

def yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, int):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)  # a JSON string is valid YAML


def save_config_value(path: Path, key: str, value: Any) -> None:
    """Set top-level ``key`` in a YAML file, keeping every other line as is.

    The last top-level occurrence is replaced (YAML keeps the last duplicate),
    keeping its trailing comment; a missing key is appended. The result is
    re-parsed, and nothing is written if the key does not read back.
    """
    path = Path(path)
    original = ""
    if path.is_file():
        # newline="" keeps \r\n visible, so a Windows-style file stays that way.
        with open(path, encoding="utf-8", newline="") as handle:
            original = handle.read()
    newline = "\r\n" if "\r\n" in original else "\n"
    lines = original.splitlines()
    pattern = re.compile(rf"^{re.escape(key)}\s*:(?P<value>[^#]*?)(?P<comment>\s+#.*)?$")
    target = None
    for index, line in enumerate(lines):
        if pattern.match(line):
            target = index
    entry = f"{key}: {yaml_scalar(value)}"
    if target is None:
        lines.append(entry)
    else:
        comment = pattern.match(lines[target]).group("comment") or ""
        lines[target] = entry + comment
    updated = newline.join(lines) + newline

    data = yaml.safe_load(updated) or {}
    if not isinstance(data, dict) or data.get(key) != value:
        raise ValueError(f"could not write {key} to {path.name} safely; edit it by hand")
    path.parent.mkdir(parents=True, exist_ok=True)  # ~/.autononymous may not exist yet
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as handle:
        handle.write(updated)
    os.replace(tmp, path)


def apply_change(setting: Setting, value: Any, config_path: Optional[Path]) -> str:
    """Apply ``value`` to the session and persist it. Returns a status line."""
    notes = []
    # Apply first: a value the session rejects must not reach config.yaml.
    if setting.apply is not None:
        setting.apply(value)
    if setting.persist and config_path is not None:
        save_config_value(config_path, setting.key, value)
        notes.append(f"saved to {Path(config_path).name}")
    elif not setting.persist:
        notes.append("this session only")
    if setting.apply is None:
        notes.append("restart to apply")
    if setting.env and os.environ.get(setting.env):
        notes.append(f"${setting.env} overrides it at startup")
    return f"{setting.label} → {format_value(setting, value)} ({'; '.join(notes)})"


def find_setting(settings: Sequence[Setting], name: str) -> Optional[Setting]:
    lowered = name.strip().lower()
    for setting in settings:
        if lowered in (setting.key.lower(), setting.label.lower()):
            return setting
    return None


def matches(setting: Setting, query: str) -> bool:
    q = query.strip().lower()
    return not q or any(q in text.lower() for text in (setting.key, setting.label, setting.description))


# ---------------------------------------------------------------------------
# Interactive panel
# ---------------------------------------------------------------------------

_VIEWPORT = 14

_STYLE = {
    "title": "bold",
    "cursor": "bold ansicyan",
    "label": "",
    "value": "ansigreen",
    "restart": "ansiyellow",
    "dim": "#888888",
    "status": "ansigreen",
    "error": "ansired",
}


class SettingsPanel:
    """The /config panel. ``run()`` returns the status line of each change."""

    def __init__(
        self,
        settings: Sequence[Setting],
        config_path: Optional[Path],
        *,
        input=None,
        output=None,
    ) -> None:
        if not HAVE_PROMPT_TOOLKIT:
            raise RuntimeError("prompt_toolkit is not installed")
        self.settings = list(settings)
        self.config_path = Path(config_path) if config_path else None
        self.cursor = 0
        self.query = ""
        self.mode = "list"  # list | search | edit
        self.status = ""
        self.error = False
        self.changes: List[str] = []

        self.search_buffer = Buffer(multiline=False, on_text_changed=self._on_search)
        self.edit_buffer = Buffer(multiline=False)
        self._list_window = Window(
            FormattedTextControl(self._render_list, focusable=True, show_cursor=False),
            wrap_lines=False,
        )
        body = HSplit(
            [
                self._list_window,
                ConditionalContainer(
                    Window(
                        BufferControl(self.search_buffer),
                        height=1,
                        get_line_prefix=lambda *_: [("class:title", "Search: ")],
                    ),
                    filter=Condition(lambda: self.mode == "search"),
                ),
                ConditionalContainer(
                    Window(BufferControl(self.edit_buffer), height=1, get_line_prefix=self._edit_prefix),
                    filter=Condition(lambda: self.mode == "edit"),
                ),
                Window(FormattedTextControl(self._render_footer), height=2),
            ]
        )
        self.app = Application(
            layout=Layout(body, focused_element=self._list_window),
            key_bindings=self._bindings(),
            style=Style.from_dict(_STYLE),
            full_screen=False,
            erase_when_done=True,
            input=input,
            output=output,
        )
        self.app.ttimeoutlen = 0.05
        self.app.timeoutlen = 0.2

    def run(self) -> List[str]:
        self.app.run()
        return self.changes

    # -- state ------------------------------------------------------------

    def visible(self) -> List[Setting]:
        return [s for s in self.settings if matches(s, self.query)]

    def selected(self) -> Optional[Setting]:
        rows = self.visible()
        if not rows:
            return None
        self.cursor = max(0, min(self.cursor, len(rows) - 1))
        return rows[self.cursor]

    def _on_search(self, buffer) -> None:
        self.query = buffer.text
        self.cursor = 0

    def _move(self, delta: int) -> None:
        rows = self.visible()
        if rows:
            self.cursor = (self.cursor + delta) % len(rows)

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status, self.error = text, error

    def _commit(self, setting: Setting, value: Any) -> bool:
        try:
            line = apply_change(setting, value, self.config_path)
        except Exception as exc:
            self._set_status(f"{setting.label}: {exc}", error=True)
            return False
        self.changes.append(line)
        self._set_status(line)
        return True

    def change_selected(self) -> None:
        """Space: toggle / cycle in place, or open the value editor."""
        setting = self.selected()
        if setting is None:
            return
        if setting.kind in ("bool", "choice"):
            try:
                self._commit(setting, next_choice(setting))
            except ValueError as exc:
                self._set_status(str(exc), error=True)
            return
        current = setting.current()
        self.edit_buffer.text = "" if current in (None, "") else format_value(setting, current)
        self.edit_buffer.cursor_position = len(self.edit_buffer.text)
        self.mode = "edit"
        self.app.layout.focus(self.edit_buffer)

    def submit_edit(self) -> None:
        setting = self.selected()
        if setting is None:
            self._back_to_list()
            return
        try:
            value = parse_value(setting, self.edit_buffer.text)
        except ValueError as exc:
            self._set_status(str(exc), error=True)
            return
        if self._commit(setting, value):
            self._back_to_list()

    def _back_to_list(self) -> None:
        self.mode = "list"
        self.app.layout.focus(self._list_window)

    # -- rendering --------------------------------------------------------

    def _edit_prefix(self, *_):
        setting = self.selected()
        return [("class:title", f"{setting.label if setting else ''}: ")]

    def _render_list(self):
        source = f" ({self.config_path.name})" if self.config_path else ""
        out = [("class:title", f"Settings{source}"), ("", "\n")]
        rows = self.visible()
        if not rows:
            out.append(("class:dim", f"  No settings match \"{self.query}\".\n"))
            return out
        self.selected()  # clamp cursor
        start = max(0, min(self.cursor - _VIEWPORT // 2, len(rows) - _VIEWPORT))
        width = max(len(s.label) for s in self.settings) + 2
        if start > 0:
            out.append(("class:dim", f"  ↑ {start} more\n"))
        for index in range(start, min(start + _VIEWPORT, len(rows))):
            setting = rows[index]
            mark, style = ("❯ ", "class:cursor") if index == self.cursor else ("  ", "class:label")
            out.append((style, f"{mark}{setting.label.ljust(width)}"))
            out.append(("class:value", format_value(setting, setting.current())))
            if setting.apply is None:
                out.append(("class:restart", "  (restart)"))
            elif not setting.persist:
                out.append(("class:dim", "  (session)"))
            out.append(("", "\n"))
        hidden = len(rows) - (start + _VIEWPORT)
        if hidden > 0:
            out.append(("class:dim", f"  ↓ {hidden} more\n"))
        current = rows[self.cursor]
        out.append(("class:dim", f"\n  {current.key}: {current.description}"))
        return out

    def _render_footer(self):
        lines = []
        if self.status:
            lines.append(("class:error" if self.error else "class:status", self.status))
        lines.append(("", "\n"))
        if self.mode == "edit":
            hint = "Enter to save · Esc to cancel"
        elif self.mode == "search":
            hint = "Type to filter · Enter to keep · Esc to clear"
        else:
            hint = "↑/↓ move · Space change · / search · Enter or Esc to close"
        lines.append(("class:dim", hint))
        return lines

    # -- keys -------------------------------------------------------------

    def _bindings(self) -> "KeyBindings":
        kb = KeyBindings()
        in_list = Condition(lambda: self.mode == "list")
        in_search = Condition(lambda: self.mode == "search")
        in_edit = Condition(lambda: self.mode == "edit")

        @kb.add("up", filter=in_list | in_search)
        @kb.add("k", filter=in_list)
        @kb.add("c-p", filter=in_list | in_search)
        def _up(event):
            self._move(-1)

        @kb.add("down", filter=in_list | in_search)
        @kb.add("j", filter=in_list)
        @kb.add("c-n", filter=in_list | in_search)
        def _down(event):
            self._move(1)

        @kb.add("space", filter=in_list)
        def _change(event):
            self.change_selected()

        @kb.add("/", filter=in_list)
        def _search(event):
            self.mode = "search"
            event.app.layout.focus(self.search_buffer)

        @kb.add("enter", filter=in_search)
        def _keep_filter(event):
            self._back_to_list()

        @kb.add("escape", filter=in_search)
        def _clear_filter(event):
            self.search_buffer.text = ""
            self._back_to_list()

        @kb.add("enter", filter=in_edit)
        def _save(event):
            self.submit_edit()

        @kb.add("escape", filter=in_edit)
        @kb.add("c-c", filter=in_edit)
        def _cancel(event):
            self._set_status("")
            self._back_to_list()

        @kb.add("enter", filter=in_list)
        @kb.add("escape", filter=in_list)
        @kb.add("q", filter=in_list)
        @kb.add("c-c", filter=in_list | in_search)
        def _close(event):
            event.app.exit()

        return kb
