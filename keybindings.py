"""
Claude Code keyboard shortcuts for the interactive prompt.

Mirrors Claude Code's default keybindings (``src/keybindings/defaultBindings.ts``
in the Claude Code source) on top of prompt_toolkit:

    Enter                 submit            \\+Enter / Ctrl+J / Alt+Enter  newline
    Esc (while working)   interrupt         Esc Esc   clear input / rewind
    Ctrl+C                clear / exit x2   Ctrl+D    exit x2 (empty input)
    Ctrl+L                redraw screen     Ctrl+R    reverse history search
    Shift+Tab / Alt+M     cycle permission mode (ask -> accept edits -> plan)
    Alt+P  model picker   Alt+T  thinking   Alt+O  fast model
    Ctrl+T task list      Ctrl+O transcript Ctrl+G / Ctrl+X Ctrl+E  $EDITOR
    Ctrl+S stash prompt   Ctrl+_ undo       Alt+V (Windows) / Ctrl+V  paste image
    Tab    complete /commands and @files    ?  shortcuts (empty input)

Keys that change agent state in place (mode, thinking, fast model, task list,
stash) run inside the prompt. Keys that need to print or ask something end the
prompt with a :class:`KeyAction` for the REPL to handle.

Ctrl+B (while a shell command runs) moves it to the background; see
core/background.py. Not ported: Ctrl+X Ctrl+K (kill background *agents*) -
subagents here run in the foreground.
"""

from __future__ import annotations

import _thread
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional, Union

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import get_app, run_in_terminal
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.filters import Condition, is_searching
    from prompt_toolkit.history import FileHistory, InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style

    HAVE_PROMPT_TOOLKIT = True
except ImportError:  # pragma: no cover - exercised only without the dependency
    HAVE_PROMPT_TOOLKIT = False

IS_WINDOWS = os.name == "nt"

# Claude Code: Windows uses alt+v because ctrl+v is the terminal's own paste.
IMAGE_PASTE_LABEL = "Alt+V" if IS_WINDOWS else "Ctrl+V"

# Claude Code's useDoublePress window for Ctrl+C / Ctrl+D exit.
DOUBLE_PRESS_SECONDS = 0.8

SHORTCUTS: list[tuple[str, str]] = [
    ("Enter", "Submit the prompt"),
    ("\\ Enter · Ctrl+J · Alt+Enter", "Insert a newline"),
    ("Esc", "Interrupt the agent while it is working"),
    ("Ctrl+B", "Move the running shell command to the background (/jobs lists them)"),
    ("Esc Esc", "Clear the input; on empty input, rewind to an earlier message"),
    ("Ctrl+C", "Clear the input / interrupt; twice on empty input to exit"),
    ("Ctrl+D", "Exit (twice on empty input)"),
    ("Ctrl+L", "Clear and redraw the screen"),
    ("Ctrl+R", "Reverse-search prompt history"),
    ("Up · Down", "Previous / next prompt"),
    ("Shift+Tab · Alt+M", "Cycle permission mode: ask → accept edits → plan"),
    ("Alt+P", "Pick a model"),
    ("Alt+T", "Toggle thinking (native reasoning)"),
    ("Alt+O", "Toggle fast model (fast_model in config.yaml)"),
    ("Ctrl+T", "Show / hide the task list"),
    ("Ctrl+O", "Show the full transcript"),
    ("Ctrl+G · Ctrl+X Ctrl+E", "Edit the prompt in $VISUAL / $EDITOR"),
    ("Ctrl+S", "Stash the prompt (restored after your next submit)"),
    ("Ctrl+_", "Undo"),
    (IMAGE_PASTE_LABEL, "Paste clipboard (image, files or text)"),
    ("Tab", "Complete /commands and @files"),
    ("?", "Show these shortcuts (on empty input)"),
    ("!cmd · #note · @file · /cmd", "Bash mode · save to memory · mention a file · command"),
]


@dataclass
class KeyAction:
    """A shortcut that ended the prompt so the REPL can act on it."""

    name: str  # exit | model_picker | transcript | rewind | paste
    text: str = ""  # what was in the input box when the key was pressed


def format_shortcuts() -> str:
    width = max(len(keys) for keys, _ in SHORTCUTS)
    return "\n".join(f"  {keys.ljust(width)}  {desc}" for keys, desc in SHORTCUTS)


@dataclass
class ShortcutHooks:
    """REPL callbacks used by in-place shortcuts. Each returns a short status."""

    mode_label: Callable[[], str]
    cycle_mode: Callable[[], str]
    toggle_thinking: Callable[[], str] = lambda: "Thinking toggle unavailable"
    toggle_fast: Callable[[], str] = lambda: "Fast mode unavailable"
    todos: Callable[[], str] = lambda: "No tasks."
    show_shortcuts: Callable[[], None] = field(default=lambda: print(format_shortcuts()))
    background_status: Callable[[], str] = lambda: ""


# ---------------------------------------------------------------------------
# Permission modes (Shift+Tab)
# ---------------------------------------------------------------------------

PERMISSION_CYCLE = ("default", "accept-edits", "plan")
PERMISSION_LABELS = {
    "default": "ask before edits",
    "accept-edits": "⏵⏵ accept edits on",
    "plan": "⏸ plan mode on",
}


def permission_mode(agent) -> str:
    """Map the agent's plan/approval flags onto Claude Code's permission modes."""
    if getattr(agent, "plan_mode", False):
        return "plan"
    return "default" if getattr(agent, "require_approval", False) else "accept-edits"


def cycle_permission_mode(agent) -> str:
    """Advance default -> accept-edits -> plan -> default. Returns the new mode."""
    current = permission_mode(agent)
    nxt = PERMISSION_CYCLE[(PERMISSION_CYCLE.index(current) + 1) % len(PERMISSION_CYCLE)]
    agent.plan_mode = nxt == "plan"
    agent.require_approval = nxt == "default"
    return nxt


# ---------------------------------------------------------------------------
# External editor (Ctrl+G)
# ---------------------------------------------------------------------------

def edit_text_externally(text: str) -> Optional[str]:
    """Open ``text`` in $VISUAL/$EDITOR (notepad / vi fallback); return the edit."""
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or ("notepad" if IS_WINDOWS else "vi")
    fd, path = tempfile.mkstemp(prefix="agent-prompt-", suffix=".md")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        command = [part.strip('"') for part in shlex.split(editor, posix=not IS_WINDOWS)]
        subprocess.call(command + [path])
        with open(path, encoding="utf-8") as handle:
            return handle.read().lstrip("﻿").rstrip("\n")
    except (OSError, ValueError):
        return None
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Completion: /commands and @files
# ---------------------------------------------------------------------------

_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
_MAX_FILE_COMPLETIONS = 100

if HAVE_PROMPT_TOOLKIT:

    class AgentCompleter(Completer):
        """Claude Code style: slash commands at the start, @paths anywhere."""

        def __init__(self, commands: Callable[[], dict[str, str]], project_root: Path) -> None:
            self._commands = commands
            self._root = project_root.resolve()

        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if text.startswith("/") and not any(ch.isspace() for ch in text):
                for name, meta in sorted(self._commands().items()):
                    if name.startswith(text):
                        yield Completion(name, start_position=-len(text), display_meta=meta)
                return
            word = document.get_word_before_cursor(WORD=True)
            if word.startswith("@"):
                yield from self._file_completions(word)

        def _file_completions(self, word: str):
            partial = word[1:].replace("\\", "/")
            dir_part, _, prefix = partial.rpartition("/")
            dir_part = f"{dir_part}/" if dir_part else ""
            base = (self._root / dir_part).resolve()
            try:
                base.relative_to(self._root)
                entries = sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except (ValueError, OSError):
                return
            shown = 0
            for entry in entries:
                name = entry.name
                if name in _SKIP_DIRS or (name.startswith(".") and not prefix.startswith(".")):
                    continue
                if not name.lower().startswith(prefix.lower()):
                    continue
                suffix = "/" if entry.is_dir() else ""
                yield Completion(
                    f"@{dir_part}{name}{suffix}",
                    start_position=-len(word),
                    display=f"{name}{suffix}",
                )
                shown += 1
                if shown >= _MAX_FILE_COMPLETIONS:
                    return


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------

_STYLE_RULES = {
    "you": "bold ansicyan",
    "bash": "bold ansimagenta",
    "memory": "bold ansiyellow",
    "bottom-toolbar": "noreverse",
    "bottom-toolbar.mode": "ansiyellow",
    "bottom-toolbar.hint": "#888888",
    "bottom-toolbar.flash": "ansigreen",
    "bottom-toolbar.todos": "",
}


class ClaudeKeys:
    """A prompt_toolkit prompt carrying Claude Code's keyboard shortcuts."""

    def __init__(
        self,
        *,
        hooks: ShortcutHooks,
        commands: Callable[[], dict[str, str]],
        project_root: Path,
        history_file: Optional[Path] = None,
        input=None,
        output=None,
    ) -> None:
        if not HAVE_PROMPT_TOOLKIT:
            raise RuntimeError("prompt_toolkit is not installed")
        self.hooks = hooks
        self.show_todos = False
        self.stash = ""
        self._next_default = ""
        self._flash = ""
        self._flash_until = 0.0
        self._last_press: dict[str, float] = {}
        history = FileHistory(str(history_file)) if history_file else InMemoryHistory()
        self.session = PromptSession(
            message=self._message,
            history=history,
            completer=AgentCompleter(commands, project_root),
            complete_while_typing=True,
            key_bindings=self._build_bindings(),
            multiline=True,
            prompt_continuation=lambda width, line_no, wrap: " " * width,
            bottom_toolbar=self._toolbar,
            style=Style.from_dict(_STYLE_RULES),
            refresh_interval=0.5,
            input=input,
            output=output,
        )

    # -- public API -------------------------------------------------------

    def prompt(self) -> Union[str, KeyAction]:
        """Read one prompt. Returns the text, or a KeyAction for the REPL."""
        default, self._next_default = self._next_default, ""
        result = self.session.prompt(default=default)
        if isinstance(result, str) and self.stash:
            # Claude Code restores a stashed prompt once you submit another.
            self._next_default, self.stash = self.stash, ""
        return result

    def queue_default(self, text: str) -> None:
        """Pre-fill the next prompt (rewind target, type-ahead, kept draft)."""
        if text:
            self._next_default = text + self._next_default

    def flash(self, message: str, seconds: float = 3.0) -> None:
        self._flash = message
        self._flash_until = time.monotonic() + seconds

    # -- rendering --------------------------------------------------------

    def _message(self):
        text = self.session.default_buffer.text if hasattr(self, "session") else ""
        if text.startswith("!"):
            return [("class:bash", "Bash"), ("", ": ")]
        if text.startswith("#"):
            return [("class:memory", "Memory"), ("", ": ")]
        return [("class:you", "You"), ("", ": ")]

    def _toolbar(self):
        parts = [
            ("class:bottom-toolbar.mode", self.hooks.mode_label()),
            ("class:bottom-toolbar.hint", " (shift+tab to cycle)"),
        ]
        if self._flash and time.monotonic() < self._flash_until:
            parts.append(("class:bottom-toolbar.flash", f"  {self._flash}"))
        elif self.stash:
            parts.append(("class:bottom-toolbar.hint", "  · prompt stashed (ctrl+s on empty input restores)"))
        else:
            parts.append(("class:bottom-toolbar.hint", "  · ? for shortcuts"))
        jobs = self.hooks.background_status()
        if jobs:
            parts.append(("class:bottom-toolbar.mode", f"  · {jobs}"))
        if self.show_todos:
            parts.append(("class:bottom-toolbar.todos", "\n" + self.hooks.todos()))
        return parts

    # -- key bindings -----------------------------------------------------

    def _double_press(self, key: str) -> bool:
        now = time.monotonic()
        last = self._last_press.get(key, 0.0)
        self._last_press[key] = now
        return now - last <= DOUBLE_PRESS_SECONDS

    def _build_bindings(self) -> "KeyBindings":
        kb = KeyBindings()
        empty = Condition(lambda: not get_app().current_buffer.text)

        def end(event, name: str) -> None:
            event.app.exit(result=KeyAction(name, event.current_buffer.text))

        # Enter submits; a trailing backslash turns it into a newline.
        # (not while Ctrl+R searching: Enter there accepts the match)
        @kb.add("enter", filter=~is_searching)
        def _submit(event):
            buf = event.current_buffer
            if buf.document.text_before_cursor.endswith("\\"):
                buf.delete_before_cursor(1)
                buf.insert_text("\n")
                return
            buf.validate_and_handle()

        @kb.add("c-j")
        @kb.add("escape", "enter")
        def _newline(event):
            event.current_buffer.insert_text("\n")

        @kb.add("c-c", filter=~is_searching)
        def _ctrl_c(event):
            buf = event.current_buffer
            if buf.text:
                buf.reset()
                return
            if self._double_press("c-c"):
                end(event, "exit")
            else:
                self.flash("Press Ctrl-C again to exit", DOUBLE_PRESS_SECONDS)

        @kb.add("c-d", filter=empty)
        def _ctrl_d(event):
            if self._double_press("c-d"):
                end(event, "exit")
            else:
                self.flash("Press Ctrl-D again to exit", DOUBLE_PRESS_SECONDS)

        @kb.add("escape", "escape")
        def _escape_escape(event):
            buf = event.current_buffer
            if buf.text:
                buf.reset()
            else:
                end(event, "rewind")

        @kb.add("c-l")
        def _redraw(event):
            event.app.renderer.clear()

        @kb.add("s-tab")
        @kb.add("escape", "m")
        def _cycle_mode(event):
            self.hooks.cycle_mode()

        @kb.add("escape", "p")
        def _model_picker(event):
            end(event, "model_picker")

        @kb.add("escape", "t")
        def _thinking(event):
            self.flash(self.hooks.toggle_thinking())

        @kb.add("escape", "o")
        def _fast(event):
            self.flash(self.hooks.toggle_fast())

        @kb.add("c-t")
        def _todos(event):
            self.show_todos = not self.show_todos

        @kb.add("c-o")
        def _transcript(event):
            end(event, "transcript")

        @kb.add("c-g", filter=~is_searching)
        @kb.add("c-x", "c-e")
        def _editor(event):
            buf = event.current_buffer

            def edit() -> None:
                edited = edit_text_externally(buf.text)
                if edited is not None:
                    buf.text = edited
                    buf.cursor_position = len(edited)

            run_in_terminal(edit, in_executor=False)

        @kb.add("c-s", filter=~is_searching)
        def _stash(event):
            buf = event.current_buffer
            if buf.text:
                self.stash = buf.text
                buf.reset()
                self.flash("Prompt stashed")
            elif self.stash:
                buf.text, self.stash = self.stash, ""
                buf.cursor_position = len(buf.text)

        paste_keys = ("escape", "v") if IS_WINDOWS else ("c-v",)

        @kb.add(*paste_keys)
        def _paste(event):
            end(event, "paste")

        @kb.add("?", filter=empty)
        def _shortcuts(event):
            run_in_terminal(self.hooks.show_shortcuts, in_executor=False)

        return kb


# ---------------------------------------------------------------------------
# Esc to interrupt while the agent works
# ---------------------------------------------------------------------------

class EscapeInterrupt:
    """
    While the agent works, Esc interrupts it exactly like Ctrl+C (raises
    KeyboardInterrupt in the main thread) and Ctrl+B moves a running shell
    command to the background. Other keys typed meanwhile are kept as
    type-ahead and pre-filled into the next prompt.

    Use :meth:`paused` around anything that reads stdin itself (approval
    prompts, interactive pickers) so the listener does not steal its keys.
    """

    def __init__(self, enabled: bool = True, on_ctrl_b: Optional[Callable[[], object]] = None) -> None:
        self.enabled = bool(enabled) and _stdin_is_tty()
        self.fired = False
        # Ctrl+B: move the running shell command to the background.
        self.on_ctrl_b = on_ctrl_b
        self._typeahead: list[str] = []
        self._lock = threading.Lock()
        self._paused = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._saved_term = None

    def __enter__(self) -> "EscapeInterrupt":
        if self.enabled:
            self._terminal_raw(True)
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        with self._lock:
            self._terminal_raw(False)

    @contextmanager
    def paused(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        with self._lock:
            self._paused = True
            self._terminal_raw(False)
        try:
            yield
        finally:
            with self._lock:
                if not self._stop.is_set():
                    self._terminal_raw(True)
                self._paused = False

    def typeahead(self) -> str:
        return "".join(self._typeahead)

    # -- internals --------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                key = None if self._paused else _poll_key()
            if key is None:
                time.sleep(0.05)
                continue
            self._handle_key(key)

    def _handle_key(self, key: str) -> None:
        if key == "\x02":  # Ctrl+B
            if self.on_ctrl_b is not None:
                self.on_ctrl_b()
        elif key == "\x1b":
            self.fired = True
            self._stop.set()
            _thread.interrupt_main()
        elif key in ("\x08", "\x7f"):
            if self._typeahead:
                self._typeahead.pop()
        elif key.isprintable():
            self._typeahead.append(key)

    def _terminal_raw(self, on: bool) -> None:
        if IS_WINDOWS:
            return  # msvcrt reads keys without any terminal mode change
        try:
            import termios
            import tty

            fd = sys.stdin.fileno()
            if on and self._saved_term is None:
                self._saved_term = termios.tcgetattr(fd)
                tty.setcbreak(fd)
            elif not on and self._saved_term is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, self._saved_term)
                self._saved_term = None
        except (ImportError, OSError, ValueError):
            pass


def _stdin_is_tty() -> bool:
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _poll_key() -> Optional[str]:
    """Return one pending keystroke without blocking, or None. '' = ignored key."""
    if IS_WINDOWS:
        import msvcrt

        if not msvcrt.kbhit():
            return None
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):  # arrow/function key: swallow its second code
            msvcrt.getwch()
            return ""
        return ch
    import select

    if not select.select([sys.stdin], [], [], 0)[0]:
        return None
    ch = os.read(sys.stdin.fileno(), 1).decode("utf-8", "ignore")
    if ch == "\x1b" and select.select([sys.stdin], [], [], 0.02)[0]:
        # An escape *sequence* (arrow key etc.), not a lone Esc: drain it.
        while select.select([sys.stdin], [], [], 0)[0]:
            os.read(sys.stdin.fileno(), 32)
        return ""
    return ch
