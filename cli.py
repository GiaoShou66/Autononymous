from __future__ import annotations

from pathlib import Path
from typing import Optional
from uuid import uuid4
import os
import re

import sys
import time
import difflib
import atexit

try:
    import readline  # Unix only; history + tab completion degrade gracefully without it
except ImportError:
    readline = None

try:
    import termios  # Unix only; used for the arrow-key interactive question picker
    import tty
except ImportError:
    termios = None
    tty = None

try:
    from pygments import lex
    from pygments.lexers import get_lexer_for_filename, TextLexer
    from pygments.token import Token
except ImportError:
    lex = None
    Token = None
    TextLexer = None
    get_lexer_for_filename = None

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from agent import Agent
from autonomous import AutonomousAgent, AutonomousConfig
from config import load_config
from memory import AgentMemory
from models import ModelClient, startup_model_hint
from core.trust import load_project_settings, prompt_trust
from hooks import HookManager, settings_path
from sessions import SessionStore
from skills import SkillRegistry
from tools import ProjectTools, ChangeTracker, fetch_url, search_web
from media import analyze_media, transcribe_audio, analyze_video, encode_image_base64, get_image_info
from mcp_client import MCPClientManager
from data_analysis import analyze_dataset
from config import PERMISSION_MODES
from settings_panel import (
    Setting,
    SettingsPanel,
    apply_change,
    find_setting,
    format_value,
    parse_value,
)
from keybindings import (
    HAVE_PROMPT_TOOLKIT,
    PERMISSION_LABELS,
    SHORTCUTS,
    ClaudeKeys,
    EscapeInterrupt,
    KeyAction,
    ShortcutHooks,
    cycle_permission_mode,
    permission_mode,
)


app = typer.Typer(help="Local AI code helper agent")
console = Console()


PROJECT_INSTRUCTION_FILES = ["CLAUDE.md", "AGENTS.md", ".agentrules", "AGENT.md"]
CUSTOM_COMMANDS_DIR = ".commands"


def _load_project_instructions(project_root: Path) -> str:
    """CLAUDE.md / AGENTS.md / GEMINI.md from ~, the repo root and each folder down to here.

    See core/rules.py: ``@path`` imports are followed, and the working directory
    counts only when it is inside the project.
    """
    from core import rules

    cwd = Path.cwd()
    try:
        cwd.resolve().relative_to(Path(project_root).resolve())
    except ValueError:
        cwd = Path(project_root)
    return rules.load_configured(Path(project_root), cwd)


def _load_custom_commands(project_root: Path) -> dict[str, str]:
    """Load user slash commands from .commands/*.md (name -> prompt template)."""
    commands: dict[str, str] = {}
    cmd_dir = project_root / CUSTOM_COMMANDS_DIR
    if cmd_dir.is_dir():
        for path in sorted(cmd_dir.glob("*.md")):
            try:
                commands[path.stem.lower()] = path.read_text(encoding="utf-8")
            except OSError:
                continue
    return commands


def _expand_file_mentions(text: str, project_root: Path) -> str:
    """Replace @path tokens with the referenced file's contents inline."""
    import re

    def repl(match: "re.Match[str]") -> str:
        rel = match.group(1)
        candidate = (project_root / rel).resolve()
        try:
            candidate.relative_to(project_root.resolve())
        except ValueError:
            return match.group(0)
        if candidate.is_file():
            try:
                body = candidate.read_text(encoding="utf-8")
            except OSError:
                return match.group(0)
            return f"{match.group(0)}\n\n--- {rel} ---\n{body}\n--- end {rel} ---\n"
        return match.group(0)

    return re.sub(r"@([\w./\\-]+)", repl, text)


UPLOAD_MAX_CHARS = 100000
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}
_MEDIA_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4", ".avi", ".mkv", ".mov", ".webm"}


def _ingest_upload(path: Path, model_client) -> str:
    """
    Read an uploaded file and return a text block to inject into the chat so
    the agent can see it. Text/code is inlined; images and audio/video are run
    through the media analyzers to produce a text description.
    """
    ext = path.suffix.lower()
    if ext in _IMAGE_EXTS:
        try:
            b64, mime = encode_image_base64(str(path))
            desc = model_client.describe_image(
                image_base64=b64, prompt="Describe this image in detail.", mime_type=mime
            )
            meta = get_image_info(str(path))
            return f"[image] {meta}\n\nAI description:\n{desc}"
        except Exception as exc:
            return f"[image] {path.name} (vision analysis failed: {exc})"
    if ext in _MEDIA_EXTS:
        try:
            return f"[media]\n{analyze_media(str(path))}"
        except Exception as exc:
            return f"[media] {path.name} (analysis failed: {exc})"
    # Default: treat as text/code.
    try:
        body = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"[binary file] {path.name} ({path.stat().st_size} bytes) — not a text file; cannot inline."
    except OSError as exc:
        return f"[error reading {path.name}: {exc}]"
    truncated = ""
    if len(body) > UPLOAD_MAX_CHARS:
        truncated = f"\n...[truncated, {len(body) - UPLOAD_MAX_CHARS} more chars]"
        body = body[:UPLOAD_MAX_CHARS]
    return f"```\n{body}{truncated}\n```"


def _paste_from_clipboard(model_client) -> tuple[str, str] | None:
    """
    Read the OS clipboard and return (label, text_block) to inject into chat.
    Handles a copied image or copied files (needs Pillow) and plain text
    (via tkinter, no extra deps). Returns None if the clipboard is empty.
    """
    # Image or copied files via Pillow, if available.
    try:
        from PIL import ImageGrab, Image  # type: ignore

        data = ImageGrab.grabclipboard()
        if isinstance(data, list) and data:
            path = Path(data[0])
            if path.is_file():
                return f"clipboard file: {path.name}", _ingest_upload(path, model_client)
        elif isinstance(data, Image.Image):
            import tempfile

            tmp = Path(tempfile.gettempdir()) / "agent_clipboard.png"
            data.save(tmp, "PNG")
            return "clipboard image", _ingest_upload(tmp, model_client)
    except Exception:
        pass  # Pillow missing or clipboard not an image; fall back to text.

    # Plain text via tkinter (always available in CPython).
    try:
        import tkinter as _tk

        root = _tk.Tk()
        root.withdraw()
        try:
            text = root.clipboard_get()
        except _tk.TclError:
            text = ""
        root.destroy()
    except Exception:
        text = ""

    text = (text or "").strip()
    if not text:
        return None
    truncated = ""
    if len(text) > UPLOAD_MAX_CHARS:
        truncated = f"\n...[truncated, {len(text) - UPLOAD_MAX_CHARS} more chars]"
        text = text[:UPLOAD_MAX_CHARS]
    return "clipboard text", f"```\n{text}{truncated}\n```"


def _split_path_and_prompt(rest: str) -> tuple[str, str]:
    """Parse `/upload` args: a quoted path, or first token as path, rest as prompt."""
    rest = rest.strip()
    if rest.startswith('"') and '"' in rest[1:]:
        end = rest.index('"', 1)
        return rest[1:end], rest[end + 1 :].strip()
    parts = rest.split(maxsplit=1)
    if not parts:
        return "", ""
    return parts[0], (parts[1] if len(parts) > 1 else "")


# (usage, description) for /help. Printed in ascending order, so add new
# commands anywhere in this list.
HELP_COMMANDS = [
    ("/agent <task>", "Delegate a subtask to a fresh subagent"),
    ("/approve on|off", "Approve each file change before it applies"),
    ("/audio <path>", "Transcribe and analyze audio (MP3/WAV/FLAC)"),
    ("/auto-skills on|off", "Enable or disable automatic skill matching"),
    ("/autocorrect <file>", "Auto-correct code errors"),
    ("/autonomous <task>", "Full autonomous mode with task decomposition"),
    ("/best [n=N] <prompt>", "Sample N answers and keep the best (default 3, text only)"),
    ("/changes [clear]", "Show (or clear) all file changes made this session"),
    ("/clear", "Reset conversation context (keeps memory/tasks)"),
    ("/clear-skills", "Clear manually loaded skills"),
    ("/commit [message]", "Stage all and commit (auto-message if omitted)"),
    ("/compact", "Compress old turns into persistent memory"),
    ("/config [key [value]]", "Settings panel; or show / set one setting (saved to config.yaml)"),
    ("/continuous <task>", "Continuous coding with auto-continuation"),
    ("/data <path> [chart]", "Profile CSV/TSV/JSON data and optionally chart it"),
    ("/delete <path>", "Delete a file from the project"),
    ("/delete-session <id>", "Delete a saved conversation"),
    ("/diff [file]", "Show git diff for project or file"),
    ("/doctor", "Check Ollama connectivity and model install"),
    ("/exit", "Exit the agent"),
    ("/export [path]", "Export the conversation to a Markdown file"),
    ("/export-sft [path]", "Export saved sessions as SFT training data (JSONL)"),
    ("/forget all|<n>", "Clear all memory, or forget lesson number n"),
    ("/git <command>", "Run git status, commit, log, branch"),
    ("/go [# or id]", "Pick a session to switch into (saves the current one)"),
    ("/grep <pattern>", "Search codebase for regex/text with line numbers"),
    ("/help", "Show this help"),
    ("/hooks [reload]", "Show lifecycle hooks from .agent/settings.json"),
    ("/http <url>", "Fetch a URL over HTTP/HTTPS and show the text response"),
    ("/image(s) <path> [prompt]", "Analyze a picture with the vision model"),
    ("/init", "Scan project and generate a CLAUDE.md"),
    ("/iterate <task>", "Iterative generation with self-improvement"),
    ("/jobs [id | kill id]", "Background commands (Ctrl+B backgrounds a running one)"),
    ("/keys", "Show Claude Code keyboard shortcuts (or type ?)"),
    ("/limits", "Show current capacity settings"),
    ("/lines <file> [s] [e]", "Read specific lines with line numbers"),
    ("/list [path]", "List files in the project"),
    ("/loop [cycles=N] [every=S] <goal>", "Run a goal autonomously until done"),
    ("/mcp", "Show configured MCP servers and discovered tools"),
    ("/media <path>", "Auto-detect media type and analyze"),
    ("/memory", "Show persistent memory (lessons + rolling summary)"),
    ("/mkdir <path>", "Create a directory in the project"),
    ("/mode <name>", "Switch mode: claude-code, codex, coder, reviewer..."),
    ("/model [name]", "Show or switch the active model"),
    ("/models", "List models exposed by the current provider"),
    ("/modes", "List available agent modes (claude-code, codex, etc.)"),
    ("/new [title]", "Start a fresh conversation"),
    ("/outline <file>", "Show classes, functions, and symbols in file"),
    ("/paste [question]", "Paste clipboard (text, or image/files with Pillow) into the chat"),
    ("/patch <path>", "Replace a snippet in a file (prompts for old and new text)"),
    ("/read <path>", "Read a file's contents"),
    ("/plan on|off", "Plan mode: agent plans, makes no changes"),
    ("/reasoning on|off", "Toggle native local-model reasoning"),
    ("/refine [rounds=N] <prompt>", "Answer, then critique and revise (default 1 round)"),
    ("/reflect", "Extract lessons from this session into memory"),
    ("/remember <note>", "Save a durable lesson to persistent memory"),
    ("/rename <title>", "Rename the current conversation"),
    ("/resume <id>", "Resume a saved session"),
    ("/review [file]", "Review the current git diff"),
    ("/routing", "Show fast/reasoning model routing"),
    ("/save [name]", "Save this conversation as a session"),
    ("/search <query>", "Search the web using DuckDuckGo"),
    ("/sessions", "List saved sessions"),
    ("/skills [query]", "List skills, or search for matching skills"),
    ("/status", "Show session status dashboard"),
    ("/stream <task>", "Long-context streaming generation"),
    ("/syntax <file>", "Validate Python/JSON/YAML syntax"),
    ("/task add|done|clear", "Manage tasks (/task add <text>, /task done <n>)"),
    ("/test [command]", "Run test suite (pytest/unittest)"),
    ("/todo", "Show the agent's task list (also /tasks)"),
    ("/tokens", "Show estimated token usage this session (also /cost)"),
    ("/typing on|off [cps]", "Toggle the typewriter animation / set speed"),
    ("/undo [file]", "Revert last file modification (checkpoint)"),
    ("/rewind [N] [--files|--conversation]", "Restore files and conversation to before message N (Esc Esc)"),
    ("/upload <path> [question]", "Upload a file (text/image/audio/video) into the chat"),
    ("/use <skill>", "Keep a skill loaded for future requests"),
    ("/video(s) <path> [prompt]", "Analyze video (extract key frames + audio transcript)"),
    ("/write <path>", "Write content to a file"),
]

HELP_PREFIXES = [
    ("!<command>", "Run a shell command directly"),
    ("#<note>", "Save a note to persistent memory"),
    ("?", "Show keyboard shortcuts"),
    ("@path", "Inline a file's contents into your message"),
]


def _help_sort_key(entry: tuple[str, str]) -> str:
    """Sort by command name only, so "/mode <name>" stays before "/models"."""
    return entry[0].split(" ", 1)[0].lower()


def _help_table(rows) -> Table:
    # Text cells, not markup strings: placeholders like [s] and [file] would
    # otherwise be Rich tags ([s] = strikethrough, which used to strike out
    # the rest of the help). The description column wraps on narrow terminals.
    table = Table(show_header=False, box=None, padding=(0, 2, 0, 2))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column()
    for usage, desc in rows:
        table.add_row(Text(usage), Text(desc))
    return table


def _print_help(custom_commands: Optional[dict] = None) -> None:
    console.print("[bold]Commands[/bold]")
    console.print(_help_table(sorted(HELP_COMMANDS, key=_help_sort_key)))
    if custom_commands:
        console.print("\n[bold]Custom commands[/bold] (.commands/)")
        names = sorted(custom_commands, key=str.lower)
        console.print(_help_table((f"/{name}", "custom command") for name in names))
    console.print("\n[bold]Input prefixes[/bold]")
    console.print(_help_table(sorted(HELP_PREFIXES)))
    console.print(
        "\nAnything else is sent to the AI assistant, which can automatically\n"
        "load relevant skills, read/write/create/delete files, run commands,\n"
        "and debug your code. Use /changes to review what the AI modified.",
        markup=False,
        highlight=False,
    )


DIFF_TOKEN_COLORS = {
    Token.Keyword: "#ff7b72" if Token else "red",
    Token.Keyword.Constant: "#79c0ff" if Token else "cyan",
    Token.Name.Function: "#d2a8ff" if Token else "magenta",
    Token.Name.Class: "#ffa657" if Token else "yellow",
    Token.Name.Builtin: "#79c0ff" if Token else "cyan",
    Token.String: "#a5d6ff" if Token else "green",
    Token.Comment: "#8b949e" if Token else "dim",
    Token.Number: "#79c0ff" if Token else "cyan",
    Token.Operator: "#ff7b72" if Token else "white",
    Token.Punctuation: "#e6edf3" if Token else "white",
} if Token else {}


def _render_code_diff(
    action: str,
    display_path: str,
    pre_text: str = "",
    post_text: str = "",
    old_snippet: Optional[str] = None,
    new_snippet: Optional[str] = None,
    old_start_line: int = 1,
) -> None:
    """Render a Claude Code / Codex style surgical code diff in the terminal."""
    lexer = None
    if get_lexer_for_filename:
        try:
            lexer = get_lexer_for_filename(display_path)
        except Exception:
            if TextLexer:
                lexer = TextLexer()

    term_width = max(80, min(console.width or 95, 120))
    pre_lines = pre_text.splitlines()
    post_lines = post_text.splitlines()

    added_count = 0
    removed_count = 0
    all_rows = []

    if old_snippet is not None and new_snippet is not None:
        # Patch diff with surrounding context lines
        if not pre_text and old_snippet:
            ctx_before_lines = []
            ctx_before_start = old_start_line
        else:
            ctx_before_lines = pre_lines[max(0, old_start_line - 4):old_start_line - 1]
            ctx_before_start = old_start_line - len(ctx_before_lines)

        old_lines = old_snippet.splitlines()
        new_lines = new_snippet.splitlines()
        sm = difflib.SequenceMatcher(None, old_lines, new_lines)

        diff_rows = []
        old_line_idx = old_start_line
        new_line_idx = old_start_line

        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for line in new_lines[j1:j2]:
                    diff_rows.append((new_line_idx, " ", line, "ctx"))
                    old_line_idx += 1
                    new_line_idx += 1
            elif tag == "delete":
                for line in old_lines[i1:i2]:
                    diff_rows.append((old_line_idx, "-", line, "del"))
                    old_line_idx += 1
                    removed_count += 1
            elif tag == "insert":
                for line in new_lines[j1:j2]:
                    diff_rows.append((new_line_idx, "+", line, "add"))
                    new_line_idx += 1
                    added_count += 1
            elif tag == "replace":
                for line in old_lines[i1:i2]:
                    diff_rows.append((old_line_idx, "-", line, "del"))
                    old_line_idx += 1
                    removed_count += 1
                for line in new_lines[j1:j2]:
                    diff_rows.append((new_line_idx, "+", line, "add"))
                    new_line_idx += 1
                    added_count += 1

        ctx_after_start = new_line_idx
        if post_lines:
            ctx_after_lines = post_lines[ctx_after_start - 1:ctx_after_start + 2]
        else:
            ctx_after_lines = []

        for i, line in enumerate(ctx_before_lines):
            all_rows.append((ctx_before_start + i, " ", line, "ctx"))
        all_rows.extend(diff_rows)
        for i, line in enumerate(ctx_after_lines):
            all_rows.append((ctx_after_start + i, " ", line, "ctx"))

    elif not pre_text and post_text:
        # Brand new file created
        added_count = len(post_lines)
        if len(post_lines) <= 45:
            for idx, line in enumerate(post_lines, 1):
                all_rows.append((idx, "+", line, "add"))
        else:
            for idx in range(1, 31):
                all_rows.append((idx, "+", post_lines[idx - 1], "add"))
            all_rows.append((None, "...", f"... ({len(post_lines) - 35} more lines)", "skip"))
            for idx in range(len(post_lines) - 4, len(post_lines) + 1):
                all_rows.append((idx, "+", post_lines[idx - 1], "add"))
    else:
        # Full file replacement / update
        sm = difflib.SequenceMatcher(None, pre_lines, post_lines)
        old_idx = 1
        new_idx = 1
        hunks = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                old_idx += (i2 - i1)
                new_idx += (j2 - j1)
            else:
                hunk_del = [(old_idx + k, "-", pre_lines[i1 + k], "del") for k in range(i2 - i1)]
                hunk_add = [(new_idx + k, "+", post_lines[j1 + k], "add") for k in range(j2 - j1)]
                removed_count += len(hunk_del)
                added_count += len(hunk_add)

                b_start = max(0, i1 - 3)
                ctx_b = [(new_idx - (i1 - b_start) + k, " ", pre_lines[b_start + k], "ctx") for k in range(i1 - b_start)]
                ctx_a = [(new_idx + len(hunk_add) + k, " ", post_lines[j2 + k], "ctx") for k in range(min(3, len(post_lines) - j2))]

                hunks.append((ctx_b, hunk_del, hunk_add, ctx_a))
                old_idx += (i2 - i1)
                new_idx += (j2 - j1)

        for idx, (cb, hd, ha, ca) in enumerate(hunks):
            if idx > 0:
                all_rows.append((None, "...", "...", "skip"))
            all_rows.extend(cb)
            all_rows.extend(hd)
            all_rows.extend(ha)
            all_rows.extend(ca)
            if len(all_rows) > 60:
                all_rows.append((None, "...", "... (additional changes omitted)", "skip"))
                break

    # Format summary header: Added X lines, removed Y lines
    added_str = f"Added {added_count} line" if added_count == 1 else f"Added {added_count} lines"
    removed_str = f"removed {removed_count} line" if removed_count == 1 else f"removed {removed_count} lines"
    if added_count > 0 and removed_count > 0:
        summary = f"{added_str}, {removed_str}"
    elif added_count > 0:
        summary = added_str
    elif removed_count > 0:
        summary = f"Removed {removed_count} line" if removed_count == 1 else f"Removed {removed_count} lines"
    else:
        summary = "No lines changed"

    console.print(f"[bold #10b981]●[/bold #10b981] [bold]{action}[/bold][dim]([/dim][bold]{escape(display_path)}[/bold][dim])[/dim]")
    console.print(f"  [dim]└ {summary}[/dim]")

    max_digits = max(4, len(str(max((r[0] for r in all_rows if r[0] is not None), default=999))))

    for line_no, marker, code, style_type in all_rows:
        if style_type == "skip":
            console.print(f"       [dim]{code}[/dim]")
            continue

        t = Text()
        if style_type == "add":
            bg = "#0c3917"
            prefix = f"  {line_no:>{max_digits}} +  "
            t.append(prefix, style=f"bold #7ee787 on {bg}")
        elif style_type == "del":
            bg = "#4d1417"
            prefix = f"  {line_no:>{max_digits}} -  "
            t.append(prefix, style=f"bold #ffa198 on {bg}")
        else:
            bg = None
            prefix = f"  {line_no:>{max_digits}}    "
            t.append(prefix, style="dim")

        if lex and Token and lexer:
            try:
                tokens = list(lex(code, lexer))
            except Exception:
                tokens = [(Token.Text, code)]

            line_len = len(prefix)
            for tok_type, tok_val in tokens:
                if tok_val == "\n":
                    continue
                color = None
                curr = tok_type
                while curr:
                    if curr in DIFF_TOKEN_COLORS:
                        color = DIFF_TOKEN_COLORS[curr]
                        break
                    curr = curr.parent
                if not color:
                    color = "#e6edf3"
                style = f"{color} on {bg}" if bg else color
                t.append(tok_val, style=style)
                line_len += len(tok_val)
        else:
            style = f"#e6edf3 on {bg}" if bg else "#e6edf3"
            t.append(code, style=style)
            line_len = len(prefix) + len(code)

        if bg and line_len < term_width:
            t.append(" " * (term_width - line_len), style=f"on {bg}")

        console.print(t, soft_wrap=True)


def _on_tool_call(name: str, args: dict, result: str) -> None:
    """Callback to display tool usage in the terminal with Claude Code aesthetic."""
    path_arg = args.get("path") or args.get("file") or ""
    display_path = str(path_arg)
    if ProjectTools.active_instance and path_arg:
        try:
            resolved = ProjectTools.active_instance._resolve_path(path_arg)
            display_path = str(resolved.relative_to(ProjectTools.active_instance.project_root))
        except Exception:
            display_path = str(path_arg)

    if name == "apply_patch":
        if "not found" in result.lower() or "error" in result.lower():
            console.print(f"[bold #10b981]●[/bold #10b981] [bold]Update[/bold][dim]([/dim][bold]{escape(display_path)}[/bold][dim])[/dim]")
            console.print(f"  [red]Failed to apply patch: {escape(result)}[/red]")
            return

        entry = None
        if ProjectTools.active_instance and ProjectTools.active_instance.changes.entries:
            for e in reversed(ProjectTools.active_instance.changes.entries):
                if e.action == "patch" and (e.path == path_arg or path_arg in e.path):
                    entry = e
                    break

        if entry:
            _render_code_diff(
                action="Update",
                display_path=display_path,
                pre_text=entry.pre_text,
                post_text=entry.post_text,
                old_snippet=entry.old_snippet,
                new_snippet=entry.new_snippet,
                old_start_line=entry.old_start_line,
            )
        else:
            _render_code_diff(
                action="Update",
                display_path=display_path,
                old_snippet=args.get("old_snippet", ""),
                new_snippet=args.get("new_snippet", ""),
            )

    elif name == "write_file":
        if "error" in result.lower():
            console.print(f"[bold #10b981]●[/bold #10b981] [bold]Write[/bold][dim]([/dim][bold]{escape(display_path)}[/bold][dim])[/dim]")
            console.print(f"  [red]Error: {escape(result)}[/red]")
            return

        entry = None
        if ProjectTools.active_instance and ProjectTools.active_instance.changes.entries:
            for e in reversed(ProjectTools.active_instance.changes.entries):
                if e.action in {"write", "create"} and (e.path == path_arg or path_arg in e.path):
                    entry = e
                    break

        if entry and entry.action == "create":
            _render_code_diff(action="Create", display_path=display_path, pre_text="", post_text=entry.post_text)
        elif entry:
            _render_code_diff(action="Update", display_path=display_path, pre_text=entry.pre_text, post_text=entry.post_text)
        else:
            content = args.get("content", "")
            _render_code_diff(action="Update", display_path=display_path, pre_text="", post_text=content)

    elif name == "delete_code":
        entry = None
        if ProjectTools.active_instance and ProjectTools.active_instance.changes.entries:
            for e in reversed(ProjectTools.active_instance.changes.entries):
                if e.action == "delete_code" and (e.path == path_arg or path_arg in e.path):
                    entry = e
                    break
        if entry:
            _render_code_diff(
                action="Update",
                display_path=display_path,
                pre_text=entry.pre_text,
                post_text=entry.post_text,
                old_snippet=entry.old_snippet,
                new_snippet="",
                old_start_line=entry.old_start_line,
            )
        else:
            _render_code_diff(
                action="Update",
                display_path=display_path,
                old_snippet=args.get("snippet", ""),
                new_snippet="",
            )

    elif name == "delete_file":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Delete[/bold][dim]([/dim][bold]{escape(display_path)}[/bold][dim])[/dim]")
        console.print("  [dim]└ Removed file[/dim]")

    elif name == "add_file":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Create[/bold][dim]([/dim][bold]{escape(display_path)}[/bold][dim])[/dim]")
        console.print("  [dim]└ Added 0 lines (empty file)[/dim]")

    elif name == "create_directory":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Directory[/bold][dim]([/dim][bold]{escape(display_path)}[/bold][dim])[/dim]")

    elif name == "read_file":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Read[/bold][dim]([/dim]{escape(display_path)}[dim])[/dim]")

    elif name == "read_lines":
        s = args.get("start_line", 1)
        e = args.get("end_line", 100)
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Read[/bold][dim]([/dim]{escape(display_path)}:{s}-{e}[dim])[/dim]")

    elif name == "list_files":
        subdir = args.get("subdir", ".") or "."
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]List[/bold][dim]([/dim]{escape(str(subdir))}[dim])[/dim]")

    elif name == "grep_search":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Grep[/bold][dim]([/dim]{escape(args.get('query', ''))}[dim])[/dim]")

    elif name == "get_outline":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Outline[/bold][dim]([/dim]{escape(display_path)}[dim])[/dim]")

    elif name == "run_command":
        cmd = args.get("command", "?")
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Run[/bold][dim]([/dim]{escape(cmd)}[dim])[/dim]")
        output_lines = result.strip().split("\n")
        if output_lines and output_lines != [""]:
            for line in output_lines[:15]:
                console.print(f"  [dim]│ {line}[/dim]")
            if len(output_lines) > 15:
                console.print(f"  [dim]│ ... ({len(output_lines) - 15} more lines)[/dim]")

    elif name == "fetch_url":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]Fetch[/bold][dim]([/dim]{escape(args.get('url', ''))}[dim])[/dim]")

    elif name == "search_web":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]WebSearch[/bold][dim]([/dim]{escape(args.get('query', ''))}[dim])[/dim]")

    elif name == "git_status":
        console.print("[bold #10b981]●[/bold #10b981] [bold]GitStatus[/bold]()")

    elif name == "git_diff":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]GitDiff[/bold][dim]([/dim]{escape(args.get('path', 'all'))}[dim])[/dim]")

    elif name == "git_commit":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]GitCommit[/bold][dim]([/dim]{escape(args.get('message', ''))}[dim])[/dim]")

    elif name == "validate_syntax":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]SyntaxCheck[/bold][dim]([/dim]{escape(display_path)}[dim])[/dim]")

    elif name == "analyze_media":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]MediaAnalysis[/bold][dim]([/dim]{escape(display_path)}[dim])[/dim]")

    elif name == "describe_image":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]VisionDescribe[/bold][dim]([/dim]{escape(display_path)}[dim])[/dim]")

    elif name == "analyze_video":
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]VideoAnalysis[/bold][dim]([/dim]{escape(display_path)}[dim])[/dim]")

    else:
        console.print(f"[bold #10b981]●[/bold #10b981] [bold]{name}[/bold]()")


class Spinner:
    """
    A lightweight threaded terminal spinner for 'thinking' / 'learning'
    animations. Runs on a background thread writing \\r frames; stop() clears
    the line. Safe to stop multiple times.
    """

    FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]

    def __init__(self, label: str, interval: float = 0.1) -> None:
        import threading

        self.label = label
        self.interval = interval
        self._stop = threading.Event()
        self._thread: Optional["object"] = None

    def start(self) -> "Spinner":
        import threading

        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        import itertools

        for frame in itertools.cycle(self.FRAMES):
            if self._stop.is_set():
                break
            sys.stdout.write(f"\r{frame} {self.label} ")
            sys.stdout.flush()
            time.sleep(self.interval)

    def stop(self, clear: bool = True) -> None:
        if self._thread is None:
            return
        self._stop.set()
        try:
            self._thread.join(timeout=1.0)
        except RuntimeError:
            pass
        self._thread = None
        if clear:
            sys.stdout.write("\r" + " " * (len(self.label) + 4) + "\r")
            sys.stdout.flush()

    def __enter__(self) -> "Spinner":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def _type_out(text: str, cps: int = 120) -> None:
    """Print text to stdout with a typewriter animation (chars per second)."""
    import time as _time

    delay = 1.0 / cps if cps and cps > 0 else 0.0
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        if delay:
            _time.sleep(delay)
    sys.stdout.write("\n")
    sys.stdout.flush()


def _approval_prompt(action: str, detail: str) -> bool:
    """Show a proposed state-changing action and ask the user to approve it."""
    console.rule(f"Approve: {action}")
    console.print(detail)
    console.rule()
    answer = Prompt.ask("Allow this change?", choices=["y", "n"], default="n")
    return answer == "y"


def _read_key() -> str:
    """Read one keypress from stdin in raw mode, decoding arrow-key escapes."""
    import select

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            # Lone Esc, or the start of an arrow-key escape sequence (\x1b[A etc).
            if select.select([sys.stdin], [], [], 0.05)[0]:
                ch2 = sys.stdin.read(1)
                if ch2 == "[" and select.select([sys.stdin], [], [], 0.05)[0]:
                    code = sys.stdin.read(1)
                    return {"A": "up", "B": "down", "C": "right", "D": "left"}.get(code, "")
            return "esc"
        if ch in ("\r", "\n"):
            return "enter"
        if ch == " ":
            return "space"
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "k":
            return "up"
        if ch == "j":
            return "down"
        if ch == "\t":
            return "down"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _render_question_frame(
    header_trail: list[str],
    question: str,
    options: list[dict],
    multi_select: bool,
    cursor: int,
    selected: set[int],
    other_index: int,
) -> str:
    lines = []
    if header_trail:
        crumbs = [
            f"[bold cyan]{escape(h)}[/bold cyan]" if i == len(header_trail) - 1 else f"[dim]{escape(h)}[/dim]"
            for i, h in enumerate(header_trail)
        ]
        lines.append(" › ".join(crumbs))
        lines.append("")
    lines.append(f"[bold]{escape(question)}[/bold]")
    lines.append("")

    total = other_index + 1
    for i in range(total):
        is_cursor = i == cursor
        pointer = "[bold cyan]›[/bold cyan]" if is_cursor else " "
        if i == other_index:
            label_fmt = "[bold cyan]Type something...[/bold cyan]" if is_cursor else "[dim]Type something...[/dim]"
            lines.append(f"{pointer} {i + 1}. {label_fmt}")
            continue
        opt = options[i]
        box = ""
        if multi_select:
            box = "[bold green]●[/bold green] " if i in selected else "[dim]○[/dim] "
        label = escape(opt.get("label", ""))
        if is_cursor:
            label_fmt = f"[bold cyan]{label}[/bold cyan]"
        elif not multi_select and i in selected:
            label_fmt = f"[bold green]{label}[/bold green] [green]✓[/green]"
        else:
            label_fmt = label
        lines.append(f"{pointer} {i + 1}. {box}{label_fmt}")
        desc = opt.get("description")
        if desc:
            lines.append(f"      [dim]{escape(desc)}[/dim]")

    lines.append("")
    hint = "Space to toggle · Enter to confirm" if multi_select else "Enter to select"
    lines.append(f"[dim]{hint} · ↑/↓ or j/k to move · number to jump · Esc to skip[/dim]")
    return "\n".join(lines)


def _fallback_pick(
    header_trail: list[str], question: str, options: list[dict], multi_select: bool
) -> Optional[list[str]]:
    """Plain numbered-prompt picker used when raw terminal mode isn't available
    (no tty, piped stdin, or non-Unix)."""
    if header_trail:
        console.print(" › ".join(f"[dim]{escape(h)}[/dim]" for h in header_trail))
    console.print(f"[bold]{escape(question)}[/bold]")
    for i, opt in enumerate(options, 1):
        console.print(f"  {i}. {escape(opt.get('label', ''))}")
        if opt.get("description"):
            console.print(f"     [dim]{escape(opt['description'])}[/dim]")
    other_num = len(options) + 1
    console.print(f"  {other_num}. Type something...")
    label = "Pick option number(s), comma-separated (blank to skip)" if multi_select else "Pick option number (blank to skip)"
    raw = Prompt.ask(label, default="").strip()
    if not raw:
        return None

    def resolve(token: str) -> Optional[str]:
        token = token.strip()
        if not token:
            return None
        if token.isdigit():
            idx = int(token)
            if idx == other_num:
                free = Prompt.ask("Your answer").strip()
                return free or None
            if 1 <= idx <= len(options):
                return options[idx - 1]["label"]
            return None
        return token  # treat free text itself as the answer

    if multi_select:
        picks = [p for p in (resolve(t) for t in raw.split(",")) if p]
        return picks or None
    picked = resolve(raw)
    return [picked] if picked else None


def _interactive_pick(
    header_trail: list[str], question: str, options: list[dict], multi_select: bool
) -> Optional[list[str]]:
    """
    Claude-Code-style interactive picker for one question: arrow keys (or
    j/k) move the cursor, Space toggles a choice on multi-select questions,
    Enter confirms, Esc skips. Returns the chosen label(s), or None if
    skipped/cancelled. Falls back to a plain numbered prompt when stdin
    isn't an interactive TTY.
    """
    if termios is None or tty is None or not sys.stdin.isatty():
        return _fallback_pick(header_trail, question, options, multi_select)

    other_index = len(options)
    cursor = 0
    selected: set[int] = set()
    prev_lines = 0
    try:
        while True:
            frame = _render_question_frame(
                header_trail, question, options, multi_select, cursor, selected, other_index
            )
            if prev_lines:
                sys.stdout.write(f"\x1b[{prev_lines}A\x1b[J")
            with console.capture() as cap:
                console.print(frame, highlight=False)
            rendered = cap.get()
            sys.stdout.write(rendered)
            sys.stdout.flush()
            prev_lines = rendered.count("\n")

            total = other_index + 1
            key = _read_key()
            if key == "up":
                cursor = (cursor - 1) % total
            elif key == "down":
                cursor = (cursor + 1) % total
            elif key.isdigit() and key != "0":
                idx = int(key) - 1
                if 0 <= idx < total:
                    cursor = idx
            elif key == "space" and multi_select and cursor != other_index:
                selected.symmetric_difference_update({cursor})
            elif key == "enter":
                if cursor == other_index:
                    free = Prompt.ask("Your answer").strip()
                    return [free] if free else None
                if multi_select:
                    picks = selected or {cursor}
                    return [options[i]["label"] for i in sorted(picks)]
                return [options[cursor]["label"]]
            elif key == "esc":
                return None
    except KeyboardInterrupt:
        return None


def _ask_user_question_ui(questions: list) -> str:
    """
    Tool callback for ask_user_question: renders each question as an
    interactive picker (single- or multi-select) and returns a plain-text
    transcript of the user's answers for the model to read as the tool result.
    """
    if not questions:
        return "No questions provided."

    headers = [q.get("header") or (q.get("question", "")[:12] or f"Q{i + 1}") for i, q in enumerate(questions)]
    console.print()
    answers = []
    for i, q in enumerate(questions):
        options = q.get("options") or []
        if not options:
            continue
        trail = [f"{h} ✓" if j < i else h for j, h in enumerate(headers)]
        picks = _interactive_pick(trail, q.get("question", ""), options, bool(q.get("multi_select")))
        if picks is None:
            console.print("[yellow]→ skipped[/yellow]\n")
            answers.append((q.get("question", ""), None))
        else:
            console.print(f"[green]✓[/green] {', '.join(picks)}\n")
            answers.append((q.get("question", ""), picks))

    if not answers:
        return "No questions had options; nothing was asked."

    parts = []
    for question_text, picks in answers:
        answer_text = ", ".join(picks) if picks else "(skipped — no preference given)"
        parts.append(f"Q: {question_text}\nA: {answer_text}")
    return "\n\n".join(parts)


def _ask_streaming(
    agent: Agent,
    prompt: str,
    ui_state: dict,
    *,
    on_tool_call=None,
    on_approval=None,
    on_ask_question=None,
    thinking_label: str = "Thinking",
    header: str = "Agent",
) -> str:
    """
    agent.ask() with live token streaming: a spinner until the first token,
    then characters appear as they arrive. If the backend doesn't actually
    stream, the finished reply is typewriter-animated instead.
    """
    streamed: list[str] = []
    delay = 1.0 / ui_state["cps"] if (ui_state["typing"] and ui_state["cps"] > 0) else 0.0
    # Claude Code: Esc interrupts the running turn; keys typed meanwhile are
    # kept and pre-filled into the next prompt.
    jobs = getattr(getattr(agent, "tools", None), "jobs", None)

    def ctrl_b() -> None:
        # Claude Code: Ctrl+B sends the running shell command to the background.
        if jobs is not None and jobs.request_background():
            thinking.stop()
            sys.stdout.write("\n[moved to background - /jobs to check]\n")
            sys.stdout.flush()

    esc = EscapeInterrupt(enabled=ui_state.get("esc_interrupt", False), on_ctrl_b=ctrl_b)
    if esc.enabled:
        thinking_label = f"{thinking_label} (esc to interrupt)"
    thinking = Spinner(thinking_label).start()

    def show_token(token: str) -> None:
        thinking.stop()
        if not streamed:
            console.print(f"[bold magenta]{header}[/bold magenta]: ", end="")
        streamed.append(token)
        if delay:
            for ch in token:
                sys.stdout.write(ch)
                sys.stdout.flush()
                time.sleep(delay)
        else:
            sys.stdout.write(token)
            sys.stdout.flush()

    def wrapped_tool_call(name: str, args: dict, result: str) -> None:
        thinking.stop()
        if on_tool_call:
            on_tool_call(name, args, result)

    def wrapped_ask_question(questions: list) -> str:
        thinking.stop()
        if on_ask_question:
            # Interactive pickers read stdin themselves; stop listening for Esc.
            with esc.paused():
                return on_ask_question(questions)
        return "ask_user_question is unavailable here."

    wrapped_approval = None
    if on_approval is not None:
        def wrapped_approval(action: str, detail: str) -> bool:
            thinking.stop()
            with esc.paused():
                return on_approval(action, detail)

    try:
        with esc:
            reply = agent.ask(
                prompt,
                on_tool_call=wrapped_tool_call,
                on_approval=wrapped_approval,
                on_token=show_token,
                on_ask_question=wrapped_ask_question,
            )
    except KeyboardInterrupt:
        # A command may still be waited on by a tool worker thread the
        # interrupt never reached; stop it (background jobs keep running).
        if jobs is not None:
            jobs.kill_foreground()
        partial = "".join(streamed)
        agent.recover_from_interruption(partial)
        console.print("\n[yellow]Interrupted.[/yellow]")
        return partial or "(interrupted)"
    finally:
        thinking.stop()
        ui_state["typeahead"] = ui_state.get("typeahead", "") + esc.typeahead()

    if streamed:
        console.print()
    else:
        console.print(f"\n[bold magenta]{header}[/bold magenta]: ", end="")
        if ui_state["typing"]:
            _type_out(reply, ui_state["cps"])
        else:
            console.print(reply, markup=False, highlight=False)
    return reply


def _print_status_line(agent: Agent, cfg) -> None:
    """One-line footer shown right above the prompt: mode, model, tokens, flags."""
    flags = []
    if agent.plan_mode:
        flags.append("plan")
    if agent.require_approval:
        flags.append("approval")
    flag_str = f" · [yellow]{'+'.join(flags)}[/yellow]" if flags else ""
    total = agent.total_tokens_in + agent.total_tokens_out
    console.print(
        f"[dim]{agent.mode} · {agent.model.model_name} · "
        f"~{total:,} tokens · {len(agent.history)} msgs[/dim]{flag_str}"
    )


def _print_banner(cfg, agent: Agent, skill_registry, agent_memory, custom_commands) -> None:
    """Boxed welcome screen summarizing the session."""
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", justify="right")
    grid.add_column()
    grid.add_row("model", f"[bold]{cfg.model_name}[/bold]")
    if cfg.routing_mode == "hybrid":
        grid.add_row(
            "routing",
            f"hybrid · fast [bold]{cfg.fast_model or cfg.model_name}[/bold] · "
            f"reasoning [bold]{cfg.reasoning_model or cfg.model_name}[/bold]",
        )
    grid.add_row("project", str(cfg.project_root))
    grid.add_row(
        "skills",
        f"{len(skill_registry)} loaded" if skill_registry else "[yellow]none (use --skills-path)[/yellow]",
    )
    grid.add_row(
        "memory",
        f"{len(agent_memory.lessons)} lessons" if not agent_memory.is_empty() else "empty",
    )
    if agent.project_instructions:
        grid.add_row("instructions", "CLAUDE.md / AGENTS.md loaded")
    if custom_commands:
        grid.add_row("commands", ", ".join(f"/{n}" for n in custom_commands))
    grid.add_row(
        "limits",
        f"{cfg.max_iterations} iterations · {cfg.max_context_turns} turns · {cfg.command_timeout}s commands",
    )
    console.print(
        Panel(
            grid,
            title="[bold green]AI Agent[/bold green]",
            subtitle="[dim]Type / to see commands · Tab completes · /exit to quit[/dim]",
            border_style="green",
            expand=False,
            padding=(1, 2),
        )
    )


def _setup_readline(history_file: Path, commands: list[str]) -> None:
    """Persist prompt history across sessions and Tab-complete slash commands."""
    if readline is None:
        return
    try:
        if history_file.exists():
            readline.read_history_file(str(history_file))
        readline.set_history_length(1000)
    except (OSError, ValueError):
        pass
    atexit.register(_save_history, history_file)

    options = sorted(set(commands))

    def completer(text: str, state: int):
        matches = [c for c in options if c.startswith(text)] if text.startswith("/") else []
        return matches[state] if state < len(matches) else None

    readline.set_completer(completer)
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind("tab: complete")
    try:
        # Show every matching command on the first Tab instead of requiring
        # a second press, so typing "/" + Tab immediately lists candidates.
        readline.parse_and_bind("set show-all-if-ambiguous on")
    except Exception:
        pass


def _save_history(history_file: Path) -> None:
    try:
        readline.write_history_file(str(history_file))
    except OSError:
        pass


# Built-in commands handled after the custom-command lookup in the REPL loop,
# with the argument each one needs.
TASK_COMMANDS = {
    "continuous": "<task>", "iterate": "<task>", "autonomous": "<task>",
    "stream": "<task>", "autocorrect": "<file>",
}

SLASH_COMMANDS = [
    "/agent", "/approve", "/attach", "/audio", "/auto-skills", "/autocorrect", "/autonomous",
    "/best", "/changes", "/clear", "/clear-skills", "/commit", "/compact", "/config", "/continuous", "/cost",
    "/data", "/delete", "/delete-session", "/diff", "/doctor", "/exit", "/export", "/export-sft", "/forget",
    "/git", "/go", "/grep", "/help", "/hooks", "/http", "/image", "/images", "/init",
    "/iterate", "/jobs", "/keys", "/limits", "/lines", "/list", "/loop", "/mcp", "/media", "/memory", "/mkdir",
    "/mode", "/model", "/models", "/modes", "/new", "/outline", "/paste", "/patch", "/plan",
    "/read", "/reasoning", "/refine", "/reflect", "/remember", "/rename", "/resume", "/review",
    "/routing", "/save", "/search", "/sessions", "/skills", "/status", "/stream", "/syntax",
    "/task", "/tasks", "/test", "/todo", "/tokens", "/typing", "/undo", "/rewind", "/upload", "/use",
    "/video", "/videos", "/write",
]

# Short description per built-in command, used by the "/" command palette and
# by "did you mean" suggestions when a typed command doesn't match anything.
SLASH_COMMAND_HELP = {
    "/agent": "Delegate a subtask to a fresh subagent",
    "/approve": "Approve each file change before it applies",
    "/attach": "Upload a file into the chat",
    "/audio": "Transcribe and analyze audio",
    "/auto-skills": "Enable or disable automatic skill matching",
    "/autocorrect": "Auto-correct code errors",
    "/autonomous": "Full autonomous mode with task decomposition",
    "/best": "Sample N answers and keep the best",
    "/changes": "Show all file changes made this session",
    "/clear": "Reset conversation context",
    "/clear-skills": "Clear manually loaded skills",
    "/commit": "Stage all and commit",
    "/compact": "Compress old turns into persistent memory",
    "/config": "Open the settings panel, or /config <key> <value>",
    "/continuous": "Continuous coding with auto-continuation",
    "/cost": "Show estimated token usage this session",
    "/data": "Profile CSV/TSV/JSON data and optionally chart it",
    "/delete": "Delete a file from the project",
    "/delete-session": "Delete a saved conversation",
    "/diff": "Show git diff for project or file",
    "/doctor": "Check Ollama connectivity and model install",
    "/exit": "Exit the agent",
    "/export": "Export the conversation to a Markdown file",
    "/export-sft": "Export saved sessions as SFT training data",
    "/forget": "Clear all memory, or forget lesson number n",
    "/git": "Run git status, commit, log, branch",
    "/go": "Pick a session to switch into",
    "/grep": "Search codebase for regex/text with line numbers",
    "/help": "Show the command list",
    "/hooks": "Show lifecycle hooks from .agent/settings.json",
    "/http": "Fetch a URL and show the text response",
    "/image": "Analyze a picture with the vision model",
    "/images": "Analyze a picture with the vision model",
    "/init": "Scan project and generate a CLAUDE.md",
    "/iterate": "Iterative generation with self-improvement",
    "/jobs": "List background commands; /jobs <id> output, /jobs kill <id>",
    "/keys": "Show keyboard shortcuts (or type ?)",
    "/limits": "Show current capacity settings",
    "/lines": "Read specific lines with line numbers",
    "/list": "List files in the project",
    "/loop": "Run a goal autonomously until done",
    "/mcp": "Show configured MCP servers and discovered tools",
    "/media": "Auto-detect media type and analyze",
    "/memory": "Show persistent memory",
    "/mkdir": "Create a directory in the project",
    "/mode": "Switch agent mode",
    "/model": "Show or switch the active model",
    "/models": "List models exposed by the current provider",
    "/modes": "List available agent modes",
    "/new": "Start a fresh conversation",
    "/outline": "Show classes, functions, and symbols in file",
    "/paste": "Paste clipboard into the chat",
    "/patch": "Apply a patch to a file",
    "/plan": "Plan mode: agent plans, makes no changes",
    "/read": "Read a file's contents",
    "/reasoning": "Toggle native local-model reasoning",
    "/refine": "Answer, then critique and revise",
    "/reflect": "Extract lessons from this session into memory",
    "/remember": "Save a durable lesson to persistent memory",
    "/rename": "Rename the current conversation",
    "/resume": "Resume a saved session",
    "/review": "Review the current git diff",
    "/routing": "Show fast/reasoning model routing",
    "/save": "Save this conversation as a session",
    "/search": "Search the web",
    "/sessions": "List saved sessions",
    "/skills": "List skills, or search for matching skills",
    "/status": "Show session status dashboard",
    "/stream": "Long-context streaming generation",
    "/syntax": "Validate Python/JSON/YAML syntax",
    "/task": "Manage tasks (add, done, clear)",
    "/tasks": "Show the agent's task list",
    "/test": "Run test suite",
    "/todo": "Show the agent's task list",
    "/tokens": "Show estimated token usage this session",
    "/typing": "Toggle the typewriter animation / set speed",
    "/undo": "Revert last file modification (checkpoint)",
    "/rewind": "Restore files and conversation to before message N",
    "/upload": "Upload a file into the chat",
    "/use": "Keep a skill loaded for future requests",
    "/video": "Analyze a video (key frames + audio transcript)",
    "/videos": "Analyze a video (key frames + audio transcript)",
    "/write": "Write content to a file",
}


def _print_command_palette(custom_commands: dict) -> None:
    """Show every available /command with a short description (triggered by typing bare '/')."""
    table = Table(title="Commands (type to filter, e.g. /sess)")
    table.add_column("Command", style="bold cyan", no_wrap=True)
    table.add_column("Description")
    rows = {cmd: SLASH_COMMAND_HELP.get(cmd, "") for cmd in SLASH_COMMANDS}
    rows.update({f"/{name}": "[dim]custom command[/dim]" for name in custom_commands})
    for cmd in sorted(rows, key=str.lower):
        table.add_row(cmd, rows[cmd])
    console.print(table)
    console.print("[dim]Press Tab after / to autocomplete, or just keep typing.[/dim]")


def _suggest_commands(cmd_name: str, custom_commands: dict, limit: int = 3) -> list[str]:
    """Fuzzy-match an unrecognized /command against known commands for a 'did you mean' hint."""
    candidates = [c[1:] for c in SLASH_COMMANDS] + list(custom_commands)
    return [f"/{c}" for c in difflib.get_close_matches(cmd_name, candidates, n=limit, cutoff=0.5)]


def _print_shortcuts() -> None:
    """Claude Code's keyboard shortcuts as wired up in keybindings.py ('?')."""
    table = Table(title="Keyboard shortcuts", title_justify="left")
    table.add_column("Keys", style="bold cyan", no_wrap=True)
    table.add_column("Action")
    for keys, desc in SHORTCUTS:
        table.add_row(escape(keys), desc)
    console.print(table)
    if not HAVE_PROMPT_TOOLKIT:
        console.print("[yellow]Install prompt_toolkit to enable them: pip install prompt_toolkit[/yellow]")


_FILE_MENTION_BLOCK = re.compile(r"\n\n--- (\S+) ---\n.*?\n--- end \1 ---\n", re.S)


def _strip_file_mentions(text: str) -> str:
    """Undo _expand_file_mentions so a rewound prompt shows what was typed."""
    return _FILE_MENTION_BLOCK.sub("", text)


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal parts
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


def _print_transcript(agent: Agent) -> None:
    """Ctrl+O: the whole conversation, tool calls and results included."""
    messages = agent.history[1:]
    if not messages:
        console.print("[dim]Transcript is empty.[/dim]")
        return
    console.rule("Transcript (Ctrl+O)")
    for message in messages:
        role = message.get("role", "?")
        if role == "user":
            console.print("[bold cyan]● You[/bold cyan]")
        elif role == "assistant":
            console.print("[bold magenta]● Agent[/bold magenta]")
        elif role == "tool":
            console.print(f"[bold green]● Tool result[/bold green] [dim]{escape(str(message.get('name', '')))}[/dim]")
        else:
            console.print(f"[bold]● {escape(role)}[/bold]")
        text = _message_text(message)
        if text:
            console.print(text, markup=False, highlight=False)
        for call in message.get("tool_calls") or []:
            fn = call.get("function", call)
            console.print(
                f"  [dim]⎿ {escape(str(fn.get('name', '')))}({escape(str(fn.get('arguments', '')))})[/dim]"
            )
    console.rule()


def _print_skills(registry: SkillRegistry, query: str | None = None) -> None:
    if not registry:
        console.print("[yellow]No skills found.[/yellow]")
        return

    skills = registry.match(query, limit=20) if query else registry.all()
    if not skills:
        console.print("[yellow]No matching skills found.[/yellow]")
        return

    table = Table(title="Available Skills" if not query else f"Skills matching: {query}")
    table.add_column("Name", style="bold cyan", no_wrap=True)
    table.add_column("Description")

    for skill in skills:
        description = skill.description.replace("\n", " ")
        if len(description) > 120:
            description = description[:117].rstrip() + "..."
        table.add_row(skill.name, description)

    console.print(table)


def _print_modes(agent: Agent) -> None:
    table = Table(title="Agent Modes")
    table.add_column("Mode", style="bold cyan", no_wrap=True)
    table.add_column("Active", justify="center")
    for mode in agent.available_modes():
        table.add_row(mode, "✓" if mode == agent.mode else "")
    console.print(table)


def _print_limits(cfg) -> None:
    table = Table(title="Capacity Settings")
    table.add_column("Setting", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("max_context_turns", str(cfg.max_context_turns))
    table.add_row("max_iterations", str(cfg.max_iterations))
    table.add_row("max_auto_skills", str(cfg.max_auto_skills))
    table.add_row("skill_prompt_chars", str(cfg.skill_prompt_chars))
    table.add_row("command_timeout", f"{cfg.command_timeout}s")
    table.add_row(
        "list_output_limit",
        "unlimited" if cfg.list_output_limit <= 0 else str(cfg.list_output_limit),
    )
    table.add_row("include_ignored_files", str(cfg.include_ignored_files))
    console.print(table)


def _print_changes(tracker: ChangeTracker) -> None:
    """Display a rich table of all recorded changes."""
    stats = tracker.stats()
    if stats:
        table = Table(title="Session Changes — Summary")
        table.add_column("Action", style="bold", no_wrap=True)
        table.add_column("Count", justify="right")
        color_map = {
            "create": "green",
            "write": "yellow",
            "patch": "blue",
            "delete_file": "red",
            "delete_code": "red",
            "mkdir": "cyan",
        }
        for action, count in sorted(stats.items()):
            color = color_map.get(action, "white")
            table.add_row(f"[{color}]{action}[/{color}]", str(count))
        console.print(table)

    if not tracker.entries:
        console.print("[dim]No changes recorded yet.[/dim]")
        return

    detail_table = Table(title="Session Changes — Detail", show_lines=True)
    detail_table.add_column("Time", style="dim", no_wrap=True)
    detail_table.add_column("Action", no_wrap=True)
    detail_table.add_column("File")
    detail_table.add_column("Details", style="dim")

    color_map = {
        "create": "green",
        "write": "yellow",
        "patch": "blue",
        "delete_file": "red",
        "delete_code": "red",
        "mkdir": "cyan",
    }
    import time as _time
    for entry in tracker.entries:
        t = _time.strftime("%H:%M:%S", _time.localtime(entry.timestamp))
        color = color_map.get(entry.action, "white")
        detail_table.add_row(
            t,
            f"[{color}]{entry.action}[/{color}]",
            entry.path,
            entry.details,
        )
    console.print(detail_table)


def _read_multiline(label: str) -> str:
    console.print(f"[bold]{label}[/bold] Finish with a line containing EOF.")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == "EOF":
            break
        lines.append(line)
    return "\n".join(lines)


def _run_headless_cli(agent, session_store, prompt, output_format, schema, out, model_client) -> int:
    """`cli.py -p`: one fresh session, one prompt, result on ``out``; returns the exit code."""
    from core import headless as _headless

    session_id = uuid4().hex[:12]

    def save() -> None:
        session_store.save(
            session_id,
            agent.history,
            agent.mode,
            agent.tasks,
            title=" ".join(prompt.split())[:64] or "Headless run",
            plan_mode=agent.plan_mode,
            require_approval=agent.require_approval,
            model_name=model_client.model_name,
        )

    try:
        return _headless.run_headless(
            agent, prompt, output_format=output_format, schema=schema, out=out,
            session_id=session_id, on_finish=save,
        )
    finally:
        sys.stdout = out
        mcp = getattr(agent, "mcp", None)
        if mcp is not None:
            try:
                mcp.close()
            except Exception:
                pass


def _run_connected(project_root, session_id, headless, prompt, output_format, schema, out) -> int:
    """`cli.py --connect`: talk to the daemon instead of building a local agent."""
    from core.daemon import DaemonClient
    from core.remote import RemoteAgent, run_remote_repl

    try:
        client = DaemonClient()
        remote = RemoteAgent.connect(project_root, session_id=session_id, client=client)
    except Exception as exc:
        sys.stdout = out
        sys.stderr.write(
            f"Error: cannot reach the daemon ({exc}). Start it with: python daemon.py\n"
        )
        return 1
    if headless:
        from core import headless as _headless

        try:
            return _headless.run_headless(remote, prompt, output_format=output_format, schema=schema,
                                          out=out, session_id=remote.session_id)
        finally:
            sys.stdout = out

    def read_line():
        try:
            return input()
        except EOFError:
            return None

    def write(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    run_remote_repl(client, remote.session_id, read_line, write)
    return 0


@app.command()
def main(
    project_path: Optional[Path] = typer.Option(
        None,
        "--project-path",
        "-C",
        help="Path to the project the agent should work on.",
    ),
    print_prompt: Optional[str] = typer.Option(
        None,
        "--print",
        "-p",
        help="Headless: run this prompt, print the answer and exit (no REPL). "
        "Piped stdin is appended; '-p -' reads the prompt from stdin only.",
    ),
    output_format: str = typer.Option(
        "text",
        "--output-format",
        help="Headless output: text, json (one result object) or stream-json (NDJSON events).",
    ),
    connect: bool = typer.Option(
        False,
        "--connect",
        help="Use the running daemon (python daemon.py) instead of a local agent: "
        "a plain session client, or with -p one headless turn.",
    ),
    daemon_session: Optional[str] = typer.Option(
        None,
        "--session",
        help="With --connect: attach to this daemon session id (shared with other clients).",
    ),
    json_schema: Optional[Path] = typer.Option(
        None,
        "--json-schema",
        help="Headless: require a JSON reply matching this JSON Schema file (retried once on mismatch).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model name (e.g. llama3.1:8b, commandcode:deepseek/deepseek-v4-pro, "
        "claude-3-5-sonnet-20241022, lmarena:claude-3-5-sonnet-20241022, "
        "groq:llama-3.3-70b-versatile, cerebras:llama3.1-8b, mistral:mistral-small-latest, "
        "cohere:command-r-plus-08-2024, pollinations:openai, gemini:gemini-2.5-flash-lite, "
        "cloudflare:@cf/meta/llama-3.1-8b-instruct, ollama-cloud:gpt-oss:120b-cloud, "
        "llamacpp:local, strata:<model-id>; "
        "or any name if custom_model_url is set).",
    ),
    max_turns: Optional[int] = typer.Option(
        None,
        "--max-turns",
        help="Maximum number of recent turns to keep in context.",
    ),
    max_iterations: Optional[int] = typer.Option(
        None,
        "--max-iterations",
        help="Maximum agent tool/reasoning loop iterations.",
    ),
    max_auto_skills: Optional[int] = typer.Option(
        None,
        "--max-auto-skills",
        help="Maximum automatically matched skills per request.",
    ),
    skill_prompt_chars: Optional[int] = typer.Option(
        None,
        "--skill-prompt-chars",
        help="Maximum characters injected from each skill.",
    ),
    command_timeout: Optional[int] = typer.Option(
        None,
        "--command-timeout",
        help="Shell command timeout in seconds.",
    ),
    list_output_limit: Optional[int] = typer.Option(
        None,
        "--list-output-limit",
        help="Maximum files shown by /list. Use 0 for unlimited.",
    ),
    include_ignored_files: bool = typer.Option(
        False,
        "--include-ignored-files/--no-include-ignored-files",
        help="Include noisy folders such as .git, .venv, and __pycache__ in file listings.",
    ),
    reasoning: Optional[bool] = typer.Option(
        None,
        "--reasoning/--no-reasoning",
        help="Enable Ollama's native reasoning pass for supported local models.",
    ),
    skills_path: Optional[Path] = typer.Option(
        None,
        "--skills-path",
        help="Path to a directory containing Claude-style skills.",
    ),
) -> None:
    """
    Start an interactive REPL with the local AI agent (or, with -p, answer one prompt and exit).
    """
    headless = print_prompt is not None
    headless_out = sys.stdout
    headless_prompt = ""
    headless_schema = None
    if headless:
        from core import headless as _headless

        try:
            if output_format not in _headless.OUTPUT_FORMATS:
                raise _headless.HeadlessUsageError(
                    f"unknown --output-format '{output_format}'; use one of "
                    + ", ".join(_headless.OUTPUT_FORMATS)
                )
            headless_schema = _headless.load_schema(json_schema) if json_schema else None
            headless_prompt = _headless.build_prompt(print_prompt or "", sys.stdin)
        except _headless.HeadlessUsageError as exc:
            sys.stderr.write(f"Error: {exc}\n")
            raise typer.Exit(code=_headless.EXIT_USAGE)
        # Only the result goes to stdout; banners, warnings and anything the
        # agent prints go to stderr so json/stream-json output stays parseable.
        sys.stdout = sys.stderr
    elif json_schema is not None or output_format != "text":
        sys.stderr.write("Error: --output-format and --json-schema need -p/--print.\n")
        raise typer.Exit(code=2)
    # Default to this script's own directory, NOT the current working
    # directory. cli.py is sometimes launched by double-clicking it directly
    # (bypassing start_cli.bat, which does `cd` first) or from a shortcut
    # whose working directory can be anywhere — even a protected folder like
    # C:\Windows\System32, where the agent then fails trying to create
    # .agent_sessions/.agent_memory.json there. See webui.py's identical fix.
    cfg_project_root = project_path.resolve() if project_path else Path.cwd()
    cfg_skills_root = skills_path.resolve() if skills_path else None
    cfg = load_config(project_root=cfg_project_root, skills_root=cfg_skills_root)

    if model:
        cfg.model_name = model
    if max_turns is not None:
        cfg.max_context_turns = max_turns
    if max_iterations is not None:
        cfg.max_iterations = max_iterations
    if max_auto_skills is not None:
        cfg.max_auto_skills = max_auto_skills
    if skill_prompt_chars is not None:
        cfg.skill_prompt_chars = skill_prompt_chars
    if command_timeout is not None:
        cfg.command_timeout = command_timeout
    if list_output_limit is not None:
        cfg.list_output_limit = list_output_limit
    if reasoning is not None:
        cfg.reasoning_enabled = reasoning
    cfg.include_ignored_files = include_ignored_files

    if connect or daemon_session:
        raise typer.Exit(code=_run_connected(
            cfg.project_root, daemon_session or "", headless, headless_prompt, output_format,
            headless_schema, headless_out,
        ))

    tools = ProjectTools(
        project_root=cfg.project_root,
        command_timeout=cfg.command_timeout,
        include_ignored_files=cfg.include_ignored_files,
        restrict_to_project=cfg.restrict_to_project,
    )
    model_client = ModelClient(
        model_name=cfg.model_name,
        timeout=cfg.request_timeout,
        reasoning=cfg.reasoning_enabled,
        routing_mode=cfg.routing_mode,
        fast_model=cfg.fast_model,
        reasoning_model=cfg.reasoning_model,
        context_window_override=cfg.context_window,
    )
    # `--model` names one model, so one model must run. Without this, relay
    # routing would keep answering with the configured fast_model and the
    # flag would appear to do nothing.
    if model:
        model_client.select_model(model)
        cfg.model_name = model_client.model_name
        cfg.routing_mode = model_client.routing_mode
    skill_registry = SkillRegistry(cfg.skills_root)
    memory_path = cfg.memory_path or (cfg.project_root / ".agent_memory.json")
    agent_memory = AgentMemory.load(memory_path, max_lessons=cfg.memory_max_lessons)
    # Project hooks run shell commands, so they load only from trusted folders.
    # Headless runs never stop to ask: an untrusted folder's hooks stay off.
    settings = load_project_settings(cfg.project_root, ask=None if headless else prompt_trust)
    hook_manager = HookManager(settings["hooks"], cfg.project_root)
    agent = Agent(
        model=model_client,
        tools=tools,
        skills=skill_registry,
        mode=cfg.mode,
        max_context_turns=cfg.max_context_turns,
        max_iterations=cfg.max_iterations,
        restrict_to_project=cfg.restrict_to_project,
        max_auto_skills=cfg.max_auto_skills,
        skill_prompt_chars=cfg.skill_prompt_chars,
        mcp=MCPClientManager(cfg.mcp_servers, timeout=cfg.request_timeout),
        memory=agent_memory,
        compact_threshold=cfg.compact_threshold,
        loop_detection=cfg.loop_detection,
        subagent_max_concurrent=cfg.subagent_max_concurrent,
        verify_rollback=cfg.verify_rollback,
        lsp_diagnostics=cfg.lsp_diagnostics,
        sandbox_mode=cfg.sandbox_mode,
        lsp_timeout=cfg.lsp_timeout,
        tool_discovery=cfg.tool_discovery,
        tool_discovery_threshold=cfg.tool_discovery_threshold,
        skill_budget_tokens=cfg.skill_budget_tokens,
        skill_budget_percent=cfg.skill_budget_percent,
        subagent_max_depth=cfg.subagent_max_depth,
        loop_tool_repeat=cfg.loop_tool_repeat,
        loop_llm_check=cfg.loop_llm_check,
        loop_check_model=cfg.loop_check_model,
        project_instructions=_load_project_instructions(cfg.project_root),
        hooks=hook_manager,
    )
    
    # Initialize autonomous agent with advanced capabilities
    autonomous_config = AutonomousConfig(
        enable_auto_continuation=True,
        enable_iteration=True,
        enable_loops=True,
        enable_task_decomposition=True,
        enable_self_correction=True,
        enable_streaming=True,
    )
    autonomous = AutonomousAgent(agent, autonomous_config)

    def reload_hooks() -> None:
        """Re-read .agent/settings.json into the live agent."""
        fresh = load_project_settings(cfg.project_root, ask=prompt_trust)
        old_session = agent.hooks.session_id if agent.hooks else ""
        agent.hooks = HookManager(fresh["hooks"], cfg.project_root)
        if old_session:
            # Same session, new config: keep the id stable for hook scripts.
            agent.hooks.session_id = old_session
        agent._fire_hook("ConfigChange", {"source": str(settings_path(cfg.project_root))})

    session_store = SessionStore(cfg.project_root / ".agent_sessions")
    custom_commands = _load_custom_commands(cfg.project_root)
    # Typewriter animation settings for the agent's output.
    ui_state = {"typing": cfg.typing_animation, "cps": cfg.typing_cps}
    # Startup defaults a /config change persists (a resumed session's own
    # flags still win, as they do in Claude Code).
    agent.plan_mode = cfg.permission_mode == "plan"
    agent.require_approval = cfg.permission_mode == "default"
    agent.auto_use_skills = cfg.auto_use_skills

    if not cfg.project_root.exists():
        console.print(
            f"[red]Project path does not exist:[/red] {cfg.project_root}\n"
            "Start again with --project-path C:/path/to/your/project or update config.yaml."
        )
        raise typer.Exit(code=1)

    if headless:
        raise typer.Exit(code=_run_headless_cli(
            agent, session_store, headless_prompt, output_format, headless_schema, headless_out,
            model_client,
        ))

    saved_sessions = session_store.list_sessions()
    current_session_id = uuid4().hex[:12]
    current_session_title = "New chat"
    if saved_sessions:
        latest = saved_sessions[0]
        try:
            data = session_store.load(str(latest["id"]))
            stored_history = data.get("history")
            if isinstance(stored_history, list) and all(isinstance(item, dict) for item in stored_history):
                agent.history = stored_history
                current_session_id = str(data.get("id", latest["id"]))
                current_session_title = str(data.get("title") or "New chat")
                agent.tasks = data.get("tasks", []) if isinstance(data.get("tasks", []), list) else []
                if data.get("mode") in agent.available_modes():
                    agent.mode = data["mode"]
                agent.plan_mode = bool(data.get("plan_mode", False))
                agent.require_approval = bool(data.get("require_approval", False))
                stored_model = str(data.get("model_name") or "").strip()
                if stored_model and not model:
                    # Same collapse as set_active_model: a restored session
                    # must resume on the model it was using, not on whatever
                    # config.yaml's relay routing prefers today.
                    model_client.select_model(stored_model)
                    cfg.model_name = model_client.model_name
                    cfg.routing_mode = model_client.routing_mode
                    agent.model = model_client
                console.print(
                    f"[green]Resumed conversation[/green] {current_session_title} "
                    f"(id: {current_session_id})."
                )
        except (OSError, ValueError, KeyError):
            pass

    def save_active_session() -> None:
        nonlocal current_session_title
        if current_session_title == "New chat":
            first_user = next(
                (message.get("content") for message in agent.history if message.get("role") == "user"),
                None,
            )
            if first_user:
                current_session_title = " ".join(str(first_user).split())[:64]
        session_store.save(
            current_session_id,
            agent.history,
            agent.mode,
            agent.tasks,
            title=current_session_title,
            plan_mode=agent.plan_mode,
            require_approval=agent.require_approval,
            model_name=model_client.model_name,
        )

    def set_active_model(model_name: str) -> None:
        """Switch models in the live session.

        Rebuilding the client with ``routing_mode``/``fast_model`` copied
        straight from config is what broke model switching: under relay
        routing the copied fast_model answered every turn regardless of what
        the user asked for. ``select_model`` both sets the name and collapses
        routing to single, so the chosen model is the one that runs.
        """
        nonlocal model_client
        model_client.select_model(model_name)
        cfg.model_name = model_client.model_name
        cfg.routing_mode = model_client.routing_mode
        agent.model = model_client

    # A restored session (or config) may name a deleted Ollama model: show and
    # save the installed model that will actually answer.
    model_client.ensure_installed()
    cfg.model_name = model_client.model_name
    cfg.routing_mode = model_client.routing_mode
    model_hint = startup_model_hint(model_client)
    if model_hint:
        console.print(f"[yellow]{model_hint}[/yellow]")

    if not saved_sessions:
        save_active_session()

    _print_banner(cfg, agent, skill_registry, agent_memory, custom_commands)
    # ---- Claude Code keyboard shortcuts (keybindings.py) ----------------
    fast_toggle: dict = {"previous": None}

    def _cycle_mode() -> str:
        mode = cycle_permission_mode(agent)
        save_active_session()
        return mode

    def _toggle_thinking() -> str:
        cfg.reasoning_enabled = not bool(model_client.reasoning)
        model_client.reasoning = cfg.reasoning_enabled
        return f"Thinking {'on' if cfg.reasoning_enabled else 'off'}"

    def _toggle_fast() -> str:
        previous = fast_toggle["previous"]
        if previous is not None:
            fast_toggle["previous"] = None
            prev_model, prev_routing = previous
            set_active_model(prev_model)
            model_client.routing_mode = cfg.routing_mode = prev_routing
            save_active_session()
            return f"Fast mode off · {prev_model}"
        fast = (getattr(model_client, "fast_model", "") or "").strip()
        if not fast or fast == model_client.model_name:
            return "Fast mode: set fast_model in config.yaml first"
        fast_toggle["previous"] = (model_client.model_name, model_client.routing_mode)
        set_active_model(fast)
        save_active_session()
        return f"Fast mode on · {fast}"

    def _background_status() -> str:
        running = agent.tools.jobs.running(background_only=True)
        if not running:
            return ""
        return f"{len(running)} background job{'s' if len(running) > 1 else ''} (/jobs)"

    def _command_menu() -> dict[str, str]:
        menu = {cmd: SLASH_COMMAND_HELP.get(cmd, "") for cmd in SLASH_COMMANDS}
        menu.update({f"/{name}": "custom command" for name in custom_commands})
        return menu

    keys: Optional[ClaudeKeys] = None
    if HAVE_PROMPT_TOOLKIT and sys.stdin.isatty() and sys.stdout.isatty():
        try:
            keys = ClaudeKeys(
                hooks=ShortcutHooks(
                    mode_label=lambda: PERMISSION_LABELS[permission_mode(agent)],
                    cycle_mode=_cycle_mode,
                    toggle_thinking=_toggle_thinking,
                    toggle_fast=_toggle_fast,
                    todos=lambda: agent.render_tasks(),
                    background_status=_background_status,
                    show_shortcuts=_print_shortcuts,
                ),
                commands=_command_menu,
                project_root=cfg.project_root,
                history_file=cfg.project_root / ".agent_prompt_history",
            )
            ui_state["esc_interrupt"] = True
        except Exception as exc:  # odd terminals: fall back to plain input
            console.print(f"[yellow]Keyboard shortcuts disabled:[/yellow] {exc}")
            keys = None
    if keys is None:
        _setup_readline(
            cfg.project_root / ".agent_repl_history",
            SLASH_COMMANDS + [f"/{n}" for n in custom_commands],
        )

    def _pick_from(title: str, labels: list[str]) -> Optional[int]:
        """Numbered picker used by Alt+P and Esc Esc. Returns an index or None."""
        if not labels:
            return None
        console.rule(title)
        for i, label in enumerate(labels, 1):
            console.print(f"  [bold cyan]{i:>2}[/bold cyan]  {escape(label)}")
        choice = Prompt.ask("Number (Enter to cancel)", default="").strip()
        if not choice.isdigit() or not 1 <= int(choice) <= len(labels):
            return None
        return int(choice) - 1

    def _live(key: str, also=None):
        """Apply a setting to cfg (read live by /loop, /list, ...) and, optionally, elsewhere."""

        def apply(value) -> None:
            if also is not None:
                also(value)
            if hasattr(cfg, key):
                setattr(cfg, key, value)

        return apply

    def _set_permission(mode: str) -> None:
        agent.plan_mode = mode == "plan"
        agent.require_approval = mode == "default"
        save_active_session()

    def _set_model(name: str) -> None:
        set_active_model(name)
        save_active_session()

    def _set_reasoning(on: bool) -> None:
        model_client.reasoning = on

    def _set_memory_limit(n: int) -> None:
        if agent.memory is not None:
            agent.memory.max_lessons = n

    def _settings() -> list[Setting]:
        """Everything /config can change, Claude Code settings-panel style."""
        S = Setting
        return [
            S("model_name", "Model", "text",
              "Model that answers: an Ollama name or provider:model. Alt+P picks from a list.",
              get=lambda: model_client.model_name, apply=_live("model_name", _set_model),
              env="AI_AGENT_MODEL"),
            S("permission_mode", "Permission mode", "choice",
              "default = ask before edits, accept-edits, plan = no changes. Shift+Tab cycles it.",
              get=lambda: permission_mode(agent), apply=_live("permission_mode", _set_permission),
              choices=lambda: PERMISSION_MODES, env="AI_AGENT_PERMISSION_MODE"),
            S("mode", "Agent mode", "choice", "Role prompt the agent works under (see /modes).",
              get=lambda: agent.mode, apply=_live("mode", lambda v: agent.set_mode(v)),
              choices=lambda: agent.available_modes(), env="AI_AGENT_MODE"),
            S("reasoning_enabled", "Thinking", "bool",
              "Native reasoning for local models that support it. Alt+T toggles it.",
              get=lambda: bool(model_client.reasoning),
              apply=_live("reasoning_enabled", _set_reasoning), env="AI_AGENT_REASONING"),
            S("routing_mode", "Model routing", "choice",
              "single = one model; hybrid/relay = fast_model for easy turns, reasoning_model for hard ones.",
              get=lambda: model_client.routing_mode,
              apply=_live("routing_mode", lambda v: setattr(model_client, "routing_mode", v)),
              choices=lambda: ("single", "hybrid", "relay"), env="AI_AGENT_ROUTING_MODE"),
            S("fast_model", "Fast model", "text", "Model for quick turns (routing) and Alt+O fast mode.",
              get=lambda: model_client.fast_model,
              apply=_live("fast_model", lambda v: setattr(model_client, "fast_model", v)),
              env="AI_AGENT_FAST_MODEL"),
            S("reasoning_model", "Reasoning model", "text", "Model for hard turns under hybrid/relay routing.",
              get=lambda: model_client.reasoning_model,
              apply=_live("reasoning_model", lambda v: setattr(model_client, "reasoning_model", v)),
              env="AI_AGENT_REASONING_MODEL"),
            S("auto_use_skills", "Auto skills", "bool", "Load matching skills automatically for each request.",
              get=lambda: agent.auto_use_skills,
              apply=_live("auto_use_skills", lambda v: setattr(agent, "auto_use_skills", v)),
              env="AI_AGENT_AUTO_SKILLS"),
            S("max_auto_skills", "Max auto skills", "int", "How many skills may load automatically per request.",
              get=lambda: agent.max_auto_skills, minimum=0,
              apply=_live("max_auto_skills", lambda v: setattr(agent, "max_auto_skills", v)),
              env="AI_AGENT_MAX_AUTO_SKILLS"),
            S("skill_prompt_chars", "Skill prompt size", "int", "Characters of each skill put in the prompt.",
              get=lambda: agent.skill_prompt_chars, minimum=0,
              apply=_live("skill_prompt_chars", lambda v: setattr(agent, "skill_prompt_chars", v)),
              env="AI_AGENT_SKILL_PROMPT_CHARS"),
            S("max_context_turns", "Context turns", "int", "Exchanges kept in context (0 = no limit).",
              get=lambda: agent.max_context_turns, minimum=0,
              apply=_live("max_context_turns", lambda v: setattr(agent, "max_context_turns", v)),
              env="AI_AGENT_MAX_TURNS"),
            S("max_iterations", "Max tool iterations", "int", "Tool-call rounds allowed in one turn.",
              get=lambda: agent.max_iterations, minimum=1,
              apply=_live("max_iterations", lambda v: setattr(agent, "max_iterations", v)),
              env="AI_AGENT_MAX_ITERATIONS"),
            S("compact_threshold", "Auto-compact at", "int",
              "Messages in history before old turns are compacted into memory (0 = off).",
              get=lambda: agent.compact_threshold, minimum=0,
              apply=_live("compact_threshold", lambda v: setattr(agent, "compact_threshold", v)),
              env="AI_AGENT_COMPACT_THRESHOLD"),
            S("memory_max_lessons", "Memory lessons", "int", "Lessons kept in persistent memory.",
              get=lambda: agent.memory.max_lessons if agent.memory else cfg.memory_max_lessons, minimum=1,
              apply=_live("memory_max_lessons", _set_memory_limit), env="AI_AGENT_MEMORY_MAX_LESSONS"),
            S("command_timeout", "Command timeout", "int", "Seconds a foreground shell command may run.",
              get=lambda: agent.tools.command_timeout, minimum=1,
              apply=_live("command_timeout", lambda v: setattr(agent.tools, "command_timeout", v)),
              env="AI_AGENT_COMMAND_TIMEOUT"),
            S("request_timeout", "Request timeout", "int", "Seconds to wait for a model response.",
              get=lambda: cfg.request_timeout, minimum=1, env="AI_AGENT_REQUEST_TIMEOUT"),
            S("list_output_limit", "List output limit", "int", "Max entries /list and list_files show (0 = all).",
              get=lambda: cfg.list_output_limit, minimum=0, apply=_live("list_output_limit"),
              env="AI_AGENT_LIST_OUTPUT_LIMIT"),
            S("include_ignored_files", "Include ignored files", "bool",
              "Show .gitignore'd files in listings and searches.",
              get=lambda: agent.tools.include_ignored_files,
              apply=_live("include_ignored_files", lambda v: setattr(agent.tools, "include_ignored_files", v)),
              env="AI_AGENT_INCLUDE_IGNORED_FILES"),
            S("restrict_to_project", "Restrict to project", "bool",
              "Keep file tools inside the project folder. Takes effect on restart.",
              get=lambda: cfg.restrict_to_project, env="AI_AGENT_RESTRICT_TO_PROJECT"),
            S("loop_max_cycles", "Loop max cycles", "int", "Default cycle cap for /loop.",
              get=lambda: cfg.loop_max_cycles, minimum=1, apply=_live("loop_max_cycles"),
              env="AI_AGENT_LOOP_MAX_CYCLES"),
            S("loop_interval_seconds", "Loop interval", "float", "Default seconds between /loop cycles.",
              get=lambda: cfg.loop_interval_seconds, minimum=0, apply=_live("loop_interval_seconds"),
              env="AI_AGENT_LOOP_INTERVAL"),
            S("typing_animation", "Typing animation", "bool", "Typewriter effect for replies that do not stream.",
              get=lambda: ui_state["typing"],
              apply=_live("typing_animation", lambda v: ui_state.__setitem__("typing", v)),
              env="AI_AGENT_TYPING"),
            S("typing_cps", "Typing speed", "int", "Characters per second for the typing animation.",
              get=lambda: ui_state["cps"], minimum=1,
              apply=_live("typing_cps", lambda v: ui_state.__setitem__("cps", v)),
              env="AI_AGENT_TYPING_CPS"),
        ]

    def _print_settings(settings: list[Setting]) -> None:
        table = Table(title=f"Settings ({cfg.config_path.name if cfg.config_path else 'not saved'})")
        table.add_column("Key", style="bold cyan", no_wrap=True)
        table.add_column("Value", style="green")
        table.add_column("About", style="dim")
        for setting in settings:
            note = "" if setting.apply else " [restart]"
            table.add_row(setting.key, escape(format_value(setting, setting.current())),
                          escape(setting.description + note))
        console.print(table)
        console.print("[dim]/config <key> <value> to change one. /config alone opens the panel.[/dim]")

    def _rewind_turns() -> list:
        """(history index, text, changed-files flag) for each earlier user message."""
        return [
            (i, _message_text(m), bool(agent.checkpoint_for_cut(i)))
            for i, m in enumerate(agent.history)
            if i > 0
            and m.get("role") == "user"
            and not _message_text(m).startswith("[SessionStart hook context]")
        ][-15:]

    def _do_rewind(cut: int, files: bool = True, conversation: bool = True) -> None:
        try:
            result = agent.rewind_to(cut, restore_files=files, restore_conversation=conversation)
        except ValueError as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            return
        if conversation:
            save_active_session()
        parts = []
        if conversation:
            parts.append(f"{result.removed_messages} message(s) removed")
        if files:
            parts.append(f"{len(result.restored_files)} file(s) restored")
        console.print(f"[green]Rewound[/green]: {', '.join(parts)}.")
        if result.restored_files:
            for name in result.restored_files[:10]:
                console.print(f"  [dim]{escape(name)}[/dim]")
            if len(result.restored_files) > 10:
                console.print(f"  [dim]... and {len(result.restored_files) - 10} more[/dim]")
        if result.note:
            console.print(f"[yellow]{escape(result.note)}[/yellow]")
        if conversation:
            console.print("Edit and resend the prompt below.")
            keys.queue_default(_strip_file_mentions(result.prompt))

    def handle_key_action(action: KeyAction) -> Optional[str]:
        """Run a prompt-ending shortcut. Returns a line to dispatch, or None."""
        if action.name == "exit":
            return "/exit"
        if action.name == "paste":
            return f"/paste {action.text}".rstrip()
        if action.name == "transcript":
            _print_transcript(agent)
            keys.queue_default(action.text)
            return None
        if action.name == "model_picker":
            keys.queue_default(action.text)
            try:
                names = model_client.list_available_models()
            except Exception as exc:
                console.print(f"[yellow]Could not list provider models:[/yellow] {exc}")
                return None
            labels = [f"{n}  (current)" if n == model_client.model_name else n for n in names]
            index = _pick_from("Select model (Alt+P)", labels)
            return f"/model {names[index]}" if index is not None else None
        if action.name == "rewind":
            turns = [
                (i, _message_text(m))
                for i, m in enumerate(agent.history)
                if i > 0
                and m.get("role") == "user"
                and not _message_text(m).startswith("[SessionStart hook context]")
            ][-15:]
            if not turns:
                console.print("[dim]Nothing to rewind to yet.[/dim]")
                return None
            labels = [" ".join(_strip_file_mentions(text).split())[:90] for _, text in turns]
            index = _pick_from("Rewind: restore the conversation to before…", labels)
            if index is None:
                return None
            cut, text = turns[index]
            _do_rewind(cut)
            return None
        return None

    _print_help(custom_commands)

    for name, status in agent.mcp.status().items():
        if status.get("connected"):
            console.print(
                f"[green]MCP connected:[/green] {name} "
                f"({status.get('tools', 0)} tools)"
            )
        else:
            console.print(f"[yellow]MCP connection issue:[/yellow] {name}: {status.get('error')}")

    started = agent._fire_hook("SessionStart", {"source": "startup"})
    if started is not None and started.context:
        # A SessionStart hook's stdout is extra context for the model.
        agent.history.append(
            {"role": "user", "content": f"[SessionStart hook context]\n{started.context}"}
        )

    while True:
        try:
            _print_status_line(agent, cfg)
            if keys is not None:
                keys.queue_default(ui_state.pop("typeahead", ""))
                user_input = keys.prompt()
            else:
                user_input = Prompt.ask("[bold cyan]You[/bold cyan]")
        except (KeyboardInterrupt, EOFError):
            console.print("\nExiting.")
            break

        if isinstance(user_input, KeyAction):
            user_input = handle_key_action(user_input)
            if user_input is None:
                continue

        stripped = user_input.strip().lstrip("\ufeff")
        if not stripped:
            continue

        if stripped == "/config" or stripped.startswith("/config "):
            rest = stripped[len("/config"):].strip()
            settings = _settings()
            if not rest and keys is not None:
                try:
                    changes = SettingsPanel(settings, cfg.config_path).run()
                except Exception as exc:
                    console.print(f"[yellow]Settings panel unavailable:[/yellow] {escape(str(exc))}")
                    _print_settings(settings)
                    continue
                for line in changes:
                    console.print(f"[green]✓[/green] {escape(line)}")
                if not changes:
                    console.print("[dim]No settings changed.[/dim]")
                continue
            if not rest or rest in {"list", "ls"}:
                _print_settings(settings)
                continue
            name, _, raw = rest.partition(" ")
            setting = find_setting(settings, name)
            if setting is None:
                close = difflib.get_close_matches(name, [s.key for s in settings], n=3, cutoff=0.5)
                hint = f" Did you mean {', '.join(close)}?" if close else " Try /config list."
                console.print(f"[yellow]Unknown setting: {escape(name)}.{hint}[/yellow]")
                continue
            if not raw.strip():
                console.print(
                    f"[bold cyan]{setting.key}[/bold cyan] = "
                    f"[green]{escape(format_value(setting, setting.current()))}[/green]\n"
                    f"[dim]{escape(setting.description)}[/dim]"
                )
                continue
            try:
                line = apply_change(setting, parse_value(setting, raw), cfg.config_path)
            except (ValueError, OSError) as exc:
                console.print(f"[red]{escape(str(exc))}[/red]")
                continue
            console.print(f"[green]✓[/green] {escape(line)}")
            continue

        if stripped in {"?", "/keys", "/shortcuts"}:
            _print_shortcuts()
            continue

        if stripped == "/":
            _print_command_palette(custom_commands)
            continue

        if stripped in {"/exit", ":q"}:
            save_active_session()
            console.print("Goodbye.")
            break

        if stripped in {"/help", ":h"}:
            _print_help(custom_commands)
            continue

        if stripped == "/hooks" or stripped == "/hooks reload":
            if stripped.endswith("reload"):
                reload_hooks()
                console.print(f"[green]Reloaded[/green] {settings_path(cfg.project_root)}")
            lines = agent.hooks.describe() if agent.hooks else []
            if not lines:
                console.print("[dim]No hooks configured.[/dim]")
                console.print(
                    f"Add them to {settings_path(cfg.project_root)}, then /hooks reload. Example:\n"
                    '{"hooks": {"PreToolUse": [{"matcher": "run_command", '
                    '"command": "python check.py"}]}}\n'
                    "Events: PreToolUse, PostToolUse, UserPromptSubmit, Stop. The hook gets JSON on "
                    "stdin; exit 2 blocks and its stderr goes back to the model.",
                    markup=False,
                )
            else:
                for line in lines:
                    console.print(line, markup=False, highlight=False)
            continue

        # "!cmd" runs a shell command directly.
        if stripped.startswith("!") and len(stripped) > 1:
            shell_cmd = stripped[1:].strip()
            console.print(f"$ {shell_cmd}", markup=False, highlight=False, style="dim")
            bang_jobs = agent.tools.jobs
            with EscapeInterrupt(
                enabled=ui_state.get("esc_interrupt", False),
                on_ctrl_b=bang_jobs.request_background,
            ) as listener:
                try:
                    out = agent.tools.run_command(shell_cmd)
                except KeyboardInterrupt:
                    bang_jobs.kill_foreground()
                    out = "Interrupted."
            ui_state["typeahead"] = ui_state.get("typeahead", "") + listener.typeahead()
            console.print(out, markup=False, highlight=False)
            continue

        if stripped == "/jobs" or stripped.startswith("/jobs "):
            parts = stripped.split()
            job_tools = agent.tools
            if len(parts) == 1:
                console.print(job_tools.command_output(None), markup=False, highlight=False)
            elif parts[1] == "kill" and len(parts) > 2:
                console.print(job_tools.kill_command(parts[2]), markup=False, highlight=False)
            else:
                console.print(job_tools.command_output(parts[1]), markup=False, highlight=False)
            continue

        # "#note" saves a lesson to persistent memory.
        if stripped.startswith("#") and len(stripped) > 1:
            note = stripped[1:].strip()
            if agent.memory and agent.memory.add_lesson(note):
                console.print(f"[green]Remembered:[/green] {escape(note)}")
            else:
                console.print("[yellow]Not saved (empty, duplicate, or memory disabled).[/yellow]")
            continue

        if stripped.startswith("/http "):
            url = stripped.split(maxsplit=1)[1]
            try:
                text = fetch_url(url)
                console.rule(f"Response from {url}")
                console.print(text)
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error fetching URL:[/red] {exc}")
            continue

        if stripped.startswith("/search "):
            query = stripped.split(maxsplit=1)[1]
            try:
                text = search_web(query)
                console.rule(f"Search results for: {query}")
                console.print(text)
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error searching web:[/red] {exc}")
            continue

        if stripped.startswith("/read "):
            path = stripped.split(maxsplit=1)[1]
            try:
                console.rule(path)
                console.print(tools.read_file(path))
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error reading file:[/red] {exc}")
            continue

        if stripped == "/list" or stripped.startswith("/list "):
            subdir = stripped.split(maxsplit=1)[1] if " " in stripped else None
            try:
                files = tools.list_files(subdir=subdir)
                if not files:
                    console.print("[yellow]No files found.[/yellow]")
                else:
                    shown_files = (
                        files
                        if cfg.list_output_limit <= 0
                        else files[: cfg.list_output_limit]
                    )
                    for path in shown_files:
                        console.print(path.relative_to(tools.project_root))
                    if cfg.list_output_limit > 0 and len(files) > cfg.list_output_limit:
                        console.print(
                            f"[dim]... {len(files) - cfg.list_output_limit} more files. "
                            "Use /list <subdir> to narrow the output.[/dim]"
                        )
            except Exception as exc:
                console.print(f"[red]Error listing files:[/red] {exc}")
            continue

        if stripped.startswith("/write "):
            path = stripped.split(maxsplit=1)[1]
            content = _read_multiline("Enter file content.")
            try:
                tools.write_file(path, content)
                console.print(f"[green]Wrote file:[/green] {path}")
            except Exception as exc:
                console.print(f"[red]Error writing file:[/red] {exc}")
            continue

        if stripped.startswith("/patch "):
            path = stripped.split(maxsplit=1)[1]
            old_snippet = _read_multiline("Enter old snippet.")
            new_snippet = _read_multiline("Enter new snippet.")
            try:
                changed = tools.apply_patch(path, old_snippet, new_snippet)
                if changed:
                    console.print(f"[green]Patched file:[/green] {path}")
                else:
                    console.print("[yellow]Old snippet not found. No changes made.[/yellow]")
            except Exception as exc:
                console.print(f"[red]Error patching file:[/red] {exc}")
            continue

        if stripped.startswith("/delete "):
            path = stripped.split(maxsplit=1)[1]
            try:
                deleted = tools.delete_file(path)
                if deleted:
                    console.print(f"[green]Deleted file:[/green] {path}")
                else:
                    console.print(f"[yellow]File not found:[/yellow] {path}")
            except Exception as exc:
                console.print(f"[red]Error deleting file:[/red] {exc}")
            continue

        if stripped.startswith("/mkdir "):
            path = stripped.split(maxsplit=1)[1]
            try:
                result_path = tools.create_directory(path)
                console.print(f"[green]Created directory:[/green] {result_path}")
            except Exception as exc:
                console.print(f"[red]Error creating directory:[/red] {exc}")
            continue

        if stripped == "/changes" or stripped.startswith("/changes "):
            sub = stripped.split(maxsplit=1)[1] if " " in stripped else None
            if sub == "clear":
                tools.changes.clear()
                console.print("[green]Changes log cleared.[/green]")
            else:
                _print_changes(tools.changes)
            continue

        if stripped == "/skills" or stripped.startswith("/skills "):
            query = stripped.split(maxsplit=1)[1] if " " in stripped else None
            _print_skills(skill_registry, query=query)
            continue

        if stripped.startswith("/use "):
            skill_name = stripped.split(maxsplit=1)[1]
            try:
                skill = agent.activate_skill(skill_name)
                console.print(f"[green]Loaded skill:[/green] {skill.name}")
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")
            continue

        if stripped == "/clear-skills":
            agent.clear_skills()
            console.print("[green]Manual skills cleared.[/green]")
            continue

        if stripped.startswith("/auto-skills"):
            parts = stripped.split(maxsplit=1)
            if len(parts) == 1:
                state = "on" if agent.auto_use_skills else "off"
                console.print(f"Auto skill matching is [bold]{state}[/bold].")
                continue
            value = parts[1].lower()
            if value not in {"on", "off"}:
                console.print("[red]Use /auto-skills on or /auto-skills off.[/red]")
                continue
            agent.auto_use_skills = value == "on"
            console.print(f"[green]Auto skill matching {value}.[/green]")
            continue

        if stripped == "/modes":
            _print_modes(agent)
            continue

        if stripped == "/models":
            try:
                models = model_client.list_available_models()
                console.print("[bold]Available models[/bold]")
                for model_name in models:
                    marker = " *" if model_name == model_client.model_name else ""
                    console.print(f"  {model_name}{marker}")
            except Exception as exc:
                console.print(f"[yellow]Could not list provider models:[/yellow] {exc}")
            continue

        if stripped == "/model" or stripped.startswith("/model "):
            if stripped == "/model":
                console.print(f"Current model: [bold]{model_client.model_name}[/bold]")
                continue
            selected_model = stripped.split(maxsplit=1)[1].strip()
            if not selected_model:
                console.print("Use /model <name>.")
                continue
            set_active_model(selected_model)
            save_active_session()
            console.print(f"[green]Model switched to:[/green] {selected_model}")
            continue

        if stripped == "/reasoning" or stripped.startswith("/reasoning "):
            parts = stripped.split(maxsplit=1)
            if len(parts) == 1:
                state = "on" if model_client.reasoning else "off"
                console.print(f"Native reasoning is [bold]{state}[/bold].")
                continue
            value = parts[1].strip().lower()
            if value not in {"on", "off"}:
                console.print("[yellow]Use /reasoning on or /reasoning off.[/yellow]")
                continue
            cfg.reasoning_enabled = value == "on"
            model_client.reasoning = cfg.reasoning_enabled
            console.print(f"[green]Native reasoning {value}.[/green]")
            continue

        if stripped == "/routing":
            console.print(
                f"Routing: [bold]{model_client.routing_mode}[/bold]\n"
                f"Fast model: [bold]{model_client.fast_model or model_client.model_name}[/bold]\n"
                f"Reasoning model: [bold]{model_client.reasoning_model or model_client.model_name}[/bold]\n"
                f"Last selected: [bold]{model_client.last_routed_model or 'none yet'}[/bold]"
            )
            continue

        if stripped == "/limits":
            _print_limits(cfg)
            continue

        if stripped == "/mcp":
            statuses = agent.mcp.status() if agent.mcp else {}
            if not statuses:
                console.print("No MCP servers configured. Add entries under mcp_servers in config.yaml.")
            for name, status in statuses.items():
                state = "connected" if status.get("connected") else "disconnected"
                color = "green" if status.get("connected") else "yellow"
                console.print(
                    f"[{color}]{name}: {state}[/{color}] — "
                    f"{status.get('tools', 0)} tools"
                )
                if status.get("error"):
                    console.print(f"  [dim]{status['error']}[/dim]")
            continue

        if stripped == "/mode" or stripped.startswith("/mode "):
            if stripped == "/mode":
                console.print(f"Current mode: [bold]{agent.mode}[/bold]")
                continue
            mode_name = stripped.split(maxsplit=1)[1]
            try:
                agent.set_mode(mode_name)
                save_active_session()
                console.print(f"[green]Mode switched to:[/green] {agent.mode}")
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")
            continue

        if stripped == "/diff" or stripped.startswith("/diff "):
            target_file = stripped.split(maxsplit=1)[1] if " " in stripped else None
            diff_text = tools.git_diff(file_path=target_file)
            console.rule("Git Diff")
            console.print(diff_text)
            console.rule()
            continue

        if stripped.startswith("/git "):
            subcmd = stripped.split(maxsplit=1)[1]
            output = tools.run_command(f"git {subcmd}")
            console.rule(f"git {subcmd}")
            console.print(output)
            console.rule()
            continue

        if stripped == "/rewind" or stripped.startswith("/rewind "):
            args = stripped.split()[1:]
            files = "--conversation" not in args
            conversation = "--files" not in args
            number = next((a for a in args if a.isdigit()), None)
            turns = _rewind_turns()
            if not turns:
                console.print("[dim]Nothing to rewind to yet.[/dim]")
                continue
            if number is None:
                for n, (_, text, changed) in enumerate(turns, 1):
                    mark = "files" if changed else "chat "
                    console.print(f"  {n:>2}. [dim]{mark}[/dim] {escape(' '.join(_strip_file_mentions(text).split())[:90])}")
                console.print("[dim]/rewind N [--files|--conversation] — go back to before message N[/dim]")
                continue
            n = int(number)
            if not 1 <= n <= len(turns):
                console.print(f"[yellow]Pick a number from 1 to {len(turns)}.[/yellow]")
                continue
            _do_rewind(turns[n - 1][0], files, conversation)
            continue

        if stripped == "/undo" or stripped.startswith("/undo "):
            path = stripped.split(maxsplit=1)[1] if " " in stripped else None
            res = tools.undo_last_change(path)
            console.print(f"[yellow]{res}[/yellow]")
            continue

        if stripped.startswith("/grep "):
            query = stripped.split(maxsplit=1)[1]
            res = tools.grep_search(query)
            console.rule(f"Grep: {query}")
            console.print(res)
            console.rule()
            continue

        if stripped.startswith("/outline "):
            path = stripped.split(maxsplit=1)[1]
            res = tools.get_outline(path)
            console.rule(f"Outline: {path}")
            console.print(res)
            console.rule()
            continue

        if stripped.startswith("/lines "):
            parts = stripped.split()
            path = parts[1]
            s = int(parts[2]) if len(parts) > 2 else 1
            e = int(parts[3]) if len(parts) > 3 else 100
            try:
                res = tools.read_lines(path, start_line=s, end_line=e)
                console.rule(f"{path} ({s}-{e})")
                console.print(res)
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error:[/red] {exc}")
            continue

        if stripped.startswith("/syntax "):
            path = stripped.split(maxsplit=1)[1]
            res = tools.validate_syntax(path)
            color = "green" if "OK" in res else "red"
            console.print(f"[{color}]{res}[/{color}]")
            continue

        if stripped == "/test" or stripped.startswith("/test "):
            cmd = stripped.split(maxsplit=1)[1] if " " in stripped else "pytest -v"
            console.print(f"[dim]Running test: {cmd}[/dim]")
            res = tools.run_command(cmd)
            console.rule(cmd)
            console.print(res)
            console.rule()
            continue

        if stripped == "/compact":
            with Spinner("Compressing context into memory"):
                res = agent.compact()
            console.print(f"[green]{res}[/green]")
            continue

        if stripped == "/clear":
            dropped = agent.clear_history()
            console.print(f"[green]Context cleared.[/green] Dropped {dropped} message(s). "
                          "Memory, tasks, skills, and mode kept.")
            continue

        if stripped == "/init":
            console.print("[dim]Scanning project to generate CLAUDE.md...[/dim]")
            try:
                files = tools.list_files()
                rels = [str(p.relative_to(tools.project_root)) for p in files]
                listing = "\n".join(rels[:200])
                if len(rels) > 200:
                    listing += f"\n...(+{len(rels) - 200} more files)"
                # Pull snippets from a few telling top-level files.
                snippet_targets = [
                    "README.md", "readme.md", "pyproject.toml", "package.json",
                    "requirements.txt", "Cargo.toml", "go.mod", "config.yaml",
                ]
                snippets = []
                for name in snippet_targets:
                    path = tools.project_root / name
                    if path.is_file():
                        try:
                            body = path.read_text(encoding="utf-8")[:1500]
                        except OSError:
                            continue
                        snippets.append(f"--- {name} ---\n{body}")
                snippet_text = "\n\n".join(snippets) or "(no manifest/readme files found)"
                content = agent.generate_project_instructions(listing, snippet_text)
                target = tools.project_root / "CLAUDE.md"
                if target.exists():
                    answer = Prompt.ask(
                        f"{target.name} exists. Overwrite?", choices=["y", "n"], default="n"
                    )
                    if answer != "y":
                        console.print("[yellow]Kept existing CLAUDE.md. Not written.[/yellow]")
                        continue
                tools.write_file("CLAUDE.md", content)
                agent.project_instructions = _load_project_instructions(cfg.project_root)
                console.print(f"[green]Wrote {target} and loaded it as project instructions.[/green]")
            except Exception as exc:
                console.print(f"[red]Error during /init:[/red] {exc}")
            continue

        if stripped == "/memory":
            mem = agent.memory
            if mem is None or mem.is_empty():
                console.print("[dim]Persistent memory is empty.[/dim]")
            else:
                if mem.rolling_summary:
                    console.rule("Rolling summary")
                    console.print(mem.rolling_summary)
                if mem.lessons:
                    console.rule(f"Lessons ({len(mem.lessons)})")
                    for i, lesson in enumerate(mem.lessons, 1):
                        console.print(f"  {i}. {lesson}")
                console.print(f"[dim]Stored at {mem.file_path}[/dim]")
            continue

        if stripped.startswith("/remember "):
            note = stripped.split(maxsplit=1)[1]
            if agent.memory and agent.memory.add_lesson(note):
                console.print(f"[green]Remembered:[/green] {note}")
            else:
                console.print("[yellow]Not saved (empty, duplicate, or memory disabled).[/yellow]")
            continue

        if stripped == "/reflect":
            with Spinner("Learning from this session"):
                res = agent.reflect()
            console.print(f"[green]{res}[/green]")
            continue

        if stripped == "/forget" or stripped.startswith("/forget "):
            arg = stripped.split(maxsplit=1)[1].strip() if " " in stripped else None
            if agent.memory is None:
                console.print("[yellow]Memory is disabled.[/yellow]")
            elif arg == "all":
                agent.memory.clear()
                console.print("[green]Cleared all persistent memory.[/green]")
            elif arg and arg.isdigit():
                idx = int(arg) - 1
                if 0 <= idx < len(agent.memory.lessons):
                    removed = agent.memory.lessons.pop(idx)
                    agent.memory.save()
                    console.print(f"[green]Forgot lesson:[/green] {removed}")
                else:
                    console.print("[yellow]No lesson with that number. See /memory.[/yellow]")
            else:
                console.print("[yellow]Use /forget all or /forget <number> (see /memory).[/yellow]")
            continue

        if stripped == "/plan" or stripped.startswith("/plan "):
            arg = stripped.split(maxsplit=1)[1].lower().strip() if " " in stripped else None
            if arg == "on":
                agent.plan_mode = True
                console.print("[green]Plan mode ON — agent will plan, not edit.[/green]")
            elif arg == "off":
                agent.plan_mode = False
                console.print("[green]Plan mode OFF — agent may make changes.[/green]")
            else:
                console.print(f"Plan mode is [bold]{'on' if agent.plan_mode else 'off'}[/bold]. Use /plan on|off.")
            save_active_session()
            continue

        if stripped == "/approve" or stripped.startswith("/approve "):
            arg = stripped.split(maxsplit=1)[1].lower().strip() if " " in stripped else None
            if arg == "on":
                agent.require_approval = True
                console.print("[green]Edit approval ON — you confirm each change.[/green]")
            elif arg == "off":
                agent.require_approval = False
                console.print("[green]Edit approval OFF — changes apply automatically.[/green]")
            else:
                state = "on" if agent.require_approval else "off"
                console.print(f"Edit approval is [bold]{state}[/bold]. Use /approve on|off.")
            save_active_session()
            continue

        if stripped == "/todo" or stripped == "/tasks":
            console.rule("Task list")
            console.print(agent.render_tasks())
            console.rule()
            continue

        if stripped.startswith("/task "):
            rest = stripped.split(maxsplit=1)[1]
            parts = rest.split(maxsplit=2)
            if parts[0] == "add" and len(parts) > 1:
                task = agent.add_task(rest.split(maxsplit=1)[1])
                console.print(f"[green]Added task {task['id']}:[/green] {task['text']}")
            elif parts[0] == "done" and len(parts) > 1 and parts[1].isdigit():
                ok = agent.update_task(int(parts[1]), "done")
                console.print("[green]Marked done.[/green]" if ok else "[yellow]No such task.[/yellow]")
            elif parts[0] == "clear":
                agent.clear_tasks()
                console.print("[green]Task list cleared.[/green]")
            else:
                console.print("[yellow]Use: /task add <text> | /task done <n> | /task clear[/yellow]")
            save_active_session()
            continue

        if stripped.startswith("/save") :
            name = stripped.split(maxsplit=1)[1].strip() if " " in stripped else ""
            session_id = name or current_session_id
            path = session_store.save(
                session_id,
                agent.history,
                agent.mode,
                agent.tasks,
                title=name or current_session_title,
                plan_mode=agent.plan_mode,
                require_approval=agent.require_approval,
                model_name=model_client.model_name,
            )
            console.print(f"[green]Session saved:[/green] {path.stem} ({path})")
            continue

        if stripped == "/sessions":
            rows = session_store.list_sessions()
            if not rows:
                console.print("[dim]No saved sessions.[/dim]")
            else:
                table = Table(title="Saved Sessions")
                table.add_column("ID", style="bold cyan")
                table.add_column("Title")
                table.add_column("Mode")
                table.add_column("Model")
                table.add_column("Messages", justify="right")
                table.add_column("Saved", style="dim")
                import time as _t
                for r in rows:
                    ts = _t.strftime("%Y-%m-%d %H:%M", _t.localtime(r["saved"]))
                    table.add_row(
                        r["id"], r.get("title", "New chat"), r["mode"],
                        r.get("model_name", ""), str(r["messages"]), ts,
                    )
                console.print(table)
                console.print(f"[dim]Active session: {current_session_id}[/dim]")
            continue

        if stripped == "/go" or stripped.startswith("/go "):
            arg = stripped.split(maxsplit=1)[1].strip() if " " in stripped else ""
            rows = session_store.list_sessions()
            if not rows:
                console.print("[yellow]No saved sessions to go to.[/yellow]")
                continue
            target_sid = None
            if not arg:
                table = Table(title="Go to session")
                table.add_column("#", style="bold cyan", justify="right")
                table.add_column("Title")
                table.add_column("Mode")
                table.add_column("Msgs", justify="right")
                table.add_column("ID", style="dim")
                for i, r in enumerate(rows, 1):
                    table.add_row(str(i), str(r.get("title", "")), str(r.get("mode", "?")),
                                  str(r.get("messages", 0)), str(r.get("id", "")))
                console.print(table)
                choice = Prompt.ask("Go to which # (blank to cancel)", default="")
                choice = choice.strip()
                if not choice:
                    continue
                if choice.isdigit() and 1 <= int(choice) <= len(rows):
                    target_sid = str(rows[int(choice) - 1]["id"])
                else:
                    console.print("[yellow]Invalid number.[/yellow]")
                    continue
            elif arg.isdigit() and 1 <= int(arg) <= len(rows):
                target_sid = str(rows[int(arg) - 1]["id"])
            else:
                target_sid = arg  # treat as a session id
            try:
                save_active_session()  # keep the current chat before switching
                data = session_store.load(target_sid)
                agent.history = data.get("history") or agent.history
                agent.tasks = data.get("tasks") or []
                if data.get("mode"):
                    agent.mode = data["mode"]
                agent.plan_mode = bool(data.get("plan_mode", False))
                agent.require_approval = bool(data.get("require_approval", False))
                stored_model = str(data.get("model_name") or "").strip()
                if stored_model:
                    set_active_model(stored_model)
                current_session_id = str(data.get("id", target_sid))
                current_session_title = str(data.get("title") or "New chat")
                console.print(
                    f"[green]Switched to session {current_session_id}[/green] "
                    f"({len(agent.history)} messages, mode {agent.mode})."
                )
            except Exception as exc:
                console.print(f"[red]{exc}[/red]")
            continue

        if stripped.startswith("/resume "):
            sid = stripped.split(maxsplit=1)[1].strip()
            try:
                data = session_store.load(sid)
                agent.history = data.get("history") or agent.history
                agent.tasks = data.get("tasks") or []
                if data.get("mode"):
                    agent.mode = data["mode"]
                agent.plan_mode = bool(data.get("plan_mode", False))
                agent.require_approval = bool(data.get("require_approval", False))
                stored_model = str(data.get("model_name") or "").strip()
                if stored_model:
                    set_active_model(stored_model)
                current_session_id = str(data.get("id", sid))
                current_session_title = str(data.get("title") or "New chat")
                console.print(
                    f"[green]Resumed session {data.get('id', sid)}[/green] "
                    f"({len(agent.history)} messages, mode {agent.mode})."
                )
            except Exception as exc:
                console.print(f"[red]{exc}[/red]")
            continue

        if stripped == "/new" or stripped.startswith("/new "):
            save_active_session()
            current_session_id = uuid4().hex[:12]
            current_session_title = stripped.partition(" ")[2].strip() or "New chat"
            agent.history = agent.history[:1]
            agent.tasks = []
            agent.plan_mode = cfg.permission_mode == "plan"
            agent.require_approval = cfg.permission_mode == "default"
            save_active_session()
            console.print(
                f"[green]Started conversation[/green] {current_session_title} "
                f"(id: {current_session_id})."
            )
            continue

        if stripped == "/typing" or stripped.startswith("/typing "):
            parts = stripped.split()
            if len(parts) == 1:
                state = "on" if ui_state["typing"] else "off"
                console.print(f"Typing animation: [bold]{state}[/bold] at {ui_state['cps']} chars/sec. "
                              "Use /typing on|off [cps].")
            else:
                arg = parts[1].lower()
                if arg == "on":
                    ui_state["typing"] = True
                elif arg == "off":
                    ui_state["typing"] = False
                if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) > 0:
                    ui_state["cps"] = int(parts[2])
                elif arg.isdigit() and int(arg) > 0:
                    ui_state["typing"] = True
                    ui_state["cps"] = int(arg)
                state = "on" if ui_state["typing"] else "off"
                console.print(f"[green]Typing animation {state}[/green] ({ui_state['cps']} chars/sec).")
            continue

        if stripped == "/status":
            table = Table(title="Session Status")
            table.add_column("Field", style="bold cyan", no_wrap=True)
            table.add_column("Value")
            table.add_row("model", agent.model.model_name)
            table.add_row("routing", agent.model.routing_mode)
            table.add_row("last routed model", agent.model.last_routed_model or "none yet")
            table.add_row("mode", agent.mode)
            table.add_row("plan_mode", "on" if agent.plan_mode else "off")
            table.add_row("approval", "on" if agent.require_approval else "off")
            table.add_row("messages", str(len(agent.history)))
            table.add_row("tasks", str(len(agent.tasks)))
            mem_lessons = len(agent.memory.lessons) if agent.memory else 0
            table.add_row("memory lessons", str(mem_lessons))
            table.add_row("active skills", str(len(agent.active_skill_names)))
            table.add_row(
                "est. tokens (in/out)",
                f"{agent.total_tokens_in:,} / {agent.total_tokens_out:,}",
            )
            console.print(table)
            continue

        if stripped == "/review" or stripped.startswith("/review "):
            target = stripped.split(maxsplit=1)[1].strip() if " " in stripped else None
            diff_text = tools.git_diff(file_path=target)
            if not diff_text.strip():
                console.print("[yellow]No diff to review (working tree clean?).[/yellow]")
                continue
            console.rule("Review")
            _ask_streaming(
                agent,
                "Review the following git diff as a senior reviewer. Prioritize bugs, "
                "regressions, security issues, and missing tests. Be specific about files "
                "and lines. Do not modify anything.\n\n```diff\n" + diff_text[:12000] + "\n```",
                ui_state,
                on_tool_call=_on_tool_call,
                thinking_label="Reviewing diff",
                header="Review",
            )
            console.rule()
            continue

        if stripped == "/commit" or stripped.startswith("/commit "):
            msg = stripped.split(maxsplit=1)[1].strip() if " " in stripped else ""
            if not msg:
                diff_text = tools.git_diff()
                if not diff_text.strip():
                    diff_text = tools.git_diff(staged=True)
                if not diff_text.strip():
                    console.print("[yellow]Nothing to commit.[/yellow]")
                    continue
                with Spinner("Generating commit message"):
                    msg = agent.ask(
                        "Write a single concise git commit message (conventional-commits style, "
                        "one subject line, optional short body) for this diff. Output only the "
                        "message, no code fences.\n\n```diff\n" + diff_text[:12000] + "\n```",
                    ).strip().strip("`").strip()
                console.print(f"[dim]Proposed:[/dim] {msg.splitlines()[0] if msg else '(empty)'}")
                if Prompt.ask("Commit with this message?", choices=["y", "n"], default="y") != "y":
                    console.print("[yellow]Commit cancelled.[/yellow]")
                    continue
            result = tools.git_commit(msg, add_all=True)
            console.print(f"[green]{result}[/green]")
            continue

        if stripped == "/doctor":
            import requests as _rq
            base = getattr(agent.model, "base_url", "http://localhost:11434")
            console.rule("Doctor")
            console.print(f"Configured model: [bold]{agent.model.model_name}[/bold]")
            try:
                resp = _rq.get(f"{base}/api/tags", timeout=10)
                resp.raise_for_status()
                installed = [m.get("name", "?") for m in (resp.json().get("models") or [])]
                console.print(f"[green]Ollama reachable[/green] at {base} ({len(installed)} models).")
                present = agent.model.model_name in installed
                mark = "[green]yes[/green]" if present else "[yellow]no (will fall back)[/yellow]"
                console.print(f"Configured model installed: {mark}")
                if installed:
                    console.print("[dim]Installed: " + ", ".join(installed[:20]) + "[/dim]")
            except Exception as exc:
                console.print(f"[red]Ollama not reachable[/red] at {base}: {exc}")
            model_hint = startup_model_hint(agent.model) if isinstance(agent.model, ModelClient) else None
            if model_hint:
                console.print(f"[yellow]{model_hint}[/yellow]")
            console.print(f"MCP servers: {len(agent.mcp.status()) if agent.mcp else 0}")
            console.rule()
            continue

        if stripped == "/export" or stripped.startswith("/export "):
            path = stripped.split(maxsplit=1)[1].strip() if " " in stripped else "conversation.md"
            lines = ["# Conversation export\n"]
            for m in agent.history:
                role = m.get("role", "?")
                content = m.get("content") or ""
                if not isinstance(content, str):
                    import json as _json
                    content = _json.dumps(content, ensure_ascii=False)
                lines.append(f"\n## {role}\n\n{content}\n")
            try:
                tools.write_file(path, "".join(lines))
                console.print(f"[green]Exported {len(agent.history)} messages to[/green] {path}")
            except Exception as exc:
                console.print(f"[red]Export failed:[/red] {exc}")
            continue

        if stripped == "/export-sft" or stripped.startswith("/export-sft "):
            out_arg = stripped.split(maxsplit=1)[1].strip() if " " in stripped else "sft_dataset.jsonl"
            out_path = cfg.project_root / out_arg
            from sft_export import export_sft_dataset
            from sessions import DEFAULT_SESSIONS_DIR
            stats = export_sft_dataset(cfg.project_root / DEFAULT_SESSIONS_DIR, out_path)
            if stats["sessions_exported"] == 0:
                console.print(
                    f"[yellow]Nothing to export[/yellow] ({stats['sessions_seen']} session(s) "
                    "scanned, none had a clean user/assistant exchange)."
                )
            else:
                console.print(
                    f"[green]Exported {stats['pairs_exported']} exchange(s) from "
                    f"{stats['sessions_exported']}/{stats['sessions_seen']} session(s)[/green] "
                    f"to {out_path} (JSONL, one chat-SFT example per line; tool calls excluded)."
                )
            continue

        if stripped.startswith("/rename "):
            current_session_title = stripped.split(maxsplit=1)[1].strip()[:120]
            save_active_session()
            console.print(f"[green]Conversation renamed:[/green] {current_session_title}")
            continue

        if stripped.startswith("/delete-session "):
            target_id = stripped.split(maxsplit=1)[1].strip()
            if session_store.delete(target_id):
                console.print(f"[green]Deleted session:[/green] {target_id}")
                if target_id == current_session_id:
                    current_session_id = uuid4().hex[:12]
                    current_session_title = "New chat"
                    agent.history = agent.history[:1]
                    agent.tasks = []
                    agent.plan_mode = False
                    save_active_session()
            else:
                console.print(f"[yellow]No saved session named {target_id}.[/yellow]")
            continue

        if stripped == "/tokens" or stripped == "/cost":
            console.print(
                f"[bold]Estimated tokens this session[/bold] (estimated, no tokenizer shipped):\n"
                f"  in:  {agent.total_tokens_in:,}\n"
                f"  out: {agent.total_tokens_out:,}\n"
                f"  total: {agent.total_tokens_in + agent.total_tokens_out:,}"
            )
            continue

        if stripped.startswith("/upload ") or stripped.startswith("/attach "):
            raw = stripped.split(maxsplit=1)[1]
            raw_path, prompt = _split_path_and_prompt(raw)
            up_path = Path(raw_path.strip().strip('"').strip("'")).expanduser()
            if not up_path.is_file():
                console.print(f"[red]File not found:[/red] {up_path}")
                continue
            console.print(f"[dim]Uploading {up_path.name}...[/dim]")
            with Spinner(f"Reading {up_path.name}"):
                block = _ingest_upload(up_path, model_client)
            # Inject the file into the conversation so the agent can see it.
            agent.history.append({
                "role": "user",
                "content": f"[Uploaded file: {up_path.name}]\n{block}",
            })
            console.print(f"[green]Uploaded[/green] {up_path.name} "
                          f"({len(block):,} chars) into the conversation.")
            if prompt:
                _ask_streaming(
                    agent, prompt, ui_state,
                    on_tool_call=_on_tool_call, on_approval=_approval_prompt,
                    on_ask_question=_ask_user_question_ui,
                )
                save_active_session()
            else:
                console.print("[dim]Ask me anything about it now.[/dim]")
            continue

        if stripped == "/paste" or stripped.startswith("/paste "):
            prompt = stripped.split(maxsplit=1)[1].strip() if " " in stripped else ""
            with Spinner("Reading clipboard"):
                pasted = _paste_from_clipboard(model_client)
            if pasted is None:
                console.print("[yellow]Clipboard is empty (or holds an image but Pillow "
                              "isn't installed: pip install pillow).[/yellow]")
                continue
            label, block = pasted
            agent.history.append({
                "role": "user",
                "content": f"[Pasted from clipboard: {label}]\n{block}",
            })
            console.print(f"[green]Pasted {label}[/green] ({len(block):,} chars) into the conversation.")
            if prompt:
                _ask_streaming(
                    agent, prompt, ui_state,
                    on_tool_call=_on_tool_call, on_approval=_approval_prompt,
                    on_ask_question=_ask_user_question_ui,
                )
                save_active_session()
            else:
                console.print("[dim]Ask me anything about it now.[/dim]")
            continue

        if stripped.startswith("/agent "):
            task = stripped.split(maxsplit=1)[1]
            console.print("[dim]Spawning subagent...[/dim]")
            result = agent.spawn_subagent(task)
            console.rule("Subagent result")
            console.print(result)
            console.rule()
            continue

        if stripped.startswith("/loop "):
            rest = stripped.split(maxsplit=1)[1].strip()
            # Optional leading "cycles=N" or "every=S" tokens, then the goal.
            cycles = cfg.loop_max_cycles
            interval = cfg.loop_interval_seconds
            tokens = rest.split()
            while tokens and ("=" in tokens[0]):
                key, _, val = tokens[0].partition("=")
                if key in {"cycles", "n"} and val.isdigit():
                    cycles = int(val)
                elif key in {"every", "interval"}:
                    try:
                        interval = float(val)
                    except ValueError:
                        pass
                else:
                    break
                tokens = tokens[1:]
            goal = " ".join(tokens).strip()
            if not goal:
                console.print("[yellow]Usage: /loop [cycles=N] [every=SECONDS] <goal>[/yellow]")
                continue

            def on_cycle(n: int, reply: str) -> None:
                console.rule(f"Loop cycle {n}")
                console.print(reply)

            console.print(
                f"[green]Starting goal loop[/green] "
                f"(max {cycles} cycles, {interval}s interval). Press Ctrl-C to stop.\n"
                f"[dim]Goal:[/dim] {goal}"
            )
            try:
                summary = agent.run_goal_loop(
                    goal,
                    max_cycles=cycles,
                    interval=interval,
                    on_tool_call=_on_tool_call,
                    on_cycle=on_cycle,
                )
                console.print(f"[bold green]{summary}[/bold green]")
            except KeyboardInterrupt:
                console.print("\n[yellow]Loop interrupted by user.[/yellow]")
            continue

        if stripped.split(maxsplit=1)[0] in {"/refine", "/best"}:
            command, _, rest = stripped.partition(" ")
            option = "rounds" if command == "/refine" else "n"
            default_count = 1 if command == "/refine" else 3
            count = default_count
            rest = rest.strip()
            if rest.startswith(f"{option}="):
                head, _, rest = rest.partition(" ")
                try:
                    count = max(1, min(int(head.split("=", 1)[1]), 8))
                except ValueError:
                    console.print(f"[yellow]{option}= needs a whole number.[/yellow]")
                    continue
            if not rest.strip():
                console.print(f"[yellow]Usage: {command} \\[{option}=N] <prompt>[/yellow]")
                continue
            label = "Refining" if command == "/refine" else f"Sampling {count} answers"
            try:
                with Spinner(label):
                    if command == "/refine":
                        reply = agent.ask_with_reflection(
                            rest, rounds=count,
                            on_tool_call=_on_tool_call, on_approval=_approval_prompt,
                    on_ask_question=_ask_user_question_ui,
                        )
                    else:
                        reply = agent.ask_best_of_n(rest, n=count)
            except KeyboardInterrupt:
                agent.recover_from_interruption("")
                console.print("\n[yellow]Interrupted.[/yellow]")
                continue
            console.print("[bold magenta]Agent[/bold magenta]: ", end="")
            console.print(reply, markup=False, highlight=False)
            if command == "/refine":
                if agent.last_critiques:
                    console.print(f"[dim]Revised after {len(agent.last_critiques)} critique(s).[/dim]")
                else:
                    console.print("[dim]Reviewer approved the first draft.[/dim]")
            else:
                console.print(f"[dim]Picked the best of {len(agent.last_candidates)} candidates.[/dim]")
            save_active_session()
            continue

        if stripped in {"/image", "/images"}:
            console.print("[yellow]Usage: /image <path> [prompt][/yellow]")
            continue
        if stripped.startswith("/images "):
            stripped = "/image" + stripped[len("/images"):]
        if stripped.startswith("/image "):
            parts = stripped.split(maxsplit=2)
            img_path = parts[1]
            prompt = parts[2] if len(parts) > 2 else "Describe this image in detail."
            try:
                console.print(f"[dim]Analyzing image: {img_path}[/dim]")
                b64_data, mime = encode_image_base64(img_path)
                desc = model_client.describe_image(
                    image_base64=b64_data, prompt=prompt, mime_type=mime
                )
                meta = get_image_info(img_path)
                console.rule(f"Image: {img_path}")
                console.print(meta)
                console.print(f"\n[bold]AI Description:[/bold]\n{desc}")
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error analyzing image:[/red] {exc}")
            continue

        if stripped.startswith("/data "):
            parts = stripped.split(maxsplit=2)
            data_path = parts[1]
            chart_path = parts[2] if len(parts) > 2 else None
            result = analyze_dataset(
                tools._resolve_path(data_path),
                chart_path=tools._resolve_path(chart_path) if chart_path else None,
            )
            console.rule(f"Data: {data_path}")
            console.print(result)
            console.rule()
            continue

        if stripped.startswith("/audio "):
            audio_path = stripped.split(maxsplit=1)[1]
            try:
                console.print(f"[dim]Transcribing audio: {audio_path}[/dim]")
                transcript = transcribe_audio(audio_path)
                console.rule(f"Audio: {audio_path}")
                console.print(transcript)
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error transcribing audio:[/red] {exc}")
            continue

        if stripped in {"/video", "/videos"}:
            console.print("[yellow]Usage: /video <path> [prompt][/yellow]")
            continue
        if stripped.startswith("/videos "):
            stripped = "/video" + stripped[len("/videos"):]
        if stripped.startswith("/video "):
            parts = stripped.split(maxsplit=2)
            vid_path = parts[1]
            prompt = parts[2] if len(parts) > 2 else "Describe what is happening in this video."
            try:
                console.print(f"[dim]Analyzing video frames & audio: {vid_path}[/dim]")
                result = analyze_video(vid_path)
                console.rule(f"Video: {vid_path}")
                console.print(result["metadata"])
                console.print(f"[green]Extracted {result['frame_count']} key frames.[/green]")
                if result["frames"]:
                    try:
                        frame_desc = model_client.describe_images(result["frames"], prompt=prompt)
                        console.print(f"\n[bold]Visual Analysis:[/bold]\n{frame_desc}")
                    except Exception:
                        pass
                if result["transcript"]:
                    console.print(f"\n[bold]Audio Transcript:[/bold]\n{result['transcript']}")
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error analyzing video:[/red] {exc}")
            continue

        if stripped.startswith("/media "):
            med_path = stripped.split(maxsplit=1)[1]
            try:
                console.print(f"[dim]Analyzing media: {med_path}[/dim]")
                res = analyze_media(med_path)
                console.rule(f"Media: {med_path}")
                console.print(res)
                console.rule()
            except Exception as exc:
                console.print(f"[red]Error analyzing media:[/red] {exc}")
            continue

        # Custom slash commands loaded from .commands/*.md
        if stripped.startswith("/"):
            cmd_name = stripped[1:].split(maxsplit=1)[0].lower()
            if cmd_name in custom_commands:
                cmd_args = stripped[1:].split(maxsplit=1)[1] if " " in stripped else ""
                template = custom_commands[cmd_name]
                message_to_send = template.replace("$ARGUMENTS", cmd_args)
                console.print(f"[dim]Running custom command /{cmd_name}...[/dim]")
            elif cmd_name in TASK_COMMANDS:
                if " " not in stripped:
                    console.print(f"[yellow]Usage: /{cmd_name} {TASK_COMMANDS[cmd_name]}[/yellow]")
                    continue
                message_to_send = stripped  # run by the autonomous handlers below
            else:
                typed = stripped.split()[0]
                suggestions = _suggest_commands(cmd_name, custom_commands)
                if suggestions:
                    console.print(
                        f"[yellow]Unknown command: {typed}.[/yellow] "
                        f"Did you mean [bold cyan]{' or '.join(suggestions)}[/bold cyan]?"
                    )
                else:
                    console.print(f"[yellow]Unknown command: {typed}. Try /help.[/yellow]")
                continue
        else:
            # Expand @file mentions into inline file contents.
            message_to_send = _expand_file_mentions(user_input, cfg.project_root)
        
        # Autonomous features
        if stripped.startswith("/continuous "):
            task = stripped.split(maxsplit=1)[1]
            console.print("[bold cyan]Starting continuous coding...[/bold cyan]")
            
            def on_progress(msg):
                console.print(f"[dim]{msg}[/dim]")
            
            result = autonomous.continuous_code(task, on_progress=on_progress)
            console.print(f"\n[bold green]Continuous coding complete![/bold green]")
            console.print(result)
            continue
        
        if stripped.startswith("/iterate "):
            task = stripped.split(maxsplit=1)[1]
            console.print("[bold cyan]Starting iterative generation...[/bold cyan]")
            
            def on_iteration(iteration, result, score):
                console.print(f"[dim]Iteration {iteration}: quality score {score:.2f}[/dim]")
            
            result = autonomous.iterative_generate(task, on_iteration=on_iteration)
            console.print(f"\n[bold green]Iterative generation complete![/bold green]")
            console.print(result)
            continue
        
        if stripped.startswith("/autonomous "):
            task = stripped.split(maxsplit=1)[1]
            console.print("[bold cyan]Starting autonomous workflow with task decomposition...[/bold cyan]")
            
            def on_task_complete(task_obj):
                console.print(f"[green]✓[/green] Completed: {task_obj.description}")
            
            result = autonomous.decompose_and_execute(task, on_task_complete=on_task_complete)
            console.print(f"\n[bold green]Autonomous workflow complete![/bold green]")
            console.print(result["summary"])
            continue
        
        if stripped.startswith("/stream "):
            task = stripped.split(maxsplit=1)[1]
            console.print("[bold cyan]Starting streaming generation...[/bold cyan]\n")
            
            def on_chunk(chunk):
                console.print(chunk, end="", markup=False)
            
            result = autonomous.stream_generate(task, on_chunk=on_chunk)
            console.print("\n\n[bold green]Streaming complete![/bold green]")
            continue
        
        if stripped.startswith("/autocorrect "):
            file_path = stripped.split(maxsplit=1)[1]
            try:
                content = tools.read_file(file_path)
                console.print(f"[dim]Auto-correcting {file_path}...[/dim]")
                
                corrected = autonomous.auto_correct(content)
                tools.write_file(file_path, corrected)
                
                console.print(f"[green]✓ Auto-corrected and saved {file_path}[/green]")
            except Exception as exc:
                console.print(f"[red]Error:[/red] {exc}")
            continue

        # Normal conversation — agent uses tools automatically
        skill_names = agent.preview_skill_names(message_to_send)
        if skill_names:
            console.print(f"[dim]Using skills: {', '.join(skill_names)}[/dim]")
        mode_flags = []
        if agent.plan_mode:
            mode_flags.append("plan")
        if agent.require_approval:
            mode_flags.append("approval")
        flag_str = f" [{'+'.join(mode_flags)}]" if mode_flags else ""
        _ask_streaming(
            agent,
            message_to_send,
            ui_state,
            on_tool_call=_on_tool_call,
            on_approval=_approval_prompt,
            on_ask_question=_ask_user_question_ui,
            thinking_label=f"Thinking in {agent.mode} mode{flag_str}",
        )
        save_active_session()

        # After each agent reply, show a brief changes summary if any new changes occurred
        if tools.changes.entries:
            recent = tools.changes.recent(5)
            if recent:
                console.print("[dim]Recent changes:[/dim]")
                for entry in recent:
                    import time as _t
                    t = _t.strftime("%H:%M:%S", _t.localtime(entry.timestamp))
                    color_map = {
                        "create": "green", "write": "yellow", "patch": "blue",
                        "delete_file": "red", "delete_code": "red", "mkdir": "cyan",
                    }
                    color = color_map.get(entry.action, "white")
                    details = f"  {entry.details}" if entry.details else ""
                    console.print(
                        f"  [dim]{t}[/dim] [{color}]{entry.action}[/{color}] "
                        f"[dim]{entry.path}{details}[/dim]"
                    )
                console.print("[dim]Use /changes to see the full log.[/dim]")

    agent._fire_hook("SessionEnd", {"reason": "exit"})
    if agent.mcp:
        agent.mcp.close()


if __name__ == "__main__":
    app()
