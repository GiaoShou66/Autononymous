from __future__ import annotations

import ipaddress
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Dict, ClassVar, Optional

from urllib.parse import urljoin, urlparse

import shutil
import requests

from core import edit_engine
from core.background import BackgroundJobs
from core.checkpoints import CheckpointStore, checkpoint_settings
from core.edit_engine import EditRefused, EditResult, ReadTracker


DEFAULT_IGNORED_DIRS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".svn",
    ".tox",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    "node_modules",
}

# Change tracking
@dataclass
class ChangeEntry:
    """A single recorded change made by the agent."""
    timestamp: float
    action: str        # "create", "write", "patch", "delete_file", "delete_code", "mkdir"
    path: str
    details: str = ""
    old_snippet: str = ""
    new_snippet: str = ""
    pre_text: str = ""
    post_text: str = ""
    old_start_line: int = 1
    #: Shadow-git snapshot taken just before the batch that made this change.
    checkpoint: str = ""
    #: True once undo_change has reverted it.
    undone: bool = False

    def summary(self) -> str:
        t = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        suffix = f"  — {self.details}" if self.details else ""
        return f"[{t}] {self.action.upper():12s} {self.path}{suffix}"


@dataclass
class ChangeTracker:
    """Records all file changes made during a session."""
    entries: List[ChangeEntry] = field(default_factory=list)
    _local: threading.local = field(default_factory=threading.local, repr=False)

    @property
    def current_checkpoint(self) -> str:
        """Set by the agent loop around a batch of tool calls (core/checkpoints.py).

        Per thread, so a background subagent's batch cannot stamp the parent's
        changes with the wrong snapshot.
        """
        return getattr(self._local, "value", "")

    @current_checkpoint.setter
    def current_checkpoint(self, value: str) -> None:
        self._local.value = value

    def record(
        self,
        action: str,
        path: str,
        details: str = "",
        old_snippet: str = "",
        new_snippet: str = "",
        pre_text: str = "",
        post_text: str = "",
        old_start_line: int = 1,
    ) -> ChangeEntry:
        entry = ChangeEntry(
            timestamp=time.time(),
            action=action,
            path=path,
            details=details,
            old_snippet=old_snippet,
            new_snippet=new_snippet,
            pre_text=pre_text,
            post_text=post_text,
            old_start_line=old_start_line,
            checkpoint=self.current_checkpoint,
        )
        self.entries.append(entry)
        return entry

    def summary(self) -> str:
        if not self.entries:
            return "No changes recorded yet."
        lines = [f"Total changes: {len(self.entries)}"]
        for entry in self.entries:
            lines.append(entry.summary())
        return "\n".join(lines)

    def clear(self) -> None:
        self.entries.clear()

    def recent(self, n: int = 10) -> List[ChangeEntry]:
        return self.entries[-n:]

    def stats(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for e in self.entries:
            counts[e.action] = counts.get(e.action, 0) + 1
        return counts

# Project tools
@dataclass
class ProjectTools:
    """
    Utilities for safely interacting with files inside a project root.
    """
    active_instance: ClassVar[Optional[ProjectTools]] = None

    project_root: Path
    command_timeout: int = 3600
    include_ignored_files: bool = True
    # Containment backstop. Real callers pass cfg.restrict_to_project, so this
    # default only governs direct construction (mostly tests and embedding).
    # It defaults to True because the two layers that enforce containment -
    # this one and ToolPermissions.is_path_allowed - used to disagree: this
    # defaulted False while the enforcing one was hardcoded True, so the YAML
    # key looked like it worked and silently did nothing. When two guards share
    # a name, the fallback must be the safe one.
    restrict_to_project: bool = True
    changes: ChangeTracker = field(default_factory=ChangeTracker)
    #: Shell jobs: foreground waits, background (run_in_background / Ctrl+B).
    jobs: BackgroundJobs = field(default_factory=BackgroundJobs, repr=False)
    #: core.sandbox.SandboxGate; set by the agent (None = no sandbox).
    sandbox_gate: Optional[Any] = field(default=None, repr=False)
    _checkpoint_store: Optional[CheckpointStore] = field(default=None, repr=False)
    #: Files read this session, so edits can be refused when the model never
    #: looked at the file or it changed since.
    reads: ReadTracker = field(default_factory=ReadTracker, repr=False)
    #: None follows config.yaml `require_read_before_edit` (default on).
    require_read_before_edit: Optional[bool] = None

    @property
    def checkpoints(self) -> CheckpointStore:
        """Shadow-git snapshots of this project (created on first use)."""
        if self._checkpoint_store is None:
            self._checkpoint_store = CheckpointStore(
                self.project_root,
                enabled=checkpoint_settings.enabled,
                timeout=checkpoint_settings.timeout,
            )
        return self._checkpoint_store

    @property
    def read_guard(self) -> bool:
        """Whether the model-facing write tools demand a prior read."""
        if self.require_read_before_edit is not None:
            return self.require_read_before_edit
        return edit_engine.require_read_before_edit()

    def __post_init__(self) -> None:
        if isinstance(self.project_root, str):
            self.project_root = Path(self.project_root).resolve()
        ProjectTools.active_instance = self

    def _resolve_path(self, relative_or_absolute: str) -> Path:
        """
        Resolve the given path. If restrict_to_project is True, ensure it stays within project_root.
        Otherwise allows full unrestricted path access.
        """
        p = Path(relative_or_absolute)
        if not p.is_absolute():
            p = self.project_root / p
        p = p.expanduser().resolve()
        if self.restrict_to_project:
            try:
                p.relative_to(self.project_root.resolve())
            except ValueError:
                raise ValueError("Refusing to access a path outside the project root.")
        return p

    def list_files(self, subdir: str | None = None, pattern: str | None = None) -> List[Path]:
        base = self.project_root if subdir is None else self._resolve_path(subdir)
        if not base.exists():
            return []
        paths: List[Path] = []
        iterator = base.rglob(pattern or "*")
        for p in iterator:
            if not p.is_file():
                continue
            relative_parts = p.relative_to(base).parts
            if (
                not self.include_ignored_files
                and any(part in DEFAULT_IGNORED_DIRS for part in relative_parts)
            ):
                continue
            paths.append(p)
        return paths

    def read_file(self, path: str) -> str:
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        raw = target.read_bytes()
        self.reads.record(target, raw)
        # The model sees "\n" whatever the file uses; write paths restore it.
        return raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")

    def write_file(
        self, path: str, content: str, backup: bool = True, *, enforce_read: bool = False
    ) -> None:
        """Write ``content`` to ``path``, keeping an existing file's line endings and BOM.

        ``backup`` is accepted for old callers and ignored: undo comes from
        shadow-git checkpoints (core/checkpoints.py), not .bak files.

        ``enforce_read`` (set by the model-facing tool) refuses to overwrite an
        existing file that was not read, or changed, since.
        """
        target = self._resolve_path(path)
        is_new = not target.exists()
        if enforce_read and not is_new:
            refusal = self.reads.check(target)
            if refusal:
                raise EditRefused(refusal)
        old_text = ""
        out = content
        target.parent.mkdir(parents=True, exist_ok=True)
        if not is_new:
            previous = target.read_bytes().decode("utf-8", errors="replace")
            out = edit_engine.adapt_eol(content, edit_engine.detect_eol(previous))
            if previous.startswith("\ufeff") and not out.startswith("\ufeff"):
                out = "\ufeff" + out
            old_text = previous.replace("\r\n", "\n")
        edit_engine.atomic_write_bytes(target, out.encode("utf-8"))
        self.reads.record(target)
        action = "create" if is_new else "write"
        line_count = len(content.splitlines())
        self.changes.record(
            action,
            path,
            f"{line_count} lines",
            pre_text=old_text,
            post_text=content,
        )

    def edit_file(
        self,
        path: str,
        old_snippet: str,
        new_snippet: str,
        replace_all: bool = False,
        backup: bool = True,
        *,
        enforce_read: bool = False,
    ) -> EditResult:
        """Replace ``old_snippet`` with ``new_snippet`` and say exactly what happened.

        The snippet must match exactly once unless ``replace_all`` (see
        ``core.edit_engine``). A miss or ambiguity returns a result with
        ``ok=False`` and a message for the model; the file is left untouched.
        """
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        if enforce_read:
            refusal = self.reads.check(target)
            if refusal:
                raise EditRefused(refusal)
        text = target.read_bytes().decode("utf-8")
        result = edit_engine.apply_edit(
            text, old_snippet, new_snippet, label=path, replace_all=replace_all
        )
        if not result.ok:
            return result
        edit_engine.atomic_write_bytes(target, result.text.encode("utf-8"))
        self.reads.record(target)
        old_lines = len(old_snippet.splitlines())
        new_lines = len(new_snippet.splitlines())
        times = f" x{result.count}" if result.count > 1 else ""
        self.changes.record(
            "patch",
            path,
            f"-{old_lines} +{new_lines} lines{times}",
            old_snippet=old_snippet,
            new_snippet=new_snippet,
            pre_text=text.replace("\r\n", "\n"),
            post_text=result.text.replace("\r\n", "\n"),
            old_start_line=result.first_line,
        )
        return result

    def apply_patch(
        self,
        path: str,
        old_snippet: str,
        new_snippet: str,
        backup: bool = True,
        replace_all: bool = False,
    ) -> bool:
        """
        Replace old_snippet with new_snippet in the file (it must match exactly
        once unless ``replace_all``). Returns True if a replacement was made and
        False if the snippet was not found; an ambiguous snippet raises
        ``EditRefused``.
        """
        result = self.edit_file(path, old_snippet, new_snippet, replace_all, backup)
        if result.ok:
            return True
        if result.kind == "ambiguous":
            raise EditRefused(result.message)
        return False

    def delete_file(self, path: str) -> bool:
        """
        Delete a file from the project. Returns True if deleted.
        """
        target = self._resolve_path(path)
        if self.sandbox_gate is not None and self.sandbox_gate.current_mode() != "off":
            from core.sandbox import check_delete

            refusal = check_delete(target, self.project_root)
            if refusal:
                raise PermissionError(refusal)
        if not target.exists():
            return False
        old_text = ""
        try:
            old_text = target.read_text(encoding="utf-8", errors="replace")
        except Exception:
            pass
        target.unlink()
        self.changes.record("delete_file", path, pre_text=old_text)
        return True

    def delete_code(self, path: str, snippet: str, backup: bool = True) -> bool:
        """
        Remove the first occurrence of a code snippet from a file.
        Returns True if the snippet was found and removed.
        """
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        text = target.read_text(encoding="utf-8")
        if snippet not in text:
            return False
        start_char = text.find(snippet)
        old_start_line = text[:start_char].count('\n') + 1 if start_char != -1 else 1
        updated = text.replace(snippet, "", 1)
        target.write_text(updated, encoding="utf-8")
        removed_lines = len(snippet.splitlines())
        self.changes.record(
            "delete_code",
            path,
            f"-{removed_lines} lines removed",
            old_snippet=snippet,
            new_snippet="",
            pre_text=text,
            post_text=updated,
            old_start_line=old_start_line,
        )
        return True

    def add_file(self, path: str) -> str:
        """
        Create an empty file at the given path (creates parent dirs as needed).
        If the file already exists it is overwritten with empty content.
        Returns the resolved absolute path as a string.
        """
        target = self._resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("", encoding="utf-8")
        self.changes.record("create", path, "0 lines (empty file)")
        return str(target)

    def create_directory(self, path: str) -> str:
        """
        Create a directory (and parents) inside the project.
        Returns the resolved path as a string.
        """
        target = self._resolve_path(path)
        target.mkdir(parents=True, exist_ok=True)
        self.changes.record("mkdir", path)
        return str(target)

    def read_lines(self, path: str, start_line: int = 1, end_line: int = 100) -> str:
        """
        Read a slice of a file with line numbers (1-indexed), like Claude Code.
        """
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total_lines = len(lines)
        start = max(1, start_line)
        end = min(total_lines, end_line)
        if start > total_lines:
            return f"File has {total_lines} lines (requested start {start_line} is beyond EOF)."
        formatted = []
        for i in range(start, end + 1):
            formatted.append(f"{i:5d}: {lines[i - 1]}")
        header = f"[{target.name} lines {start}-{end} of {total_lines}]\n"
        return header + "\n".join(formatted)

    def grep_search(self, query: str, subdir: str | None = None, is_regex: bool = False, max_matches: int = 50) -> str:
        """
        Search for text or regex across files in the project. Returns matching files, line numbers, and snippets.
        """
        import re
        base = self.project_root if subdir is None else self._resolve_path(subdir)
        if not base.exists():
            return f"Directory not found: {base}"
        
        flags = re.IGNORECASE
        pattern = re.compile(query if is_regex else re.escape(query), flags)
        matches = []
        
        for file_path in base.rglob("*"):
            if not file_path.is_file():
                continue
            relative_parts = file_path.relative_to(self.project_root).parts
            if not self.include_ignored_files and any(p in DEFAULT_IGNORED_DIRS for p in relative_parts):
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                for line_no, line in enumerate(content.splitlines(), start=1):
                    if pattern.search(line):
                        rel_path = str(file_path.relative_to(self.project_root))
                        snippet = line.strip()[:150]
                        matches.append(f"{rel_path}:{line_no}: {snippet}")
                        if len(matches) >= max_matches:
                            return f"Found {len(matches)}+ matches (capped at {max_matches}):\n" + "\n".join(matches)
            except Exception:
                continue

        if not matches:
            return f"No matches found for '{query}'."
        return f"Found {len(matches)} match(es):\n" + "\n".join(matches)

    def get_outline(self, path: str) -> str:
        """
        Extract symbols (classes, functions, methods, imports) from a code file using AST.
        """
        import ast
        target = self._resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        if target.suffix != ".py":
            import verify

            ts_outline = verify.outline(target, target.read_text(encoding="utf-8", errors="replace"))
            if ts_outline:
                return ts_outline
        
        if target.suffix == ".py":
            try:
                tree = ast.parse(target.read_text(encoding="utf-8", errors="replace"), filename=str(target))
                symbols = []
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        symbols.append(f"Class: {node.name} (line {node.lineno})")
                        for item in node.body:
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                symbols.append(f"  Method: {item.name}() (line {item.lineno})")
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols.append(f"Function: {node.name}() (line {node.lineno})")
                    elif isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                        symbols.append(f"Import: {', '.join(names)} (line {node.lineno})")
                    elif isinstance(node, ast.ImportFrom):
                        names = [alias.name for alias in node.names]
                        symbols.append(f"From {node.module or ''} import {', '.join(names)} (line {node.lineno})")
                if not symbols:
                    return f"No top-level functions or classes found in {target.name}."
                return f"Outline of {target.name}:\n" + "\n".join(symbols)
            except SyntaxError as e:
                return f"Syntax error in {target.name} at line {e.lineno}: {e.msg}"
        
        # Generic outline using regex for non-python files
        import re
        content = target.read_text(encoding="utf-8", errors="replace")
        func_pattern = re.compile(r'^\s*(?:async\s+)?(?:def|function|class|interface|type)\s+([A-Za-z0-9_]+)', re.MULTILINE)
        found = [f"{m.group(0).strip()} (line {content[:m.start()].count(chr(10)) + 1})" for m in func_pattern.finditer(content)]
        if found:
            return f"Outline of {target.name}:\n" + "\n".join(found[:50])
        return f"File {target.name}: {len(content.splitlines())} lines."

    UNDOABLE_ACTIONS = ("create", "write", "patch", "delete_code", "delete_file")

    def undo_last_change(self, path: str | None = None) -> str:
        """Revert the most recent change (to ``path`` if given), then the one before.

        Each call undoes one more change. The file goes back to the shadow-git
        snapshot taken just before the batch that changed it; a file the change
        created is removed. With checkpoints unavailable it falls back to the
        text the change tracker kept.
        """
        wanted = self._resolve_path(path) if path else None
        for entry in reversed(self.changes.entries):
            if entry.action not in self.UNDOABLE_ACTIONS or entry.undone:
                continue
            if wanted is not None and self._resolve_path(entry.path) != wanted:
                continue
            outcome = self._undo_entry(entry)
            if outcome:
                entry.undone = True
                self.changes.record("undo", entry.path, outcome)
                return f"Undid {entry.action} of {entry.path}: {outcome}."
        scope = f" for {path}" if path else ""
        return f"No change{scope} left to undo."

    def _undo_entry(self, entry: ChangeEntry) -> str:
        """Revert one change; returns what was done, or "" when it cannot be."""
        target = self._resolve_path(entry.path)
        if entry.checkpoint and self.checkpoints.available:
            try:
                rel = target.resolve().relative_to(self.project_root.resolve()).as_posix()
            except ValueError:
                rel = ""
            if rel:
                try:
                    outcome = self.checkpoints.restore_path(entry.checkpoint, rel)
                except Exception:
                    outcome = ""
                if outcome:
                    self.reads.record(target) if target.exists() else self.reads.forget(target)
                    return "restored from checkpoint" if outcome == "restored" else "removed (it did not exist before)"
        if entry.action in ("write", "patch", "delete_code", "delete_file") and (entry.pre_text or entry.action == "write"):
            current = target.read_bytes().decode("utf-8", errors="replace") if target.exists() else ""
            text = edit_engine.adapt_eol(entry.pre_text, edit_engine.detect_eol(current)) if current else entry.pre_text
            edit_engine.atomic_write_bytes(target, text.encode("utf-8"))
            self.reads.record(target)
            return "restored from the saved previous text"
        return ""

    def _run_git(self, *args: str, timeout: int | None = None) -> tuple[int, str]:
        """Run ``git <args>`` as an argument list with ``shell=False``.

        Model-supplied values (paths, commit messages) are passed as single
        argv entries, so ``;``, ``$(...)`` and quotes in them are inert. Never
        build a git command string and hand it to a shell.
        """
        import subprocess

        from core.safe_env import sanitized_env

        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout or self.command_timeout,
                stdin=subprocess.DEVNULL,
                shell=False,
                env=sanitized_env({"GIT_TERMINAL_PROMPT": "0"}),
            )
        except FileNotFoundError:
            return 127, "Error: git is not installed or not on PATH."
        except subprocess.TimeoutExpired:
            return 124, "Error: git timed out."
        except OSError as exc:
            return 1, f"Error running git: {exc}"
        output = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, output.strip()

    def git_status(self) -> str:
        """Get git repository status."""
        _, output = self._run_git("status", "--short", "-b")
        return output

    def git_diff(self, file_path: str | None = None, staged: bool = False) -> str:
        """Get git diff for the repo or a specific file."""
        args = ["diff"]
        if staged:
            args.append("--cached")
        if file_path:
            # "--" ends option parsing so a path like "--output=x" is a path.
            args += ["--", file_path]
        _, output = self._run_git(*args)
        return output if output else "No git diff."

    def git_commit(self, message: str, add_all: bool = True) -> str:
        """Stage files and create a git commit."""
        if add_all:
            code, add_res = self._run_git("add", "-A")
            if code != 0:
                return f"Git add failed: {add_res}"
        _, res = self._run_git("commit", "-m", message)
        return res

    def validate_syntax(self, path: str) -> str:
        """
        Validate syntax of a Python, JSON, or YAML file before saving or running.
        """
        target = self._resolve_path(path)
        if not target.exists():
            return f"File not found: {target}"
        content = target.read_text(encoding="utf-8", errors="replace")
        ext = target.suffix.lower()
        if ext == ".py":
            import ast
            try:
                ast.parse(content, filename=str(target))
                return f"OK: {target.name} has valid Python syntax."
            except SyntaxError as e:
                return f"Syntax Error in {target.name} at line {e.lineno}, col {e.offset}: {e.msg}\n  {e.text}"
        elif ext == ".json":
            import json
            try:
                json.loads(content)
                return f"OK: {target.name} has valid JSON syntax."
            except Exception as e:
                return f"JSON Parse Error in {target.name}: {e}"
        elif ext in {".yaml", ".yml"}:
            try:
                import yaml
                yaml.safe_load(content)
                return f"OK: {target.name} has valid YAML syntax."
            except Exception as e:
                return f"YAML Parse Error in {target.name}: {e}"
        return f"OK: {target.name} format checked."

    def run_command(
        self, command: str, timeout: int | None = None, run_in_background: bool = False
    ) -> str:
        """
        Run a shell command in the project directory and return stdout/stderr.

        ``run_in_background`` starts it as a job and returns its id at once
        (read it with :meth:`command_output`). A foreground command can still
        be moved to the background mid-run with Ctrl+B.
        """
        if run_in_background:
            return self._with_sandbox_notice(self.jobs.start_background(command, self.project_root))
        effective_timeout = timeout or self.command_timeout
        try:
            return self._with_sandbox_notice(
                self.jobs.run_foreground(command, self.project_root, effective_timeout)
            )
        except Exception as e:
            return f"Error running command: {e}"

    def _with_sandbox_notice(self, output: str) -> str:
        notice = self.sandbox_gate.take_notice() if self.sandbox_gate is not None else ""
        return f"{notice}\n{output}" if notice else output

    def command_output(self, job_id: str | None = None) -> str:
        """New output of a background job, or the job list when no id is given."""
        return self.jobs.output(job_id)

    def kill_command(self, job_id: str) -> str:
        """Stop a background job and everything it started."""
        return self.jobs.kill(job_id)


MAX_HTTP_RESPONSE_BYTES = 2_000_000
MAX_HTTP_REDIRECTS = 5


def _validate_http_destination(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Only credential-free http:// and https:// URLs are allowed.")
    host = parsed.hostname.rstrip(".").lower()
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            addresses = [ipaddress.ip_address(item[4][0]) for item in
                         socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80),
                                            type=socket.SOCK_STREAM)]
        except OSError as exc:
            raise ValueError(f"Could not resolve HTTP destination: {host}") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise ValueError("HTTP destination resolves to a non-public address.")


def _bounded_http_request(method: str, url: str, *, timeout: int, max_bytes: int,
                          headers: Optional[dict] = None, params=None, json_body=None, data=None):
    """Request with per-hop destination validation and bounded streamed body."""
    current, current_method = url, method
    for redirect in range(MAX_HTTP_REDIRECTS + 1):
        _validate_http_destination(current)
        response = requests.request(
            current_method, current, headers=headers, params=params if redirect == 0 else None,
            json=json_body if redirect == 0 else None, data=data if redirect == 0 else None,
            timeout=timeout, allow_redirects=False, stream=True,
        )
        params = json_body = data = None
        if getattr(response, "is_redirect", False) or getattr(response, "is_permanent_redirect", False):
            location = response.headers.get("Location")
            response.close()
            if not location or redirect >= MAX_HTTP_REDIRECTS:
                raise ValueError("Too many or invalid HTTP redirects.")
            if current_method not in {"GET", "HEAD"}:
                raise ValueError("Redirects for mutating HTTP requests are blocked.")
            current = urljoin(current, location)
            continue
        if hasattr(response, "iter_content"):
            chunks, size = [], 0
            for chunk in response.iter_content(chunk_size=16384):
                if chunk:
                    size += len(chunk)
                    if size > max_bytes:
                        response.close()
                        raise ValueError(f"HTTP response exceeded {max_bytes} bytes.")
                    chunks.append(chunk)
            response._content = b"".join(chunks)
        else:
            body = getattr(response, "content", None)
            if body is None:
                body = str(getattr(response, "text", "")).encode("utf-8", "replace")
            if len(body) > max_bytes:
                response.close()
                raise ValueError(f"HTTP response exceeded {max_bytes} bytes.")
            response._content = body
        return response
    raise ValueError("Too many HTTP redirects.")


def fetch_url(url: str, timeout: int = 15) -> str:
    """Fetch a public HTTP(S) page with redirect and response-size limits."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    resp = _bounded_http_request("GET", url, headers=headers, timeout=timeout,
                                 max_bytes=MAX_HTTP_RESPONSE_BYTES)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "")
    if "text/html" in content_type:
        try:
            from bs4 import BeautifulSoup
            from markdownify import markdownify as md
            soup = BeautifulSoup(resp.text, "html.parser")
            for element in soup(["script", "style", "nav", "footer", "aside"]):
                element.extract()
            import re
            return re.sub(r'\n{3,}', '\n\n', md(str(soup), heading_style="ATX").strip())
        except ImportError:
            pass
    return resp.text


def http_request(
    method: str,
    url: str,
    headers: Dict[str, str] | None = None,
    params: Dict[str, str] | None = None,
    json_body: Dict | list | None = None,
    data: str | None = None,
    timeout: int = 30,
    max_chars: int = 20000,
) -> str:
    """
    Make a general HTTP/HTTPS request to an external API and return a compact
    summary of the response (status, key headers, and body).

    Supports any method (GET/POST/PUT/PATCH/DELETE), custom headers, query
    params, and either a JSON or a raw text body. The body is truncated to
    ``max_chars`` so large responses don't flood the context.
    """
    method = (method or "GET").upper()
    allowed = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
    if method not in allowed:
        raise ValueError(f"Unsupported HTTP method: {method}")

    req_headers = {"User-Agent": "# Autononymous/1.0"}
    if headers:
        req_headers.update(headers)

    resp = _bounded_http_request(
        method, url, headers=req_headers, params=params or None, json_body=json_body,
        data=data, timeout=timeout, max_bytes=min(MAX_HTTP_RESPONSE_BYTES, max(1, max_chars) * 8),
    )

    body = resp.text or ""
    truncated = ""
    if len(body) > max_chars:
        truncated = f"\n...[truncated, {len(body) - max_chars} more chars]"
        body = body[:max_chars]

    content_type = resp.headers.get("Content-Type", "")
    summary = (
        f"{method} {url}\n"
        f"Status: {resp.status_code} {resp.reason}\n"
        f"Content-Type: {content_type}\n"
        f"--- Body ---\n{body}{truncated}"
    )
    return summary


def search_web(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo.
    """
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        engine = DDGS()
        results = list(engine.text(query, max_results=max_results))
        close = getattr(engine, "close", None)
        if callable(close):
            close()
        if not results:
            return "No results found."
        formatted = []
        for i, res in enumerate(results, 1):
            formatted.append(f"{i}. {res.get('title')}\n   URL: {res.get('href')}\n   Snippet: {res.get('body')}")
        return "\n\n".join(formatted)
    except ImportError:
        return "Error: web search dependency is missing. Install the project requirements and retry."
    except Exception as e:
        return f"Search failed: {e}"
