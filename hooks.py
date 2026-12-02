from __future__ import annotations

import json
import os
import re
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


SETTINGS_DIR = ".agent"
SETTINGS_FILE = "settings.json"
HOOK_EVENTS = (
    "PreToolUse",
    "PostToolUse",
    "PostToolUseFailure",
    "UserPromptSubmit",
    "Stop",
    "SessionStart",
    "SessionEnd",
    "PreCompact",
    "PostCompact",
    "SubagentStart",
    "SubagentStop",
    "PermissionDenied",
    "PermissionRequest",
    "ConfigChange",
)
#: Hook output longer than this is saved to a file; the model gets a preview and the path.
MAX_HOOK_OUTPUT_CHARS = 3000
HOOK_OUTPUT_PREVIEW_CHARS = 1500
#: Load ~/.autononymous/settings.json hooks as well as the project's.
GLOBAL_HOOKS = True


def configure(max_output_chars: int = 3000, global_hooks: bool = True) -> None:
    """Apply config.yaml ``hook_output_max_chars`` / ``global_hooks``."""
    global MAX_HOOK_OUTPUT_CHARS, HOOK_OUTPUT_PREVIEW_CHARS, GLOBAL_HOOKS
    MAX_HOOK_OUTPUT_CHARS = max(200, int(max_output_chars))
    HOOK_OUTPUT_PREVIEW_CHARS = min(1500, MAX_HOOK_OUTPUT_CHARS // 2)
    GLOBAL_HOOKS = bool(global_hooks)
#: Values a hook may return as ``permissionDecision``.
PERMISSION_DECISIONS = ("allow", "deny", "ask")


def settings_path(project_root: Path | str) -> Path:
    return Path(project_root) / SETTINGS_DIR / SETTINGS_FILE


def load_settings(project_root: Path | str) -> Dict[str, Any]:
    """Read .agent/settings.json; a missing or broken file yields empty settings."""
    path = settings_path(project_root)
    data: Dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (json.JSONDecodeError, OSError):
            data = {}
    if not isinstance(data.get("hooks"), dict):
        data["hooks"] = {}
    return data


def global_settings_path() -> Path:
    """``~/.autononymous/settings.json``: hooks that apply to every project."""
    from core.trust import home_dir

    return home_dir() / SETTINGS_FILE


def load_global_hooks() -> Dict[str, Any]:
    path = global_settings_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    hooks = data.get("hooks") if isinstance(data, dict) else None
    return hooks if isinstance(hooks, dict) else {}


def save_settings(project_root: Path | str, data: Dict[str, Any]) -> Path:
    path = settings_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(path)
    return path


@dataclass
class HookOutcome:
    blocked: bool = False
    # stderr of the hook that blocked (exit code 2), shown to the model.
    message: str = ""
    # stdout of hooks that exited 0; used as extra context for UserPromptSubmit.
    context: str = ""
    warnings: List[str] = field(default_factory=list)
    # JSON output mode (exit 0 with a JSON object on stdout):
    # ``permissionDecision`` from hookSpecificOutput, one of PERMISSION_DECISIONS.
    permission_decision: str = ""
    permission_reason: str = ""
    # ``updatedInput``: replacement tool arguments for PreToolUse.
    updated_input: Optional[Dict[str, Any]] = None
    # ``systemMessage``: a notice for the user, not the model.
    system_message: str = ""
    # ``continue: false``: stop the whole turn; ``stopReason`` says why.
    stop: bool = False
    stop_reason: str = ""


class HookManager:
    """
    Runs user-defined shell commands at agent lifecycle events.

    Config shape (same events as Claude Code):
        {"PreToolUse": [{"matcher": "run_command|write_file", "command": "python check.py"}]}
    Claude Code's nested form {"matcher": ..., "hooks": [{"type": "command",
    "command": ...}]} is accepted too.

    A hook receives a JSON payload on stdin. Exit code 0 means ok (stdout is
    kept as context), exit code 2 blocks (stderr goes back to the model), any
    other exit code is a non-blocking warning.
    """

    def __init__(
        self,
        hooks: Optional[Dict[str, Any]],
        cwd: Path | str,
        timeout: int = 30,
        include_global: Optional[bool] = None,
    ) -> None:
        self.cwd = Path(cwd)
        self.timeout = timeout
        # Sent to every hook so a script can tell sessions apart.
        self.session_id = uuid.uuid4().hex
        self.transcript_path = ""
        self.hooks: Dict[str, List[Dict[str, str]]] = {}
        # Global hooks (~/.autononymous/settings.json) run first, then the
        # project's. They are the user's own, so no folder-trust check applies.
        if include_global is None:
            include_global = GLOBAL_HOOKS
        sources = [load_global_hooks() if include_global else {}, hooks or {}]
        for source in sources:
            for event, entries in source.items():
                if event in HOOK_EVENTS and isinstance(entries, list):
                    self.hooks.setdefault(event, []).extend(self._flatten(entries))

    @staticmethod
    def _flatten(entries: List[Any]) -> List[Dict[str, str]]:
        flat: List[Dict[str, str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            matcher = str(entry.get("matcher") or "")
            if isinstance(entry.get("command"), str) and entry["command"].strip():
                flat.append({"matcher": matcher, "command": entry["command"]})
            for nested in entry.get("hooks") or []:
                if isinstance(nested, dict) and isinstance(nested.get("command"), str):
                    flat.append({"matcher": matcher, "command": nested["command"]})
        return flat

    def has(self, event: str) -> bool:
        return bool(self.hooks.get(event))

    def describe(self) -> List[str]:
        lines: List[str] = []
        for event in HOOK_EVENTS:
            for hook in self.hooks.get(event, []):
                matcher = hook["matcher"] or "*"
                lines.append(f"{event} [{matcher}]: {hook['command']}")
        return lines

    @staticmethod
    def _matches(matcher: str, tool_name: str) -> bool:
        if matcher in {"", "*"}:
            return True
        try:
            return re.fullmatch(matcher, tool_name) is not None
        except re.error:
            return matcher == tool_name

    def run(self, event: str, payload: Dict[str, Any], tool_name: str = "") -> HookOutcome:
        outcome = HookOutcome()
        body = dict(payload)
        body["hook_event_name"] = event
        body["cwd"] = str(self.cwd)
        body["session_id"] = self.session_id
        if self.transcript_path:
            body["transcript_path"] = self.transcript_path
        stdin_text = json.dumps(body, ensure_ascii=False, default=str)
        from core.safe_env import sanitized_env

        env = sanitized_env({"AGENT_PROJECT_DIR": str(self.cwd)})

        for hook in self.hooks.get(event, []):
            if tool_name and not self._matches(hook["matcher"], tool_name):
                continue
            try:
                proc = subprocess.run(
                    hook["command"],
                    shell=True,
                    input=stdin_text,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=str(self.cwd),
                    env=env,
                )
            except subprocess.TimeoutExpired:
                outcome.warnings.append(f"hook timed out after {self.timeout}s: {hook['command']}")
                continue
            except OSError as exc:
                outcome.warnings.append(f"hook failed to start ({exc}): {hook['command']}")
                continue

            stdout = (proc.stdout or "").strip()
            stderr = self._spill((proc.stderr or "").strip(), event)
            if proc.returncode == 0:
                parsed = self._parse_json_output(stdout)
                if parsed is None:
                    if stdout:
                        outcome.context = (outcome.context + "\n" + self._spill(stdout, event)).strip()
                elif self._apply_json(outcome, parsed, hook["command"]):
                    outcome.message = self._spill(outcome.message, event)
                    return outcome
            elif proc.returncode == 2:
                outcome.blocked = True
                outcome.message = stderr or self._spill(stdout, event) or f"Blocked by hook: {hook['command']}"
                return outcome
            else:
                outcome.warnings.append(
                    f"hook exited {proc.returncode}: {hook['command']}"
                    + (f" ({stderr})" if stderr else "")
                )
        outcome.context = self._spill(outcome.context, event)
        outcome.permission_reason = self._spill(outcome.permission_reason, event)
        return outcome

    def _spill(self, text: str, event: str) -> str:
        """Save hook output over MAX_HOOK_OUTPUT_CHARS to a file; return a preview + path."""
        if len(text) <= MAX_HOOK_OUTPUT_CHARS or "[hook output saved to " in text:
            return text
        from core.trust import home_dir

        folder = home_dir() / "hook-output" / self.session_id
        try:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{event}-{uuid.uuid4().hex[:8]}.txt"
            path.write_text(text, encoding="utf-8")
        except OSError:
            return text[:MAX_HOOK_OUTPUT_CHARS] + "\n...[hook output truncated]"
        return (
            text[:HOOK_OUTPUT_PREVIEW_CHARS].rstrip()
            + f"\n...[hook output saved to {path} ({len(text)} chars); read it for the rest]"
        )

    @staticmethod
    def _parse_json_output(stdout: str) -> Optional[Dict[str, Any]]:
        """Return the JSON object a hook printed, or None for plain-text output.

        Only a whole-stdout JSON object counts. Anything else (plain text, a
        JSON list, text with a JSON fragment inside) stays ordinary context,
        so existing hooks that just ``echo`` keep working unchanged.
        """
        if not stdout.startswith("{"):
            return None
        try:
            value = json.loads(stdout)
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def _apply_json(outcome: HookOutcome, data: Dict[str, Any], command: str) -> bool:
        """Fold one hook's JSON output into ``outcome``.

        Returns True when the hook ended the chain (a block or ``continue:
        false``), so the caller stops running later hooks for this event.
        """
        if isinstance(data.get("systemMessage"), str) and data["systemMessage"]:
            outcome.system_message = data["systemMessage"]

        specific = data.get("hookSpecificOutput")
        if isinstance(specific, dict):
            decision = str(specific.get("permissionDecision") or "").lower()
            if decision in PERMISSION_DECISIONS:
                outcome.permission_decision = decision
                outcome.permission_reason = str(specific.get("permissionDecisionReason") or "")
            elif decision:
                outcome.warnings.append(
                    f"hook returned unknown permissionDecision {decision!r}: {command}"
                )
            if isinstance(specific.get("updatedInput"), dict):
                outcome.updated_input = specific["updatedInput"]
            extra = specific.get("additionalContext")
            if isinstance(extra, str) and extra.strip():
                outcome.context = (outcome.context + "\n" + extra.strip()).strip()

        # Top-level decision: "block" is the same as exit code 2; "approve" is
        # the older spelling of permissionDecision allow.
        top = str(data.get("decision") or "").lower()
        reason = str(data.get("reason") or "")
        if top == "block":
            outcome.blocked = True
            outcome.message = reason or f"Blocked by hook: {command}"
            return True
        if top == "approve" and not outcome.permission_decision:
            outcome.permission_decision = "allow"
            outcome.permission_reason = reason
        if outcome.permission_decision == "deny":
            outcome.blocked = True
            outcome.message = outcome.permission_reason or f"Denied by hook: {command}"
            return True

        if data.get("continue") is False:
            outcome.stop = True
            outcome.stop_reason = str(data.get("stopReason") or "Stopped by hook.")
            return True
        return False
