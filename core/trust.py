"""Trusted project folders.

A project's ``.agent/settings.json`` can declare hooks: shell commands that run
on session start and around every tool call. Opening an untrusted checkout (a
cloned repo, a downloaded archive) must not execute commands its author chose,
so project hooks load only from folders the user has explicitly trusted.

Trusted folders live in ``~/.autononymous/trusted_folders.json`` as a JSON list
of paths. Trusting a folder also trusts everything under it. ``AUTONOMOUS_HOME``
relocates the directory (used by tests and portable installs).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

#: ask(project_root, hooks) -> True to trust the folder and load its hooks.
TrustPrompt = Callable[[Path, Any], bool]


def home_dir() -> Path:
    override = os.environ.get("AUTONOMOUS_HOME")
    return Path(override) if override else Path.home() / ".autononymous"


def trusted_folders_path() -> Path:
    return home_dir() / "trusted_folders.json"


def _norm(path: Path | str) -> str:
    """Canonical form for comparison: symlinks resolved, case-folded on Windows."""
    return os.path.normcase(os.path.realpath(str(path)))


def trusted_folders() -> List[str]:
    """The stored list; a missing, unreadable or malformed file means no trust."""
    try:
        data = json.loads(trusted_folders_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [str(item) for item in data if isinstance(item, str) and item.strip()]


def is_trusted(folder: Path | str) -> bool:
    target = _norm(folder)
    for entry in trusted_folders():
        root = _norm(entry)
        if target == root or target.startswith(root.rstrip(os.sep) + os.sep):
            return True
    return False


def trust_folder(folder: Path | str) -> Path:
    """Remember ``folder`` as trusted. Written atomically."""
    resolved = os.path.realpath(str(folder))
    folders = trusted_folders()
    if _norm(resolved) not in {_norm(item) for item in folders}:
        folders.append(resolved)
    path = trusted_folders_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".trusted-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(folders, handle, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def describe_hooks(hooks: Any) -> str:
    """One line naming what a folder's hooks would run, for the prompt."""
    commands: List[str] = []
    if isinstance(hooks, dict):
        for event, entries in hooks.items():
            for entry in entries if isinstance(entries, list) else []:
                for hook in (entry or {}).get("hooks", []) if isinstance(entry, dict) else []:
                    command = (hook or {}).get("command") if isinstance(hook, dict) else None
                    if command:
                        commands.append(f"{event}: {str(command)[:120]}")
    if not commands:
        return "hooks (commands that run automatically)"
    shown = "; ".join(commands[:5])
    return shown + (f"; and {len(commands) - 5} more" if len(commands) > 5 else "")


def prompt_trust(project_root: Path, hooks: Any) -> bool:
    """Ask on the terminal. No interactive terminal means no."""
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    print(
        f"\nThis folder has project hooks that run shell commands automatically:\n"
        f"  {project_root}\n  {describe_hooks(hooks)}\n"
        "Only trust folders whose contents you wrote or have reviewed.",
        file=sys.stderr,
    )
    try:
        answer = input("Trust this folder and run its hooks? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}


def load_project_settings(
    project_root: Path | str, ask: Optional[TrustPrompt] = None
) -> Dict[str, Any]:
    """Load ``.agent/settings.json`` but drop its hooks unless the folder is trusted.

    No project hooks, or a trusted folder: returned as-is. Otherwise ``ask`` (if
    given) may grant trust, which is then remembered. When trust is not granted
    the hooks are withheld: ``settings["hooks"]`` is empty and the declined
    hooks stay available as ``settings["untrusted_hooks"]`` so a caller that can
    ask later (ACP) still can.
    """
    from hooks import load_settings

    root = Path(project_root)
    settings = load_settings(root)
    if not settings["hooks"] or is_trusted(root):
        return settings
    if ask is not None and ask(root, settings["hooks"]):
        trust_folder(root)
        return settings
    withheld = dict(settings)
    withheld["untrusted_hooks"] = settings["hooks"]
    withheld["hooks"] = {}
    print(
        f"Project hooks in {root} were not loaded: the folder is not trusted. "
        f"Add it to {trusted_folders_path()} to enable them.",
        file=sys.stderr,
    )
    return withheld
