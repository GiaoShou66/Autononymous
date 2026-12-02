"""Git worktrees for subagents that must not touch the main checkout.

``isolation: worktree`` gives a subagent its own copy of the project at
``<project>/.autononymous/wt/<id>``, created with ``git worktree add``. The
copy starts from HEAD plus the parent's uncommitted changes to tracked files
(``git stash create``; untracked files are not carried over). When the subagent
is done its changes come back as a diff, and ``apply`` merges that diff into the
main checkout, or the worktree is discarded.

Everything runs git as an argument list with ``shell=False`` and a scrubbed
environment.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional, Tuple

from core.safe_env import sanitized_env

WORKTREE_DIR = Path(".autononymous") / "wt"
#: Diffs longer than this are cut when shown to the model (the full diff is kept).
MAX_SHOWN_DIFF = 8000


class WorktreeError(RuntimeError):
    pass


def _git(cwd: Path | str, *args: str, input_text: Optional[str] = None, timeout: int = 120) -> Tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            input=input_text,
            timeout=timeout,
            env=sanitized_env({"GIT_TERMINAL_PROMPT": "0"}),
            shell=False,
        )
    except FileNotFoundError as exc:
        raise WorktreeError("git is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise WorktreeError(f"git {args[0]} timed out") from exc
    return proc.returncode, (proc.stdout if proc.returncode == 0 else (proc.stderr or proc.stdout))


def is_git_repo(project_root: Path | str) -> bool:
    try:
        code, out = _git(project_root, "rev-parse", "--is-inside-work-tree")
    except WorktreeError:
        return False
    return code == 0 and out.strip() == "true"


def _ignore_wt_dir(project_root: Path) -> None:
    """Keep ``.autononymous/`` out of the user's ``git status`` (local, not committed)."""
    code, out = _git(project_root, "rev-parse", "--git-path", "info/exclude")
    if code != 0:
        return
    exclude = Path(project_root) / out.strip() if not Path(out.strip()).is_absolute() else Path(out.strip())
    try:
        exclude.parent.mkdir(parents=True, exist_ok=True)
        text = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
        if ".autononymous/" not in text.splitlines():
            with exclude.open("a", encoding="utf-8", newline="") as handle:
                handle.write(("" if text.endswith(chr(10)) or not text else chr(10)) + ".autononymous/" + chr(10))
    except OSError:
        pass


def create_worktree(project_root: Path | str, run_id: str) -> Tuple[Path, str]:
    """Create the worktree; return ``(path, base_commit)``."""
    root = Path(project_root).resolve()
    if not is_git_repo(root):
        raise WorktreeError("isolation=worktree needs the project to be a git repository")
    code, head = _git(root, "rev-parse", "--verify", "HEAD")
    if code != 0:
        raise WorktreeError("isolation=worktree needs at least one commit in the repository")
    base = head.strip()
    # Tracked, uncommitted edits ride along; an empty result means a clean tree.
    code, stash = _git(root, "stash", "create")
    if code == 0 and stash.strip():
        base = stash.strip()
    _ignore_wt_dir(root)
    path = root / WORKTREE_DIR / run_id
    path.parent.mkdir(parents=True, exist_ok=True)
    code, out = _git(root, "worktree", "add", "--detach", str(path), base)
    if code != 0:
        raise WorktreeError(f"git worktree add failed: {out.strip()[:300]}")
    return path, base


def worktree_diff(path: Path | str, base: str) -> Tuple[str, str]:
    """``(stat, diff)`` of everything the worktree changed relative to ``base``."""
    _git(path, "add", "-A")
    _, stat = _git(path, "diff", "--cached", "--stat", base)
    _, diff = _git(path, "diff", "--cached", "--binary", base)
    return stat.strip(), diff


def apply_diff(project_root: Path | str, diff: str) -> Tuple[bool, str]:
    """Merge ``diff`` into the main checkout. Returns ``(ok, message)``."""
    if not diff.strip():
        return True, "The subagent made no changes."
    code, out = _git(project_root, "apply", "--whitespace=nowarn", input_text=diff)
    if code == 0:
        return True, "Applied cleanly."
    code, out3 = _git(project_root, "apply", "--3way", "--whitespace=nowarn", input_text=diff)
    if code == 0:
        return True, "Applied with a three-way merge."
    return False, f"The diff does not apply to the current files: {(out3 or out).strip()[:400]}"


def remove_worktree(project_root: Path | str, path: Path | str) -> None:
    root = Path(project_root)
    try:
        _git(root, "worktree", "remove", "--force", str(path))
        _git(root, "worktree", "prune")
    except WorktreeError:
        pass
    # Anything git left behind (open handles on Windows).
    import shutil

    shutil.rmtree(path, ignore_errors=True)


def shorten(diff: str, limit: int = MAX_SHOWN_DIFF) -> str:
    if len(diff) <= limit:
        return diff
    return diff[:limit].rstrip() + f"\n... [diff truncated, {len(diff) - limit} more characters]"
