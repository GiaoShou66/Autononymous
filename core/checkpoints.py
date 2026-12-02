"""Shadow-git checkpoints: snapshot the project before the agent changes it.

A second git repository lives under ``~/.autononymous/history/<project_hash>``
and is pointed at the project with ``--git-dir`` and ``--work-tree``. The
project's own ``.git`` is never read as a repository, written to, or
configured; no hooks, user config, or signing settings of the user's apply,
because the shadow repo runs with an isolated config.

What it gives:

* ``snapshot()`` before every batch of mutating tool calls (identical trees
  reuse the previous commit, so quiet turns cost no storage);
* ``restore()`` puts the whole project back to a snapshot, deleting files the
  snapshot did not have, after taking a "before rewind" snapshot so even a
  rewind can be undone;
* ``restore_path()`` does the same for one file (``undo_change``).

Only the project root is covered (and anything the project's .gitignore does
not ignore). Files outside it, and ignored files, are never touched.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import threading
from pathlib import Path
from typing import List, Optional, Tuple

from core.safe_env import sanitized_env
from core.trust import home_dir

#: Always kept out of snapshots, whatever the project's .gitignore says.
ALWAYS_EXCLUDE = (
    ".git/",
    ".autononymous/",
    ".agent_results/",
    ".agent_memory*",
    "*.tmp",
)

NEWLINE = chr(10)

AUTHOR = {
    "GIT_AUTHOR_NAME": "Autononymous",
    "GIT_AUTHOR_EMAIL": "checkpoint@autononymous.invalid",
    "GIT_COMMITTER_NAME": "Autononymous",
    "GIT_COMMITTER_EMAIL": "checkpoint@autononymous.invalid",
}


class _Settings:
    """Applied from config.yaml by ``load_config`` (checkpoints, checkpoint_dir)."""

    enabled = True
    timeout = 60
    root: Optional[Path] = None


checkpoint_settings = _Settings()


def history_root() -> Path:
    if checkpoint_settings.root is not None:
        return Path(checkpoint_settings.root)
    return home_dir() / "history"


def project_hash(project_root: Path | str) -> str:
    key = os.path.normcase(os.path.realpath(str(project_root)))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class CheckpointError(RuntimeError):
    pass


class CheckpointStore:
    def __init__(
        self,
        project_root: Path | str,
        root: Optional[Path | str] = None,
        enabled: bool = True,
        timeout: int = 60,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        base = Path(root) if root else history_root()
        self.git_dir = base / project_hash(self.project_root)
        self.enabled = bool(enabled)
        self.timeout = timeout
        self._ready = False
        self._disabled_reason = ""
        # Background subagents snapshot concurrently; one git index at a time.
        self._lock = threading.RLock()

    # -- availability -------------------------------------------------------

    @property
    def available(self) -> bool:
        if not self.enabled or self._disabled_reason:
            return False
        with self._lock:  # two threads must not both run `git init`
            try:
                self._ensure_repo()
            except CheckpointError as exc:
                self._disabled_reason = str(exc)
                return False
        return True

    @property
    def disabled_reason(self) -> str:
        return self._disabled_reason

    def _disable(self, reason: str) -> None:
        self._disabled_reason = reason

    # -- git plumbing -------------------------------------------------------

    def _env(self) -> dict:
        env = sanitized_env(AUTHOR)
        # The user's global/system git config (hooks, autocrlf, signing,
        # includes) must not leak into the shadow repository.
        env["GIT_CONFIG_GLOBAL"] = os.devnull
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_TERMINAL_PROMPT"] = "0"
        env.pop("GIT_DIR", None)
        env.pop("GIT_WORK_TREE", None)
        env.pop("GIT_INDEX_FILE", None)
        return env

    def _git(self, *args: str, check: bool = True, timeout: Optional[int] = None) -> Tuple[int, str]:
        cmd = [
            "git",
            f"--git-dir={self.git_dir}",
            f"--work-tree={self.project_root}",
            "-c", "core.autocrlf=false",
            "-c", "core.safecrlf=false",
            "-c", "core.longpaths=true",
            "-c", "core.quotepath=off",
            "-c", "commit.gpgsign=false",
            "-c", "gc.auto=256",
            *args,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout or self.timeout,
                env=self._env(),
                shell=False,
            )
        except FileNotFoundError as exc:
            raise CheckpointError("git is not installed") from exc
        except subprocess.TimeoutExpired as exc:
            raise CheckpointError(f"git {args[0]} timed out after {timeout or self.timeout}s") from exc
        out = (proc.stdout or "") + (proc.stderr if proc.returncode else "")
        if check and proc.returncode != 0:
            raise CheckpointError(f"git {args[0]} failed: {out.strip()[:300]}")
        return proc.returncode, (proc.stdout or "").strip() if proc.returncode == 0 else out.strip()

    def _ensure_repo(self) -> None:
        if self._ready:
            return
        if not self._git_installed():
            raise CheckpointError("git is not installed")
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.mkdir(parents=True, exist_ok=True)
            init = subprocess.run(
                ["git", "init", "--quiet", "--bare", str(self.git_dir)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=self.timeout, env=self._env(), shell=False,
            )
            if init.returncode != 0:
                raise CheckpointError(f"git init failed: {(init.stderr or '').strip()[:200]}")
            # --bare sets core.bare=true; the work tree is supplied per command.
            subprocess.run(
                ["git", f"--git-dir={self.git_dir}", "config", "core.bare", "false"],
                capture_output=True, env=self._env(), timeout=self.timeout, shell=False,
            )
        exclude = self.git_dir / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        exclude.write_text(NEWLINE.join(ALWAYS_EXCLUDE) + NEWLINE, encoding="utf-8")
        self._ready = True

    @staticmethod
    def _git_installed() -> bool:
        import shutil

        return shutil.which("git") is not None

    # -- public API ---------------------------------------------------------

    def snapshot(self, label: str = "checkpoint") -> Optional[str]:
        """Commit the project as it is now; return the commit id (None if unavailable).

        If nothing changed since the last snapshot, that snapshot's id is
        returned and nothing is written.
        """
        if not self.available:
            return None
        with self._lock:
            return self._snapshot_locked(label)

    def _snapshot_locked(self, label: str) -> Optional[str]:
        try:
            self._git("add", "-A", "--", ".")
            _, tree = self._git("write-tree")
            code, head_tree = self._git("rev-parse", "--verify", "-q", "HEAD^{tree}", check=False)
            if code == 0 and head_tree == tree:
                return self._git("rev-parse", "HEAD")[1]
            self._git("commit", "-q", "--allow-empty", "--no-verify", "-m", label[:200])
            return self._git("rev-parse", "HEAD")[1]
        except CheckpointError as exc:
            self._disable(str(exc))
            return None

    def restore(self, commit: str) -> List[str]:
        """Put the project back to ``commit``. Returns the paths that changed.

        The current state is snapshotted first (label "before rewind"), so the
        restore itself can be reversed. Files the snapshot did not contain are
        deleted; ignored files are left alone.
        """
        if not self.available:
            raise CheckpointError(self._disabled_reason or "checkpoints are off")
        self._verify(commit)
        with self._lock:
            self.snapshot("before rewind")
            _, changed = self._git("diff", "--name-only", commit, "HEAD", check=False)
            self._git("read-tree", "--reset", "-u", commit)
        return [line for line in changed.splitlines() if line]

    def restore_path(self, commit: str, relpath: str) -> str:
        """Restore one file to its state at ``commit``. Returns "restored" or "deleted"."""
        if not self.available:
            raise CheckpointError(self._disabled_reason or "checkpoints are off")
        self._verify(commit)
        rel = relpath.replace("\\", "/")
        code, _ = self._git("cat-file", "-e", f"{commit}:{rel}", check=False)
        target = self.project_root / rel
        if code == 0:
            self._git("checkout", commit, "--", rel)
            # `checkout <commit> -- path` also stages it; keep the index in step
            # with the commit so a later snapshot sees the file as unchanged.
            return "restored"
        if target.exists():
            target.unlink()
        self._git("rm", "-q", "--cached", "--ignore-unmatch", "--", rel, check=False)
        return "deleted"

    def changed_since(self, commit: str) -> List[str]:
        """Paths that differ between ``commit`` and the project as it is now."""
        if not self.available:
            return []
        try:
            self._git("add", "-A", "--", ".")
            _, out = self._git("diff", "--cached", "--name-only", commit)
        except CheckpointError:
            return []
        return [line for line in out.splitlines() if line]

    def log(self, limit: int = 20) -> List[Tuple[str, str]]:
        """Newest-first ``(commit, label)`` pairs."""
        if not self.available:
            return []
        code, out = self._git("log", f"-{limit}", "--format=%H%x09%s", check=False)
        if code != 0:
            return []
        pairs = []
        for line in out.splitlines():
            commit, _, label = line.partition("\t")
            pairs.append((commit, label))
        return pairs

    def _verify(self, commit: str) -> None:
        code, _ = self._git("cat-file", "-e", f"{commit}^{{commit}}", check=False)
        if code != 0:
            raise CheckpointError(f"checkpoint {commit[:8]} is not in this project's history")
