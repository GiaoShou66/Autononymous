"""Run model-chosen commands with limited write access.

``sandbox_mode``: ``auto`` (default) | ``off`` | ``read-only`` | ``workspace-write``.
``auto`` is off in an interactive session and ``workspace-write`` in ``/loop``
and ``/autonomous``, where nobody watches each command.

* ``workspace-write``: a command may write under the project root and a private
  temp directory, nowhere else. ``.git`` and ``.autononymous`` stay read-only.
* ``read-only``: it may write only to the private temp directory.

The private temp directory is ``~/.autononymous/sandbox-tmp/<hash>``; the
child gets ``TMP``/``TEMP``/``TMPDIR`` pointing at it.

Backends (optional; nothing is installed for you):

* Linux: ``bwrap`` (bubblewrap): read-only bind of ``/``, writable project and
  temp, ``--unshare-pid``.
* macOS: ``sandbox-exec`` with a deny-default profile that allows writes only
  under the writable roots.
* Windows: a write-restricted token, ACLs and a Job Object (core/sandbox_win.py).

Not covered in this version: network access (a sandboxed command can still use
the network), reads (it can read whatever you can), MCP servers, and the file
tools themselves (those are governed by approval, plan mode and
restrict_to_project).

With no working backend the sandbox *fails closed* in unattended modes (the
command is refused) and warns once in an interactive session.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IS_WINDOWS = os.name == "nt"
MODES = ("off", "read-only", "workspace-write")
PROTECTED_DIRS = (".git", ".autononymous")
FILE_ATTRIBUTE_REPARSE_POINT = 0x400


class SandboxUnavailable(RuntimeError):
    """No working sandbox backend on this machine."""


def normalize_mode(value: Any) -> str:
    text = str(value or "auto").strip().lower().replace("_", "-")
    if text in MODES or text == "auto":
        return text
    if text in ("true", "on", "yes"):
        return "workspace-write"
    if text in ("false", "no", "none"):
        return "off"
    return "auto"


def effective_mode(configured: Any, unattended: bool) -> str:
    """Resolve ``auto`` against whether anyone is watching."""
    mode = normalize_mode(configured)
    if mode == "auto":
        return "workspace-write" if unattended else "off"
    return mode


def home_dir() -> Path:
    from core.trust import home_dir as _home

    return _home()


def _key(root: Path) -> str:
    return hashlib.sha256(os.path.realpath(root).lower().encode("utf-8")).hexdigest()[:16]


def private_tmp(root: Path) -> Path:
    """A temp dir only the sandbox uses, so no ACL is ever granted on %TEMP% or /tmp."""
    path = home_dir() / "sandbox-tmp" / _key(root)
    path.mkdir(parents=True, exist_ok=True)
    return Path(os.path.realpath(path))


@dataclass
class SandboxPolicy:
    mode: str
    root: Path
    writable: List[Path] = field(default_factory=list)
    protected: List[Path] = field(default_factory=list)

    @classmethod
    def for_project(cls, root: Path, mode: str) -> "SandboxPolicy":
        root = Path(os.path.realpath(root))
        tmp = private_tmp(root)
        writable = [tmp] if mode == "read-only" else [root, tmp]
        protected = [root / name for name in PROTECTED_DIRS] if mode == "workspace-write" else []
        return cls(mode=mode, root=root, writable=writable, protected=protected)

    @property
    def tmp(self) -> Path:
        return self.writable[-1]

    def child_env(self, env: Dict[str, str]) -> Dict[str, str]:
        out = dict(env)
        for name in ("TMPDIR", "TEMP", "TMP"):
            out[name] = str(self.tmp)
        return out


# ---------------------------------------------------------------------------
# Delete guard: never follow a junction or symlink out of the project
# ---------------------------------------------------------------------------


def is_reparse_point(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if os.path.islink(path):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT)


def check_delete(target: Path, root: Path) -> Optional[str]:
    """Why deleting ``target`` is refused, or None.

    Every path component from the project root down is checked without
    following links: a junction or symlink on the way means the delete could
    land outside the project.
    """
    absolute_root = Path(os.path.abspath(root))
    try:
        rel = Path(os.path.abspath(target)).relative_to(absolute_root)
    except ValueError:
        return f"Refusing to delete {target}: it is outside the project."
    current = absolute_root
    for part in rel.parts:
        current = current / part
        if is_reparse_point(current):
            return (
                f"Refusing to delete {target}: {current} is a symlink or junction, "
                "so the delete could reach outside the project."
            )
    return None


# ---------------------------------------------------------------------------
# POSIX backends
# ---------------------------------------------------------------------------


def bwrap_argv(policy: SandboxPolicy, cwd: Path) -> List[str]:
    argv = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
            "--unshare-pid", "--die-with-parent", "--new-session"]
    for path in policy.writable:
        argv += ["--bind", str(path), str(path)]
    for path in policy.protected:
        if path.exists():
            argv += ["--ro-bind", str(path), str(path)]
    argv += ["--chdir", str(cwd), "--"]
    return argv


def _sbpl_quote(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def seatbelt_profile(policy: SandboxPolicy) -> str:
    """macOS sandbox-exec profile: deny by default, writes only under the writable roots."""
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process*)",
        "(allow signal (target self))",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        "(allow ipc-posix-shm)",
        "(allow network*)",
        "(allow file-read*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/tty") (subpath "/dev/fd"))',
    ]
    roots = " ".join(f"(subpath {_sbpl_quote(Path(os.path.realpath(p)))})" for p in policy.writable)
    if roots:
        lines.append(f"(allow file-write* {roots})")
    for path in policy.protected:
        lines.append(f"(deny file-write* (subpath {_sbpl_quote(Path(os.path.realpath(path)))}))")
    return "\n".join(lines) + "\n"


def backend_name() -> str:
    if IS_WINDOWS:
        return "windows"
    if sys.platform == "darwin":
        return "sandbox-exec"
    return "bwrap"


_probe_cache: Dict[str, Tuple[bool, str]] = {}


def probe_backend(name: str) -> Tuple[bool, str]:
    """(works, reason) for a backend. Cached: the answer does not change mid-run."""
    if name not in _probe_cache:
        _probe_cache[name] = _probe(name)
    return _probe_cache[name]


def _probe(name: str) -> Tuple[bool, str]:
    if name == "windows":
        try:
            from core import sandbox_win

            sandbox_win.probe()
        except (ImportError, OSError) as exc:
            return False, f"cannot create a restricted token: {exc}"
        return True, ""
    if name == "sandbox-exec":
        return (True, "") if shutil.which("sandbox-exec") else (False, "sandbox-exec not found")
    exe = shutil.which("bwrap")
    if not exe:
        return False, "bwrap (bubblewrap) not found; install it, e.g. `apt install bubblewrap`"
    try:
        proc = subprocess.run([exe, "--ro-bind", "/", "/", "--unshare-pid", "true"],
                              capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"bwrap does not run: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip()[:200]
        return False, f"bwrap cannot create a sandbox here (user namespaces disabled?): {detail}"
    return True, ""


# ---------------------------------------------------------------------------
# The Sandbox object
# ---------------------------------------------------------------------------


class Sandbox:
    """Spawns processes under a policy. ``popen_shell`` is run_command's plug point."""

    def __init__(self, policy: SandboxPolicy, backend: Optional[str] = None) -> None:
        self.policy = policy
        self.backend = backend or backend_name()
        self._sid: Optional[str] = None

    def available(self) -> Tuple[bool, str]:
        return probe_backend(self.backend)

    def describe(self) -> str:
        return f"{self.policy.mode} via {self.backend}"

    def popen_shell(self, command: str, cwd: Path, env: Dict[str, str], **kw: Any):
        if self.backend == "windows":
            comspec = os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe")
            return self._spawn_windows(f'"{comspec}" /s /c "{command}"', cwd, env, **kw)
        return self.popen_argv(["/bin/sh", "-c", command], cwd, env, **kw)

    def popen_argv(self, argv: Sequence[str], cwd: Path, env: Dict[str, str], **kw: Any):
        if self.backend == "windows":
            return self._spawn_windows(subprocess.list2cmdline(list(argv)), cwd, env, **kw)
        return self._spawn_posix(list(argv), cwd, env, **kw)

    def wrap_argv(self, argv: List[str], cwd: Path) -> List[str]:
        """The full POSIX argv: the backend's launcher in front of the command."""
        if self.backend == "bwrap":
            return bwrap_argv(self.policy, Path(cwd)) + argv
        return ["sandbox-exec", "-p", seatbelt_profile(self.policy)] + argv

    def _spawn_posix(self, argv: List[str], cwd: Path, env: Dict[str, str], *,
                     stdin_pipe: bool = False, stderr_devnull: bool = False, text: bool = False):
        extra: Dict[str, Any] = {"text": True, "encoding": "utf-8"} if text else {}
        return subprocess.Popen(
            self.wrap_argv(argv, cwd), cwd=str(cwd), env=self.policy.child_env(env),
            start_new_session=True,
            stdin=subprocess.PIPE if stdin_pipe else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if stderr_devnull else subprocess.PIPE,
            **extra,
        )

    def _spawn_windows(self, cmdline: str, cwd: Path, env: Dict[str, str], **kw: Any):
        from core import sandbox_win

        state = home_dir() / "sandbox.json"
        key = f"{str(self.policy.root).lower()}|{self.policy.mode}"
        if self._sid is None:
            self._sid = sandbox_win.capability_sid(state, key)
        sandbox_win.ensure_grants(state, key, self._sid, self.policy.writable, self.policy.protected)
        return sandbox_win.spawn(cmdline, cwd, self.policy.child_env(env), self._sid, **kw)


_sandboxes: Dict[Tuple[str, str], Sandbox] = {}
_sandboxes_lock = threading.Lock()


def get_sandbox(root: Path, mode: str) -> Sandbox:
    """One Sandbox per (project, mode), so the SID and grants are set up once."""
    key = (os.path.realpath(root), mode)
    with _sandboxes_lock:
        if key not in _sandboxes:
            _sandboxes[key] = Sandbox(SandboxPolicy.for_project(Path(root), mode))
        return _sandboxes[key]


class SandboxGate:
    """Decides, per spawn, whether and how to sandbox; owned by ProjectTools.

    ``mode`` is the configured value; ``unattended`` is a callable because
    /loop and /autonomous flip it at run time. ``resolve`` returns the Sandbox
    to use, None for "run normally", or raises SandboxUnavailable (fail closed).
    """

    def __init__(self, root: Path, mode: str = "auto", unattended=lambda: False) -> None:
        self.root = Path(root)
        self.mode = normalize_mode(mode)
        self.unattended = unattended
        self.notice = ""
        self._warned = False

    def current_mode(self) -> str:
        return effective_mode(self.mode, bool(self.unattended()))

    def resolve(self) -> Optional[Sandbox]:
        mode = self.current_mode()
        if mode == "off":
            return None
        sandbox = get_sandbox(self.root, mode)
        ok, reason = sandbox.available()
        if ok:
            return sandbox
        if self.unattended():
            raise SandboxUnavailable(
                f"Refused: sandbox_mode is {mode} for this unattended run, but no sandbox "
                f"backend works here ({reason}). Install one, or set sandbox_mode: off."
            )
        if not self._warned:
            self._warned = True
            self.notice = (
                f"[Warning: sandbox_mode is {mode} but no sandbox backend works here "
                f"({reason}); commands run unsandboxed.]"
            )
        return None

    def take_notice(self) -> str:
        notice, self.notice = self.notice, ""
        return notice
