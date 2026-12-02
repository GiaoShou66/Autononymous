"""Windows sandbox backend: restricted token + ACLs + Job Object, ctypes only.

The token is made with ``CreateRestrictedToken`` and the flags
``DISABLE_MAX_PRIVILEGE | LUA_TOKEN | WRITE_RESTRICTED``. Its restricting SIDs
are a per-workspace synthetic capability SID (``S-1-5-21-<random>``, kept in
``~/.autononymous/sandbox.json``), Everyone and the logon SID. With
WRITE_RESTRICTED the restricting SIDs are only consulted for *write* access, so
the process reads what you can read but can write only where one of those SIDs
is granted write. ``ensure_grants`` adds an inheritable allow ACE for the
capability SID on the writable roots and a deny ACE on protected directories
(``.git``, ``.autononymous``).

The child starts suspended via ``CreateProcessAsUserW`` (no extra privilege is
needed for a restricted copy of our own token), is put in a Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` and then resumed, so nothing it starts
outlives it.

Importing this module on another OS raises ImportError; ``core.sandbox`` only
imports it on Windows.
"""

from __future__ import annotations

import ctypes
import io
import json
import os
import secrets
import subprocess
import threading
import time
from ctypes import wintypes as wt
from pathlib import Path
from typing import Any, Dict, List, Optional

if os.name != "nt":  # pragma: no cover - guarded by core.sandbox
    raise ImportError("core.sandbox_win is Windows-only")

import msvcrt

_advapi = ctypes.WinDLL("advapi32", use_last_error=True)
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
HANDLE = wt.HANDLE
PVOID = ctypes.c_void_p


class SID_AND_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("Sid", PVOID), ("Attributes", wt.DWORD)]


class TRUSTEE_W(ctypes.Structure):
    _fields_ = [("pMultipleTrustee", PVOID), ("MultipleTrusteeOperation", ctypes.c_int),
                ("TrusteeForm", ctypes.c_int), ("TrusteeType", ctypes.c_int), ("ptstrName", PVOID)]


class EXPLICIT_ACCESS_W(ctypes.Structure):
    _fields_ = [("grfAccessPermissions", wt.DWORD), ("grfAccessMode", ctypes.c_int),
                ("grfInheritance", wt.DWORD), ("Trustee", TRUSTEE_W)]


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("nLength", wt.DWORD), ("lpSecurityDescriptor", PVOID), ("bInheritHandle", wt.BOOL)]


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("lpReserved", wt.LPWSTR), ("lpDesktop", wt.LPWSTR),
                ("lpTitle", wt.LPWSTR), ("dwX", wt.DWORD), ("dwY", wt.DWORD),
                ("dwXSize", wt.DWORD), ("dwYSize", wt.DWORD), ("dwXCountChars", wt.DWORD),
                ("dwYCountChars", wt.DWORD), ("dwFillAttribute", wt.DWORD), ("dwFlags", wt.DWORD),
                ("wShowWindow", wt.WORD), ("cbReserved2", wt.WORD), ("lpReserved2", PVOID),
                ("hStdInput", HANDLE), ("hStdOutput", HANDLE), ("hStdError", HANDLE)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", HANDLE), ("hThread", HANDLE), ("dwProcessId", wt.DWORD),
                ("dwThreadId", wt.DWORD)]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def _declare(fn, restype, *argtypes):
    fn.restype = restype
    fn.argtypes = list(argtypes)


_declare(_k32.GetCurrentProcess, HANDLE)
_declare(_advapi.OpenProcessToken, wt.BOOL, HANDLE, wt.DWORD, ctypes.POINTER(HANDLE))
_declare(_advapi.GetTokenInformation, wt.BOOL, HANDLE, ctypes.c_int, PVOID, wt.DWORD,
         ctypes.POINTER(wt.DWORD))
_declare(_advapi.ConvertStringSidToSidW, wt.BOOL, wt.LPCWSTR, ctypes.POINTER(PVOID))
_declare(_k32.LocalFree, PVOID, PVOID)
_declare(_advapi.CreateRestrictedToken, wt.BOOL, HANDLE, wt.DWORD, wt.DWORD, PVOID, wt.DWORD, PVOID,
         wt.DWORD, PVOID, ctypes.POINTER(HANDLE))
_declare(_advapi.CreateProcessAsUserW, wt.BOOL, HANDLE, wt.LPCWSTR, wt.LPWSTR, PVOID, PVOID, wt.BOOL,
         wt.DWORD, PVOID, wt.LPCWSTR, ctypes.POINTER(STARTUPINFOW), ctypes.POINTER(PROCESS_INFORMATION))
_declare(_k32.CloseHandle, wt.BOOL, HANDLE)
_declare(_k32.CreateJobObjectW, HANDLE, PVOID, wt.LPCWSTR)
_declare(_k32.SetInformationJobObject, wt.BOOL, HANDLE, ctypes.c_int, PVOID, wt.DWORD)
_declare(_k32.AssignProcessToJobObject, wt.BOOL, HANDLE, HANDLE)
_declare(_k32.TerminateJobObject, wt.BOOL, HANDLE, wt.UINT)
_declare(_k32.TerminateProcess, wt.BOOL, HANDLE, wt.UINT)
_declare(_k32.ResumeThread, wt.DWORD, HANDLE)
_declare(_k32.WaitForSingleObject, wt.DWORD, HANDLE, wt.DWORD)
_declare(_k32.GetExitCodeProcess, wt.BOOL, HANDLE, ctypes.POINTER(wt.DWORD))
_declare(_k32.CreatePipe, wt.BOOL, ctypes.POINTER(HANDLE), ctypes.POINTER(HANDLE), PVOID, wt.DWORD)
_declare(_k32.SetHandleInformation, wt.BOOL, HANDLE, wt.DWORD, wt.DWORD)
_declare(_k32.GetConsoleWindow, HANDLE)
_declare(_k32.AllocConsole, wt.BOOL)
_user32 = ctypes.WinDLL("user32", use_last_error=True)
_declare(_user32.ShowWindow, wt.BOOL, HANDLE, ctypes.c_int)
_declare(_k32.CreateFileW, HANDLE, wt.LPCWSTR, wt.DWORD, wt.DWORD, PVOID, wt.DWORD, wt.DWORD, HANDLE)
_declare(_advapi.GetNamedSecurityInfoW, wt.DWORD, wt.LPCWSTR, ctypes.c_int, wt.DWORD, PVOID, PVOID,
         ctypes.POINTER(PVOID), PVOID, ctypes.POINTER(PVOID))
_declare(_advapi.SetEntriesInAclW, wt.DWORD, wt.ULONG, PVOID, PVOID, ctypes.POINTER(PVOID))
_declare(_advapi.SetNamedSecurityInfoW, wt.DWORD, wt.LPWSTR, ctypes.c_int, wt.DWORD, PVOID, PVOID,
         PVOID, PVOID)

INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
TOKEN_ALL_ACCESS = 0xF01FF
TOKEN_GROUPS = 2
SE_GROUP_LOGON_ID = 0xC0000000
DISABLE_MAX_PRIVILEGE, LUA_TOKEN, WRITE_RESTRICTED = 0x1, 0x4, 0x8
CREATE_SUSPENDED, CREATE_NEW_PROCESS_GROUP = 0x4, 0x200
CREATE_UNICODE_ENVIRONMENT = 0x400
SW_HIDE = 0
STARTF_USESTDHANDLES = 0x100
HANDLE_FLAG_INHERIT = 0x1
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
JobObjectExtendedLimitInformation = 9
WAIT_OBJECT_0 = 0
SE_FILE_OBJECT, DACL_SECURITY_INFORMATION = 1, 4
SET_ACCESS, DENY_ACCESS = 2, 3
SUB_CONTAINERS_AND_OBJECTS_INHERIT = 3
#: generic read / write / execute on files, plus DELETE and FILE_DELETE_CHILD
ACCESS_READ_WRITE = 0x120089 | 0x120116 | 0x1200A0 | 0x10000 | 0x40
#: only the bits that change something: write data, append, EA, attributes, DELETE,
#: FILE_DELETE_CHILD. Denying READ_CONTROL/SYNCHRONIZE would break reads.
ACCESS_WRITE_BITS = 0x2 | 0x4 | 0x10 | 0x100 | 0x10000 | 0x40
GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
FILE_SHARE_ALL, OPEN_EXISTING = 0x7, 3

STATE_LOCK = threading.Lock()


def _err() -> OSError:
    return ctypes.WinError(ctypes.get_last_error())


def _sid(text: str) -> int:
    ptr = PVOID()
    if not _advapi.ConvertStringSidToSidW(text, ctypes.byref(ptr)):
        raise _err()
    return ptr.value


def _logon_sid(token: HANDLE):
    """(SID address, buffer that owns it) of the token's logon session."""
    size = wt.DWORD(0)
    _advapi.GetTokenInformation(token, TOKEN_GROUPS, None, 0, ctypes.byref(size))
    buf = ctypes.create_string_buffer(size.value)
    if not _advapi.GetTokenInformation(token, TOKEN_GROUPS, buf, size, ctypes.byref(size)):
        raise _err()
    count = wt.DWORD.from_buffer(buf).value
    entries = (SID_AND_ATTRIBUTES * count).from_buffer(buf, ctypes.sizeof(PVOID))
    for entry in entries:
        if (entry.Attributes & SE_GROUP_LOGON_ID) == SE_GROUP_LOGON_ID:
            return entry.Sid, buf
    raise OSError("no logon SID in the process token")


def set_ace(path: Path, sid_text: str, mask: int, mode: int) -> None:
    """Merge one inheritable ACE for ``sid_text`` into ``path``'s DACL."""
    sid = _sid(sid_text)
    old, descriptor, new = PVOID(), PVOID(), PVOID()
    try:
        access = EXPLICIT_ACCESS_W(mask, mode, SUB_CONTAINERS_AND_OBJECTS_INHERIT,
                                   TRUSTEE_W(None, 0, 0, 0, sid))
        rc = _advapi.GetNamedSecurityInfoW(str(path), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
                                           None, None, ctypes.byref(old), None, ctypes.byref(descriptor))
        if rc:
            raise ctypes.WinError(rc)
        rc = _advapi.SetEntriesInAclW(1, ctypes.byref(access), old, ctypes.byref(new))
        if rc:
            raise ctypes.WinError(rc)
        rc = _advapi.SetNamedSecurityInfoW(str(path), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
                                           None, None, new, None)
        if rc:
            raise ctypes.WinError(rc)
    finally:
        for ptr in (new, descriptor):
            if ptr:
                _k32.LocalFree(ptr)
        _k32.LocalFree(sid)


# -- persistent state ---------------------------------------------------------


def _load(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(path: Path, state: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def capability_sid(state_file: Path, key: str) -> str:
    """The synthetic capability SID for ``key`` (workspace|mode), created once and kept."""
    with STATE_LOCK:
        state = _load(state_file)
        entry = state.setdefault("workspaces", {}).setdefault(key, {})
        if not entry.get("sid"):
            entry["sid"] = "S-1-5-21-" + "-".join(str(secrets.randbits(32)) for _ in range(4))
            _save(state_file, state)
        return entry["sid"]


def ensure_grants(state_file: Path, key: str, sid_text: str,
                  writable: List[Path], protected: List[Path]) -> None:
    """Allow the SID to write on ``writable``, deny it on ``protected``. Once per path:
    rewriting ACLs over a big tree is slow, so what was done is recorded."""
    with STATE_LOCK:
        state = _load(state_file)
        done = state.setdefault("workspaces", {}).setdefault(key, {}).setdefault("granted", {})
        for paths, mask, mode, label in ((writable, ACCESS_READ_WRITE, SET_ACCESS, "allow"),
                                         (protected, ACCESS_WRITE_BITS, DENY_ACCESS, "deny")):
            for path in paths:
                tag = f"{label}|{path}"
                if tag in done or not path.exists():
                    continue
                set_ace(path, sid_text, mask, mode)
                done[tag] = True
                _save(state_file, state)


# -- token, job, process ------------------------------------------------------


def make_restricted_token(sid_text: str) -> HANDLE:
    process_token = HANDLE()
    if not _advapi.OpenProcessToken(_k32.GetCurrentProcess(), TOKEN_ALL_ACCESS,
                                    ctypes.byref(process_token)):
        raise _err()
    everyone = _sid("S-1-1-0")
    capability = _sid(sid_text)
    try:
        logon, _owner = _logon_sid(process_token)
        restricting = (SID_AND_ATTRIBUTES * 3)(
            SID_AND_ATTRIBUTES(capability, 0), SID_AND_ATTRIBUTES(everyone, 0),
            SID_AND_ATTRIBUTES(logon, 0))
        token = HANDLE()
        if not _advapi.CreateRestrictedToken(
                process_token, DISABLE_MAX_PRIVILEGE | LUA_TOKEN | WRITE_RESTRICTED,
                0, None, 0, None, 3, restricting, ctypes.byref(token)):
            raise _err()
        return token
    finally:
        _k32.CloseHandle(process_token)
        _k32.LocalFree(everyone)
        _k32.LocalFree(capability)


def probe() -> None:
    """Raise OSError when a restricted token cannot be made here."""
    _k32.CloseHandle(make_restricted_token("S-1-5-21-1-2-3-4"))


def _make_job() -> HANDLE:
    job = _k32.CreateJobObjectW(None, None)
    if not job:
        raise _err()
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                        ctypes.byref(info), ctypes.sizeof(info)):
        _k32.CloseHandle(job)
        raise _err()
    return job


_console_lock = threading.Lock()


def ensure_console() -> None:
    """Give this process a (hidden) console if it has none.

    Measured on Windows 11: a child on a restricted token dies with
    STATUS_DLL_INIT_FAILED (0xC0000142) when it has to get a console of its own
    (CREATE_NO_WINDOW, DETACHED_PROCESS, CREATE_NEW_CONSOLE all fail for
    python.exe). Inheriting the parent's console works, so a parent without
    one (pythonw, a service) allocates one and hides its window.
    """
    with _console_lock:
        if _k32.GetConsoleWindow():
            return
        if _k32.AllocConsole():
            window = _k32.GetConsoleWindow()
            if window:
                _user32.ShowWindow(window, SW_HIDE)


def _env_block(env: Dict[str, str]):
    text = "".join(f"{k}={v}\0" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper())) + "\0"
    return ctypes.create_unicode_buffer(text, len(text))


def _inheritable() -> SECURITY_ATTRIBUTES:
    return SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), None, True)


def _pipe(child_reads: bool):
    """(parent end, child end) as ints; only the child end is inheritable."""
    r, w = HANDLE(), HANDLE()
    sa = _inheritable()
    if not _k32.CreatePipe(ctypes.byref(r), ctypes.byref(w), ctypes.byref(sa), 0):
        raise _err()
    parent, child = (w.value, r.value) if child_reads else (r.value, w.value)
    _k32.SetHandleInformation(parent, HANDLE_FLAG_INHERIT, 0)
    return parent, child


def _nul(access: int) -> int:
    sa = _inheritable()
    handle = _k32.CreateFileW("NUL", access, FILE_SHARE_ALL, ctypes.byref(sa), OPEN_EXISTING, 0, None)
    if not handle or handle == INVALID_HANDLE_VALUE:
        raise _err()
    return handle


def _stream(handle: int, writing: bool, text: bool):
    fd = msvcrt.open_osfhandle(handle, 0 if writing else os.O_RDONLY)
    raw = os.fdopen(fd, "wb" if writing else "rb", buffering=0)
    if not text:
        return raw
    if writing:
        return io.TextIOWrapper(io.BufferedWriter(raw), encoding="utf-8", write_through=True,
                                line_buffering=True)
    return io.TextIOWrapper(io.BufferedReader(raw), encoding="utf-8", errors="replace")


class WinProcess:
    """Enough of ``subprocess.Popen`` for core.background and the REPL worker."""

    def __init__(self, info: PROCESS_INFORMATION, job: HANDLE, stdin, stdout, stderr) -> None:
        self.pid = info.dwProcessId
        self._process = info.hProcess
        self._job = job
        self.stdin, self.stdout, self.stderr = stdin, stdout, stderr
        self.returncode: Optional[int] = None
        self._lock = threading.Lock()

    def poll(self) -> Optional[int]:
        with self._lock:
            if self.returncode is None and self._process:
                if _k32.WaitForSingleObject(self._process, 0) == WAIT_OBJECT_0:
                    code = wt.DWORD()
                    _k32.GetExitCodeProcess(self._process, ctypes.byref(code))
                    self.returncode = int(code.value)
                    self._release()
            return self.returncode

    def wait(self, timeout: Optional[float] = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired("sandboxed command", timeout)
            time.sleep(0.02)
        return int(self.returncode)

    def kill_tree(self) -> None:
        """Terminate the job: the command and everything it started."""
        with self._lock:
            if self._job:
                _k32.TerminateJobObject(self._job, 1)

    kill = terminate = kill_tree

    def _release(self) -> None:
        if self._process:
            _k32.CloseHandle(self._process)
            self._process = None
        if self._job:
            _k32.CloseHandle(self._job)  # KILL_ON_JOB_CLOSE ends any leftover children
            self._job = None

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self._release()
        except Exception:
            pass


def spawn(cmdline: str, cwd: Path, env: Dict[str, str], sid_text: str, *,
          stdin_pipe: bool = False, stderr_devnull: bool = False, text: bool = False) -> WinProcess:
    ensure_console()
    token = make_restricted_token(sid_text)
    job: Optional[HANDLE] = _make_job()
    child_handles: List[int] = []
    parent_handles: List[int] = []
    try:
        out_parent, out_child = _pipe(child_reads=False)
        parent_handles.append(out_parent)
        child_handles.append(out_child)
        if stderr_devnull:
            err_parent, err_child = None, _nul(GENERIC_WRITE)
        else:
            err_parent, err_child = _pipe(child_reads=False)
            parent_handles.append(err_parent)
        child_handles.append(err_child)
        if stdin_pipe:
            in_parent, in_child = _pipe(child_reads=True)
            parent_handles.append(in_parent)
        else:
            in_parent, in_child = None, _nul(GENERIC_READ)
        child_handles.append(in_child)

        startup = STARTUPINFOW()
        startup.cb = ctypes.sizeof(startup)
        startup.dwFlags = STARTF_USESTDHANDLES
        startup.hStdInput, startup.hStdOutput, startup.hStdError = in_child, out_child, err_child
        info = PROCESS_INFORMATION()
        command = ctypes.create_unicode_buffer(cmdline)
        # No console flags on purpose: the child shares our console (see ensure_console).
        flags = CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT
        environment = _env_block(env)
        if not _advapi.CreateProcessAsUserW(token, None, command, None, None, True, flags,
                                            ctypes.cast(environment, PVOID), str(cwd),
                                            ctypes.byref(startup), ctypes.byref(info)):
            raise _err()
        try:
            if not _k32.AssignProcessToJobObject(job, info.hProcess):
                error = _err()
                _k32.TerminateProcess(info.hProcess, 1)
                _k32.CloseHandle(info.hProcess)
                raise error
            _k32.ResumeThread(info.hThread)
        finally:
            _k32.CloseHandle(info.hThread)
        stdin = _stream(in_parent, True, text) if in_parent else None
        stdout = _stream(out_parent, False, text)
        stderr = _stream(err_parent, False, text) if err_parent else None
        parent_handles.clear()  # now owned by the streams
        proc = WinProcess(info, job, stdin, stdout, stderr)
        job = None  # owned by the process object
        return proc
    finally:
        for handle in child_handles + parent_handles:
            _k32.CloseHandle(handle)
        _k32.CloseHandle(token)
        if job:
            _k32.CloseHandle(job)
