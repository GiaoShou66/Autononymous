"""Shell commands that can run in the background.

Claude Code's Bash tool takes ``run_in_background``: the command starts, the
tool returns a job id at once, and the model reads output later
(BashOutput / TaskOutput) or stops it (KillShell). A command already running
in the foreground can be pushed to the background with Ctrl+B.

:class:`BackgroundJobs` does both here. Every command runs as a :class:`Job`;
a foreground call just waits on it. While it waits, :meth:`request_background`
(the Ctrl+B handler) makes the wait return early, leaving the process running.

Processes start in their own process group/session so a Ctrl+C at the prompt
does not reach background jobs, and stopping a job kills its whole tree.
"""

from __future__ import annotations

import atexit
import codecs
import locale
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

IS_WINDOWS = os.name == "nt"

#: Output kept per stream; older output is dropped (the tail matters most).
MAX_BUFFER_CHARS = 1_000_000
#: Cap on how much one command_output call returns to the model.
MAX_READ_CHARS = 30_000
MAX_RUNNING_JOBS = 10


class _Stream:
    """Thread-safe growing text buffer with an absolute read cursor."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._text = ""
        self._dropped = 0  # chars discarded from the front
        self._read_to = 0  # absolute offset already returned by read_new()

    def append(self, chunk: str) -> None:
        with self._lock:
            self._text += chunk
            excess = len(self._text) - MAX_BUFFER_CHARS
            if excess > 0:
                self._text = self._text[excess:]
                self._dropped += excess

    def all(self) -> str:
        with self._lock:
            return self._text

    def read_new(self) -> str:
        with self._lock:
            start = max(self._read_to - self._dropped, 0)
            chunk = self._text[start:]
            self._read_to = self._dropped + len(self._text)
            return chunk

    def mark_read(self) -> None:
        with self._lock:
            self._read_to = self._dropped + len(self._text)


@dataclass
class Job:
    id: str
    command: str
    process: subprocess.Popen
    started: float = field(default_factory=time.time)
    background: bool = False
    #: Set by Ctrl+B; the foreground waiter returns and the job keeps running.
    background_requested: threading.Event = field(default_factory=threading.Event)
    killed: bool = False
    #: True once the model has been told this background job finished.
    notified: bool = False
    stdout: _Stream = field(default_factory=_Stream)
    stderr: _Stream = field(default_factory=_Stream)
    _readers: List[threading.Thread] = field(default_factory=list)

    @property
    def returncode(self) -> Optional[int]:
        return self.process.poll()

    @property
    def running(self) -> bool:
        return self.returncode is None

    def status(self) -> str:
        if self.running:
            return "running"
        if self.killed:
            return "killed"
        return f"exited {self.returncode}"

    def wait_readers(self, timeout: float = 2.0) -> None:
        for reader in self._readers:
            reader.join(timeout)


def _format_output(stdout: str, stderr: str) -> str:
    output = stdout
    if stderr:
        output += f"\nSTDERR:\n{stderr}"
    return output


def _tail(text: str, limit: int = MAX_READ_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"[... {len(text) - limit} earlier chars omitted ...]\n" + text[-limit:]


class BackgroundJobs:
    """Starts, waits on, backgrounds, reads and kills shell commands."""

    def __init__(self) -> None:
        #: core.sandbox.SandboxGate, installed by the agent; None runs commands normally.
        self.gate = None
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._counter = 0
        atexit.register(self.kill_all)

    # -- starting ---------------------------------------------------------

    def start(self, command: str, cwd: Path, *, background: bool = False) -> Job:
        if background and len(self.running(background_only=True)) >= MAX_RUNNING_JOBS:
            raise RuntimeError(
                f"{MAX_RUNNING_JOBS} background jobs are already running; "
                "stop one with kill_command first."
            )
        kwargs: dict = {}
        if IS_WINDOWS:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        from core.safe_env import sanitized_env

        # May raise SandboxUnavailable (a RuntimeError): unattended runs fail closed.
        sandbox = self.gate.resolve() if self.gate is not None else None
        if sandbox is not None:
            process = sandbox.popen_shell(command, cwd, sanitized_env())
        else:
            process = subprocess.Popen(
                command,
                shell=True,
                cwd=str(cwd),
                env=sanitized_env(),
                stdin=subprocess.DEVNULL,  # non-interactive, like Claude Code's Bash
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **kwargs,
            )
        with self._lock:
            self._counter += 1
            job = Job(id=f"bg{self._counter}", command=command, process=process, background=background)
            self._jobs[job.id] = job
        for pipe, stream in ((process.stdout, job.stdout), (process.stderr, job.stderr)):
            reader = threading.Thread(target=self._pump, args=(pipe, stream), daemon=True)
            reader.start()
            job._readers.append(reader)
        return job

    @staticmethod
    def _pump(pipe, stream: _Stream) -> None:
        decoder = codecs.getincrementaldecoder(locale.getpreferredencoding(False) or "utf-8")(
            errors="replace"
        )
        try:
            fd = pipe.fileno()
            while True:
                data = os.read(fd, 4096)
                if not data:
                    break
                stream.append(decoder.decode(data).replace("\r\n", "\n"))
            stream.append(decoder.decode(b"", final=True))
        except (OSError, ValueError):
            pass
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    # -- foreground -------------------------------------------------------

    def run_foreground(self, command: str, cwd: Path, timeout: float) -> str:
        """Run and wait. Ctrl+B (request_background) detaches; timeout kills."""
        job = self.start(command, cwd)
        deadline = time.monotonic() + timeout
        try:
            while job.running:
                if job.background_requested.is_set():
                    job.background = True
                    partial = _format_output(job.stdout.all(), job.stderr.all()).strip()
                    job.stdout.mark_read()
                    job.stderr.mark_read()
                    shown = f"\nOutput so far:\n{_tail(partial, 4000)}" if partial else ""
                    return (
                        f"Command moved to the background by the user (Ctrl+B) as job {job.id}. "
                        f"It is still running. Use command_output with job_id={job.id} to read "
                        f"new output, or kill_command to stop it.{shown}"
                    )
                if time.monotonic() >= deadline:
                    self.kill(job.id)
                    job.wait_readers()
                    partial = _format_output(job.stdout.all(), job.stderr.all()).strip()
                    shown = f"\nOutput before timeout:\n{_tail(partial)}" if partial else ""
                    self._forget(job.id)
                    return f"Command timed out after {int(timeout)} seconds.{shown}"
                time.sleep(0.05)
        except BaseException:
            # Esc / Ctrl+C interrupts the turn: never leave the process behind.
            self.kill(job.id)
            self._forget(job.id)
            raise
        job.wait_readers()
        self._forget(job.id)
        output = _format_output(job.stdout.all(), job.stderr.all())
        output += f"\nExit code: {job.returncode}"
        return output.strip()

    def request_background(self) -> int:
        """Ctrl+B: detach every foreground command still running. Returns count."""
        count = 0
        with self._lock:
            for job in self._jobs.values():
                if not job.background and job.running:
                    job.background_requested.set()
                    count += 1
        return count

    def has_foreground(self) -> bool:
        with self._lock:
            return any(not j.background and j.running for j in self._jobs.values())

    # -- background -------------------------------------------------------

    def start_background(self, command: str, cwd: Path) -> str:
        try:
            job = self.start(command, cwd, background=True)
        except (OSError, RuntimeError) as exc:
            return f"Error starting background command: {exc}"
        time.sleep(0.2)  # catch commands that fail immediately
        if not job.running:
            job.wait_readers()
            job.notified = True
            output = _format_output(job.stdout.read_new(), job.stderr.read_new())
            return f"Background job {job.id} already finished ({job.status()}).\n{_tail(output)}".strip()
        return (
            f"Started background job {job.id}: {job.command}\n"
            f"Use command_output with job_id={job.id} to read its output, "
            "or kill_command to stop it. You will be told when it finishes."
        )

    def output(self, job_id: Optional[str] = None) -> str:
        """New output since the last read (Claude Code's BashOutput)."""
        if not job_id:
            return self.describe()
        job = self._get(job_id)
        if job is None:
            return f"No job named {job_id}. {self.describe()}"
        if not job.running:
            job.wait_readers()
            job.notified = True
        out, err = job.stdout.read_new(), job.stderr.read_new()
        body = _format_output(out, err).strip() or "(no new output)"
        return f"Job {job.id} [{job.status()}] {job.command}\n{_tail(body)}"

    def kill(self, job_id: str) -> str:
        job = self._get(job_id)
        if job is None:
            return f"No job named {job_id}."
        if not job.running:
            return f"Job {job.id} already {job.status()}."
        job.killed = True
        _kill_tree(job.process)
        try:
            job.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            job.process.kill()
        job.notified = True
        return f"Killed job {job.id}: {job.command}"

    def kill_all(self) -> None:
        for job in self.running():
            self.kill(job.id)

    def kill_foreground(self) -> int:
        """After Esc/Ctrl+C: stop foreground commands (possibly waited on by a
        worker thread the interrupt never reached). Background jobs survive."""
        victims = [j for j in self.running() if not j.background]
        for job in victims:
            self.kill(job.id)
        return len(victims)

    # -- status -----------------------------------------------------------

    def running(self, background_only: bool = False) -> List[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        return [j for j in jobs if j.running and (j.background or not background_only)]

    def jobs(self) -> List[Job]:
        with self._lock:
            return [j for j in self._jobs.values() if j.background]

    def describe(self) -> str:
        jobs = self.jobs()
        if not jobs:
            return "No background jobs."
        lines = [f"{j.id} [{j.status()}] {j.command}" for j in jobs]
        return "Background jobs:\n" + "\n".join(lines)

    def pop_finished_notices(self) -> List[str]:
        """Background jobs that ended since the model last heard about them."""
        notices = []
        for job in self.jobs():
            if not job.running and not job.notified:
                job.notified = True
                notices.append(
                    f"Background job {job.id} finished ({job.status()}): {job.command}. "
                    f"Use command_output with job_id={job.id} to read its output."
                )
        return notices

    # -- internals --------------------------------------------------------

    def _get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id.strip())

    def _forget(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and not job.background:
                del self._jobs[job_id]


def _kill_tree(process: subprocess.Popen) -> None:
    """Stop the shell and everything it started."""
    if hasattr(process, "kill_tree"):  # sandboxed on Windows: terminate its Job Object
        process.kill_tree()
        return
    try:
        if IS_WINDOWS:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        else:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        try:
            process.kill()
        except OSError:
            pass
