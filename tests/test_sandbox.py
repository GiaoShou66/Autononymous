"""Command sandbox: modes, policy, backends (mocked), gate, delete guard, and a
real Windows test that a sandboxed command cannot write outside the project."""

import os
import shutil
import subprocess
import sys
import tempfile
import types
import uuid
from pathlib import Path

import pytest

from core import sandbox
from core.sandbox import (
    Sandbox,
    SandboxGate,
    SandboxPolicy,
    SandboxUnavailable,
    check_delete,
    effective_mode,
    normalize_mode,
    seatbelt_profile,
)
from tools import ProjectTools


@pytest.fixture(autouse=True)
def fresh_caches():
    sandbox._probe_cache.clear()
    sandbox._sandboxes.clear()
    yield
    sandbox._probe_cache.clear()
    sandbox._sandboxes.clear()


def force_backend(monkeypatch, ok, reason="no backend here"):
    monkeypatch.setattr(sandbox, "probe_backend", lambda name: (ok, "" if ok else reason))


# --------------------------------------------------------------------------
# Modes and policy
# --------------------------------------------------------------------------


class TestModes:
    def test_normalize(self):
        assert normalize_mode("workspace_write") == "workspace-write"
        assert normalize_mode("READ-ONLY") == "read-only"
        assert normalize_mode(None) == "auto"
        assert normalize_mode("banana") == "auto"
        assert normalize_mode(True) == "workspace-write"
        assert normalize_mode("false") == "off"

    def test_auto_is_off_interactively_and_on_unattended(self):
        assert effective_mode("auto", unattended=False) == "off"
        assert effective_mode("auto", unattended=True) == "workspace-write"

    def test_explicit_modes_ignore_attendance(self):
        assert effective_mode("off", unattended=True) == "off"
        assert effective_mode("read-only", unattended=False) == "read-only"


class TestPolicy:
    def test_workspace_write(self, tmp_path):
        policy = SandboxPolicy.for_project(tmp_path, "workspace-write")
        root = Path(os.path.realpath(tmp_path))
        assert policy.writable[0] == root and len(policy.writable) == 2
        assert root / ".git" in policy.protected and root / ".autononymous" in policy.protected

    def test_read_only_writes_only_to_private_tmp(self, tmp_path):
        policy = SandboxPolicy.for_project(tmp_path, "read-only")
        assert policy.writable == [policy.tmp] and policy.protected == []
        assert "sandbox-tmp" in str(policy.tmp)

    def test_private_tmp_is_per_project_and_exists(self, tmp_path):
        a = sandbox.private_tmp(tmp_path / "a")
        b = sandbox.private_tmp(tmp_path / "b")
        assert a != b and a.is_dir()

    def test_child_env_points_temp_at_private_dir(self, tmp_path):
        policy = SandboxPolicy.for_project(tmp_path, "workspace-write")
        env = policy.child_env({"PATH": "x", "TEMP": "elsewhere"})
        assert env["TEMP"] == env["TMP"] == env["TMPDIR"] == str(policy.tmp) and env["PATH"] == "x"


# --------------------------------------------------------------------------
# POSIX backends (argv and profile; Popen mocked so this runs everywhere)
# --------------------------------------------------------------------------


class FakePopen:
    calls = []

    def __init__(self, argv, **kw):
        FakePopen.calls.append((argv, kw))
        self.stdout = self.stderr = None


class TestPosixBackends:
    def test_bwrap_argv(self, tmp_path):
        (tmp_path / ".git").mkdir()
        policy = SandboxPolicy.for_project(tmp_path, "workspace-write")
        argv = sandbox.bwrap_argv(policy, tmp_path)
        joined = " ".join(argv)
        assert argv[:5] == ["bwrap", "--ro-bind", "/", "/", "--dev"]
        assert "--unshare-pid" in argv and argv[-1] == "--"
        assert f"--bind {policy.root} {policy.root}" in joined
        assert f"--ro-bind {policy.root / '.git'} {policy.root / '.git'}" in joined
        assert ".autononymous" not in joined  # does not exist, so not bound

    def test_bwrap_read_only_binds_no_project(self, tmp_path):
        policy = SandboxPolicy.for_project(tmp_path, "read-only")
        argv = sandbox.bwrap_argv(policy, tmp_path)
        binds = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
        assert binds == [str(policy.tmp)]

    def test_seatbelt_profile(self, tmp_path):
        policy = SandboxPolicy.for_project(tmp_path, "workspace-write")
        profile = seatbelt_profile(policy).replace("\\\\", "\\")
        assert profile.startswith("(version 1)\n(deny default)")
        assert f'(subpath "{os.path.realpath(policy.root)}")' in profile
        assert "(deny file-write* (subpath" in profile and ".git" in profile

    def test_seatbelt_quotes_paths(self):
        assert sandbox._sbpl_quote(Path("/a\"b")).endswith('a\\"b"')

    def test_popen_wraps_with_bwrap(self, tmp_path, monkeypatch):
        FakePopen.calls.clear()
        monkeypatch.setattr(sandbox.subprocess, "Popen", FakePopen)
        sb = Sandbox(SandboxPolicy.for_project(tmp_path, "workspace-write"), backend="bwrap")
        sb.popen_shell("echo hi", tmp_path, {"PATH": "/bin"})
        argv, kw = FakePopen.calls[-1]
        assert argv[0] == "bwrap" and argv[-3:] == ["/bin/sh", "-c", "echo hi"]
        assert kw["start_new_session"] is True and kw["env"]["TMPDIR"] == str(sb.policy.tmp)
        assert kw["stdin"] == subprocess.DEVNULL

    def test_popen_wraps_with_sandbox_exec(self, tmp_path, monkeypatch):
        FakePopen.calls.clear()
        monkeypatch.setattr(sandbox.subprocess, "Popen", FakePopen)
        sb = Sandbox(SandboxPolicy.for_project(tmp_path, "workspace-write"), backend="sandbox-exec")
        sb.popen_argv(["python3", "-u", "w.py"], tmp_path, {}, stdin_pipe=True, text=True)
        argv, kw = FakePopen.calls[-1]
        assert argv[:2] == ["sandbox-exec", "-p"] and "(deny default)" in argv[2]
        assert argv[-3:] == ["python3", "-u", "w.py"] and kw["stdin"] == subprocess.PIPE and kw["text"]

    def test_missing_bwrap_is_reported(self, monkeypatch):
        monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
        ok, reason = sandbox._probe("bwrap")
        assert not ok and "bubblewrap" in reason
        assert sandbox._probe("sandbox-exec") == (False, "sandbox-exec not found")

    def test_bwrap_that_cannot_unshare_is_reported(self, monkeypatch):
        monkeypatch.setattr(sandbox.shutil, "which", lambda name: "/usr/bin/bwrap")
        monkeypatch.setattr(sandbox.subprocess, "run",
                            lambda *a, **k: types.SimpleNamespace(returncode=1, stderr=b"no userns"))
        ok, reason = sandbox._probe("bwrap")
        assert not ok and "no userns" in reason

    def test_probe_is_cached(self, monkeypatch):
        calls = []
        monkeypatch.setattr(sandbox, "_probe", lambda name: calls.append(name) or (True, ""))
        sandbox.probe_backend("bwrap")
        sandbox.probe_backend("bwrap")
        assert calls == ["bwrap"]


# --------------------------------------------------------------------------
# Windows backend with sandbox_win mocked (runs on every OS)
# --------------------------------------------------------------------------


def install_fake_win(monkeypatch, mod):
    import core

    monkeypatch.setitem(sys.modules, "core.sandbox_win", mod)
    monkeypatch.setattr(core, "sandbox_win", mod, raising=False)


class TestWindowsBackendMocked:
    def fake_module(self, calls):
        mod = types.ModuleType("core.sandbox_win")
        mod.capability_sid = lambda state, key: calls.append(("sid", key)) or "S-1-5-21-1-2-3-4"
        mod.ensure_grants = lambda state, key, sid, w, p: calls.append(("grant", sid, list(w), list(p)))
        mod.spawn = lambda cmdline, cwd, env, sid, **kw: calls.append(("spawn", cmdline, env, sid, kw)) or "proc"
        return mod

    def test_shell_command_goes_through_restricted_spawn(self, tmp_path, monkeypatch):
        calls = []
        install_fake_win(monkeypatch, self.fake_module(calls))
        policy = SandboxPolicy.for_project(tmp_path, "workspace-write")
        sb = Sandbox(policy, backend="windows")
        assert sb.popen_shell("echo hi", tmp_path, {"PATH": "x"}) == "proc"
        assert [c[0] for c in calls] == ["sid", "grant", "spawn"]
        assert calls[1][2] == policy.writable and calls[1][3] == policy.protected
        assert calls[2][1].endswith('/s /c "echo hi"') and calls[2][2]["TEMP"] == str(policy.tmp)

    def test_sid_is_looked_up_once_per_sandbox(self, tmp_path, monkeypatch):
        calls = []
        install_fake_win(monkeypatch, self.fake_module(calls))
        sb = Sandbox(SandboxPolicy.for_project(tmp_path, "read-only"), backend="windows")
        sb.popen_argv(["python", "-c", "print(1)"], tmp_path, {})
        sb.popen_argv(["python", "-c", "print(2)"], tmp_path, {})
        assert [c[0] for c in calls].count("sid") == 1
        assert calls[-1][1] == "python -c print(2)"

    def test_probe_failure_is_unavailable(self, monkeypatch):
        mod = types.ModuleType("core.sandbox_win")

        def boom():
            raise OSError("CreateRestrictedToken failed")

        mod.probe = boom
        install_fake_win(monkeypatch, mod)
        ok, reason = sandbox._probe("windows")
        assert not ok and "restricted token" in reason


@pytest.mark.skipif(os.name != "nt", reason="ctypes structures are Windows-only")
class TestWindowsStructures:
    def test_restricting_sids_and_flags(self, monkeypatch):
        from core import sandbox_win as w

        seen = {}
        real = w._advapi.CreateRestrictedToken

        class Spy:
            def __call__(self, token, flags, *rest):
                seen["flags"] = flags
                seen["count"] = rest[4]  # RestrictedSidCount
                return real(token, flags, *rest)

        monkeypatch.setattr(w._advapi, "CreateRestrictedToken", Spy())
        w._k32.CloseHandle(w.make_restricted_token("S-1-5-21-9-9-9-9"))
        assert seen["flags"] == w.DISABLE_MAX_PRIVILEGE | w.LUA_TOKEN | w.WRITE_RESTRICTED
        assert seen["count"] == 3

    def test_capability_sid_is_persisted(self, tmp_path):
        from core import sandbox_win as w

        state = tmp_path / "sandbox.json"
        first = w.capability_sid(state, "c:\\p|workspace-write")
        assert first.startswith("S-1-5-21-") and len(first.split("-")) == 8
        assert w.capability_sid(state, "c:\\p|workspace-write") == first
        assert w.capability_sid(state, "c:\\p|read-only") != first

    def test_deny_mask_never_blocks_reads(self):
        from core import sandbox_win as w

        assert not w.ACCESS_WRITE_BITS & (0x1 | 0x20000 | 0x100000)  # read data, READ_CONTROL, SYNCHRONIZE


# --------------------------------------------------------------------------
# The gate: fail closed unattended, warn interactively
# --------------------------------------------------------------------------


class TestGate:
    def test_off_means_no_sandbox(self, tmp_path):
        assert SandboxGate(tmp_path, "auto", lambda: False).resolve() is None
        assert SandboxGate(tmp_path, "off", lambda: True).resolve() is None

    def test_unattended_without_backend_fails_closed(self, tmp_path, monkeypatch):
        force_backend(monkeypatch, False, "bwrap missing")
        gate = SandboxGate(tmp_path, "auto", lambda: True)
        with pytest.raises(SandboxUnavailable, match="bwrap missing"):
            gate.resolve()

    def test_interactive_without_backend_warns_once(self, tmp_path, monkeypatch):
        force_backend(monkeypatch, False, "bwrap missing")
        gate = SandboxGate(tmp_path, "workspace-write", lambda: False)
        assert gate.resolve() is None
        assert "Warning" in gate.take_notice() and gate.take_notice() == ""
        gate.resolve()
        assert gate.take_notice() == ""

    def test_available_backend_returns_a_sandbox(self, tmp_path, monkeypatch):
        force_backend(monkeypatch, True)
        sb = SandboxGate(tmp_path, "read-only", lambda: False).resolve()
        assert isinstance(sb, Sandbox) and sb.policy.mode == "read-only"

    def test_mode_follows_the_unattended_flag_live(self, tmp_path):
        state = {"u": False}
        gate = SandboxGate(tmp_path, "auto", lambda: state["u"])
        assert gate.current_mode() == "off"
        state["u"] = True
        assert gate.current_mode() == "workspace-write"


# --------------------------------------------------------------------------
# Delete guard
# --------------------------------------------------------------------------


def make_link(link: Path, target: Path) -> bool:
    try:
        if os.name == "nt":
            proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                  capture_output=True)
            return proc.returncode == 0
        os.symlink(target, link)
        return True
    except OSError:
        return False


class TestDeleteGuard:
    def test_plain_file_is_fine(self, tmp_path):
        (tmp_path / "a").mkdir()
        assert check_delete(tmp_path / "a" / "f.txt", tmp_path) is None

    def test_outside_is_refused(self, tmp_path):
        assert "outside" in check_delete(tmp_path.parent / "x.txt", tmp_path)

    def test_link_on_the_path_is_refused(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "victim.txt").write_text("keep me")
        root = tmp_path / "proj"
        root.mkdir()
        if not make_link(root / "link", outside):
            pytest.skip("cannot create a junction/symlink here")
        assert "symlink or junction" in check_delete(root / "link" / "victim.txt", root)

    def test_tools_refuse_only_when_the_sandbox_is_on(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "victim.txt").write_text("keep me")
        root = tmp_path / "proj"
        root.mkdir()
        if not make_link(root / "link", outside):
            pytest.skip("cannot create a junction/symlink here")
        tools = ProjectTools(project_root=root, restrict_to_project=False)  # containment off, as in config.yaml
        tools.sandbox_gate = SandboxGate(root, "workspace-write", lambda: False)
        with pytest.raises(PermissionError):
            tools.delete_file("link/victim.txt")
        assert (outside / "victim.txt").exists()
        tools.sandbox_gate = SandboxGate(root, "auto", lambda: False)  # off: today's behaviour
        assert tools.delete_file("link/victim.txt") is True


# --------------------------------------------------------------------------
# Agent integration
# --------------------------------------------------------------------------


def make_agent(root, **kw):
    from agent import Agent
    from models import ModelClient

    return Agent(model=ModelClient(model_name="x"), tools=ProjectTools(project_root=root),
                 compact_threshold=0, loop_detection=False, **kw)


class TestAgentIntegration:
    def test_gate_is_installed_on_tools_and_jobs(self, tmp_path):
        agent = make_agent(tmp_path, sandbox_mode="read-only")
        assert agent.tools.sandbox_gate is agent.tools.jobs.gate
        assert agent.tools.sandbox_gate.mode == "read-only"

    def test_interactive_default_runs_commands_normally(self, tmp_path):
        agent = make_agent(tmp_path)
        assert "hello" in agent.tools.run_command("echo hello")

    def test_unattended_without_backend_refuses_commands(self, tmp_path, monkeypatch):
        force_backend(monkeypatch, False, "nothing installed")
        agent = make_agent(tmp_path)
        agent.unattended = True
        out = agent.tools.run_command("echo hello")
        assert "Refused" in out and "nothing installed" in out and "hello" not in out
        assert "Refused" in agent.tools.run_command("echo hello", run_in_background=True)

    def test_unattended_without_backend_refuses_run_python(self, tmp_path, monkeypatch):
        force_backend(monkeypatch, False, "nothing installed")
        agent = make_agent(tmp_path)
        agent.unattended = True
        out = agent._tool_run_python({"code": "print(42)"})
        assert "Refused" in out and "42" not in out

    def test_interactive_explicit_mode_without_backend_warns_and_runs(self, tmp_path, monkeypatch):
        force_backend(monkeypatch, False, "nothing installed")
        agent = make_agent(tmp_path, sandbox_mode="workspace-write")
        first = agent.tools.run_command("echo hello")
        assert first.startswith("[Warning: sandbox_mode is workspace-write") and "hello" in first
        assert not agent.tools.run_command("echo again").startswith("[Warning")

    def test_child_shares_the_gate_and_inherits_attendance(self, tmp_path):
        agent = make_agent(tmp_path, sandbox_mode="read-only")
        agent.unattended = True
        child = agent._make_child(None)
        assert child.tools.sandbox_gate is agent.tools.sandbox_gate
        assert child.sandbox_mode == "read-only" and child.unattended is True

    def test_worktree_child_gets_its_own_gate(self, tmp_path):
        agent = make_agent(tmp_path, sandbox_mode="workspace-write")
        wt = tmp_path / "wt"
        wt.mkdir()
        child = agent._make_child(None, workdir=wt)
        assert child.tools.sandbox_gate is not agent.tools.sandbox_gate
        assert child.tools.sandbox_gate.root == wt and child.tools.sandbox_gate.mode == "workspace-write"

    def test_config_key(self, monkeypatch):
        import config

        monkeypatch.setenv("AI_AGENT_SANDBOX_MODE", "read_only")
        assert config.load_config().sandbox_mode == "read-only"
        monkeypatch.setenv("AI_AGENT_SANDBOX_MODE", "nonsense")
        assert config.load_config().sandbox_mode == "auto"


# --------------------------------------------------------------------------
# Real Windows sandbox
# --------------------------------------------------------------------------


def _windows_backend_works() -> bool:
    if os.name != "nt":
        return False
    return sandbox._probe("windows")[0]


@pytest.fixture
def plain_dirs(monkeypatch):
    """Project + outside dirs with ordinary inherited ACLs.

    pytest's tmp_path (like tempfile.mkdtemp) is created with mode 0o700, which on
    Windows gives a DACL holding only OWNER RIGHTS; the restricted token's write
    check does not pass through that ACE (see README), so these tests use plain
    directories under the system temp dir instead.
    """
    base = Path(tempfile.gettempdir()) / f"autononymous-sbtest-{uuid.uuid4().hex[:8]}"
    base.mkdir()
    for name in ("home", "proj", "proj/.git", "outside"):
        (base / name).mkdir()
    monkeypatch.setenv("AUTONOMOUS_HOME", str(base / "home"))
    yield base
    shutil.rmtree(base, ignore_errors=True)


@pytest.mark.skipif(not _windows_backend_works(), reason="Windows restricted-token sandbox not available")
class TestRealWindowsSandbox:
    PROBE = r"""
import os, sys
def tryw(p):
    try:
        with open(p, 'w') as f:
            f.write('x')
        return 'OK'
    except OSError as e:
        return type(e).__name__
print('inside', tryw(os.path.join(sys.argv[1], 'a.txt')))
print('git', tryw(os.path.join(sys.argv[1], '.git', 'HEAD')))
print('tmp', tryw(os.path.join(os.environ['TEMP'], 't.txt')))
print('outside', tryw(os.path.join(sys.argv[2], 'o.txt')))
"""

    def run(self, sb, argv, cwd):
        proc = sb.popen_argv(argv, cwd, dict(os.environ))
        out = proc.stdout.read().decode("utf-8", "replace")
        proc.stderr.read()
        return proc.wait(30), out

    def test_writing_outside_the_project_fails(self, plain_dirs):
        root, outside = plain_dirs / "proj", plain_dirs / "outside"
        sb = sandbox.get_sandbox(root, "workspace-write")
        rc, out = self.run(sb, [sys.executable, "-c", self.PROBE, str(root), str(outside)], root)
        assert rc == 0, out
        assert "outside PermissionError" in out
        assert not (outside / "o.txt").exists()
        assert "inside OK" in out and (root / "a.txt").exists()
        assert "git PermissionError" in out
        assert "tmp OK" in out

    def test_read_only_mode_cannot_write_the_project(self, plain_dirs):
        root, outside = plain_dirs / "proj", plain_dirs / "outside"
        sb = sandbox.get_sandbox(root, "read-only")
        rc, out = self.run(sb, [sys.executable, "-c", self.PROBE, str(root), str(outside)], root)
        assert "inside PermissionError" in out and "tmp OK" in out
        assert not (root / "a.txt").exists()

    def test_run_command_in_an_unattended_agent_is_sandboxed(self, plain_dirs):
        root, outside = plain_dirs / "proj", plain_dirs / "outside"
        agent = make_agent(root)
        agent.unattended = True
        agent.tools.run_command(f'echo x> "{outside / "cmd.txt"}"')
        agent.tools.run_command("echo y> inside.txt")
        assert not (outside / "cmd.txt").exists()
        assert (root / "inside.txt").exists()

    def test_kill_ends_the_whole_job(self, plain_dirs):
        root = plain_dirs / "proj"
        sb = sandbox.get_sandbox(root, "workspace-write")
        proc = sb.popen_argv([sys.executable, "-c", "import time; time.sleep(60)"], root, dict(os.environ))
        assert proc.poll() is None
        proc.kill()
        assert proc.wait(10) != 0

    def test_run_python_worker_runs_inside_the_sandbox(self, plain_dirs):
        root, outside = plain_dirs / "proj", plain_dirs / "outside"
        agent = make_agent(root)
        agent.unattended = True
        target = str(outside / "py.txt").replace("\\", "/")
        out = agent._tool_run_python({"code": f"open('{target}', 'w').write('x')"})
        assert not (outside / "py.txt").exists(), out
        assert "2" in agent._tool_run_python({"code": "print(1 + 1)"})
