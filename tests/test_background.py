"""Background shell jobs: run_in_background, Ctrl+B, command_output, kill_command."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.background import BackgroundJobs
from core.tool_handlers import HANDLERS
from keybindings import EscapeInterrupt
from tools import ProjectTools

PY = f'"{sys.executable}"'


def py(code: str) -> str:
    return f'{PY} -c "{code}"'


def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def tools(tmp_path):
    t = ProjectTools(project_root=tmp_path)
    yield t
    t.jobs.kill_all()


def test_foreground_keeps_old_output_format(tools):
    out = tools.run_command(py("import sys; print('hi'); print('bad', file=sys.stderr); sys.exit(3)"))
    assert out.startswith("hi")
    assert "STDERR:\nbad" in out
    assert out.endswith("Exit code: 3")
    assert tools.jobs.jobs() == []  # finished foreground commands leave no job


def test_foreground_timeout_kills_and_keeps_partial_output(tools):
    out = tools.run_command(py("import time; print('started', flush=True); time.sleep(30)"), timeout=1)
    assert out.startswith("Command timed out after 1 seconds.")
    assert "started" in out
    assert tools.jobs.running() == []


def test_run_in_background_returns_at_once_and_streams_output(tools):
    t0 = time.monotonic()
    msg = tools.run_command(
        py("import time; [(print(i, flush=True), time.sleep(0.4)) for i in range(3)]"),
        run_in_background=True,
    )
    assert time.monotonic() - t0 < 1.5
    assert "Started background job bg1" in msg
    job = tools.jobs.jobs()[0]
    assert wait_until(lambda: not job.running)
    first = tools.command_output("bg1")
    assert "[exited 0]" in first and "0\n1\n2" in first
    assert "(no new output)" in tools.command_output("bg1")  # only new output
    assert "bg1 [exited 0]" in tools.command_output()  # no id: job list


def test_finished_background_job_is_announced_once(tools):
    tools.run_command(py("import time; time.sleep(0.6)"), run_in_background=True)
    assert tools.jobs.pop_finished_notices() == []
    assert wait_until(lambda: not tools.jobs.running())
    notices = tools.jobs.pop_finished_notices()
    assert len(notices) == 1 and "bg1 finished (exited 0)" in notices[0]
    assert tools.jobs.pop_finished_notices() == []


def test_immediate_failure_is_reported_inline(tools):
    msg = tools.run_command(py("import sys; print('boom'); sys.exit(2)"), run_in_background=True)
    if "already finished" not in msg:  # slow machine: still starting at 0.2s
        assert wait_until(lambda: not tools.jobs.running())
        msg = tools.command_output("bg1")
        assert "[exited 2]" in msg and "boom" in msg
        return
    assert "already finished (exited 2)" in msg and "boom" in msg
    assert tools.jobs.pop_finished_notices() == []


def test_ctrl_b_moves_running_foreground_command_to_background(tools):
    result = {}
    cmd = py("import time; print('working', flush=True); time.sleep(1.5); print('done', flush=True)")
    worker = threading.Thread(target=lambda: result.setdefault("out", tools.run_command(cmd)))
    worker.start()
    assert wait_until(tools.jobs.has_foreground)
    assert wait_until(lambda: "working" in tools.jobs.running()[0].stdout.all())
    assert tools.jobs.request_background() == 1
    worker.join(5)
    assert "moved to the background by the user (Ctrl+B) as job bg1" in result["out"]
    assert "working" in result["out"]
    job = tools.jobs.jobs()[0]
    assert job.running  # still going after the tool call returned
    assert wait_until(lambda: not job.running)
    body = tools.command_output("bg1").split("\n", 1)[1]  # drop the header line
    assert body == "done"  # "working" was already shown at Ctrl+B time


def test_request_background_with_nothing_running_is_a_no_op(tools):
    assert tools.jobs.request_background() == 0


def test_kill_command_stops_job(tools):
    tools.run_command(py("import time; time.sleep(60)"), run_in_background=True)
    job = tools.jobs.jobs()[0]
    assert "Killed job bg1" in tools.kill_command("bg1")
    assert not job.running and job.status() == "killed"
    assert "already killed" in tools.kill_command("bg1")
    assert "No job named bg9" in tools.kill_command("bg9")


def test_kill_foreground_spares_background_jobs(tools):
    tools.run_command(py("import time; time.sleep(30)"), run_in_background=True)
    jobs: BackgroundJobs = tools.jobs
    fg = jobs.start(py("import time; time.sleep(30)"), tools.project_root)
    assert jobs.kill_foreground() == 1
    assert not fg.running
    assert len(jobs.running(background_only=True)) == 1


def test_tool_handlers_accept_string_booleans(tools):
    agent = type("A", (), {"tools": tools})()
    msg = HANDLERS["run_command"](agent, {"command": py("import time; time.sleep(5)"), "run_in_background": "true"})
    assert "Started background job" in msg
    assert "[running]" in HANDLERS["command_output"](agent, {"job_id": "bg1"})
    assert "Killed" in HANDLERS["kill_command"](agent, {"job_id": "bg1"})


def test_escape_listener_ctrl_b_calls_back():
    calls = []
    listener = EscapeInterrupt(enabled=False, on_ctrl_b=lambda: calls.append(1))
    listener._handle_key("\x02")
    assert calls == [1] and not listener.fired and listener.typeahead() == ""


def test_new_tools_have_schema_and_metadata():
    from agent import TOOL_SCHEMAS
    from core.tools_registry import TOOL_META

    names = {s["function"]["name"]: s for s in TOOL_SCHEMAS}
    assert "run_in_background" in names["run_command"]["function"]["parameters"]["properties"]
    for name in ("command_output", "kill_command"):
        assert name in names and name in TOOL_META and name in HANDLERS
    assert TOOL_META["command_output"]["is_read_only"]
