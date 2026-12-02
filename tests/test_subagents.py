"""Background subagents, worktree isolation, resume, caps."""

import json
import shutil
import subprocess
import threading
import time

import pytest

from core.subagents import SubagentManager
from tools import ProjectTools

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t")
    git(root, "config", "user.name", "t")
    (root / "a.txt").write_text("one\n")
    (root / "b.txt").write_text("bee\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.lock = threading.Lock()

    def chat(self, messages, tools=None):
        with self.lock:
            self.seen.append(messages)
            n = len(self.seen)
        return self.replies[min(n - 1, len(self.replies) - 1)]


def reply(content="", tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def call(name, args, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def make_agent(root, model=None, **kw):
    from agent import Agent

    return Agent(model=model or Scripted([reply("child done")]), tools=ProjectTools(project_root=root),
                 compact_threshold=0, loop_detection=False, **kw)


# --------------------------------------------------------------------------
# Manager behaviour with stub children (no model, no git)
# --------------------------------------------------------------------------


class Child:
    def __init__(self):
        self.history = []


def start(mgr, root, run_child, **kw):
    params = dict(project_root=root, depth=0, task="t", mode="", build_child=lambda wd: Child(),
                  run_child=run_child, background=True)
    params.update(kw)
    return mgr.start(**params)


class TestManager:
    def test_background_returns_at_once_with_an_id(self, tmp_path):
        mgr = SubagentManager()
        gate = threading.Event()
        out = start(mgr, tmp_path, lambda c, t: (gate.wait(5), "answer")[1])
        assert "Started subagent" in out and "agent_result" in out
        run_id = next(iter(mgr.runs))
        assert mgr.get(run_id).running
        gate.set()
        mgr.get(run_id).thread.join(5)
        assert mgr.result(run_id).endswith("answer") and mgr.get(run_id).status == "done"

    def test_result_waits_when_asked(self, tmp_path):
        mgr = SubagentManager()
        start(mgr, tmp_path, lambda c, t: (time.sleep(0.2), "slow answer")[1])
        run_id = next(iter(mgr.runs))
        assert "still running" in mgr.result(run_id)
        assert "slow answer" in mgr.result(run_id, wait=True, timeout=5)

    def test_foreground_blocks_and_returns_the_bare_answer(self, tmp_path):
        mgr = SubagentManager()
        assert start(mgr, tmp_path, lambda c, t: "plain", background=False) == "plain"

    def test_concurrency_cap(self, tmp_path):
        mgr = SubagentManager(max_concurrent=2)
        gate = threading.Event()
        slow = lambda c, t: (gate.wait(5), "x")[1]
        start(mgr, tmp_path, slow)
        start(mgr, tmp_path, slow)
        third = start(mgr, tmp_path, slow)
        assert "already running" in third and "limit 2" in third
        assert len(mgr.runs) == 2
        gate.set()

    def test_cap_frees_up_when_one_finishes(self, tmp_path):
        mgr = SubagentManager(max_concurrent=1)
        start(mgr, tmp_path, lambda c, t: "x")
        next(iter(mgr.runs.values())).thread.join(5)
        assert "Started" in start(mgr, tmp_path, lambda c, t: "y")

    def test_depth_cap(self, tmp_path):
        mgr = SubagentManager(max_depth=2)
        assert "depth limit (2)" in start(mgr, tmp_path, lambda c, t: "x", depth=2)
        assert "Started" in start(mgr, tmp_path, lambda c, t: "x", depth=1)

    def test_a_crashing_child_is_reported_not_raised(self, tmp_path):
        mgr = SubagentManager()

        def boom(c, t):
            raise RuntimeError("model exploded")

        start(mgr, tmp_path, boom)
        run = next(iter(mgr.runs.values()))
        run.thread.join(5)
        assert run.status == "failed" and "model exploded" in run.result

    def test_finished_runs_produce_one_notice_each(self, tmp_path):
        mgr = SubagentManager()
        start(mgr, tmp_path, lambda c, t: "x", task="research the thing")
        next(iter(mgr.runs.values())).thread.join(5)
        notices = mgr.pop_finished_notices()
        assert len(notices) == 1 and "research the thing" in notices[0]
        assert mgr.pop_finished_notices() == []

    def test_running_runs_are_not_announced(self, tmp_path):
        mgr = SubagentManager()
        gate = threading.Event()
        start(mgr, tmp_path, lambda c, t: (gate.wait(5), "x")[1])
        assert mgr.pop_finished_notices() == []
        gate.set()

    def test_unknown_isolation_and_ids(self, tmp_path):
        mgr = SubagentManager()
        assert "Unknown isolation" in start(mgr, tmp_path, lambda c, t: "x", isolation="vm")
        assert "No subagent" in mgr.result("nope")
        assert "No subagent" in mgr.apply("nope", tmp_path)

    def test_resume_reuses_the_same_child(self, tmp_path):
        mgr = SubagentManager()
        seen = []
        start(mgr, tmp_path, lambda c, t: (seen.append((c, t)), "first")[1], background=False)
        run_id = next(iter(mgr.runs))
        out = mgr.start(project_root=tmp_path, depth=0, task="second", mode="", build_child=lambda wd: Child(),
                        run_child=lambda c, t: (seen.append((c, t)), "second answer")[1],
                        background=False, resume_from=run_id)
        assert out == "second answer"
        assert seen[0][0] is seen[1][0] and seen[1][1] == "second"

    def test_resume_rejects_unknown_running_and_finished_runs(self, tmp_path):
        mgr = SubagentManager()
        gate = threading.Event()
        start(mgr, tmp_path, lambda c, t: (gate.wait(5), "x")[1])
        run_id = next(iter(mgr.runs))
        again = lambda rid: mgr.start(project_root=tmp_path, depth=0, task="t", mode="",
                                      build_child=lambda wd: Child(), run_child=lambda c, t: "y",
                                      background=False, resume_from=rid)
        assert "No subagent" in again("ghost")
        assert "still running" in again(run_id)
        gate.set()


# --------------------------------------------------------------------------
# The spawn_agent / agent_result tools on a real Agent
# --------------------------------------------------------------------------


class TestTools:
    def test_spawn_agent_defaults_to_background(self, tmp_path):
        agent = make_agent(tmp_path)
        out = agent._execute_tool_inner("spawn_agent", {"task": "summarise the repository layout"})
        assert "Started subagent" in out
        run = next(iter(agent.subagents.runs.values()))
        run.thread.join(10)
        assert agent._execute_tool_inner("agent_result", {"id": run.id}).endswith("child done")

    def test_run_in_background_false_blocks(self, tmp_path):
        agent = make_agent(tmp_path)
        out = agent._execute_tool_inner(
            "spawn_agent", {"task": "summarise the repository layout", "run_in_background": False})
        assert out == "child done"

    def test_notice_rides_on_the_next_user_message(self, tmp_path):
        agent = make_agent(tmp_path)
        agent._execute_tool_inner("spawn_agent", {"task": "summarise the repository layout"})
        next(iter(agent.subagents.runs.values())).thread.join(10)
        agent.model = Scripted([reply("ack")])
        agent.ask_turn("what now")
        sent = agent.model.seen[0]
        assert any("Subagent sa1" in str(m.get("content")) for m in sent if m["role"] == "user")

    def test_agent_result_wait_blocks_until_done(self, tmp_path):
        agent = make_agent(tmp_path)
        agent._execute_tool_inner("spawn_agent", {"task": "summarise the repository layout"})
        run_id = next(iter(agent.subagents.runs))
        out = agent._execute_tool_inner("agent_result", {"id": run_id, "wait": True, "timeout": 10})
        assert "done" in out and "child done" in out

    def test_config_caps_reach_the_manager_and_children(self, tmp_path):
        agent = make_agent(tmp_path, subagent_max_concurrent=1, subagent_max_depth=3)
        assert agent.subagents.max_concurrent == 1 and agent.subagents.max_depth == 3
        child = agent._make_child(None)
        assert child.subagent_max_depth == 3 and child.depth == 1

    def test_depth_limit_blocks_grandchildren(self, tmp_path):
        agent = make_agent(tmp_path, subagent_max_depth=1)
        assert agent.spawn_subagent("summarise the repository layout") == "child done"
        child = agent._make_child(None)  # depth 1: already at the limit
        assert "depth limit" in child.spawn_subagent("and delegate this further")

    def test_background_child_has_no_approver_and_fails_closed(self, tmp_path):
        agent = make_agent(tmp_path, require_approval=True)
        agent._approval_cb = lambda a, d: True  # parent's approver
        child_calls = [call("run_command", {"command": "echo hi"})]
        agent.model = Scripted([reply("", child_calls), reply("gave up")])
        agent.spawn_subagent("run a command and report", background=True)
        run = next(iter(agent.subagents.runs.values()))
        run.thread.join(10)
        tool_results = [m["content"] for m in run.child.history if m.get("role") == "tool"]
        assert tool_results and tool_results[0].startswith("Blocked:")

    def test_children_inherit_plan_mode(self, tmp_path):
        agent = make_agent(tmp_path, plan_mode=True)
        assert agent._make_child(None).plan_mode is True

    def test_spawn_is_a_write_tool_and_agent_result_is_read_only(self, tmp_path):
        agent = make_agent(tmp_path)
        assert agent.tool_registry.get("spawn_agent").is_read_only is False
        assert agent.tool_registry.get("agent_result").is_read_only is True
        assert agent.tool_registry.get("apply_agent").is_read_only is False

    def test_config_keys_load(self, monkeypatch):
        import config

        monkeypatch.setenv("AI_AGENT_SUBAGENTS_MAX_CONCURRENT", "7")
        monkeypatch.setenv("AI_AGENT_SUBAGENTS_MAX_DEPTH", "3")
        cfg = config.load_config()
        assert (cfg.subagent_max_concurrent, cfg.subagent_max_depth) == (7, 3)


# --------------------------------------------------------------------------
# Worktree isolation (real git)
# --------------------------------------------------------------------------


@needs_git
class TestWorktree:
    def run_in_worktree(self, repo, child_script):
        agent = make_agent(repo)
        agent.model = Scripted(child_script)
        out = agent.spawn_subagent("edit things in isolation please", background=False, isolation="worktree")
        return agent, out

    def edit_script(self):
        return [
            reply("", [call("read_file", {"path": "a.txt"}, "1")]),
            reply("", [call("write_file", {"path": "a.txt", "content": "ONE changed\n"}, "2"),
                       call("write_file", {"path": "new.txt", "content": "made\n"}, "3")]),
            reply("edited"),
        ]

    def test_child_edits_stay_out_of_the_main_checkout(self, repo):
        agent, out = self.run_in_worktree(repo, self.edit_script())
        assert (repo / "a.txt").read_text() == "one\n"
        assert not (repo / "new.txt").exists()
        assert "ONE changed" in out and "new.txt" in out and "apply_agent" in out

    def test_worktree_lives_under_dot_autononymous(self, repo):
        agent, _ = self.run_in_worktree(repo, self.edit_script())
        run = next(iter(agent.subagents.runs.values()))
        assert run.worktree.parent == (repo / ".autononymous" / "wt").resolve() or run.worktree.parent == repo / ".autononymous" / "wt"
        assert (run.worktree / "a.txt").read_text() == "ONE changed\n"

    def test_dot_autononymous_is_hidden_from_git_status(self, repo):
        self.run_in_worktree(repo, self.edit_script())
        assert ".autononymous" not in git(repo, "status", "--porcelain")

    def test_apply_merges_the_diff_and_removes_the_worktree(self, repo):
        agent, _ = self.run_in_worktree(repo, self.edit_script())
        run = next(iter(agent.subagents.runs.values()))
        out = agent._execute_tool_inner("apply_agent", {"id": run.id})
        assert "Applied cleanly" in out
        assert (repo / "a.txt").read_text() == "ONE changed\n"
        assert (repo / "new.txt").read_text() == "made\n"
        assert not run.worktree.exists() and run.status == "applied"

    def test_discard_throws_the_changes_away(self, repo):
        agent, _ = self.run_in_worktree(repo, self.edit_script())
        run = next(iter(agent.subagents.runs.values()))
        out = agent._execute_tool_inner("apply_agent", {"id": run.id, "discard": True})
        assert "Discarded" in out
        assert (repo / "a.txt").read_text() == "one\n" and not run.worktree.exists()

    def test_apply_twice_is_refused(self, repo):
        agent, _ = self.run_in_worktree(repo, self.edit_script())
        run = next(iter(agent.subagents.runs.values()))
        agent._execute_tool_inner("apply_agent", {"id": run.id})
        assert "already applied" in agent._execute_tool_inner("apply_agent", {"id": run.id})

    def test_conflicting_apply_keeps_the_worktree(self, repo):
        agent, _ = self.run_in_worktree(repo, self.edit_script())
        run = next(iter(agent.subagents.runs.values()))
        (repo / "a.txt").write_text("main changed it too\n")
        out = agent._execute_tool_inner("apply_agent", {"id": run.id})
        assert "does not apply" in out and run.worktree.exists() and run.status == "done"

    def test_uncommitted_edits_to_tracked_files_are_visible_to_the_child(self, repo):
        (repo / "b.txt").write_text("bee, edited but not committed\n")
        agent = make_agent(repo)
        agent.model = Scripted([reply("", [call("read_file", {"path": "b.txt"}, "1")]), reply("saw it")])
        agent.spawn_subagent("read b.txt in isolation", background=False, isolation="worktree")
        run = next(iter(agent.subagents.runs.values()))
        tool_out = [m["content"] for m in run.child.history if m.get("role") == "tool"][0]
        assert "edited but not committed" in tool_out
        assert run.diff.strip() == ""  # carried over, but not counted as the child's work

    def test_child_without_changes_reports_none(self, repo):
        agent = make_agent(repo)
        agent.model = Scripted([reply("looked, changed nothing")])
        out = agent.spawn_subagent("just look around the code", background=False, isolation="worktree")
        assert "changed no files" in out

    def test_non_git_project_is_refused_cleanly(self, tmp_path):
        agent = make_agent(tmp_path)
        out = agent.spawn_subagent("edit things in isolation please", background=False, isolation="worktree")
        assert "git repository" in out

    def test_background_worktree_run_announces_the_diff(self, repo):
        agent = make_agent(repo)
        agent.model = Scripted(self.edit_script())
        agent.spawn_subagent("edit things in isolation please", background=True, isolation="worktree")
        run = next(iter(agent.subagents.runs.values()))
        run.thread.join(20)
        notice = agent.subagents.pop_finished_notices()[0]
        assert "apply_agent" in notice

    def test_apply_on_a_non_worktree_run_explains(self, tmp_path):
        agent = make_agent(tmp_path)
        agent.spawn_subagent("summarise the repository layout", background=False)
        run_id = next(iter(agent.subagents.runs))
        assert "did not use a worktree" in agent._execute_tool_inner("apply_agent", {"id": run_id})

    def test_cleanup_removes_unapplied_worktrees(self, repo):
        agent, _ = self.run_in_worktree(repo, self.edit_script())
        run = next(iter(agent.subagents.runs.values()))
        agent.subagents.cleanup(repo)
        assert not run.worktree.exists() and "worktree" not in git(repo, "worktree", "list").split("\n", 1)[-1].lower().replace(str(repo).lower(), "")


@needs_git
class TestCheckpointLockAndThreads:
    def test_current_checkpoint_is_per_thread(self, tmp_path):
        tools = ProjectTools(project_root=tmp_path)
        tools.changes.current_checkpoint = "main"
        seen = []
        t = threading.Thread(target=lambda: seen.append(tools.changes.current_checkpoint))
        t.start(); t.join()
        assert seen == [""] and tools.changes.current_checkpoint == "main"

    def test_concurrent_snapshots_do_not_corrupt_the_shadow_repo(self, tmp_path):
        from core.checkpoints import CheckpointStore

        root = tmp_path / "p"
        root.mkdir()
        store = CheckpointStore(root, root=tmp_path / "h")
        errors = []

        def worker(n):
            for i in range(4):
                (root / f"f{n}.txt").write_text(str(i))
                if not store.snapshot(f"w{n}-{i}"):
                    errors.append(store.disabled_reason)

        threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
        [t.start() for t in threads]; [t.join() for t in threads]
        assert not errors and len(store.log(50)) >= 4
