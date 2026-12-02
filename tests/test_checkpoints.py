"""Shadow-git checkpoints, /undo on top of them, rewind, and the .bak removal."""

import json
import os
import shutil
import subprocess

import pytest

from core.checkpoints import CheckpointError, CheckpointStore, project_hash
from tools import ProjectTools

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    return root


@pytest.fixture
def store(project, tmp_path):
    return CheckpointStore(project, root=tmp_path / "hist")


def write(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())


class TestStore:
    def test_snapshot_returns_a_commit_and_lives_outside_the_project(self, store, project, tmp_path):
        write(project, "a.txt", "one")
        commit = store.snapshot("first")
        assert commit and len(commit) == 40
        assert store.git_dir.parent == tmp_path / "hist"
        assert not (project / ".git").exists()

    def test_hash_is_stable_per_project(self, project, tmp_path):
        assert project_hash(project) == project_hash(str(project))
        other = tmp_path / "other"
        other.mkdir()
        assert project_hash(project) != project_hash(other)

    def test_unchanged_tree_reuses_the_commit(self, store, project):
        write(project, "a.txt", "one")
        first = store.snapshot("a")
        assert store.snapshot("b") == first
        assert len(store.log()) == 1

    def test_restore_brings_back_edits_deletions_and_removes_new_files(self, store, project):
        write(project, "a.txt", "one")
        write(project, "sub/b.txt", "bee")
        base = store.snapshot("base")
        write(project, "a.txt", "CHANGED")
        (project / "sub" / "b.txt").unlink()
        write(project, "new.txt", "new")
        changed = store.restore(base)
        assert (project / "a.txt").read_text() == "one"
        assert (project / "sub" / "b.txt").read_text() == "bee"
        assert not (project / "new.txt").exists()
        assert {"a.txt", "new.txt", "sub/b.txt"} <= set(changed)

    def test_restore_is_byte_exact_for_crlf_and_bom(self, store, project):
        write(project, "a.txt", b"\xef\xbb\xbfone\r\ntwo\r\n")
        base = store.snapshot("base")
        write(project, "a.txt", b"x\n")
        store.restore(base)
        assert (project / "a.txt").read_bytes() == b"\xef\xbb\xbfone\r\ntwo\r\n"

    def test_a_rewind_can_itself_be_undone(self, store, project):
        write(project, "a.txt", "one")
        base = store.snapshot("base")
        write(project, "a.txt", "later work")
        store.restore(base)
        before_rewind = next(c for c, label in store.log() if label != "base")
        store.restore(before_rewind)
        assert (project / "a.txt").read_text() == "later work"

    def test_restore_path_restores_or_deletes_one_file(self, store, project):
        write(project, "a.txt", "one")
        write(project, "keep.txt", "keep")
        base = store.snapshot("base")
        write(project, "a.txt", "two")
        write(project, "made.txt", "made")
        write(project, "keep.txt", "edited")
        assert store.restore_path(base, "a.txt") == "restored"
        assert store.restore_path(base, "made.txt") == "deleted"
        assert (project / "a.txt").read_text() == "one"
        assert not (project / "made.txt").exists()
        assert (project / "keep.txt").read_text() == "edited"  # untouched

    def test_users_dot_git_is_never_touched(self, store, project):
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        before = (project / ".git" / "config").read_bytes()
        write(project, "a.txt", "one")
        base = store.snapshot("base")
        write(project, "a.txt", "two")
        store.restore(base)
        assert (project / ".git" / "config").read_bytes() == before
        status = subprocess.run(["git", "-C", str(project), "log"], capture_output=True, text=True)
        assert "does not have any commits" in (status.stderr + status.stdout)
        assert ".git" not in " ".join(store.changed_since(base))

    def test_gitignored_files_are_left_alone(self, store, project):
        write(project, ".gitignore", "secret.env\n")
        write(project, "a.txt", "one")
        base = store.snapshot("base")
        write(project, "secret.env", "TOKEN=1")
        write(project, "a.txt", "two")
        store.restore(base)
        assert (project / "secret.env").read_text() == "TOKEN=1"

    def test_user_git_config_does_not_leak_in(self, store, project, monkeypatch, tmp_path):
        cfg = tmp_path / "gitconfig"
        cfg.write_text("[core]\n\thooksPath = /nonexistent\n[commit]\n\tgpgsign = true\n")
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
        write(project, "a.txt", "one")
        assert store.snapshot("base")

    def test_unknown_commit_is_refused(self, store, project):
        write(project, "a.txt", "one")
        store.snapshot("base")
        with pytest.raises(CheckpointError):
            store.restore("0" * 40)

    def test_disabled_store_does_nothing(self, project, tmp_path):
        off = CheckpointStore(project, root=tmp_path / "h", enabled=False)
        write(project, "a.txt", "x")
        assert off.snapshot("x") is None and not off.available

    def test_missing_git_disables_it_without_raising(self, project, tmp_path, monkeypatch):
        monkeypatch.setattr(CheckpointStore, "_git_installed", staticmethod(lambda: False))
        broken = CheckpointStore(project, root=tmp_path / "h")
        assert broken.snapshot("x") is None
        assert "git is not installed" in broken.disabled_reason

    def test_changed_since_lists_differences(self, store, project):
        write(project, "a.txt", "one")
        base = store.snapshot("base")
        write(project, "a.txt", "two")
        assert store.changed_since(base) == ["a.txt"]


@pytest.fixture
def tools(project, tmp_path):
    t = ProjectTools(project_root=project, command_timeout=5)
    t._checkpoint_store = CheckpointStore(project, root=tmp_path / "hist")
    return t


class TestUndoOnTopOfCheckpoints:
    def test_no_bak_files_are_written(self, tools, project):
        write(project, "a.txt", "one")
        tools.read_file("a.txt")
        tools.write_file("a.txt", "two")
        tools.apply_patch("a.txt", "two", "three")
        tools.delete_code("a.txt", "three")
        assert not list(project.rglob("*.bak"))

    def test_undo_walks_back_one_change_at_a_time(self, tools, project):
        write(project, "a.txt", "v0")
        steps = []
        for text in ("v1", "v2", "v3"):
            commit = tools.checkpoints.snapshot(f"before {text}")
            tools.changes.current_checkpoint = commit
            tools.read_file("a.txt")
            tools.write_file("a.txt", text)
            steps.append(commit)
        tools.changes.current_checkpoint = ""
        assert tools.undo_last_change("a.txt").startswith("Undid write")
        assert (project / "a.txt").read_text() == "v2"
        tools.undo_last_change("a.txt")
        assert (project / "a.txt").read_text() == "v1"
        tools.undo_last_change("a.txt")
        assert (project / "a.txt").read_text() == "v0"
        assert "No change" in tools.undo_last_change("a.txt")

    def test_undo_removes_a_created_file(self, tools, project):
        tools.changes.current_checkpoint = tools.checkpoints.snapshot("before")
        tools.write_file("brand_new.txt", "hello")
        tools.changes.current_checkpoint = ""
        assert "removed" in tools.undo_last_change()
        assert not (project / "brand_new.txt").exists()

    def test_undo_restores_a_deleted_file(self, tools, project):
        write(project, "a.txt", "keep me")
        tools.changes.current_checkpoint = tools.checkpoints.snapshot("before")
        tools.delete_file("a.txt")
        tools.changes.current_checkpoint = ""
        tools.undo_last_change()
        assert (project / "a.txt").read_text() == "keep me"

    def test_undo_preserves_crlf(self, tools, project):
        write(project, "a.txt", b"one\r\ntwo\r\n")
        tools.read_file("a.txt")
        tools.changes.current_checkpoint = tools.checkpoints.snapshot("before")
        tools.apply_patch("a.txt", "two", "TWO")
        tools.undo_last_change()
        assert (project / "a.txt").read_bytes() == b"one\r\ntwo\r\n"

    def test_without_checkpoints_undo_falls_back_to_saved_text(self, project, tmp_path):
        t = ProjectTools(project_root=project, command_timeout=5)
        t._checkpoint_store = CheckpointStore(project, root=tmp_path / "h", enabled=False)
        write(project, "a.txt", "one\n")
        t.read_file("a.txt")
        t.write_file("a.txt", "two\n")
        assert "saved previous text" in t.undo_last_change()
        assert (project / "a.txt").read_text() == "one\n"

    def test_undone_file_may_be_edited_without_a_re_read(self, tools, project):
        write(project, "a.txt", "one")
        tools.read_file("a.txt")
        tools.changes.current_checkpoint = tools.checkpoints.snapshot("before")
        tools.write_file("a.txt", "two")
        tools.undo_last_change()
        tools.write_file("a.txt", "three", enforce_read=True)


# --------------------------------------------------------------------------
# Agent: snapshot before mutating batches, rewind
# --------------------------------------------------------------------------


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        return self.replies[min(len(self.seen) - 1, len(self.replies) - 1)]


def call(name, args, cid):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def reply(content="", tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


@pytest.fixture
def agent(tools):
    from agent import Agent

    return Agent(model=Scripted([reply("ok")]), tools=tools, compact_threshold=0,
                 loop_detection=False)


class TestAgentCheckpoints:
    def test_read_only_batches_do_not_snapshot(self, agent, project):
        write(project, "a.txt", "one")
        agent.model = Scripted([reply("", [call("read_file", {"path": "a.txt"}, "1")]), reply("done")])
        agent.ask_turn("look")
        assert agent.tools.checkpoints.log() == []
        assert not any("_checkpoint" in m for m in agent.history)

    def test_mutating_batch_snapshots_and_stamps_messages(self, agent, project):
        agent.model = Scripted([
            reply("", [call("write_file", {"path": "n.txt", "content": "hi"}, "1")]), reply("done")])
        agent.ask_turn("make a file")
        stamped = [m for m in agent.history if "_checkpoint" in m]
        assert {m["role"] for m in stamped} == {"user", "assistant"}
        assert len({m["_checkpoint"] for m in stamped}) == 1
        assert agent.tools.changes.entries[-1].checkpoint == stamped[0]["_checkpoint"]
        assert agent.tools.changes.current_checkpoint == ""

    def test_checkpoint_key_never_reaches_the_model(self, agent, project):
        agent.model = Scripted([
            reply("", [call("write_file", {"path": "n.txt", "content": "hi"}, "1")]), reply("done")])
        agent.ask_turn("make a file")
        agent.ask_turn("and again")
        for sent in agent.model.seen:
            assert all(not k.startswith("_") for m in sent for k in m)

    def test_agent_undo_after_a_turn(self, agent, project):
        write(project, "a.txt", "original")
        agent.model = Scripted([
            reply("", [call("read_file", {"path": "a.txt"}, "1")]),
            reply("", [call("write_file", {"path": "a.txt", "content": "changed"}, "2")]),
            reply("done")])
        agent.ask_turn("change it")
        assert (project / "a.txt").read_text() == "changed"
        agent.tools.undo_last_change()
        assert (project / "a.txt").read_text() == "original"

    def test_checkpoints_can_be_turned_off(self, agent, project):
        agent.checkpoints_enabled = False
        agent.model = Scripted([
            reply("", [call("write_file", {"path": "n.txt", "content": "hi"}, "1")]), reply("done")])
        agent.ask_turn("make a file")
        assert agent.tools.checkpoints.log() == []

    def test_unavailable_git_warns_once_and_work_continues(self, agent, project, monkeypatch):
        monkeypatch.setattr(CheckpointStore, "_git_installed", staticmethod(lambda: False))
        agent.tools._checkpoint_store = CheckpointStore(project, root=project.parent / "x")
        agent.model = Scripted([
            reply("", [call("write_file", {"path": "n.txt", "content": "hi"}, "1")]), reply("done")])
        result = agent.ask_turn("make a file")
        assert result.text == "done" and (project / "n.txt").exists()
        assert any("Checkpoints are off" in n for n in agent._hook_notices)


class TestRewind:
    def two_turns(self, agent, project):
        write(project, "a.txt", "start")
        agent.model = Scripted([
            reply("", [call("read_file", {"path": "a.txt"}, "1")]),
            reply("", [call("write_file", {"path": "a.txt", "content": "turn one"}, "2")]),
            reply("one done"),
            reply("", [call("write_file", {"path": "b.txt", "content": "second file"}, "3")]),
            reply("two done")])
        agent.ask_turn("first request")
        agent.ask_turn("second request")

    def user_index(self, agent, text):
        return next(i for i, m in enumerate(agent.history)
                    if m.get("role") == "user" and m.get("content") == text)

    def test_rewind_second_turn_undoes_only_its_changes(self, agent, project):
        self.two_turns(agent, project)
        cut = self.user_index(agent, "second request")
        result = agent.rewind_to(cut)
        assert not (project / "b.txt").exists()
        assert (project / "a.txt").read_text() == "turn one"
        assert result.prompt == "second request" and result.restored_files == ["b.txt"]
        assert agent.history[-1].get("content") == "one done"
        assert all(m.get("content") != "second request" for m in agent.history)

    def test_rewind_first_turn_restores_the_original(self, agent, project):
        self.two_turns(agent, project)
        agent.rewind_to(self.user_index(agent, "first request"))
        assert (project / "a.txt").read_text() == "start"
        assert not (project / "b.txt").exists()
        assert len(agent.history) == 1  # only the system prompt remains

    def test_conversation_only_leaves_files(self, agent, project):
        self.two_turns(agent, project)
        agent.rewind_to(self.user_index(agent, "second request"), restore_files=False)
        assert (project / "b.txt").exists()

    def test_files_only_leaves_conversation(self, agent, project):
        self.two_turns(agent, project)
        before = len(agent.history)
        agent.rewind_to(self.user_index(agent, "second request"), restore_conversation=False)
        assert len(agent.history) == before and not (project / "b.txt").exists()

    def test_rewind_to_a_turn_with_no_later_changes_touches_no_files(self, agent, project):
        self.two_turns(agent, project)
        agent.model = Scripted([reply("just chatting")])
        agent.ask_turn("third request")
        cut = self.user_index(agent, "third request")
        result = agent.rewind_to(cut)
        assert result.restored_files == [] and "No file changes" in result.note
        assert (project / "b.txt").exists()

    def test_rewind_requires_a_user_message(self, agent, project):
        self.two_turns(agent, project)
        with pytest.raises(ValueError):
            agent.rewind_to(0)
        assistant = next(i for i, m in enumerate(agent.history) if m.get("role") == "assistant")
        with pytest.raises(ValueError):
            agent.rewind_to(assistant)

    def test_model_must_re_read_after_files_changed_under_it(self, agent, project):
        self.two_turns(agent, project)
        agent.rewind_to(self.user_index(agent, "first request"))
        out = agent._execute_tool_inner("write_file", {"path": "a.txt", "content": "x"})
        assert "read_file" in out

    def test_rewind_can_be_reversed(self, agent, project):
        self.two_turns(agent, project)
        agent.rewind_to(self.user_index(agent, "first request"))
        assert (project / "a.txt").read_text() == "start"
        pre = next(c for c, label in agent.tools.checkpoints.log() if label == "before rewind")
        agent.tools.checkpoints.restore(pre)
        assert (project / "b.txt").read_text() == "second file"


class TestSessions:
    def test_checkpoint_ids_survive_save_and_load(self, agent, project, tmp_path):
        from sessions import SessionStore, checkpoint_of, checkpoints_in

        agent.model = Scripted([
            reply("", [call("write_file", {"path": "n.txt", "content": "hi"}, "1")]), reply("done")])
        agent.ask_turn("make a file")
        store = SessionStore(tmp_path / "sessions")
        store.save("s1", agent.history, agent.mode)
        loaded = store.load("s1")["history"]
        assert checkpoints_in(loaded) == checkpoints_in(agent.history) != []
        assert checkpoint_of(loaded[1]) == checkpoint_of(agent.history[1])

    def test_rewind_works_on_a_resumed_session(self, agent, project, tmp_path):
        from sessions import SessionStore

        agent.model = Scripted([
            reply("", [call("write_file", {"path": "n.txt", "content": "hi"}, "1")]), reply("done")])
        agent.ask_turn("make a file")
        store = SessionStore(tmp_path / "sessions")
        store.save("s1", agent.history, agent.mode)
        agent.history = store.load("s1")["history"]
        agent.rewind_to(1)
        assert not (project / "n.txt").exists()

    def test_helpers_ignore_unstamped_messages(self):
        from sessions import checkpoint_of, checkpoints_in

        assert checkpoint_of({"role": "user", "content": "x"}) == ""
        assert checkpoints_in([{"_checkpoint": "a"}, {"_checkpoint": "a"}, {}]) == ["a"]


class TestConfig:
    def test_keys_load(self, monkeypatch, tmp_path):
        import config
        from core.checkpoints import checkpoint_settings

        monkeypatch.setenv("AI_AGENT_CHECKPOINTS", "false")
        monkeypatch.setenv("AI_AGENT_CHECKPOINT_DIR", str(tmp_path / "ck"))
        try:
            cfg = config.load_config()
            assert cfg.checkpoints is False and cfg.checkpoint_dir == str(tmp_path / "ck")
            assert checkpoint_settings.enabled is False
            assert checkpoint_settings.root == tmp_path / "ck"
        finally:
            monkeypatch.delenv("AI_AGENT_CHECKPOINTS")
            monkeypatch.delenv("AI_AGENT_CHECKPOINT_DIR")
            config.load_config()
