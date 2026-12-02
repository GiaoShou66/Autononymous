"""Edit engine: unique matching, three tiers, closest lines, EOL/BOM, atomic write, read guard."""

import os

import pytest

from core import edit_engine as ee
from core.edit_engine import EditRefused, ReadTracker, apply_edit
from tools import ProjectTools


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------


class TestUniqueness:
    def test_single_exact_match_is_replaced(self):
        r = apply_edit("a\nb\nc\n", "b", "B")
        assert r.ok and r.text == "a\nB\nc\n" and r.tier == "exact" and r.count == 1

    def test_two_matches_are_refused_and_lines_are_named(self):
        r = apply_edit("x = 1\ny\nx = 1\n", "x = 1", "x = 2", label="f.py")
        assert not r.ok and r.kind == "ambiguous"
        assert "2 places in f.py" in r.message and "lines 1, 3" in r.message
        assert "replace_all" in r.message

    def test_replace_all_changes_every_occurrence(self):
        r = apply_edit("x = 1\ny\nx = 1\n", "x = 1", "x = 2", replace_all=True)
        assert r.ok and r.text == "x = 2\ny\nx = 2\n" and r.count == 2

    def test_overlapping_occurrences_count_as_ambiguous(self):
        assert apply_edit("aaa", "aa", "b").kind == "ambiguous"

    def test_replace_all_never_replaces_overlapping_spans_twice(self):
        r = apply_edit("aaa", "aa", "b", replace_all=True)
        assert r.ok and r.text == "ba" and r.count == 1

    def test_first_match_is_no_longer_silently_chosen(self):
        text = "def a():\n    return None\n\ndef b():\n    return None\n"
        r = apply_edit(text, "return None", "return 1")
        assert not r.ok

    def test_empty_snippet_is_refused(self):
        assert apply_edit("abc", "", "x").kind == "empty"


class TestTiers:
    def test_curly_quotes_match_straight_quotes(self):
        r = apply_edit("say “hello”\n", 'say "hello"', "say 'bye'")
        assert r.ok and r.tier == "normalized" and r.text == "say 'bye'\n"

    def test_en_and_em_dashes_match_hyphen(self):
        r = apply_edit("a – b — c", "a - b - c", "x")
        assert r.ok and r.tier == "normalized"

    def test_non_ascii_spaces_match_plain_spaces(self):
        r = apply_edit("a b c", "a b c", "x")
        assert r.ok and r.tier == "normalized"

    def test_normalised_match_replaces_the_original_span(self):
        r = apply_edit("keep “q” keep", '"q"', "Q")
        assert r.text == "keep Q keep"

    def test_trailing_whitespace_is_ignored_line_by_line(self):
        text = "def f():  \n    return 1\t\nend\n"
        r = apply_edit(text, "def f():\n    return 1\n", "def f():\n    return 2\n")
        assert r.ok and r.tier == "lines"
        assert r.text == "def f():\n    return 2\nend\n"

    def test_lines_tier_keeps_the_rest_of_the_file(self):
        r = apply_edit("a  \nb  \nc\n", "a\nb", "X")
        assert r.ok and r.tier == "lines"
        assert r.text.startswith("X") and r.text.endswith("c\n")

    def test_exact_tier_wins_when_it_matches(self):
        assert apply_edit("a b", "a b", "x").tier == "exact"

    def test_leading_whitespace_is_not_ignored(self):
        assert apply_edit("x = 1\n", "  x = 1\n", "y").ok is False

    def test_no_fuzzy_matching(self):
        r = apply_edit("def compute(a, b):\n    return a + b\n", "def compute(a,b):\n    return a+b", "x")
        assert not r.ok and r.kind == "miss"

    def test_blank_only_snippet_never_matches_by_lines(self):
        assert ee._line_matches("a\n  \nb", "   \n") == []


class TestClosestLines:
    TEXT = "import os\n\ndef alpha():\n    return 1\n\ndef beta():\n    x = 2\n    return x\n"

    def test_miss_reports_lines_with_numbers(self):
        r = apply_edit(self.TEXT, "def beta():\n    x = 3\n    return x\n", "z", label="m.py")
        assert not r.ok and r.kind == "miss"
        assert "Closest lines are 6-" in r.message
        assert "     6 | def beta():" in r.message
        assert "     8 |     return x" in r.message
        assert "2 of 3 lines" in r.message

    def test_voting_picks_the_best_aligned_region(self):
        text = "x\n" * 5 + "def f():\n    a\n    b\n" + "x\n" * 5
        first, last, aligned, total = ee.closest_region(text, "def f():\n    a\n    CHANGED")
        assert first == 6 and aligned == 2 and total == 3

    def test_no_shared_lines_says_so(self):
        r = apply_edit("a\nb\n", "zzz\nyyy", "q")
        assert "none of its lines appear" in r.message

    def test_a_miss_changes_nothing(self):
        r = apply_edit(self.TEXT, "def gamma():", "x")
        assert not r.ok and r.text == ""


class TestLineEndings:
    def test_detect(self):
        assert ee.detect_eol("a\r\nb\r\n") == "\r\n"
        assert ee.detect_eol("a\nb\n") == "\n"
        assert ee.detect_eol("a\r\nb\nc\n") == "\n"

    def test_lf_snippet_matches_crlf_file_and_keeps_crlf(self):
        r = apply_edit("a\r\nb\r\nc\r\n", "a\nb\n", "X\nY\n")
        assert r.ok and r.text == "X\r\nY\r\nc\r\n"

    def test_crlf_snippet_matches_lf_file_and_keeps_lf(self):
        r = apply_edit("a\nb\nc\n", "a\r\nb\r\n", "X\r\nY\r\n")
        assert r.ok and r.text == "X\nY\nc\n"


# --------------------------------------------------------------------------
# Atomic write
# --------------------------------------------------------------------------


class TestAtomicWrite:
    def test_writes_and_leaves_no_temp_files(self, tmp_path):
        target = tmp_path / "f.txt"
        ee.atomic_write_bytes(target, b"hello")
        assert target.read_bytes() == b"hello"
        assert [p.name for p in tmp_path.iterdir()] == ["f.txt"]

    def test_replaces_an_existing_file(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_bytes(b"old")
        ee.atomic_write_bytes(target, b"new")
        assert target.read_bytes() == b"new"

    def test_creates_parent_directories(self, tmp_path):
        ee.atomic_write_bytes(tmp_path / "a" / "b" / "f.txt", b"x")
        assert (tmp_path / "a" / "b" / "f.txt").read_bytes() == b"x"

    @pytest.mark.parametrize("winerror", [5, 32, 33])
    def test_locked_file_is_retried_with_backoff(self, tmp_path, monkeypatch, winerror):
        target = tmp_path / "f.txt"
        real_replace = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(1)
            if len(calls) < 3:
                err = PermissionError(13, "locked")
                err.winerror = winerror
                raise err
            return real_replace(src, dst)

        sleeps = []
        monkeypatch.setattr(ee.os, "replace", flaky)
        ee.atomic_write_bytes(target, b"ok", sleep=sleeps.append)
        assert target.read_bytes() == b"ok"
        assert len(calls) == 3 and sleeps == [0.05, 0.1]

    def test_other_errors_are_not_retried(self, tmp_path, monkeypatch):
        calls = []

        def broken(src, dst):
            calls.append(1)
            err = OSError(28, "disk full")
            err.winerror = 112
            raise err

        monkeypatch.setattr(ee.os, "replace", broken)
        with pytest.raises(OSError):
            ee.atomic_write_bytes(tmp_path / "f.txt", b"x", sleep=lambda s: None)
        assert len(calls) == 1
        assert list(tmp_path.iterdir()) == []  # temp cleaned up

    def test_gives_up_after_the_last_retry(self, tmp_path, monkeypatch):
        def always(src, dst):
            err = PermissionError(13, "locked")
            err.winerror = 32
            raise err

        monkeypatch.setattr(ee.os, "replace", always)
        with pytest.raises(PermissionError):
            ee.atomic_write_bytes(tmp_path / "f.txt", b"x", sleep=lambda s: None)
        assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------
# ProjectTools integration: EOL, BOM, read guard
# --------------------------------------------------------------------------


@pytest.fixture
def tools(tmp_path):
    return ProjectTools(project_root=tmp_path, command_timeout=5)


class TestToolsPreserveFormat:
    def test_crlf_file_stays_crlf_through_apply_patch(self, tools, tmp_path):
        (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
        tools.read_file("a.txt")
        assert tools.apply_patch("a.txt", "two", "TWO") is True
        assert (tmp_path / "a.txt").read_bytes() == b"one\r\nTWO\r\nthree\r\n"

    def test_lf_file_stays_lf(self, tools, tmp_path):
        (tmp_path / "a.txt").write_bytes(b"one\ntwo\n")
        tools.apply_patch("a.txt", "two", "TWO")
        assert (tmp_path / "a.txt").read_bytes() == b"one\nTWO\n"

    def test_bom_survives_patch(self, tools, tmp_path):
        (tmp_path / "a.txt").write_bytes(b"\xef\xbb\xbfone\r\ntwo\r\n")
        tools.apply_patch("a.txt", "two", "2")
        assert (tmp_path / "a.txt").read_bytes() == b"\xef\xbb\xbfone\r\n2\r\n"

    def test_write_file_keeps_crlf_and_bom_of_an_existing_file(self, tools, tmp_path):
        (tmp_path / "a.txt").write_bytes(b"\xef\xbb\xbfold\r\n")
        tools.write_file("a.txt", "new\nlines\n")
        assert (tmp_path / "a.txt").read_bytes() == b"\xef\xbb\xbfnew\r\nlines\r\n"

    def test_new_files_are_written_with_lf_even_on_windows(self, tools, tmp_path):
        tools.write_file("fresh.txt", "a\nb\n")
        assert (tmp_path / "fresh.txt").read_bytes() == b"a\nb\n"

    def test_read_file_shows_the_model_plain_newlines(self, tools, tmp_path):
        (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\r\n")
        assert tools.read_file("a.txt") == "one\ntwo\n"

    def test_ambiguous_apply_patch_raises_with_a_message(self, tools, tmp_path):
        (tmp_path / "a.txt").write_text("x\nx\n")
        with pytest.raises(EditRefused, match="2 places"):
            tools.apply_patch("a.txt", "x", "y")
        assert (tmp_path / "a.txt").read_text() == "x\nx\n"

    def test_apply_patch_miss_still_returns_false(self, tools, tmp_path):
        (tmp_path / "a.txt").write_text("hello\n")
        assert tools.apply_patch("a.txt", "absent", "y") is False

    def test_patch_is_recorded_with_normalised_newlines(self, tools, tmp_path):
        (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\r\n")
        tools.apply_patch("a.txt", "two", "2")
        entry = tools.changes.entries[-1]
        assert "\r" not in entry.pre_text and "\r" not in entry.post_text
        assert entry.old_start_line == 2


class TestReadGuard:
    def test_unread_existing_file_is_refused(self, tools, tmp_path):
        (tmp_path / "a.txt").write_text("hello\n")
        with pytest.raises(EditRefused, match="read_file first"):
            tools.write_file("a.txt", "x", enforce_read=True)
        assert (tmp_path / "a.txt").read_text() == "hello\n"

    def test_unread_existing_file_is_refused_for_patch(self, tools, tmp_path):
        (tmp_path / "a.txt").write_text("hello\n")
        with pytest.raises(EditRefused):
            tools.edit_file("a.txt", "hello", "bye", enforce_read=True)

    def test_new_files_need_no_read(self, tools, tmp_path):
        tools.write_file("new.txt", "x", enforce_read=True)
        assert (tmp_path / "new.txt").read_text() == "x"

    def test_after_reading_edits_are_allowed(self, tools, tmp_path):
        (tmp_path / "a.txt").write_text("hello\n")
        tools.read_file("a.txt")
        tools.write_file("a.txt", "x\n", enforce_read=True)
        assert (tmp_path / "a.txt").read_text() == "x\n"

    def test_a_file_changed_since_reading_is_refused(self, tools, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("hello\n")
        tools.read_file("a.txt")
        target.write_text("someone else edited this\n")
        os.utime(target, ns=(1, 1))  # make sure mtime differs even on coarse clocks
        with pytest.raises(EditRefused, match="changed on disk"):
            tools.write_file("a.txt", "x", enforce_read=True)

    def test_touching_without_changing_is_fine(self, tools, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("hello\n")
        tools.read_file("a.txt")
        os.utime(target, ns=(5, 5))
        tools.write_file("a.txt", "x\n", enforce_read=True)

    def test_own_writes_do_not_need_a_re_read(self, tools, tmp_path):
        (tmp_path / "a.txt").write_text("one\n")
        tools.read_file("a.txt")
        tools.write_file("a.txt", "two\n", enforce_read=True)
        tools.edit_file("a.txt", "two", "three", enforce_read=True)
        assert (tmp_path / "a.txt").read_text() == "three\n"

    def test_guard_is_off_for_internal_callers(self, tools, tmp_path):
        (tmp_path / "a.txt").write_text("hello\n")
        tools.write_file("a.txt", "x\n")  # /write, CLAUDE.md saves: no enforce_read
        assert (tmp_path / "a.txt").read_text() == "x\n"

    def test_tracker_ignores_a_missing_file(self, tmp_path):
        assert ReadTracker().check(tmp_path / "nope.txt") is None

    def test_read_guard_follows_config_unless_overridden(self, tools):
        ee.set_require_read_before_edit(False)
        try:
            assert tools.read_guard is False
            tools.require_read_before_edit = True
            assert tools.read_guard is True
        finally:
            ee.set_require_read_before_edit(True)


class TestModelFacingTools:
    @pytest.fixture
    def agent(self, tools):
        from agent import Agent
        from models import ModelClient

        return Agent(model=ModelClient(model_name="deepseek:deepseek-chat", timeout=5),
                     tools=tools, compact_threshold=0)

    def test_write_file_tool_refuses_an_unread_file_with_advice(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("hello\n")
        out = agent._execute_tool_inner("write_file", {"path": "a.txt", "content": "x"})
        assert "read_file" in out and (tmp_path / "a.txt").read_text() == "hello\n"

    def test_read_then_write_works_through_the_tools(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("hello\n")
        agent._execute_tool_inner("read_file", {"path": "a.txt"})
        out = agent._execute_tool_inner("write_file", {"path": "a.txt", "content": "x\n"})
        assert out.startswith("Successfully wrote")

    def test_apply_patch_tool_reports_ambiguity(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("x\nx\n")
        agent._execute_tool_inner("read_file", {"path": "a.txt"})
        out = agent._execute_tool_inner(
            "apply_patch", {"path": "a.txt", "old_snippet": "x", "new_snippet": "y"})
        assert "2 places" in out

    def test_apply_patch_tool_replace_all(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("x\nx\n")
        agent._execute_tool_inner("read_file", {"path": "a.txt"})
        out = agent._execute_tool_inner(
            "apply_patch",
            {"path": "a.txt", "old_snippet": "x", "new_snippet": "y", "replace_all": True})
        assert "2 replacements" in out and (tmp_path / "a.txt").read_text() == "y\ny\n"

    def test_apply_patch_tool_reports_the_closest_lines_on_a_miss(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("alpha\nbeta\ngamma\n")
        agent._execute_tool_inner("read_file", {"path": "a.txt"})
        out = agent._execute_tool_inner(
            "apply_patch", {"path": "a.txt", "old_snippet": "alpha\nBETA", "new_snippet": "z"})
        assert "Closest lines are 1-" in out and "     1 | alpha" in out

    def test_apply_patch_tool_mentions_a_tier_match(self, agent, tmp_path):
        (tmp_path / "a.txt").write_text("say “hi”\n", encoding="utf-8")
        agent._execute_tool_inner("read_file", {"path": "a.txt"})
        out = agent._execute_tool_inner(
            "apply_patch", {"path": "a.txt", "old_snippet": 'say "hi"', "new_snippet": "x"})
        assert "curly quotes" in out
