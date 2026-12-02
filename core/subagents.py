"""Background subagents: run, wait for, resume, and merge back.

``spawn_agent`` used to block until the child finished. Now, by default, it
returns at once with a run id; the child works in a thread, a notice rides on
the parent's next message when it finishes, and ``agent_result`` fetches (or
waits for) the answer. A child may work in its own git worktree, in which case
its result includes a diff and ``apply_agent`` merges it into the real project.

Two caps keep this bounded: ``max_concurrent`` background runs at once, and
``max_depth`` levels of subagents spawning subagents.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core import worktree as wt


@dataclass
class SubagentRun:
    id: str
    task: str
    mode: str = ""
    status: str = "running"  # running | done | failed | applied | discarded
    result: str = ""
    started: float = field(default_factory=time.time)
    finished: float = 0.0
    child: Any = None
    thread: Optional[threading.Thread] = None
    worktree: Optional[Path] = None
    base: str = ""
    stat: str = ""
    diff: str = ""
    notified: bool = False

    @property
    def running(self) -> bool:
        return self.status == "running"


class SubagentManager:
    def __init__(self, max_concurrent: int = 4, max_depth: int = 2) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_depth = max(1, int(max_depth))
        self.runs: Dict[str, SubagentRun] = {}
        self._lock = threading.RLock()
        self._counter = itertools.count(1)

    # -- bookkeeping --------------------------------------------------------

    def _new_id(self) -> str:
        return f"sa{next(self._counter)}-{int(time.time()) % 100000:05d}"

    def running_count(self) -> int:
        with self._lock:
            return sum(1 for run in self.runs.values() if run.running)

    def get(self, run_id: str) -> Optional[SubagentRun]:
        with self._lock:
            return self.runs.get(run_id)

    def pop_finished_notices(self) -> List[str]:
        """One line per run that finished since the last call."""
        notices: List[str] = []
        with self._lock:
            for run in self.runs.values():
                if run.running or run.notified:
                    continue
                run.notified = True
                extra = f" Changes are in worktree; apply_agent {run.id} to merge." if run.worktree and run.diff.strip() else ""
                notices.append(
                    f"Subagent {run.id} {run.status}: {run.task[:80]!r}. "
                    f"Fetch it with agent_result {run.id}.{extra}"
                )
        return notices

    # -- starting -----------------------------------------------------------

    def start(
        self,
        *,
        project_root: Path,
        depth: int,
        task: str,
        mode: str,
        build_child: Callable[[Optional[Path]], Any],
        run_child: Callable[[Any, str], str],
        background: bool,
        isolation: str = "none",
        resume_from: str = "",
    ) -> str:
        """Start (or resume) a subagent. Returns the text the model should see."""
        if depth >= self.max_depth:
            return (
                f"Subagent depth limit ({self.max_depth}) reached; do this step directly "
                "instead of delegating it."
            )
        isolation = (isolation or "none").strip().lower()
        if isolation not in ("none", "worktree"):
            return f"Unknown isolation {isolation!r}; use 'none' or 'worktree'."

        run: Optional[SubagentRun] = None
        if resume_from:
            run = self.get(resume_from)
            if run is None or run.child is None:
                return f"No subagent {resume_from} to resume."
            if run.running:
                return f"Subagent {resume_from} is still running; wait for it with agent_result."
            if run.status in ("applied", "discarded"):
                return f"Subagent {resume_from} was already {run.status}; start a new one."
            run.status, run.result, run.notified = "running", "", False
            run.task = task
        else:
            if background and self.running_count() >= self.max_concurrent:
                return (
                    f"{self.running_count()} background subagents are already running "
                    f"(limit {self.max_concurrent}). Wait for one with agent_result, "
                    "or do this step yourself."
                )
            run = SubagentRun(id=self._new_id(), task=task, mode=mode)
            workdir: Optional[Path] = None
            if isolation == "worktree":
                try:
                    run.worktree, run.base = wt.create_worktree(project_root, run.id)
                except wt.WorktreeError as exc:
                    return f"Could not start the subagent: {exc}"
                workdir = run.worktree
            run.child = build_child(workdir)
            with self._lock:
                self.runs[run.id] = run

        def work() -> None:
            try:
                answer = run_child(run.child, task)
                status = "done"
            except Exception as exc:  # a child crash must not take the parent down
                answer, status = f"Subagent failed: {exc}", "failed"
            if run.worktree:
                try:
                    run.stat, run.diff = wt.worktree_diff(run.worktree, run.base)
                except wt.WorktreeError as exc:
                    answer += f"\n(Could not read the worktree's changes: {exc})"
            run.result = answer
            run.finished = time.time()
            run.status = status

        if background:
            run.thread = threading.Thread(target=work, name=f"subagent-{run.id}", daemon=True)
            run.thread.start()
            where = " in its own worktree" if run.worktree else ""
            return (
                f"Started subagent {run.id}{where} in the background. Keep working; "
                f"you will be told when it finishes. Fetch its answer with agent_result {run.id}."
            )
        work()
        # A plain foreground run keeps the old contract: just the answer.
        return self.describe(run) if run.worktree else run.result

    # -- results ------------------------------------------------------------

    def describe(self, run: SubagentRun) -> str:
        if run.running:
            return f"Subagent {run.id} is still running ({int(time.time() - run.started)}s)."
        text = f"Subagent {run.id} {run.status}.\n\n{run.result}"
        if run.worktree is not None and run.status in ("done", "failed"):
            if run.diff.strip():
                text += (
                    f"\n\n--- changes in worktree ---\n{run.stat}\n\n{wt.shorten(run.diff)}\n"
                    f"\nMerge them into the project with apply_agent {run.id}, "
                    f"or throw them away with apply_agent {run.id} discard=true."
                )
            else:
                text += "\n\n(The subagent changed no files in its worktree.)"
        return text

    def result(self, run_id: str, wait: bool = False, timeout: float = 120.0) -> str:
        run = self.get(run_id)
        if run is None:
            known = ", ".join(self.runs) or "none"
            return f"No subagent {run_id!r}. Known: {known}."
        if run.running and wait and run.thread is not None:
            run.thread.join(timeout=max(0.0, timeout))
        return self.describe(run)

    # -- merging back -------------------------------------------------------

    def apply(self, run_id: str, project_root: Path, discard: bool = False) -> str:
        run = self.get(run_id)
        if run is None:
            return f"No subagent {run_id!r}."
        if run.worktree is None:
            return f"Subagent {run_id} did not use a worktree; there is nothing to apply."
        if run.running:
            return f"Subagent {run_id} is still running."
        if run.status in ("applied", "discarded"):
            return f"Subagent {run_id} was already {run.status}."
        if discard:
            wt.remove_worktree(project_root, run.worktree)
            run.status = "discarded"
            return f"Discarded the worktree of subagent {run_id}."
        ok, message = wt.apply_diff(project_root, run.diff)
        if not ok:
            return f"{message}\nThe worktree was kept; resolve it by hand or discard it."
        wt.remove_worktree(project_root, run.worktree)
        run.status = "applied"
        return f"Subagent {run_id}: {message}\n{run.stat}"

    def cleanup(self, project_root: Path) -> None:
        """Remove worktrees of runs that were never applied or discarded."""
        for run in list(self.runs.values()):
            if run.worktree and run.status not in ("applied", "discarded") and not run.running:
                wt.remove_worktree(project_root, run.worktree)
                run.status = "discarded"
