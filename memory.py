from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


DEFAULT_MEMORY_FILE = ".agent_memory.json"
DEFAULT_MAX_LESSONS = 200

#: MEMORY.md index mode (config.yaml ``memory_index``). Lessons live in a short
#: Markdown index that goes into every prompt (capped at INDEX_MAX_LINES lines /
#: INDEX_MAX_BYTES bytes); longer notes go to topic files next to it, which the
#: model opens with ``read_memory`` when an index entry is relevant.
INDEX_ENABLED = True
INDEX_DIR = ""
INDEX_FILE = "MEMORY.md"
INDEX_MAX_LINES = 200
INDEX_MAX_BYTES = 25_000


def configure(index: bool = True, directory: str = "") -> None:
    """Apply config.yaml ``memory_index`` / ``memory_dir``."""
    global INDEX_ENABLED, INDEX_DIR
    INDEX_ENABLED = bool(index)
    INDEX_DIR = str(directory or "")


def topic_slug(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (topic or "").lower()).strip("-")
    return slug[:60] or "notes"


@dataclass
class AgentMemory:
    """
    Persistent long-term memory for the agent.

    Two kinds of memory are stored in a single JSON file so they survive
    process restarts:

    - ``lessons``: durable, self-authored notes the agent chooses to keep
      (preferences, facts about the project, mistakes not to repeat). This is
      what lets the agent "self-improve" across sessions.
    - ``rolling_summary``: a compressed summary of older conversation turns
      that were dropped from the live context window. Instead of discarding
      old history outright, the agent folds it into this summary, so the gist
      of a long session is retained without keeping every message.
    """

    file_path: Path
    lessons: List[str] = field(default_factory=list)
    rolling_summary: str = ""
    max_lessons: int = DEFAULT_MAX_LESSONS
    updated: float = 0.0
    #: Folder holding MEMORY.md and topic files; None = the older JSON-only memory.
    index_dir: Optional[Path] = None
    _index_snapshot: List[str] = field(default_factory=list, repr=False)

    @classmethod
    def load(cls, file_path: Path | str, max_lessons: int = DEFAULT_MAX_LESSONS) -> "AgentMemory":
        path = Path(file_path).expanduser().resolve()
        memory = cls(file_path=path, max_lessons=max_lessons)
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = {}
            if isinstance(data, dict):
                raw_lessons = data.get("lessons")
                if isinstance(raw_lessons, list):
                    memory.lessons = [str(item).strip() for item in raw_lessons if str(item).strip()]
                summary = data.get("rolling_summary")
                if isinstance(summary, str):
                    memory.rolling_summary = summary.strip()
                updated = data.get("updated")
                if isinstance(updated, (int, float)):
                    memory.updated = float(updated)
        if INDEX_ENABLED:
            folder = Path(INDEX_DIR).expanduser() if INDEX_DIR else Path(".agent") / "memory"
            memory.index_dir = folder if folder.is_absolute() else path.parent / folder
            memory._load_index()
        return memory

    # -- MEMORY.md index --------------------------------------------------

    @property
    def index_path(self) -> Optional[Path]:
        return self.index_dir / INDEX_FILE if self.index_dir is not None else None

    def _load_index(self) -> None:
        index = self.index_path
        if index is not None and index.is_file():
            try:
                text = index.read_text(encoding="utf-8")
            except OSError:
                return
            self.lessons = [
                line[2:].strip() if line.startswith("- ") else line.strip()
                for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            self._index_snapshot = list(self.lessons)
        elif self.lessons:
            self._write_index()  # first run in index mode: move the JSON lessons over

    def _write_index(self) -> None:
        index = self.index_path
        if index is None:
            return
        body = "# Memory\n\n" + "".join(f"- {lesson}\n" for lesson in self.lessons)
        try:
            index.parent.mkdir(parents=True, exist_ok=True)
            temporary = index.with_name(index.name + ".tmp")
            temporary.write_text(body, encoding="utf-8")
            os.replace(temporary, index)
            self._index_snapshot = list(self.lessons)
        except OSError:
            pass

    def add_topic_note(self, topic: str, note: str) -> Optional[str]:
        """Append ``note`` to the topic file and link it from MEMORY.md. Returns the file name."""
        if self.index_dir is None:
            return None
        topic, note = (topic or "").strip(), (note or "").strip()
        if not topic or not note:
            return None
        slug = topic_slug(topic)
        path = self.index_dir / f"{slug}.md"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            existing = path.read_text(encoding="utf-8") if path.is_file() else f"# {topic}\n"
            if note not in existing:
                path.write_text(existing.rstrip("\n") + f"\n\n{note}\n", encoding="utf-8")
        except OSError:
            return None
        if not any(f"]({slug}.md)" in lesson for lesson in self.lessons):
            hook = note.splitlines()[0][:100]
            self.lessons.append(f"[{topic}]({slug}.md) - {hook}")
            self.save()
        return path.name

    def read_topic(self, name: str) -> Optional[str]:
        if self.index_dir is None:
            return None
        stem = name[:-3] if name.lower().endswith(".md") else name
        path = self.index_dir / f"{topic_slug(stem)}.md"
        if not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def topics(self) -> List[str]:
        if self.index_dir is None or not self.index_dir.is_dir():
            return []
        return sorted(p.stem for p in self.index_dir.glob("*.md") if p.name != INDEX_FILE)

    def save(self) -> None:
        self.updated = time.time()
        payload = {
            "lessons": self.lessons,
            "rolling_summary": self.rolling_summary,
            "updated": self.updated,
        }
        try:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            self.file_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            # Memory is best-effort; never crash the agent over a failed write.
            pass
        # Rewrite MEMORY.md only when the lessons changed here, so saving the
        # rolling summary never clobbers an edit you made to the file meanwhile.
        if self.index_dir is not None and self.lessons != self._index_snapshot:
            self._write_index()

    def add_lesson(self, text: str) -> bool:
        """Append a durable lesson. Returns False if empty or a duplicate."""
        note = (text or "").strip()
        if not note:
            return False
        if note in self.lessons:
            return False
        self.lessons.append(note)
        if len(self.lessons) > self.max_lessons:
            # Keep the most recent lessons when over the cap.
            self.lessons = self.lessons[-self.max_lessons:]
        self.save()
        return True

    def set_summary(self, text: str) -> None:
        self.rolling_summary = (text or "").strip()
        self.save()

    def clear(self) -> None:
        self.lessons = []
        self.rolling_summary = ""
        self.save()

    def is_empty(self) -> bool:
        return not self.lessons and not self.rolling_summary

    def render_for_prompt(self, max_chars: int = 8000) -> str:
        """Render memory as a system-prompt section, or empty string if none."""
        if self.is_empty():
            return ""
        if self.index_dir is not None:
            return self._render_index()
        parts: List[str] = ["## Persistent memory (carried across sessions)"]
        if self.rolling_summary:
            parts.append(
                "Summary of earlier conversation that scrolled out of context:\n"
                + self.rolling_summary
            )
        if self.lessons:
            bullets = "\n".join(f"- {lesson}" for lesson in self.lessons)
            parts.append("Lessons and facts to remember and apply:\n" + bullets)
        block = "\n\n".join(parts)
        # Line and byte caps first. They drop the oldest lines and say so, so
        # one enormous note cannot crowd out everything written after it.
        from core.context import cap_memory_text

        block = cap_memory_text(block)
        if len(block) > max_chars:
            block = block[:max_chars].rstrip() + "\n...[memory truncated]..."
        return block

    def _render_index(self) -> str:
        from core.context import cap_memory_text

        parts: List[str] = ["## Persistent memory (carried across sessions)"]
        if self.rolling_summary:
            parts.append(
                "Summary of earlier conversation that scrolled out of context:\n"
                + self.rolling_summary
            )
        if self.lessons:
            index = "\n".join(f"- {lesson}" for lesson in self.lessons)
            index = cap_memory_text(index, max_lines=INDEX_MAX_LINES, max_bytes=INDEX_MAX_BYTES)
            parts.append(
                "Memory index (MEMORY.md). Entries that link a topic file have more detail; "
                "open one with read_memory when it is relevant.\n" + index
            )
        return "\n\n".join(parts)
