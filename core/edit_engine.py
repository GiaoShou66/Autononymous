"""Edit engine: find a snippet in a file and replace it without surprises.

What it guarantees, and why:

* **Unique match.** ``apply_patch`` used to replace the first occurrence and
  never checked there was only one, so a snippet like ``return None`` silently
  edited the wrong function. A snippet must now match exactly once, or the
  caller passes ``replace_all``.
* **Three match tiers**, tried in order, each used only if the one before found
  nothing: exact text; text after folding typographic quotes, dashes and
  non-ASCII spaces to ASCII (models and documents love curly quotes); and
  line by line ignoring trailing whitespace. There is no fuzzy matching: a miss
  is reported with the closest lines instead of guessing.
* **Line endings and BOM are preserved**; a CRLF file stays CRLF.
* **Atomic writes**: temp file plus ``os.replace``, retried when Windows says
  the target is briefly locked (antivirus, indexers, an editor).
* **Read before edit**: an existing file must have been read in this session,
  and be unchanged since, before it can be overwritten or patched.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Settings (config.yaml `require_read_before_edit`; applied from load_config)
# ---------------------------------------------------------------------------

_require_read_before_edit = True


def set_require_read_before_edit(enabled: bool) -> None:
    global _require_read_before_edit
    _require_read_before_edit = bool(enabled)


def require_read_before_edit() -> bool:
    return _require_read_before_edit


class EditRefused(ValueError):
    """An edit was refused; the message is written for the model to act on."""


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

# Every entry maps ONE character to ONE character, so a position in the
# normalised text is the same position in the original.
_FOLD: Dict[int, str] = {}
for _ch in "‘’‚‛′":
    _FOLD[ord(_ch)] = "'"
for _ch in "“”„‟″":
    _FOLD[ord(_ch)] = '"'
for _ch in "‐‑‒–—―−":
    _FOLD[ord(_ch)] = "-"
for _ch in [" ", " ", " ", " ", "　"] + [chr(c) for c in range(0x2000, 0x200B)]:
    _FOLD[ord(_ch)] = " "


def normalize(text: str) -> str:
    """Fold typographic quotes/dashes and non-ASCII spaces to ASCII (same length)."""
    return text.translate(_FOLD)


@dataclass(frozen=True)
class Match:
    start: int
    end: int
    tier: str  # "exact" | "normalized" | "lines"


def _occurrences(haystack: str, needle: str) -> List[int]:
    """Start of every occurrence, overlapping ones included (ambiguity counts them)."""
    found: List[int] = []
    at = haystack.find(needle)
    while at != -1:
        found.append(at)
        at = haystack.find(needle, at + 1)
    return found


def _line_spans(text: str) -> List[Tuple[int, int]]:
    """(start, end) of each line, ``end`` excluding the newline."""
    spans: List[Tuple[int, int]] = []
    pos = 0
    for part in text.split("\n"):
        spans.append((pos, pos + len(part)))
        pos += len(part) + 1
    return spans


def _line_matches(text: str, old: str) -> List[Match]:
    old_lines = old.split("\n")
    trailing_newline = old.endswith("\n")
    if trailing_newline:
        old_lines = old_lines[:-1]
    keys = [line.rstrip() for line in old_lines]
    if not any(keys):
        return []
    spans = _line_spans(text)
    text_keys = [text[s:e].rstrip() for s, e in spans]
    width = len(keys)
    found: List[Match] = []
    for i in range(len(text_keys) - width + 1):
        if text_keys[i:i + width] == keys:
            start = spans[i][0]
            end = spans[i + width - 1][1]
            if trailing_newline and i + width - 1 < len(spans) - 1:
                end += 1  # the snippet ended with a newline, so take that one too
            found.append(Match(start, end, "lines"))
    return found


def find_matches(text: str, old: str) -> List[Match]:
    """Matches from the first tier that finds any. Empty list means a miss."""
    if not old:
        return []
    hits = _occurrences(text, old)
    if hits:
        return [Match(i, i + len(old), "exact") for i in hits]
    hits = _occurrences(normalize(text), normalize(old))
    if hits:
        return [Match(i, i + len(old), "normalized") for i in hits]
    return _line_matches(text, old)


def _non_overlapping(matches: List[Match]) -> List[Match]:
    kept: List[Match] = []
    last_end = -1
    for match in sorted(matches, key=lambda m: m.start):
        if match.start >= last_end:
            kept.append(match)
            last_end = match.end
    return kept


# ---------------------------------------------------------------------------
# Line endings
# ---------------------------------------------------------------------------


def detect_eol(text: str) -> str:
    crlf = text.count("\r\n")
    lone_lf = text.count("\n") - crlf
    return "\r\n" if crlf > lone_lf else "\n"


def adapt_eol(snippet: str, eol: str) -> str:
    """Rewrite ``snippet``'s line endings to ``eol``."""
    plain = snippet.replace("\r\n", "\n")
    return plain.replace("\n", "\r\n") if eol == "\r\n" else plain


# ---------------------------------------------------------------------------
# Closest lines on a miss
# ---------------------------------------------------------------------------


def closest_region(text: str, old: str, max_lines: int = 12) -> Optional[Tuple[int, int, int, int]]:
    """Where the snippet's lines best line up with the file.

    Every non-blank line of ``old`` votes for the offsets at which an equal
    (whitespace-trimmed) line appears in the file; the offset with most votes
    wins. Returns ``(first_line, last_line, aligned, total)`` with 1-based line
    numbers, or None when no line of the snippet appears anywhere. It reports,
    it never applies anything.
    """
    file_lines = text.split("\n")
    wanted = [line.strip() for line in old.split("\n")]
    where: Dict[str, List[int]] = {}
    for number, line in enumerate(file_lines):
        key = line.strip()
        if key:
            where.setdefault(key, []).append(number)
    votes: Counter = Counter()
    total = 0
    for index, key in enumerate(wanted):
        if not key:
            continue
        total += 1
        for number in where.get(key, ()):
            votes[number - index] += 1
    if not votes:
        return None
    offset, aligned = max(votes.items(), key=lambda item: (item[1], -item[0]))
    first = max(0, offset)
    last = min(len(file_lines), offset + len(wanted), first + max_lines)
    return first + 1, max(first + 1, last), aligned, total


def miss_message(label: str, text: str, old: str) -> str:
    region = closest_region(text, old)
    if region is None:
        return (
            f"old_snippet was not found in {label}, and none of its lines appear in "
            "the file. Re-read the file and copy the text exactly. No changes made."
        )
    first, last, aligned, total = region
    lines = text.split("\n")
    shown = "\n".join(f"{n:>6} | {lines[n - 1]}" for n in range(first, last + 1))
    return (
        f"old_snippet was not found in {label}. Closest lines are {first}-{last} "
        f"({aligned} of {total} lines of your snippet appear there at matching offsets):\n"
        f"{shown}\n"
        "Re-read that region and copy the text exactly. No changes made."
    )


# ---------------------------------------------------------------------------
# Applying an edit
# ---------------------------------------------------------------------------


@dataclass
class EditResult:
    ok: bool
    text: str = ""
    count: int = 0
    tier: str = ""
    first_line: int = 1
    message: str = ""
    #: "ok" | "miss" | "ambiguous" | "empty"
    kind: str = "ok"


def apply_edit(
    text: str, old: str, new: str, label: str = "the file", replace_all: bool = False
) -> EditResult:
    """Replace ``old`` with ``new`` in ``text`` under the uniqueness rule."""
    if not old:
        return EditResult(False, kind="empty", message="old_snippet is empty. No changes made.")

    eol = detect_eol(text)
    # A snippet that matches byte for byte is used as written (mixed-ending
    # files); otherwise its newlines are made to agree with the file's.
    if old in text:
        use_old, use_new = old, new
    else:
        use_old, use_new = adapt_eol(old, eol), adapt_eol(new, eol)

    matches = find_matches(text, use_old)
    if not matches:
        return EditResult(False, kind="miss", message=miss_message(label, text, old))

    if replace_all:
        chosen = _non_overlapping(matches)
    elif len(matches) > 1:
        lines = [text[: m.start].count("\n") + 1 for m in matches]
        shown = ", ".join(str(n) for n in lines[:8]) + (", ..." if len(lines) > 8 else "")
        return EditResult(
            False,
            kind="ambiguous",
            message=(
                f"old_snippet matches {len(matches)} places in {label} (lines {shown}). "
                "Include more surrounding lines so it matches exactly once, or pass "
                "replace_all=true to change every occurrence. No changes made."
            ),
        )
    else:
        chosen = matches

    pieces: List[str] = []
    cursor = 0
    for match in chosen:
        pieces.append(text[cursor:match.start])
        pieces.append(use_new)
        cursor = match.end
    pieces.append(text[cursor:])
    return EditResult(
        True,
        text="".join(pieces),
        count=len(chosen),
        tier=chosen[0].tier,
        first_line=text[: chosen[0].start].count("\n") + 1,
    )


# ---------------------------------------------------------------------------
# Atomic write
# ---------------------------------------------------------------------------

#: ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION: a file
#: another process briefly holds open. They clear on their own, so retry.
RETRYABLE_WINERRORS = frozenset({5, 32, 33})
_BACKOFF = (0.05, 0.1, 0.2, 0.4, 0.8)


def atomic_write_bytes(
    path: Path | str, data: bytes, sleep: Callable[[float], None] = time.sleep
) -> None:
    """Write ``data`` to ``path`` via a temp file in the same folder + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            try:
                shutil.copymode(target, temp_name)
            except OSError:
                pass
        for attempt in range(len(_BACKOFF) + 1):
            try:
                os.replace(temp_name, target)
                return
            except OSError as exc:
                winerror = getattr(exc, "winerror", None)
                if winerror not in RETRYABLE_WINERRORS or attempt == len(_BACKOFF):
                    raise
                sleep(_BACKOFF[attempt])
    finally:
        if os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Read-before-edit
# ---------------------------------------------------------------------------


def _key(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ReadTracker:
    """``{realpath: (mtime_ns, sha256)}`` for every file the agent has read."""

    def __init__(self) -> None:
        self._seen: Dict[str, Tuple[int, str]] = {}

    def record(self, path: Path | str, data: Optional[bytes] = None) -> None:
        """Remember the file as it is now (call after reading or writing it)."""
        try:
            raw = Path(path).read_bytes() if data is None else data
            self._seen[_key(path)] = (os.stat(path).st_mtime_ns, _digest(raw))
        except OSError:
            self._seen.pop(_key(path), None)

    def forget(self, path: Path | str) -> None:
        self._seen.pop(_key(path), None)

    def check(self, path: Path | str) -> Optional[str]:
        """None when the file may be edited; otherwise what to tell the model."""
        target = Path(path)
        if not target.exists():
            return None  # creating a new file needs no read
        seen = self._seen.get(_key(path))
        if seen is None:
            return (
                f"{target.name} already exists but has not been read in this session. "
                "Read it with read_file first, then retry, so the edit is based on "
                "its current contents. No changes made."
            )
        mtime_ns, digest = seen
        try:
            if os.stat(target).st_mtime_ns == mtime_ns:
                return None
            if _digest(target.read_bytes()) == digest:
                self._seen[_key(path)] = (os.stat(target).st_mtime_ns, digest)
                return None  # touched, not changed
        except OSError:
            pass
        return (
            f"{target.name} changed on disk since you read it. Read it again with "
            "read_file, then retry. No changes made."
        )
