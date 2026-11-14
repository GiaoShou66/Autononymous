"""Context management techniques ported from the Claude Code harness.

The agent loop already compacts when history gets long, but it does it in one
blunt way: summarise everything. The harness this is modelled on does several
cheaper things first, and only summarises when those are not enough:

- a tool result that is too big to read in one go is written to disk and the
  model gets a preview plus the path, so the bytes stop travelling through
  every later request
- a single request has a budget for tool results, and results over that budget
  are replaced by a pointer to the persisted copy
- once the prompt cache is cold (a new session, or right after a compaction),
  old tool results are cleared entirely, because nothing is cached to protect
- a response that hit the output token limit is resumed rather than accepted,
  up to a small number of attempts
- memory is capped by lines and bytes as well as by item count, so one huge
  note cannot fill the context on its own

Every function here is pure. It takes messages and returns messages, so it can
be tested without a model, a filesystem beyond a temp directory, or the agent.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# A single tool result bigger than this is too large to hand back inline. It is
# written to disk and the model gets the head and tail of it plus the path.
MAX_TOOL_RESULT_CHARS = 40_000

# How much of a persisted result to show inline. The head is usually the part
# that says what the output is; the tail is usually where the error is.
PREVIEW_HEAD_CHARS = 2_000
PREVIEW_TAIL_CHARS = 2_000

# The total tool-result budget for one request. Results beyond it are replaced
# by a pointer, oldest first, so the most recent output survives.
TOOL_RESULT_BUDGET_CHARS = 160_000

# After this many messages, tool results older than the newest few are cleared
# on a cold cache. Small enough that a short session is never touched.
MICROCOMPACT_MIN_MESSAGES = 12
MICROCOMPACT_KEEP_RECENT = 6

# A response cut off at the output limit is resumed at most this many times.
# The model is told which attempt it is on, because the wording of the nudge
# changes: the last one asks it to wrap up instead of continuing.
MAX_OUTPUT_RECOVERY_ATTEMPTS = 3

# Memory caps. The item cap already exists; these two stop one enormous note,
# or a long run of short ones, from crowding the prompt out.
MEMORY_MAX_LINES = 200
MEMORY_MAX_BYTES = 24_000

# Finish reasons that mean "the model stopped because it ran out of room", as
# opposed to "the model decided it was done". Spelled differently per backend.
OUTPUT_LIMIT_REASONS = frozenset(
    {"length", "max_tokens", "model_length", "MAX_TOKENS"}
)

# An API rejection that means the prompt itself is too long. Matched loosely
# because every backend phrases it differently.
PROMPT_TOO_LONG_MARKERS = (
    "prompt is too long",
    "context length",
    "maximum context",
    "context window",
    "too many tokens",
    "exceeds the maximum",
    "input is too long",
    "reduce the length",
)

_PERSISTED_HEADER = "[result persisted: {chars} chars from {name} -> {path}]"


def _content_text(message: Dict[str, Any]) -> str:
    """Flatten the content of a message to text, whatever shape it arrived in."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or ""))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _tool_name(message: Dict[str, Any]) -> str:
    return str(message.get("name") or message.get("tool_name") or "tool")


def is_prompt_too_long(response: Dict[str, Any]) -> bool:
    """True when the backend rejected the request for being too long.

    The model clients here report a backend failure as an assistant message
    whose content starts with an error tag, rather than raising. So this looks
    at the text. A real answer that merely discusses context limits does not
    match, because those are not prefixed with an error tag.
    """
    if not isinstance(response, dict):
        return False
    text = _content_text(response).lower()
    if not text.startswith("["):
        return False
    return any(marker in text for marker in PROMPT_TOO_LONG_MARKERS)


def hit_output_limit(response: Dict[str, Any], finish_reason: str = "") -> bool:
    """True when the model stopped because it ran out of output tokens.

    Only counts when there is no tool call. A tool call means the model got far
    enough to ask for something, so the turn should go on normally and any
    truncation is in the accompanying text rather than in the action.

    ``finish_reason`` is passed in because the agent loop strips the private key
    off the message before it can be stored in history. A caller that has not
    stripped it yet can omit the argument and it is read off the message.
    """
    if not isinstance(response, dict):
        return False
    if response.get("tool_calls"):
        return False
    reason = finish_reason or str(
        response.get("finish_reason") or response.get("stop_reason") or ""
    )
    return reason in OUTPUT_LIMIT_REASONS


def recovery_nudge(attempt: int, max_attempts: int = MAX_OUTPUT_RECOVERY_ATTEMPTS) -> str:
    """The message that asks the model to resume a truncated response.

    The wording names the attempt, and the last attempt tells the model to wrap
    up rather than keep going, so a response that cannot finish still ends.
    """
    if attempt >= max_attempts:
        return (
            "Your previous response was cut off because it reached the output "
            f"limit. This is resume attempt {attempt} of {max_attempts}, the "
            "last one. Finish the answer concisely now. Do not restart it."
        )
    return (
        "Your previous response was cut off because it reached the output "
        f"limit. Resume exactly where you stopped. This is attempt {attempt} of "
        f"{max_attempts}. Do not repeat what you already wrote."
    )


def _preview(text: str) -> str:
    """Head and tail of a long result, with the gap marked."""
    if len(text) <= PREVIEW_HEAD_CHARS + PREVIEW_TAIL_CHARS + 64:
        return text
    omitted = len(text) - PREVIEW_HEAD_CHARS - PREVIEW_TAIL_CHARS
    return (
        text[:PREVIEW_HEAD_CHARS].rstrip()
        + f"\n\n... [{omitted} characters omitted; the full output is in the file above] ...\n\n"
        + text[-PREVIEW_TAIL_CHARS:].lstrip()
    )


def persist_tool_result(
    text: str,
    tool_name: str,
    directory: Path,
    call_id: str = "",
    limit: int = MAX_TOOL_RESULT_CHARS,
) -> Optional[str]:
    """Write an oversized tool result to disk and return the preview message.

    Returns None when the result is small enough to keep inline, so the caller
    can treat None as "use the original". The file name carries the tool name
    and call id so two results from the same turn never collide.
    """
    if not isinstance(text, str) or len(text) <= limit:
        return None

    directory.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", tool_name)[:40] or "tool"
    # The file name is derived from the content, not from the call. The budget
    # step runs on every request and would otherwise write a fresh copy of the
    # same old result each time; with a content hash the second write finds the
    # file already there and reuses it. It also makes two threads persisting
    # the same text at once harmless, since they write identical bytes.
    # ``call_id`` is accepted for callers that want to log it, but it plays no
    # part in the name.
    digest = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:12]
    path = directory / f"{safe_name}-{digest}.txt"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    header = _PERSISTED_HEADER.format(chars=len(text), name=tool_name, path=path)
    return f"{header}\n\n{_preview(text)}"


def apply_tool_result_budget(
    messages: List[Dict[str, Any]],
    directory: Path,
    budget: int = TOOL_RESULT_BUDGET_CHARS,
) -> List[Dict[str, Any]]:
    """Keep the newest tool results that fit in the budget, persist the rest.

    Walks tool results from newest to oldest, counting characters. Once the
    budget is spent, every older tool result is replaced by a pointer to its
    persisted copy. Non-tool messages are untouched. The input list is not
    mutated.
    """
    tool_indexes = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if not tool_indexes:
        return messages

    kept: set = set()
    used = 0
    for index in reversed(tool_indexes):
        size = len(_content_text(messages[index]))
        if used + size > budget:
            # Everything older than the first result that does not fit goes
            # too. Skipping past it to keep a smaller, older result would
            # keep stale output while dropping the newest, which is backwards.
            break
        kept.add(index)
        used += size

    if len(kept) == len(tool_indexes):
        return messages

    over_budget = set(tool_indexes) - kept
    result: List[Dict[str, Any]] = []
    for index, message in enumerate(messages):
        if index in over_budget:
            text = _content_text(message)
            preview = persist_tool_result(
                text,
                _tool_name(message),
                directory,
                call_id=str(message.get("tool_call_id") or index),
                limit=0,  # already over budget, so always persist
            )
            replacement = dict(message)
            replacement["content"] = preview or text
            result.append(replacement)
        else:
            result.append(message)
    return result


def microcompact(
    messages: List[Dict[str, Any]],
    keep_recent: int = MICROCOMPACT_KEEP_RECENT,
    min_messages: int = MICROCOMPACT_MIN_MESSAGES,
) -> List[Dict[str, Any]]:
    """Clear old tool results, keeping only the newest few.

    Meant for the moment the prompt cache is cold: a fresh session, or the
    request right after a full compaction. Clearing there is free, because
    there is no cached prefix to invalidate. Once the cache is warm, clearing
    would move the prefix and cost a full cache write, so the caller should
    not call this on a warm cache.

    Tool results within the newest ``keep_recent`` messages are preserved, so
    the model still sees what it just did. Older ones become a one-line stub.
    """
    if len(messages) < min_messages:
        return messages

    cutoff = len(messages) - keep_recent
    changed = False
    result: List[Dict[str, Any]] = []
    for index, message in enumerate(messages):
        content = _content_text(message)
        if index < cutoff and message.get("role") == "tool" and content:
            replacement = dict(message)
            replacement["content"] = (
                f"[{_tool_name(message)} result cleared to free context. "
                "Re-run the tool if you still need it.]"
            )
            result.append(replacement)
            changed = True
        else:
            result.append(message)
    return result if changed else messages


def cap_memory_text(
    text: str,
    max_lines: int = MEMORY_MAX_LINES,
    max_bytes: int = MEMORY_MAX_BYTES,
) -> str:
    """Trim a rendered memory block to a line cap and a byte cap.

    Drops the oldest lines first, because the memory file appends new lessons
    at the end, so the tail is the newest and most relevant. Returns the text
    unchanged when it already fits, so the caller can skip rewriting.
    """
    if not text:
        return text

    lines = text.splitlines()
    if len(lines) <= max_lines and len(text.encode("utf-8")) <= max_bytes:
        return text

    if len(lines) > max_lines:
        lines = lines[-max_lines:]

    while lines and len("\n".join(lines).encode("utf-8")) > max_bytes:
        lines.pop(0)

    trimmed = "\n".join(lines)
    if not trimmed:
        return ""
    return f"[older memory omitted to fit context]\n{trimmed}"


def read_files_to_restore(
    messages: List[Dict[str, Any]],
    limit: int = 5,
    max_chars: int = 12_000,
) -> List[Dict[str, str]]:
    """Find files the model read recently, to restore after a compaction.

    Compaction replaces the whole history with a summary, which throws away the
    contents of files the model just read. Those are usually exactly what it
    needs next, so this collects the most recent successful reads, newest
    first, skipping duplicates and anything too large to be worth re-injecting.
    """
    found: List[Dict[str, str]] = []
    seen: set = set()

    # Pair each tool call with the result that answered it. Results carry the
    # call id; calls carry the path.
    results_by_id: Dict[str, str] = {}
    for message in messages:
        if message.get("role") == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id:
                results_by_id[call_id] = _content_text(message)

    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") not in {"read_file", "read_lines"}:
                continue
            raw_args = function.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(args, dict):
                continue
            path = str(args.get("path") or "")
            if not path or path in seen:
                continue
            content = results_by_id.get(str(call.get("id") or ""))
            if not content:
                continue
            lowered = content.lower()
            if lowered.startswith("[") and "error" in lowered:
                continue
            if len(content) > max_chars:
                continue
            seen.add(path)
            found.append({"path": path, "content": content})
            if len(found) >= limit:
                return found
    return found


def restoration_message(files: List[Dict[str, str]]) -> Optional[Dict[str, Any]]:
    """Build the message that puts freshly read files back after a compaction.

    Returned as a user message, because that is where the model expects to find
    file contents it asked for. Returns None when there is nothing to restore.
    """
    if not files:
        return None
    parts = [
        "These files were read earlier in the conversation. Their contents were "
        "kept across the context compaction so you do not have to re-read them:"
    ]
    for item in files:
        parts.append(f"\n=== {item['path']} ===\n{item['content']}")
    return {"role": "user", "content": "\n".join(parts)}


# ---------------------------------------------------------------------------
# Error recognition, cleanup, summary parsing, delegation checks
# ---------------------------------------------------------------------------

# Backends here report failure as an ordinary assistant message whose text
# starts with a bracketed tag such as "[Ollama error]" or "[Anthropic backend]".
_API_ERROR_RE = re.compile(
    r"^\s*\[[^\]\n]{1,48}(error|backend)\]"
    r"|^\s*\[[^\]\n]{1,48}\]\s*no api key",
    re.IGNORECASE,
)


def is_api_error(response: Dict[str, Any]) -> bool:
    """True when a model reply is really a backend failure, not an answer.

    A Stop hook must never run on one of these. The hook sees a bad "answer",
    blocks it, the loop retries, the backend fails again, and the cycle repeats
    for as long as the hook keeps blocking. Recognising the error up front is
    what breaks that cycle.
    """
    if not isinstance(response, dict):
        return False
    return bool(_API_ERROR_RE.match(_content_text(response)))


def prune_old_results(directory: Path, max_age_days: float = 7.0) -> int:
    """Delete persisted tool results older than ``max_age_days``.

    Persisted results only need to outlive the conversation that produced them.
    Returns how many files were removed. Never raises: cleanup must not be able
    to break a turn.
    """
    import time

    if not directory.is_dir():
        return 0
    cutoff = time.time() - max_age_days * 86400
    removed = 0
    for path in directory.glob("*.txt"):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


# The structured summary asks for these sections, in order. Keeping the list in
# one place means the prompt and any test that checks it cannot drift apart.
SUMMARY_SECTIONS = (
    "Primary request and intent",
    "Key technical concepts",
    "Files and code sections",
    "Errors and fixes",
    "Problem solving",
    "All user messages",
    "Pending tasks",
    "Current work",
    "Optional next step",
)


def summary_instruction() -> str:
    """The prompt that asks for a structured, scratchpad-then-summary reply."""
    numbered = "\n".join(f"{i}. {name}" for i, name in enumerate(SUMMARY_SECTIONS, 1))
    return (
        "You are compressing an agent conversation so it fits in a limited "
        "context window while losing as little useful information as possible. "
        "First think inside <analysis> tags: go through the conversation in "
        "order and note every user request, decision, file touched, error and "
        "fix. Then write the final summary inside <summary> tags with exactly "
        "these sections:\n"
        f"{numbered}\n"
        "Quote the user's own words for the section on user messages. In the "
        "last section only name a next step that follows directly from the "
        "latest user request. Merge any previous summary into the result."
    )


def parse_summary(text: str) -> str:
    """Pull the summary out of an analysis-then-summary reply.

    The <analysis> block is a scratchpad that exists to improve the summary and
    is thrown away. A reply with no tags at all is returned whole, so a model
    that ignores the format still produces a usable summary.
    """
    if not text:
        return ""
    match = re.search(r"<summary>(.*?)</summary>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    open_tag = re.search(r"<summary>(.*)", text, re.DOTALL | re.IGNORECASE)
    if open_tag:
        return open_tag.group(1).strip()
    stripped = re.sub(r"<analysis>.*?</analysis>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return stripped.strip()


# A worker agent cannot see the conversation that spawned it, so a task that
# points back at that conversation is unusable. These phrases are the common
# ways a model hands off understanding instead of doing it.
_LAZY_DELEGATION = (
    "based on your findings",
    "based on the findings",
    "based on your research",
    "based on the research",
    "based on our discussion",
    "as we discussed",
    "as discussed",
    "the bug we discussed",
    "from the above",
    "as mentioned earlier",
    "like before",
)

MIN_DELEGATED_TASK_CHARS = 12


def check_delegated_task(task: str) -> Optional[str]:
    """Return a refusal message when a subagent task cannot stand alone.

    None means the task is acceptable. The message tells the model what to
    fix, because the model reads it as the tool result and tries again.
    """
    text = (task or "").strip()
    lowered = text.lower()
    for phrase in _LAZY_DELEGATION:
        if phrase in lowered:
            return (
                f"Task rejected: it says '{phrase}', but the subagent cannot see "
                "this conversation. Rewrite it so it stands alone: name the files "
                "and line numbers, say exactly what to change or find, and state "
                "what done looks like."
            )
    if len(text) < MIN_DELEGATED_TASK_CHARS:
        return (
            "Task rejected: too short to be self-contained. The subagent starts "
            "with no context, so include the goal, the relevant file paths, and "
            "what done looks like."
        )
    return None
