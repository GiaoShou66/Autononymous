"""Tool handlers, extracted from ``Agent._execute_tool_inner``.

Each function here takes the owning ``Agent`` plus the parsed arguments and
returns the text the model should see. They were previously ``elif name ==
"..."`` branches in one 308-line method; pulling them out means a tool is now
a named, individually testable unit rather than a slice of a conditional.

Handlers stay deliberately thin: they translate arguments, call the underlying
implementation, and phrase the result. Policy (plan mode, approval, path
containment) is *not* here - it runs before dispatch, in
``Agent._execute_tool_inner``, driven by each tool's :class:`ToolDef` metadata.

The agentic technique handlers (``think``, ``run_python``, ...) remain methods
on ``Agent`` because they need the agent's model client and lazily-built
subsystems; ``core.tools_registry`` wires both families into one registry.
"""

from __future__ import annotations

from typing import Any, Dict

import verify
from core.edit_engine import EditRefused
from data_analysis import analyze_dataset
from media import analyze_media, analyze_video, encode_image_base64
from tools import fetch_url, http_request, search_web


def read_file(agent: Any, arguments: Dict[str, Any]) -> str:
    # Agent.read_file_cached answers "unchanged" for a repeat read whose
    # earlier text is still in history, and reads normally otherwise.
    reader = getattr(agent, "read_file_cached", None)
    if reader is not None:
        return reader(arguments["path"])
    return agent.tools.read_file(arguments["path"])


def list_files(agent: Any, arguments: Dict[str, Any]) -> str:
    subdir = arguments.get("subdir")
    files = agent.tools.list_files(subdir=subdir or None)
    if not files:
        return "No files found."
    return "\n".join(str(f.relative_to(agent.tools.project_root)) for f in files)


def list_skill_files(agent: Any, arguments: Dict[str, Any]) -> str:
    if not agent.skills:
        return "No skill registry is configured."
    skill_name = arguments["skill_name"]
    skill = agent.skills.get(skill_name)
    if not skill:
        return f"Unknown skill: {skill_name}"
    files = agent.skills.list_skill_files(skill_name)
    if not files:
        return f"No files found for skill: {skill_name}"
    return "\n".join(str(f.relative_to(skill.root)) for f in files)


def read_skill_file(agent: Any, arguments: Dict[str, Any]) -> str:
    if not agent.skills:
        return "No skill registry is configured."
    return agent.skills.read_skill_file(arguments["skill_name"], arguments["path"])


def _snapshot_bytes(tools: Any, path: str):
    """``(resolved path, current bytes or None)`` taken just before an edit."""
    try:
        target = tools._resolve_path(path)
        return target, (target.read_bytes() if target.exists() else None)
    except Exception:
        return None, None


def _rollback_if_broken(agent: Any, path: str, target: Any, before: Any) -> Any:
    """Undo an edit that broke a file which parsed before it.

    The rule (see verify.parse_regression): an edit may leave an already broken
    file broken, but it may not turn a file that parsed into one that does not.
    Returns the message for the model, or None when the edit stands.
    """
    if target is None or before is None or not getattr(agent, "verify_rollback", True):
        return None
    try:
        after = target.read_bytes()
        problem = verify.parse_regression(
            target, before.decode("utf-8", errors="replace"), after.decode("utf-8", errors="replace")
        )
        if not problem:
            return None
        from core import edit_engine

        edit_engine.atomic_write_bytes(target, before)
    except OSError:
        return None
    tools = agent.tools
    tools.reads.record(target)
    entries = tools.changes.entries
    if entries and entries[-1].path == path:
        entries[-1].undone = True
    tools.changes.record("rollback", path, problem.splitlines()[0])
    return (
        f"Edit rolled back: {path} parsed before your edit and does not after it "
        f"({problem}). The file is unchanged. Fix the new text and try again."
    )


def write_file(agent: Any, arguments: Dict[str, Any]) -> str:
    tools = agent.tools
    target, before = _snapshot_bytes(tools, arguments["path"])
    try:
        tools.write_file(
            arguments["path"], arguments["content"],
            enforce_read=getattr(tools, "read_guard", False),
        )
    except EditRefused as refusal:
        return str(refusal)
    rolled = _rollback_if_broken(agent, arguments["path"], target, before)
    if rolled:
        return rolled
    return f"Successfully wrote file: {arguments['path']}"


_TIER_NOTES = {
    "normalized": " (matched after treating curly quotes, dashes and special spaces as plain ASCII)",
    "lines": " (matched line by line, ignoring trailing whitespace)",
}


def apply_patch(agent: Any, arguments: Dict[str, Any]) -> str:
    tools = agent.tools
    target, before = _snapshot_bytes(tools, arguments["path"])
    try:
        result = tools.edit_file(
            arguments["path"],
            arguments["old_snippet"],
            arguments["new_snippet"],
            replace_all=bool(arguments.get("replace_all")),
            enforce_read=getattr(tools, "read_guard", False),
        )
    except EditRefused as refusal:
        return str(refusal)
    if not result.ok:
        return result.message
    rolled = _rollback_if_broken(agent, arguments["path"], target, before)
    if rolled:
        return rolled
    note = _TIER_NOTES.get(result.tier, "")
    count = f" ({result.count} replacements)" if result.count > 1 else ""
    return f"Successfully patched file: {arguments['path']}{count}{note}"


def delete_file(agent: Any, arguments: Dict[str, Any]) -> str:
    if agent.tools.delete_file(arguments["path"]):
        return f"Successfully deleted file: {arguments['path']}"
    return f"File not found: {arguments['path']}"


def delete_code(agent: Any, arguments: Dict[str, Any]) -> str:
    removed = agent.tools.delete_code(arguments["path"], arguments["snippet"])
    if removed:
        return f"Successfully removed code from: {arguments['path']}"
    return f"Snippet not found in {arguments['path']}. No changes made."


def add_file(agent: Any, arguments: Dict[str, Any]) -> str:
    return f"Successfully created empty file: {agent.tools.add_file(arguments['path'])}"


def create_directory(agent: Any, arguments: Dict[str, Any]) -> str:
    result = agent.tools.create_directory(arguments["path"])
    return f"Successfully created directory: {result}"


def fetch_url_tool(agent: Any, arguments: Dict[str, Any]) -> str:
    return fetch_url(arguments["url"], timeout=int(arguments.get("timeout") or 30))


def search_web_tool(agent: Any, arguments: Dict[str, Any]) -> str:
    return search_web(arguments["query"], max_results=int(arguments.get("max_results") or 5))


def search_codebase(agent: Any, arguments: Dict[str, Any]) -> str:
    index = agent._get_code_index()
    hits = index.search(arguments["query"])
    if not hits:
        return "No matching files found."
    return index.render(hits)


def http_request_tool(agent: Any, arguments: Dict[str, Any]) -> str:
    return http_request(
        arguments.get("method", "GET"),
        arguments["url"],
        headers=arguments.get("headers"),
        params=arguments.get("params"),
        json_body=arguments.get("json_body"),
        data=arguments.get("data"),
        timeout=int(arguments.get("timeout") or 30),
    )


def run_command(agent: Any, arguments: Dict[str, Any]) -> str:
    timeout = arguments.get("timeout")
    return agent.tools.run_command(
        arguments["command"],
        timeout=int(timeout) if isinstance(timeout, (int, float)) and timeout > 0 else None,
        run_in_background=_truthy(arguments.get("run_in_background")),
    )


def _truthy(value: Any) -> bool:
    # Local models sometimes send booleans as strings.
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def command_output(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.command_output(arguments.get("job_id"))


def kill_command(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.kill_command(arguments["job_id"])


def analyze_media_tool(agent: Any, arguments: Dict[str, Any]) -> str:
    return analyze_media(arguments["path"], prompt=arguments.get("prompt", ""))


def describe_image(agent: Any, arguments: Dict[str, Any]) -> str:
    path = arguments["path"]
    prompt = arguments.get("prompt", "Describe this image in detail.")
    try:
        b64_data, mime = encode_image_base64(path)
        description = agent.model.describe_image(
            image_base64=b64_data, prompt=prompt, mime_type=mime
        )
        from media import get_image_info

        metadata = get_image_info(path)
        return f"{metadata}\n\n=== AI Description ===\n{description}"
    except Exception as exc:
        return f"Image analysis error: {exc}"


def analyze_video_tool(agent: Any, arguments: Dict[str, Any]) -> str:
    path = arguments["path"]
    max_frames = int(arguments.get("max_frames") or 8)
    prompt = arguments.get("prompt", "Describe what is happening in this video.")
    try:
        result = analyze_video(path, max_frames=max_frames)
        parts = [
            "=== Video Analysis ===",
            result["metadata"],
            f"\nExtracted {result['frame_count']} key frames.",
        ]
        if result["frames"]:
            try:
                frame_desc = agent.model.describe_images(
                    images_base64=result["frames"], prompt=prompt
                )
                parts.append(f"\n=== Visual Analysis ===\n{frame_desc}")
            except Exception:
                parts.append("\n(Vision model not available for frame analysis)")
        if result["transcript"]:
            parts.append(f"\n{result['transcript']}")
        else:
            parts.append("\n(No audio transcript available)")
        return "\n".join(parts)
    except Exception as exc:
        return f"Video analysis error: {exc}"


def analyze_data(agent: Any, arguments: Dict[str, Any]) -> str:
    chart_path = arguments.get("chart_path")
    resolved_chart = agent.tools._resolve_path(chart_path) if chart_path else None
    return analyze_dataset(
        agent.tools._resolve_path(arguments["path"]),
        chart_path=resolved_chart,
        max_preview_rows=min(max(int(arguments.get("max_preview_rows") or 8), 0), 20),
    )


def read_lines(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.read_lines(
        arguments["path"],
        start_line=int(arguments.get("start_line") or 1),
        end_line=int(arguments.get("end_line") or 100),
    )


def grep_search(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.grep_search(
        arguments["query"],
        subdir=arguments.get("subdir"),
        is_regex=bool(arguments.get("is_regex", False)),
        max_matches=int(arguments.get("max_matches") or 50),
    )


def get_outline(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.get_outline(arguments["path"])


def undo_change(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.undo_last_change(arguments.get("path"))


def git_status(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.git_status()


def git_diff(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.git_diff(
        file_path=arguments.get("path"), staged=bool(arguments.get("staged", False))
    )


def lsp_check(agent: Any, paths: Any = None) -> str:
    """Language-server diagnostics for ``paths`` (default: files changed this session)."""
    from pathlib import Path

    from core import lsp

    tools = agent.tools
    root = Path(tools.project_root)
    if isinstance(paths, str):
        paths = [paths]
    targets = []
    if paths:
        for raw in paths:
            try:
                targets.append(tools._resolve_path(str(raw)))
            except Exception as exc:
                return f"Cannot check {raw}: {exc}"
    else:
        seen = set()
        for entry in tools.changes.entries:
            if entry.action in ("delete_file", "mkdir", "rollback") or entry.path in seen:
                continue
            seen.add(entry.path)
            try:
                targets.append(tools._resolve_path(entry.path))
            except Exception:
                continue
    targets = [t for t in targets if t.is_file()]
    if not targets:
        return "No files to check."
    return lsp.diagnostics_for(root, targets, timeout=float(getattr(agent, "lsp_timeout", 20.0)))


def get_diagnostics(agent: Any, arguments: Dict[str, Any]) -> str:
    return lsp_check(agent, arguments.get("paths"))


def git_commit(agent: Any, arguments: Dict[str, Any]) -> str:
    result = agent.tools.git_commit(
        arguments["message"], add_all=bool(arguments.get("add_all", True))
    )
    # A commit is a milestone: with lsp_diagnostics on, report what the language
    # server thinks of the files changed this session.
    if str(getattr(agent, "lsp_diagnostics", "off")).lower() == "on":
        report = lsp_check(agent)
        if report not in ("No diagnostics.", "No files to check.") and not report.startswith("No language server"):
            result = f"{result}\n\n[Language server diagnostics]\n{report}"
    return result


def validate_syntax(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.tools.validate_syntax(arguments["path"])


def remember(agent: Any, arguments: Dict[str, Any]) -> str:
    if not agent.memory:
        return "Persistent memory is not enabled."
    note = arguments.get("note", "")
    topic = str(arguments.get("topic") or "").strip()
    if topic and getattr(agent.memory, "index_dir", None) is not None:
        saved = agent.memory.add_topic_note(topic, note)
        if saved:
            return f"Remembered under topic {topic!r} ({saved}), linked from the memory index."
        return "Nothing saved (note or topic was empty, or the file could not be written)."
    if agent.memory.add_lesson(note):
        return f"Remembered: {note.strip()}"
    return "Nothing saved (note was empty or already remembered)."


def read_memory(agent: Any, arguments: Dict[str, Any]) -> str:
    memory = agent.memory
    if not memory or getattr(memory, "index_dir", None) is None:
        return "Topic memory is not enabled (memory_index is off or memory is disabled)."
    topic = str(arguments.get("topic") or "").strip()
    if not topic:
        topics = memory.topics()
        return ("Memory topics: " + ", ".join(topics)) if topics else "No memory topics yet."
    text = memory.read_topic(topic)
    if text is None:
        return f"No memory topic {topic!r}. Topics: {', '.join(memory.topics()) or 'none'}."
    return text


def add_task(agent: Any, arguments: Dict[str, Any]) -> str:
    text = (arguments.get("text") or "").strip()
    if not text:
        return "No task text provided."
    task = agent.add_task(text)
    return f"Added task {task['id']}: {task['text']}"


def update_task(agent: Any, arguments: Dict[str, Any]) -> str:
    task_id = int(arguments.get("task_id") or 0)
    status = arguments.get("status", "")
    if agent.update_task(task_id, status):
        return f"Task {task_id} -> {status}"
    return f"Could not update task {task_id} (unknown id or bad status)."


def list_tasks(agent: Any, arguments: Dict[str, Any]) -> str:
    return agent.render_tasks()


def spawn_agent(agent: Any, arguments: Dict[str, Any]) -> str:
    from core.context import check_delegated_task

    task = (arguments.get("task") or "").strip()
    if not task:
        return "No task provided for the subagent."
    # A subagent starts with no memory of this conversation. A task that says
    # "based on your findings" points at context it cannot see, so refuse it
    # here and let the model rewrite it, instead of running a doomed subagent.
    resume_from = str(arguments.get("resume_from") or "").strip()
    refusal = None if resume_from else check_delegated_task(task)
    if refusal:
        return refusal
    background = arguments.get("run_in_background")
    return agent.spawn_subagent(
        task,
        mode=arguments.get("mode"),
        background=True if background is None else bool(background),
        isolation=str(arguments.get("isolation") or "none"),
        resume_from=resume_from,
    )


def search_tools(agent: Any, arguments: Dict[str, Any]) -> str:
    query = str(arguments.get("query") or "").strip()
    if not query:
        return "search_tools needs a query."
    try:
        limit = int(arguments.get("limit") or 8)
    except (TypeError, ValueError):
        limit = 8
    return agent.search_tools(query, limit=max(1, min(limit, 25)))


def load_tools(agent: Any, arguments: Dict[str, Any]) -> str:
    names = arguments.get("names")
    if isinstance(names, str):
        names = [names]
    return agent.load_tools(list(names or []))


def read_skill(agent: Any, arguments: Dict[str, Any]) -> str:
    if not agent.skills:
        return "No skill registry is configured."
    name = str(arguments.get("name") or "").strip()
    skill = agent.skills.get(name)
    if skill is None:
        return f"No skill named {name!r}. Available: {', '.join(agent.skills.names()) or 'none'}."
    return skill.format_for_prompt(max_chars=agent.skill_prompt_chars)


def agent_result(agent: Any, arguments: Dict[str, Any]) -> str:
    run_id = str(arguments.get("id") or "").strip()
    if not run_id:
        return "agent_result needs the subagent id."
    try:
        timeout = float(arguments.get("timeout") or 120)
    except (TypeError, ValueError):
        timeout = 120.0
    return agent.subagents.result(run_id, wait=bool(arguments.get("wait")), timeout=min(timeout, 600))


def apply_agent(agent: Any, arguments: Dict[str, Any]) -> str:
    run_id = str(arguments.get("id") or "").strip()
    if not run_id:
        return "apply_agent needs the subagent id."
    return agent.subagents.apply(
        run_id, agent.tools.project_root, discard=bool(arguments.get("discard"))
    )


def ask_user_question(agent: Any, arguments: Dict[str, Any]) -> str:
    questions = arguments.get("questions") or []
    if not questions:
        return "No questions provided."
    if agent._ask_question_cb is None:
        return (
            "ask_user_question is unavailable in this context (no interactive "
            "terminal, e.g. inside a subagent). Make a reasonable assumption, "
            "state it, and continue."
        )
    return agent._ask_question_cb(questions)


# ---------------------------------------------------------------------------
# Registry data: name -> handler
# ---------------------------------------------------------------------------

HANDLERS = {
    # -- files ---------------------------------------------------------
    "read_file": read_file,
    "list_files": list_files,
    "read_lines": read_lines,
    "get_outline": get_outline,
    "write_file": write_file,
    "apply_patch": apply_patch,
    "delete_file": delete_file,
    "delete_code": delete_code,
    "add_file": add_file,
    "create_directory": create_directory,
    "undo_change": undo_change,
    # -- search --------------------------------------------------------
    "grep_search": grep_search,
    "search_codebase": search_codebase,
    "search_web": search_web_tool,
    "fetch_url": fetch_url_tool,
    "http_request": http_request_tool,
    "validate_syntax": validate_syntax,
    # -- exec ----------------------------------------------------------
    "run_command": run_command,
    "command_output": command_output,
    "kill_command": kill_command,
    # -- media / data --------------------------------------------------
    "analyze_media": analyze_media_tool,
    "describe_image": describe_image,
    "analyze_video": analyze_video_tool,
    "analyze_data": analyze_data,
    # -- git -----------------------------------------------------------
    "git_status": git_status,
    "git_diff": git_diff,
    "git_commit": git_commit,
    # -- state ---------------------------------------------------------
    "remember": remember,
    "read_memory": read_memory,
    "add_task": add_task,
    "update_task": update_task,
    "list_tasks": list_tasks,
    # -- agents --------------------------------------------------------
    "spawn_agent": spawn_agent,
    "get_diagnostics": get_diagnostics,
    "search_tools": search_tools,
    "load_tools": load_tools,
    "read_skill": read_skill,
    "agent_result": agent_result,
    "apply_agent": apply_agent,
    "ask_user_question": ask_user_question,
    # -- skills --------------------------------------------------------
    "list_skill_files": list_skill_files,
    "read_skill_file": read_skill_file,
}


def wrap(agent: Any, handler) -> Any:
    """Bind an ``(agent, args)`` handler to one agent instance."""
    return lambda arguments: handler(agent, arguments)
