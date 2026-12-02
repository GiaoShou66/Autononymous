"""Tool registry: the single source of truth for what a tool *is*.

Two functions, deliberately different shapes:

- :func:`build_tool_registry` returns a :class:`~core.tool_def.ToolRegistry`
  holding full :class:`~core.tool_def.ToolDef` objects. Policy reads metadata
  from here, so nothing has to hard-code tool names any more.
- :func:`create_tool_registry` returns the plain ``{name: callable}`` mapping
  :class:`~core.tool_dispatcher.ToolDispatcher` expects, derived from the same
  definitions. Kept so the dispatcher's contract does not change.

Before this, the registry was a pass-through: every entry called back into
``agent._execute_tool_inner``, so there were two dispatch tables and neither
knew anything about the tools. Now the handlers live in
``core.tool_handlers`` (filesystem, git, media) and on ``Agent`` (agentic
techniques), and the metadata below is what plan mode, approval, and the
concurrency policy consult.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List

from core.tool_def import PermissionDecision, ToolRegistry, build_tool
from core.tool_handlers import HANDLERS, wrap

if TYPE_CHECKING:
    from agent import Agent


# ---------------------------------------------------------------------------
# Metadata table
#
# is_read_only    -> stays available in plan mode; the important safety flag
# is_destructive  -> irreversible (delete/overwrite/send-class); stronger approval
# concurrency     -> two calls may overlap safely
# ---------------------------------------------------------------------------

def http_call_writes(arguments: Dict[str, Any]) -> bool:
    """True unless the request is a GET or HEAD.

    Absent method means GET (that is what ``http_request`` itself defaults
    to). Anything unrecognised - including OPTIONS, a non-string, or a method
    with odd whitespace - counts as a write, so it fails closed.
    """
    method = arguments.get("method")
    if method is None or method == "":
        return False
    if not isinstance(method, str):
        return True
    return method.strip().upper() not in {"GET", "HEAD"}


READ = dict(is_read_only=True, is_concurrency_safe=True)
READ_STATEFUL = dict(is_read_only=True, is_concurrency_safe=False)
WRITE = dict(is_read_only=False, is_concurrency_safe=False)
#: Planned state or bookkeeping - mutates, but no file or process is risked,
#: so gating it behind an approval prompt is pure friction.
QUIET_WRITE = dict(is_read_only=False, is_concurrency_safe=False, approval="never")
DESTRUCTIVE = dict(
    is_read_only=False,
    is_destructive=True,
    is_concurrency_safe=False,
    approval="always",
)

#: Per-tool metadata, keyed by primary name.
TOOL_META: Dict[str, Dict[str, Any]] = {
    # -- files: reads ---------------------------------------------------
    "read_file": dict(READ, search_hint="open and read a file's contents"),
    "list_files": dict(READ, search_hint="list directory entries"),
    "read_lines": dict(READ, search_hint="read a line range of a file"),
    "get_outline": dict(READ, search_hint="structural outline of a source file"),
    # -- files: writes --------------------------------------------------
    "write_file": dict(WRITE, search_hint="create or overwrite a file"),
    "apply_patch": dict(WRITE, search_hint="replace an exact snippet in a file"),
    "add_file": dict(WRITE, search_hint="create an empty file"),
    "create_directory": dict(WRITE, search_hint="make a directory"),
    "undo_change": dict(WRITE, search_hint="revert the last tracked change"),
    # -- files: irreversible --------------------------------------------
    "delete_file": dict(DESTRUCTIVE, search_hint="delete a file permanently"),
    "delete_code": dict(DESTRUCTIVE, search_hint="remove a code snippet permanently"),
    # -- search ---------------------------------------------------------
    "grep_search": dict(READ, search_hint="regex search across project files"),
    "search_codebase": dict(READ, search_hint="semantic search over the codebase index"),
    "search_web": dict(READ, search_hint="keyword search the public web"),
    "fetch_url": dict(READ, search_hint="download one URL"),
    "http_request": dict(
        READ_STATEFUL,
        search_hint="send a raw HTTP request",
        write_when=http_call_writes,
    ),
    "validate_syntax": dict(READ, search_hint="syntax-check a source file"),
    # -- execution ------------------------------------------------------
    "run_command": dict(DESTRUCTIVE, search_hint="run a shell command"),
    # Reading a job's buffered output touches nothing; stopping one only ends
    # a process the agent itself started.
    "command_output": dict(READ_STATEFUL, search_hint="read a background command's output"),
    "kill_command": dict(QUIET_WRITE, search_hint="stop a background command"),
    # -- media / data ---------------------------------------------------
    "analyze_media": dict(READ_STATEFUL, search_hint="describe an image or audio file"),
    "describe_image": dict(READ_STATEFUL, search_hint="vision description of an image"),
    "analyze_video": dict(READ_STATEFUL, search_hint="extract frames and describe a video"),
    "analyze_data": dict(READ_STATEFUL, search_hint="profile a dataset and chart it"),
    # -- git ------------------------------------------------------------
    "git_status": dict(READ, search_hint="working tree status"),
    "git_diff": dict(READ, search_hint="show uncommitted changes"),
    "git_commit": dict(WRITE, search_hint="commit staged changes"),
    # -- state ----------------------------------------------------------
    "remember": dict(QUIET_WRITE, search_hint="save a durable lesson to memory"),
    "read_memory": dict(READ, search_hint="open a memory topic file from the index"),
    # The task list is how a plan is recorded, so plan mode must allow writing
    # to it - its own refusal message tells the model to use add_task.
    "add_task": dict(
        QUIET_WRITE, allowed_in_plan_mode=True, search_hint="add an item to the task list"
    ),
    "update_task": dict(
        QUIET_WRITE, allowed_in_plan_mode=True, search_hint="change a task's status"
    ),
    "list_tasks": dict(READ, search_hint="show the current task list"),
    # -- agents ---------------------------------------------------------
    "spawn_agent": dict(
        WRITE, search_hint="delegate a task to a subagent, in the background or a git worktree"
    ),
    "get_diagnostics": dict(READ, search_hint="type errors lint language server pyright"),
    "search_tools": dict(READ, search_hint="find tools by what they do"),
    "load_tools": dict(
        QUIET_WRITE, allowed_in_plan_mode=True, search_hint="make found tools callable"
    ),
    "read_skill": dict(READ, search_hint="read a skill's full instructions"),
    "agent_result": dict(READ, search_hint="get or wait for a background subagent's answer"),
    "apply_agent": dict(
        WRITE, search_hint="merge a worktree subagent's changes into the project, or discard them"
    ),
    "ask_user_question": dict(
        READ_STATEFUL,
        requires_user_interaction=True,
        search_hint="ask the user to choose between options",
    ),
    # -- skills ---------------------------------------------------------
    "list_skill_files": dict(READ, search_hint="list files bundled with a skill"),
    "read_skill_file": dict(READ, search_hint="read a file bundled with a skill"),
    # -- agentic techniques ---------------------------------------------
    # `think` is not read-only: react can dispatch any tool, including writers.
    "think": dict(WRITE, search_hint="explicit reasoning or search strategy"),
    # Arbitrary code, like run_command: asks every time, in every mode.
    "run_python": dict(DESTRUCTIVE, search_hint="execute Python in a persistent REPL"),
    "web_research": dict(READ_STATEFUL, search_hint="search then extract ranked passages"),
    "recall": dict(READ, search_hint="search long-term memory by relevance"),
    "run_sop": dict(WRITE, search_hint="run an ordered procedure with validation"),
    "orchestrate": dict(WRITE, search_hint="split a goal across worker agents"),
    "computer_use": dict(DESTRUCTIVE, search_hint="drive the desktop GUI"),
    "graph_recall": dict(READ, search_hint="query the project knowledge graph"),
    "self_improve": dict(WRITE, search_hint="generate and verify practice tasks"),
    "export_training_data": dict(WRITE, search_hint="export SFT or DPO training rows"),
}

#: Agentic technique tools whose handler is a method on ``Agent``.
AGENTIC_METHODS: Dict[str, str] = {
    "think": "_tool_think",
    "run_python": "_tool_run_python",
    "web_research": "_tool_web_research",
    "recall": "_tool_recall",
    "run_sop": "_tool_run_sop",
    "orchestrate": "_tool_orchestrate",
    "computer_use": "_tool_computer_use",
    "graph_recall": "_tool_graph_recall",
    "self_improve": "_tool_self_improve",
    "export_training_data": "_tool_export_training_data",
}

#: Tools whose ``path`` argument must stay inside the project.
PATH_TOOLS = {
    "read_file",
    "read_lines",
    "get_outline",
    "write_file",
    "apply_patch",
    "delete_file",
    "delete_code",
    "add_file",
    "create_directory",
    "validate_syntax",
    "analyze_media",
    "describe_image",
    "analyze_video",
    "analyze_data",
}


def _path_permission(
    project_root: Any, restrict: bool = True
) -> Callable[[Dict[str, Any]], PermissionDecision]:
    """Containment check for tools that take a ``path`` argument.

    A missing path returns ``passthrough`` rather than allow, so a malformed
    call still reaches the global policy instead of being silently approved.

    ``restrict=False`` returns a check that never denies. This layer used to
    deny unconditionally, which made ``restrict_to_project`` a lie: an operator
    who set it false in config got the flag honoured by two of the three
    containment layers and overridden by this one, so the setting had no
    observable effect at all.
    """
    from pathlib import Path

    root = Path(project_root)

    def check(arguments: Dict[str, Any]) -> PermissionDecision:
        raw = arguments.get("path")
        if not raw:
            return PermissionDecision.defer()
        if not restrict:
            return PermissionDecision.defer()
        try:
            target = Path(raw)
            if not target.is_absolute():
                target = root / target
            target.resolve().relative_to(root.resolve())
        except (ValueError, OSError):
            return PermissionDecision.deny(f"Path '{raw}' is outside the project root")
        return PermissionDecision.defer()

    return check


def build_tool_registry(agent: "Agent") -> ToolRegistry:
    """Assemble every tool the agent can call, with its metadata attached."""
    registry = ToolRegistry()
    project_root = getattr(getattr(agent, "tools", None), "project_root", ".")
    # Read the flag off the agent so the per-tool check obeys the same setting
    # as the two other containment layers instead of always denying.
    restrict = getattr(agent, "restrict_to_project", True)

    for name, handler in HANDLERS.items():
        meta = dict(TOOL_META.get(name, {}))
        if name in PATH_TOOLS:
            meta.setdefault(
                "check_permissions", _path_permission(project_root, restrict)
            )
        registry.add(build_tool(name, wrap(agent, handler), **meta))

    for name, method_name in AGENTIC_METHODS.items():
        method = getattr(agent, method_name, None)
        if method is None:  # pragma: no cover - defensive
            continue
        registry.add(build_tool(name, method, **TOOL_META.get(name, {})))

    return registry


def create_tool_registry(agent: "Agent") -> Dict[str, Callable]:
    """Plain ``{name: callable}`` view for :class:`ToolDispatcher`.

    Entries route back through ``agent._execute_tool_inner`` rather than
    straight to the handler. That is deliberate: policy (plan mode, approval,
    path containment) lives there, and a dispatcher entry bound directly to a
    handler would run the tool while silently skipping every gate.

    The dispatcher calls ``tool_func(**ctx.arguments)``, so these adapters take
    keywords and re-pack them as the single positional dict handlers expect.
    """
    registry = getattr(agent, "tool_registry", None) or build_tool_registry(agent)

    def bind(tool_name: str) -> Callable:
        def call(**kwargs: Any) -> Any:
            return agent._execute_tool_inner(tool_name, kwargs)

        return call

    table: Dict[str, Callable] = {}
    for tool in registry.all():
        for name in [tool.name, *tool.aliases]:
            table[name] = bind(tool.name)
    return table


def list_tool_names(agent: "Agent") -> List[str]:
    registry = getattr(agent, "tool_registry", None) or build_tool_registry(agent)
    return registry.names()
