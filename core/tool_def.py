"""Tool definition layer: metadata + fail-closed defaults.

A tool in this project used to be an ``elif name == "..."`` branch inside
``Agent._execute_tool_inner``. That made several things impossible:

- parallel execution, because nothing declared a tool safe to run concurrently
- a real plan mode, because "mutating" was a hard-coded name set
- permissions sharper than "is this name in the set", because a tool could not
  describe what it touches
- per-tool UI treatment, because a tool could not say it was a read or a search

:class:`ToolDef` fixes that by making each tool a value that carries its own
metadata, and :func:`build_tool` fills in defaults that fail closed - a tool
that forgets to declare itself read-only is treated as a writer, one that
forgets to declare itself concurrency-safe is serialised, and so on. The
defaults are the safe answer for every question, so an incomplete tool is
merely slow, never dangerous.

Permission decisions are three-state rather than a bool, following the shape
that makes composable policy possible:

- ``allow`` - run it, optionally with rewritten input
- ``deny``  - refuse, with a reason the model can read and act on
- ``passthrough`` - "not my call", defer to the next checker in the chain

The third state is what lets a per-tool check and a project-wide check coexist
without either having to know about the other: a tool that has no opinion
returns ``passthrough`` and the broader policy decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

# A handler takes the parsed tool arguments and returns text for the model.
Handler = Callable[[Dict[str, Any]], str]


# ---------------------------------------------------------------------------
# Permission decisions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PermissionDecision:
    """Outcome of one permission check.

    ``behavior`` is ``"allow"``, ``"deny"``, or ``"passthrough"``.
    ``updated_input`` lets a checker rewrite arguments (e.g. normalise a path
    before it reaches the handler) instead of merely refusing.
    """

    behavior: str
    message: str = ""
    updated_input: Optional[Dict[str, Any]] = None

    @property
    def allowed(self) -> bool:
        return self.behavior == "allow"

    @property
    def denied(self) -> bool:
        return self.behavior == "deny"

    @property
    def passthrough(self) -> bool:
        return self.behavior == "passthrough"

    @classmethod
    def allow(cls, updated_input: Optional[Dict[str, Any]] = None) -> "PermissionDecision":
        return cls("allow", "", updated_input)

    @classmethod
    def deny(cls, message: str) -> "PermissionDecision":
        return cls("deny", message)

    @classmethod
    def defer(cls, message: str = "") -> "PermissionDecision":
        return cls("passthrough", message)


def resolve_permissions(
    decisions: Sequence[PermissionDecision],
) -> PermissionDecision:
    """Fold a chain of decisions: first ``deny`` wins, then first ``allow``.

    ``passthrough`` entries abstain. If everything abstains the result is
    ``passthrough``, and the caller decides - which is why callers should end
    their chain with a policy that has an opinion.
    """
    for decision in decisions:
        if decision.denied:
            return decision
    for decision in decisions:
        if decision.allowed:
            return decision
    return PermissionDecision.defer()


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------


@dataclass
class ToolDef:
    """One tool: its handler, schema, and the metadata policy reads.

    Metadata fields exist so that callers never have to hard-code tool names:

    - ``is_read_only`` gates plan mode. A read-only tool stays available while
      planning; anything else is refused.
    - ``is_destructive`` marks irreversible operations (delete, overwrite,
      send) so approval prompts can be stronger for those than for a plain
      write.
    - ``is_concurrency_safe`` says whether two calls may overlap. Defaults to
      False: a tool that has not thought about it gets serialised.
    - ``interrupt_behavior`` says what happens when the user sends a new
      message mid-call: ``"cancel"`` drops the tool, ``"block"`` waits.
    - ``search_hint`` is a short phrase used to match the tool by keyword when
      the model is choosing between similar tools.
    """

    name: str
    handler: Handler
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)
    aliases: List[str] = field(default_factory=list)

    is_read_only: bool = False
    is_destructive: bool = False
    is_concurrency_safe: bool = False
    interrupt_behavior: str = "block"
    requires_user_interaction: bool = False
    search_hint: str = ""
    #: When the user must confirm this call.
    #:
    #: - ``"never"``    - no prompt (planned state, memory notes, ...)
    #: - ``"mutating"`` - prompt only when ``require_approval`` is on; the
    #:                    tier for ordinary file/exec changes
    #: - ``"always"``   - prompt every time, regardless of settings
    #:
    #: ``build_tool`` derives ``"always"`` from ``is_destructive`` when the
    #: caller does not say otherwise, so an irreversible tool cannot
    #: accidentally land in the no-prompt tier.
    approval: str = "mutating"

    #: Whether plan mode allows this tool. ``None`` derives the answer from
    #: ``is_read_only``, which is right for almost everything: planning may
    #: read but not change the workspace.
    #:
    #: The exception is the task list itself. Plan mode's own refusal message
    #: tells the model to record its plan with ``add_task``, so blocking that
    #: tool would make plan mode unusable - it would refuse a write and then
    #: refuse the very tool it recommended instead.
    allowed_in_plan_mode: Optional[bool] = None

    # Optional per-tool permission hook, consulted before the global policy.
    check_permissions: Optional[Callable[[Dict[str, Any]], PermissionDecision]] = None

    #: Per-call write classification for a tool that is read-only for some
    #: arguments and a writer for others (``http_request``: GET reads, POST
    #: writes). Receives the call's arguments and returns True when THIS call
    #: writes. A tool-level ``is_read_only=True`` alone cannot express that, and
    #: used to let POST/DELETE run in plan mode.
    write_when: Optional[Callable[[Dict[str, Any]], bool]] = None

    def matches(self, name: str) -> bool:
        return name == self.name or name in self.aliases

    def is_write_call(self, arguments: Optional[Dict[str, Any]] = None) -> bool:
        """Whether this particular call changes something."""
        if not self.is_read_only:
            return True
        if self.write_when is None:
            return False
        try:
            return bool(self.write_when(arguments or {}))
        except Exception:
            # A classifier that cannot decide must not wave the call through.
            return True

    def plan_mode_allows(self, arguments: Optional[Dict[str, Any]] = None) -> bool:
        """Whether plan mode may run this tool (this call, when arguments given)."""
        if self.allowed_in_plan_mode is not None:
            return self.allowed_in_plan_mode
        if arguments is not None and self.write_when is not None:
            return not self.is_write_call(arguments)
        return self.is_read_only

    def permission(self, arguments: Dict[str, Any]) -> PermissionDecision:
        """This tool's own opinion; ``passthrough`` when it has none."""
        if self.check_permissions is None:
            return PermissionDecision.defer()
        return self.check_permissions(arguments)

    def describe(self) -> str:
        flags = []
        if self.is_read_only:
            flags.append("read-only")
        if self.is_destructive:
            flags.append("destructive")
        if self.is_concurrency_safe:
            flags.append("concurrent")
        suffix = f" [{', '.join(flags)}]" if flags else ""
        return f"{self.name}{suffix}: {self.description}".strip()


# Defaults applied by build_tool(). Every value is the safe answer, so a tool
# that declares nothing is serialised, treated as a writer, and not
# destructive-by-default (which would spam approval prompts for ordinary
# writes nobody flagged).
TOOL_DEFAULTS: Dict[str, Any] = {
    "description": "",
    "input_schema": {},
    "aliases": [],
    "is_read_only": False,
    "is_destructive": False,
    "is_concurrency_safe": False,
    "interrupt_behavior": "block",
    "requires_user_interaction": False,
    "search_hint": "",
    "check_permissions": None,
    "write_when": None,
    "approval": "mutating",
    "allowed_in_plan_mode": None,
}

APPROVAL_TIERS = ("never", "mutating", "always")


def build_tool(
    name: str,
    handler: Handler,
    **kwargs: Any,
) -> ToolDef:
    """Build a :class:`ToolDef`, filling unset fields from :data:`TOOL_DEFAULTS`.

    Unknown keyword arguments raise rather than being silently dropped, so a
    typo in a tool declaration fails at import time instead of quietly
    disabling the metadata the caller meant to set.
    """
    unknown = set(kwargs) - set(TOOL_DEFAULTS)
    if unknown:
        raise TypeError(
            f"build_tool('{name}') got unknown field(s): {', '.join(sorted(unknown))}"
        )
    fields: Dict[str, Any] = dict(TOOL_DEFAULTS)
    fields.update(kwargs)
    if not name:
        raise ValueError("build_tool needs a non-empty name")
    if not callable(handler):
        raise TypeError(f"build_tool('{name}') handler must be callable")

    tier = fields["approval"]
    if tier not in APPROVAL_TIERS:
        raise ValueError(
            f"build_tool('{name}') approval must be one of "
            f"{', '.join(APPROVAL_TIERS)}; got '{tier}'"
        )
    # A destructive tool must not sit in a tier that can skip the prompt.
    if fields["is_destructive"] and "approval" not in kwargs:
        fields["approval"] = "always"

    return ToolDef(name=name, handler=handler, **fields)


# ---------------------------------------------------------------------------
# A registry that resolves names and aliases
# ---------------------------------------------------------------------------


class ToolRegistry:
    """Name -> :class:`ToolDef`, with alias resolution and metadata queries.

    ``add`` refuses duplicates so a typo cannot silently shadow a real tool;
    the error names both, since a shadowed tool is otherwise invisible.
    """

    def __init__(self, tools: Optional[Sequence[ToolDef]] = None) -> None:
        self._by_name: Dict[str, ToolDef] = {}
        self._primary: List[ToolDef] = []
        for tool in tools or ():
            self.add(tool)

    def add(self, tool: ToolDef) -> ToolDef:
        names = [tool.name, *tool.aliases]
        for candidate in names:
            existing = self._by_name.get(candidate)
            if existing is not None and existing is not tool:
                raise ValueError(
                    f"Tool name '{candidate}' already registered by "
                    f"'{existing.name}'; '{tool.name}' would shadow it"
                )
        for candidate in names:
            self._by_name[candidate] = tool
        self._primary.append(tool)
        return tool

    def get(self, name: str) -> Optional[ToolDef]:
        return self._by_name.get(name)

    def require(self, name: str) -> ToolDef:
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"No tool registered as '{name}'")
        return tool

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __len__(self) -> int:
        return len(self._primary)

    def names(self) -> List[str]:
        """Primary names only (no aliases), in registration order."""
        return [tool.name for tool in self._primary]

    def all(self) -> List[ToolDef]:
        return list(self._primary)

    # -- metadata queries used by policy ---------------------------------

    def is_read_only(self, name: str) -> bool:
        tool = self.get(name)
        return bool(tool and tool.is_read_only)

    def is_destructive(self, name: str) -> bool:
        tool = self.get(name)
        return bool(tool and tool.is_destructive)

    def is_concurrency_safe(self, name: str) -> bool:
        tool = self.get(name)
        return bool(tool and tool.is_concurrency_safe)

    def mutating_names(self) -> List[str]:
        """Every registered tool that is not read-only."""
        return [tool.name for tool in self._primary if not tool.is_read_only]

    def describe_all(self) -> str:
        return "\n".join(tool.describe() for tool in self._primary)
