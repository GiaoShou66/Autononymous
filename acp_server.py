"""ACP server: run this agent inside an editor (Zed, JetBrains, Neovim, Emacs).

The Agent Client Protocol (https://agentclientprotocol.com, v1) is JSON-RPC 2.0
over stdio, one JSON message per line. The editor starts this script, sends
prompts, and renders what comes back: streamed text, tool calls with diffs,
permission prompts, the task plan and the permission mode picker.

    python acp_server.py                  # editors pass the project as `cwd`
    python acp_server.py --log acp.log    # also log the traffic to a file

Threads:
- main thread: runs agent turns (session/new, session/load, session/prompt),
  one at a time. Cancel works like Esc in the CLI: it interrupts this thread.
- reader thread: reads stdin, answers quick requests (initialize,
  session/set_mode, session/cancel) and hands replies to our own requests
  (session/request_permission) back to whoever is waiting.

stdout belongs to the protocol. main() moves the real stdout aside and points
fd 1 at stderr, so a stray print() - ours, a library's or a child process's -
cannot corrupt the stream.
"""

from __future__ import annotations

import _thread
import argparse
import itertools
import json
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional
from urllib.parse import unquote, urlparse

PROTOCOL_VERSION = 1
AGENT_INFO = {"name": "ai-agent", "title": "AI Agent", "version": "0.1.0"}

# Same ids as config.PERMISSION_MODES, so /config, Shift+Tab and the editor's
# mode picker all mean the same thing.
MODES = [
    {
        "id": "default",
        "name": "Ask",
        "description": "Ask before every file change and command",
    },
    {
        "id": "accept-edits",
        "name": "Accept edits",
        "description": "Edit files without asking; still ask before shell commands, Python and deletes",
    },
    {
        "id": "plan",
        "name": "Plan",
        "description": "Read and plan only; no changes",
    },
]
MODE_IDS = {mode["id"] for mode in MODES}

BUILTIN_COMMANDS = [
    {"name": "clear", "description": "Clear the conversation (keeps memory and tasks)"},
    {"name": "compact", "description": "Compress older turns into persistent memory"},
    {
        "name": "model",
        "description": "Show or switch the model",
        "input": {"hint": "model name (empty to show the current one)"},
    },
    {"name": "tasks", "description": "Show the task list"},
]
CUSTOM_COMMANDS_DIR = ".commands"

# ACP tool kinds pick the icon the editor shows next to a tool call.
TOOL_KINDS = {
    "read_file": "read",
    "read_lines": "read",
    "get_outline": "read",
    "list_files": "read",
    "list_skill_files": "read",
    "read_skill_file": "read",
    "git_status": "read",
    "git_diff": "read",
    "list_tasks": "read",
    "command_output": "read",
    "recall": "read",
    "graph_recall": "read",
    "write_file": "edit",
    "add_file": "edit",
    "apply_patch": "edit",
    "delete_code": "edit",
    "create_directory": "edit",
    "undo_change": "edit",
    "delete_file": "delete",
    "grep_search": "search",
    "search_codebase": "search",
    "run_command": "execute",
    "run_python": "execute",
    "kill_command": "execute",
    "git_commit": "execute",
    "validate_syntax": "execute",
    "search_web": "fetch",
    "fetch_url": "fetch",
    "http_request": "fetch",
    "web_research": "fetch",
    "think": "think",
}
TOOL_VERBS = {
    "read": "Read",
    "edit": "Edit",
    "delete": "Delete",
    "search": "Search",
    "execute": "Run",
    "fetch": "Fetch",
}
TASK_TOOLS = {"add_task", "update_task", "list_tasks"}
PLAN_STATUS = {"pending": "pending", "in_progress": "in_progress", "done": "completed"}
FAILED_PREFIXES = ("Blocked", "Error", "Change rejected", "Unknown tool", "Permission denied", "Cancelled")
MAX_TOOL_OUTPUT = 4000
MAX_INLINE_FILE = 100_000
# Tool calls still running on worker threads when a turn ends get this long
# to finish before they are reported as failed and their late updates dropped.
DRAIN_SECONDS = 3.0
SESSION_START_CONTEXT = "[SessionStart hook context]"

# JSON-RPC error codes.
PARSE_ERROR = -32700
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
NOT_FOUND = -32002


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _log(message: str) -> None:
    sys.stderr.write(f"[acp] {message}\n")
    sys.stderr.flush()


# --------------------------------------------------------------- conversions


def _uri_to_path(uri: str) -> Optional[Path]:
    parsed = urlparse(uri)
    if parsed.scheme not in ("", "file"):
        return None
    if parsed.netloc and parsed.netloc != "localhost":
        return None  # file://host/share: a network path
    raw = unquote(parsed.path if parsed.scheme else uri)
    # file:///C:/x arrives as "/C:/x" on Windows.
    if len(raw) > 2 and raw[0] == "/" and raw[2] == ":":
        raw = raw[1:]
    # UNC paths (\\host\share, //host/share) would make Windows contact that
    # host and offer the user's credentials; never open them.
    if raw.startswith(("\\\\", "//")):
        return None
    return Path(raw)


def _read_small_text(path: Optional[Path]) -> Optional[str]:
    """The file's text if it is a regular file of at most MAX_INLINE_FILE bytes."""
    if path is None:
        return None
    try:
        if not path.is_file() or path.stat().st_size > MAX_INLINE_FILE:
            return None
        with path.open("rb") as handle:
            data = handle.read(MAX_INLINE_FILE + 1)
    except (OSError, ValueError):
        return None
    if len(data) > MAX_INLINE_FILE:  # grew after stat
        return None
    return data.decode("utf-8", errors="replace")


def _fenced(label: str, text: str) -> str:
    return f"[File: {label}]\n```\n{text}\n```"


def prompt_to_text(blocks: List[Dict[str, Any]]) -> str:
    """Flatten ACP prompt content blocks into one user message."""
    parts: List[str] = []
    for block in blocks or []:
        kind = block.get("type")
        if kind == "text":
            parts.append(str(block.get("text", "")))
        elif kind == "resource":
            resource = block.get("resource") or {}
            uri = str(resource.get("uri", ""))
            if "text" in resource:
                parts.append(_fenced(uri, str(resource["text"])))
            else:
                parts.append(f"[Attached binary resource: {uri}]")
        elif kind == "resource_link":
            uri = str(block.get("uri", ""))
            path = _uri_to_path(uri)
            text = _read_small_text(path)
            if text is not None:
                parts.append(_fenced(str(path), text))
            else:
                parts.append(f"[Referenced file: {path or uri}]")
        elif kind in ("image", "audio"):
            parts.append(f"[{kind} attachment not supported by this agent]")
    return "\n\n".join(part for part in parts if part)


def mcp_servers_from_acp(servers: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Map ACP McpServer entries to config.yaml's mcp_servers format."""
    out: Dict[str, Dict[str, Any]] = {}
    for server in servers or []:
        name = str(server.get("name") or "").strip()
        if not name:
            continue
        kind = server.get("type")
        if kind in ("http", "sse"):
            headers = {h["name"]: h.get("value", "") for h in server.get("headers") or [] if "name" in h}
            out[name] = {
                "url": server.get("url"),
                "headers": headers,
                "transport": "sse" if kind == "sse" else "streamable_http",
            }
        elif server.get("command"):
            env = {e["name"]: e.get("value", "") for e in server.get("env") or [] if "name" in e}
            out[name] = {
                "command": server["command"],
                "args": list(server.get("args") or []),
                "env": env,
            }
    return out


def tool_kind(name: str) -> str:
    return TOOL_KINDS.get(name, "other")


def _main_argument(arguments: Dict[str, Any]) -> str:
    for key in ("command", "path", "file_path", "pattern", "query", "url", "task", "text"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().splitlines()[0]
    return ""


def tool_title(name: str, arguments: Dict[str, Any]) -> str:
    verb = TOOL_VERBS.get(tool_kind(name))
    detail = _main_argument(arguments)
    if verb is None:
        title = f"{name} {detail}".strip()
    else:
        title = f"{verb} {detail}" if detail else f"{verb} ({name})"
    return title if len(title) <= 100 else title[:97] + "..."


def tool_locations(arguments: Dict[str, Any], root: Path) -> List[Dict[str, Any]]:
    for key in ("path", "file_path", "file"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            path = Path(value)
            if not path.is_absolute():
                path = root / path
            location: Dict[str, Any] = {"path": str(path.resolve())}
            line = arguments.get("start_line") or arguments.get("line")
            if isinstance(line, int) and line > 0:
                location["line"] = line
            return [location]
    return []


def plan_entries(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "content": str(task.get("text", "")),
            "priority": "medium",
            "status": PLAN_STATUS.get(str(task.get("status")), "pending"),
        }
        for task in tasks
    ]


def _text_block(text: str) -> Dict[str, Any]:
    return {"type": "text", "text": text}


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def load_custom_commands(root: Path) -> Dict[str, str]:
    commands: Dict[str, str] = {}
    folder = root / CUSTOM_COMMANDS_DIR
    if folder.is_dir():
        for path in sorted(folder.glob("*.md")):
            try:
                commands[path.stem.lower()] = path.read_text(encoding="utf-8")
            except OSError:
                continue
    return commands


# ------------------------------------------------------------------- session


@dataclass
class Session:
    id: str
    agent: Any
    cwd: Path
    title: str = "New chat"
    always_allow: set = field(default_factory=set)
    custom_commands: Dict[str, str] = field(default_factory=dict)
    store: Any = None
    # Turn bookkeeping, guarded by AcpServer._turn_lock. Each session/prompt
    # gets a new generation; a cancel marks the generation it stopped.
    turn_gen: int = 0
    cancelled_gen: int = -1
    queued_prompts: int = 0
    cancel_queued: bool = False
    # Tool calls in flight (call id -> generation) and ones whose turn already
    # ended; guarded by `cond`, which a turn waits on before it replies.
    inflight: Dict[str, int] = field(default_factory=dict)
    abandoned: set = field(default_factory=set)
    cond: threading.Condition = field(default_factory=threading.Condition)

    @property
    def cancelled(self) -> bool:
        return self.cancelled_gen == self.turn_gen

    @property
    def mode(self) -> str:
        if getattr(self.agent, "plan_mode", False):
            return "plan"
        return "default" if getattr(self.agent, "require_approval", False) else "accept-edits"

    def set_mode(self, mode_id: str) -> None:
        self.agent.plan_mode = mode_id == "plan"
        self.agent.require_approval = mode_id == "default"

    def mode_state(self) -> Dict[str, Any]:
        return {"currentModeId": self.mode, "availableModes": MODES}

    def save(self) -> None:
        if self.store is None:
            return
        model = getattr(self.agent, "model", None)
        try:
            self.store.save(
                self.id,
                self.agent.history,
                getattr(self.agent, "mode", ""),
                tasks=list(getattr(self.agent, "tasks", []) or []),
                title=self.title,
                plan_mode=bool(getattr(self.agent, "plan_mode", False)),
                require_approval=bool(getattr(self.agent, "require_approval", False)),
                model_name=str(getattr(model, "model_name", "") or ""),
            )
        except Exception as exc:  # saving must never break a turn
            _log(f"could not save session {self.id}: {exc}")


def build_agent(cwd: Path, mcp_servers: Dict[str, Dict[str, Any]]) -> Any:
    """Build an Agent for `cwd` the way cli.py does, plus the editor's MCP servers."""
    from agent import Agent
    from config import load_config, resolve_config_path
    from core.trust import load_project_settings
    from hooks import HookManager
    from mcp_client import MCPClientManager
    from memory import AgentMemory
    from models import ModelClient
    from skills import SkillRegistry
    from tools import ProjectTools

    # Resolve session-local paths explicitly. The daemon/ACP process can host
    # sessions for multiple roots, so changing its process-wide cwd is unsafe.
    # Always this install's config (resolve_config_path: $AI_AGENT_CONFIG, a
    # source checkout's config.yaml, else ~/.autononymous), never one that
    # happens to sit in the opened project: the editor opens projects without
    # asking, and a project's config could start arbitrary MCP commands.
    config_path = resolve_config_path()
    cfg = load_config(config_path=config_path, project_root=cwd)
    if cfg.daemon_connect:
        # The session lives in the daemon; the editor's MCP servers are not
        # forwarded (the daemon starts its own from config.yaml).
        from core.remote import RemoteAgent

        return RemoteAgent.connect(cwd)
    servers = dict(cfg.mcp_servers)
    servers.update(mcp_servers)
    for server_config in servers.values():
        if not isinstance(server_config, dict):
            continue
        configured_cwd = server_config.get("cwd")
        if configured_cwd:
            candidate = Path(configured_cwd).expanduser()
            server_config["cwd"] = str((cwd / candidate).resolve() if not candidate.is_absolute() else candidate.resolve())
        else:
            server_config["cwd"] = str(cwd.resolve())
    tools = ProjectTools(
        project_root=cfg.project_root,
        command_timeout=cfg.command_timeout,
        include_ignored_files=cfg.include_ignored_files,
        restrict_to_project=cfg.restrict_to_project,
    )
    model_client = ModelClient(
        model_name=cfg.model_name,
        timeout=cfg.request_timeout,
        reasoning=cfg.reasoning_enabled,
        routing_mode=cfg.routing_mode,
        fast_model=cfg.fast_model,
        reasoning_model=cfg.reasoning_model,
        context_window_override=cfg.context_window,
    )
    model_client.ensure_installed()  # config may name a deleted Ollama model
    memory_path = cfg.memory_path or (cfg.project_root / ".agent_memory.json")
    # The editor opens projects without asking, so a project's hooks must not
    # run until the user trusts the folder. Declined hooks are kept on the agent
    # and offered once at the first prompt (AcpServer._offer_trust).
    settings = load_project_settings(cfg.project_root)
    agent = Agent(
        model=model_client,
        tools=tools,
        skills=SkillRegistry(cfg.skills_root),
        mode=cfg.mode,
        max_context_turns=cfg.max_context_turns,
        max_iterations=cfg.max_iterations,
        restrict_to_project=cfg.restrict_to_project,
        max_auto_skills=cfg.max_auto_skills,
        skill_prompt_chars=cfg.skill_prompt_chars,
        mcp=MCPClientManager(servers, timeout=cfg.request_timeout),
        memory=AgentMemory.load(memory_path, max_lessons=cfg.memory_max_lessons),
        compact_threshold=cfg.compact_threshold,
        loop_detection=cfg.loop_detection,
        subagent_max_concurrent=cfg.subagent_max_concurrent,
        verify_rollback=cfg.verify_rollback,
        lsp_diagnostics=cfg.lsp_diagnostics,
        sandbox_mode=cfg.sandbox_mode,
        lsp_timeout=cfg.lsp_timeout,
        tool_discovery=cfg.tool_discovery,
        tool_discovery_threshold=cfg.tool_discovery_threshold,
        skill_budget_tokens=cfg.skill_budget_tokens,
        skill_budget_percent=cfg.skill_budget_percent,
        subagent_max_depth=cfg.subagent_max_depth,
        loop_tool_repeat=cfg.loop_tool_repeat,
        loop_llm_check=cfg.loop_llm_check,
        loop_check_model=cfg.loop_check_model,
        project_instructions=_project_instructions(cfg.project_root),
        hooks=HookManager(settings["hooks"], cfg.project_root),
    )
    agent.plan_mode = cfg.permission_mode == "plan"
    agent.require_approval = cfg.permission_mode == "default"
    agent.auto_use_skills = cfg.auto_use_skills
    agent.untrusted_project_hooks = settings.get("untrusted_hooks") or None
    return agent


def _project_instructions(root: Path) -> str:
    try:
        from cli import _load_project_instructions
    except Exception:
        return ""
    return _load_project_instructions(root)


def _session_store(cwd: Path) -> Any:
    from sessions import SessionStore

    return SessionStore(cwd / ".agent_sessions")


# -------------------------------------------------------------------- server


class AcpServer:
    def __init__(
        self,
        reader: BinaryIO,
        writer: BinaryIO,
        agent_factory: Callable[[Path, Dict[str, Dict[str, Any]]], Any] = build_agent,
        store_factory: Optional[Callable[[Path], Any]] = _session_store,
        log_file: Optional[Any] = None,
    ):
        self.reader = reader
        self.writer = writer
        self.agent_factory = agent_factory
        self.store_factory = store_factory
        self.log_file = log_file
        self.sessions: Dict[str, Session] = {}
        self.client_capabilities: Dict[str, Any] = {}
        self._write_lock = threading.Lock()
        self._work: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._request_ids = itertools.count(1)
        self._pending: Dict[Any, Dict[str, Any]] = {}
        self._pending_lock = threading.Lock()
        # Guards `_active`, the session whose turn runs on the main thread:
        # a cancel may only interrupt while a turn is running.
        self._turn_lock = threading.Lock()
        self._active: Optional[Session] = None
        self._last_opened: Optional[Session] = None
        self._local = threading.local()
        self._closed = threading.Event()

    # ---- wire

    def send(self, message: Dict[str, Any]) -> None:
        message = {"jsonrpc": "2.0", **message}
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        with self._write_lock:
            self.writer.write(data)
            self.writer.flush()
            if self.log_file:
                self.log_file.write("<- " + data.decode("utf-8"))
                self.log_file.flush()

    def respond(self, request_id: Any, result: Any) -> None:
        self.send({"id": request_id, "result": result})

    def respond_error(self, request_id: Any, code: int, message: str) -> None:
        self.send({"id": request_id, "error": {"code": code, "message": message}})

    def notify(self, method: str, params: Dict[str, Any]) -> None:
        self.send({"method": method, "params": params})

    def update(self, session_id: str, update: Dict[str, Any]) -> None:
        self.notify("session/update", {"sessionId": session_id, "update": update})

    def request(self, method: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Send a request to the client and wait for its result (None = no answer)."""
        request_id = f"agent-{next(self._request_ids)}"
        waiter: Dict[str, Any] = {"event": threading.Event(), "result": None}
        with self._pending_lock:
            self._pending[request_id] = waiter
        try:
            self.send({"id": request_id, "method": method, "params": params})
            # Short waits so a cancel (KeyboardInterrupt) can land on Windows.
            while not waiter["event"].wait(0.1):
                if self._closed.is_set():
                    return None
        finally:
            with self._pending_lock:
                self._pending.pop(request_id, None)
        return waiter["result"]

    # ---- reader thread

    def _read_loop(self) -> None:
        try:
            for raw in self.reader:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if self.log_file:
                    with self._write_lock:
                        self.log_file.write("-> " + line + "\n")
                        self.log_file.flush()
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    self.respond_error(None, PARSE_ERROR, "Parse error")
                    continue
                if isinstance(message, dict):
                    self._dispatch(message)
        except Exception as exc:  # a dead reader must still end the server
            _log(f"reader stopped: {exc!r}")
        finally:
            self._closed.set()
            with self._pending_lock:
                for waiter in self._pending.values():
                    waiter["event"].set()
            self._work.put(None)

    def _dispatch(self, message: Dict[str, Any]) -> None:
        method = message.get("method")
        if method is None:
            # A reply to one of our requests.
            with self._pending_lock:
                waiter = self._pending.get(message.get("id"))
            if waiter is not None:
                waiter["result"] = message.get("result")
                waiter["event"].set()
            return
        request_id = message.get("id")
        params = message.get("params") or {}
        if method == "session/cancel":
            self.on_cancel(params)
            return
        quick = {
            "initialize": self.on_initialize,
            "authenticate": lambda _params: {},
            "session/set_mode": self.on_set_mode,
        }
        if method in quick:
            self._run_handler(request_id, quick[method], params)
        elif method in ("session/new", "session/load", "session/prompt"):
            if method == "session/prompt":
                # Counted so a cancel for a prompt still in the queue is kept.
                session = self.sessions.get(str(params.get("sessionId")))
                if session is not None:
                    with self._turn_lock:
                        session.queued_prompts += 1
            self._work.put(message)
        elif request_id is not None:
            self.respond_error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    def _run_handler(self, request_id: Any, handler: Callable, params: Dict[str, Any]) -> bool:
        try:
            result = handler(params)
        except RpcError as exc:
            if request_id is not None:
                self.respond_error(request_id, exc.code, str(exc))
            return False
        except Exception as exc:
            _log(f"handler failed: {exc!r}")
            if request_id is not None:
                self.respond_error(request_id, INTERNAL_ERROR, str(exc))
            return False
        if request_id is not None:
            self.respond(request_id, result)
        return True

    # ---- main thread

    def serve(self) -> None:
        threading.Thread(target=self._read_loop, name="acp-reader", daemon=True).start()
        handlers = {
            "session/new": self.on_new_session,
            "session/load": self.on_load_session,
            "session/prompt": self.on_prompt,
        }
        while True:
            try:
                message = self._work.get()
                if message is None:
                    break
                params = message.get("params") or {}
                ok = self._run_handler(message.get("id"), handlers[message["method"]], params)
                if ok and message["method"] == "session/new" and self._last_opened:
                    # After the reply, once the client knows the session id.
                    self.announce_commands(self._last_opened)
            except KeyboardInterrupt:  # a cancel that landed between turns
                continue

    # ---- handlers

    def on_initialize(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self.client_capabilities = params.get("clientCapabilities") or {}
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "agentCapabilities": {
                "loadSession": True,
                "promptCapabilities": {"image": False, "audio": False, "embeddedContext": True},
                "mcpCapabilities": {"http": True, "sse": True},
            },
            "agentInfo": AGENT_INFO,
            "authMethods": [],
        }

    def _session(self, params: Dict[str, Any]) -> Session:
        session = self.sessions.get(str(params.get("sessionId")))
        if session is None:
            raise RpcError(NOT_FOUND, f"Unknown session: {params.get('sessionId')}")
        return session

    @staticmethod
    def _cwd(params: Dict[str, Any]) -> Path:
        raw = params.get("cwd")
        if not raw:
            raise RpcError(INVALID_PARAMS, "cwd is required")
        cwd = Path(str(raw))
        if not cwd.is_dir():
            raise RpcError(INVALID_PARAMS, f"cwd is not a folder: {cwd}")
        return cwd.resolve()

    def _open_session(self, session_id: str, params: Dict[str, Any], cwd: Path) -> Session:
        agent = self.agent_factory(cwd, mcp_servers_from_acp(params.get("mcpServers") or []))
        session = Session(
            id=session_id,
            agent=agent,
            cwd=cwd,
            store=self.store_factory(cwd) if self.store_factory else None,
            custom_commands=load_custom_commands(cwd),
        )
        self._instrument(session)
        old = self.sessions.get(session_id)
        self.sessions[session_id] = session
        if old is not None:  # reloaded: release the previous agent's servers and jobs
            self._close_session(old)
        self._last_opened = session
        return session

    @staticmethod
    def _close_session(session: Session) -> None:
        agent = session.agent
        jobs = getattr(getattr(agent, "tools", None), "jobs", None)
        try:
            if jobs is not None:
                jobs.kill_all()
        except Exception as exc:
            _log(f"could not stop jobs of session {session.id}: {exc!r}")
        try:
            if getattr(agent, "mcp", None) is not None:
                agent.mcp.close()
        except Exception as exc:
            _log(f"could not close MCP servers of session {session.id}: {exc!r}")

    @staticmethod
    def _session_start(session: Session, source: str) -> None:
        """Fire the SessionStart hook; its output becomes context, as in the CLI."""
        agent = session.agent
        fire = getattr(agent, "_fire_hook", None)
        if fire is None:
            return
        # A reload must not pile up context from earlier starts.
        agent.history = [
            m for m in agent.history
            if not (m.get("role") == "user" and _message_text(m.get("content")).startswith(SESSION_START_CONTEXT))
        ]
        started = fire("SessionStart", {"source": source})
        if started is not None and getattr(started, "context", ""):
            agent.history.append({"role": "user", "content": f"{SESSION_START_CONTEXT}\n{started.context}"})

    def announce_commands(self, session: Session) -> None:
        builtin = {command["name"] for command in BUILTIN_COMMANDS}
        commands = list(BUILTIN_COMMANDS) + [
            {"name": name, "description": "Custom command (.commands/)", "input": {"hint": "arguments"}}
            for name in session.custom_commands
            if name not in builtin
        ]
        commands.sort(key=lambda command: command["name"])
        self.update(session.id, {"sessionUpdate": "available_commands_update", "availableCommands": commands})

    def on_new_session(self, params: Dict[str, Any]) -> Dict[str, Any]:
        session = self._open_session(uuid.uuid4().hex[:12], params, self._cwd(params))
        self._session_start(session, "startup")
        return {"sessionId": session.id, "modes": session.mode_state()}

    def on_load_session(self, params: Dict[str, Any]) -> Dict[str, Any]:
        session_id = str(params.get("sessionId") or "")
        cwd = self._cwd(params)
        store = self.store_factory(cwd) if self.store_factory else None
        if store is None:
            raise RpcError(NOT_FOUND, "Sessions are not stored")
        try:
            data = store.load(session_id)
        except (FileNotFoundError, ValueError) as exc:
            raise RpcError(NOT_FOUND, str(exc))
        session = self._open_session(session_id, params, cwd)
        agent = session.agent
        if isinstance(data.get("history"), list):
            agent.history = data["history"]
        if isinstance(data.get("tasks"), list):
            agent.tasks = data["tasks"]
        session.title = str(data.get("title") or session.title)
        if "plan_mode" in data or "require_approval" in data:
            agent.plan_mode = bool(data.get("plan_mode"))
            agent.require_approval = bool(data.get("require_approval"))
        # The model and agent mode the conversation used, as the CLI restores them.
        stored_model = str(data.get("model_name") or "").strip()
        model = getattr(agent, "model", None)
        if stored_model and model is not None and stored_model != getattr(model, "model_name", ""):
            model.select_model(stored_model)
        stored_mode = data.get("mode")
        available = getattr(agent, "available_modes", None)
        if stored_mode and available is not None and stored_mode in available():
            agent.mode = stored_mode
        self._session_start(session, "resume")
        # The spec wants the whole conversation streamed before the reply.
        self._replay(session)
        self.announce_commands(session)
        return {"modes": session.mode_state()}

    def _replay(self, session: Session) -> None:
        for message in session.agent.history:
            role = message.get("role")
            text = _message_text(message.get("content"))
            if role == "user" and text and not text.startswith(SESSION_START_CONTEXT):
                self.update(session.id, {"sessionUpdate": "user_message_chunk", "content": _text_block(text)})
            elif role == "assistant":
                if text:
                    self.update(session.id, {"sessionUpdate": "agent_message_chunk", "content": _text_block(text)})
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    name = str(function.get("name", "tool"))
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                    except (TypeError, json.JSONDecodeError):
                        arguments = {}
                    if not isinstance(arguments, dict):
                        arguments = {}
                    self.update(
                        session.id,
                        {
                            "sessionUpdate": "tool_call",
                            "toolCallId": str(call.get("id") or uuid.uuid4().hex),
                            "title": tool_title(name, arguments),
                            "kind": tool_kind(name),
                            "status": "completed",
                            "rawInput": arguments,
                        },
                    )
        if getattr(session.agent, "tasks", None):
            self.update(session.id, {"sessionUpdate": "plan", "entries": plan_entries(session.agent.tasks)})

    def on_set_mode(self, params: Dict[str, Any]) -> Dict[str, Any]:
        session = self._session(params)
        mode_id = params.get("modeId")
        if mode_id not in MODE_IDS:
            raise RpcError(INVALID_PARAMS, f"Unknown mode: {mode_id}")
        session.set_mode(str(mode_id))
        return {}

    def on_cancel(self, params: Dict[str, Any]) -> None:
        session = self.sessions.get(str(params.get("sessionId")))
        if session is None:
            return
        with self._turn_lock:
            if self._active is not session:
                # Not started yet: drop the queued prompt when its turn comes.
                if session.queued_prompts > 0:
                    session.cancel_queued = True
                return
            if session.cancelled:
                return
            session.cancelled_gen = session.turn_gen
            # Interrupt first, as Esc does in the CLI: killing the command
            # first would let the next tool call in the batch start.
            _thread.interrupt_main()
        jobs = getattr(getattr(session.agent, "tools", None), "jobs", None)
        if jobs is not None:
            try:
                jobs.kill_foreground()  # commands that worker threads wait on
            except Exception as exc:
                _log(f"could not stop the running command: {exc!r}")
        # Release a turn that is waiting on a permission answer.
        with self._pending_lock:
            for waiter in self._pending.values():
                waiter["event"].set()

    def _offer_trust(self, session: Session) -> None:
        """Ask once whether to trust this folder's project hooks.

        Hooks run shell commands, and the editor opens folders without asking,
        so they are withheld until the user agrees. This is asked at the first
        prompt rather than at session/new: the client does not know the session
        id until session/new has returned, so it could not show the question.
        """
        agent = session.agent
        hooks = getattr(agent, "untrusted_project_hooks", None)
        if not hooks:
            return
        agent.untrusted_project_hooks = None  # once per session, whatever the answer
        from core.trust import describe_hooks, trust_folder
        from hooks import HookManager

        try:
            result = self.request(
                "session/request_permission",
                {
                    "sessionId": session.id,
                    "toolCall": {
                        "toolCallId": uuid.uuid4().hex,
                        "title": "Trust this folder's project hooks?",
                        "kind": "execute",
                        "status": "pending",
                        "content": [{
                            "type": "content",
                            "content": _text_block(
                                f"{session.cwd} defines hooks that run shell commands "
                                f"automatically: {describe_hooks(hooks)}. Only trust "
                                "folders whose contents you wrote or have reviewed."
                            ),
                        }],
                    },
                    "options": [
                        {"optionId": "trust-folder", "name": "Trust folder and load hooks",
                         "kind": "allow_always"},
                        {"optionId": "no-trust", "name": "Don't load project hooks",
                         "kind": "reject_once"},
                    ],
                },
            )
        except Exception as exc:  # a failed question is a refusal
            _log(f"trust prompt failed for {session.cwd}: {exc!r}")
            return
        outcome = (result or {}).get("outcome") or {}
        if outcome.get("outcome") != "selected" or outcome.get("optionId") != "trust-folder":
            return
        trust_folder(session.cwd)
        agent.hooks = HookManager(hooks, session.cwd)
        self._session_start(session, "startup")

    def on_prompt(self, params: Dict[str, Any]) -> Dict[str, Any]:
        session = self._session(params)
        self._offer_trust(session)
        with self._turn_lock:
            session.queued_prompts = max(0, session.queued_prompts - 1)
            if session.cancel_queued:
                session.cancel_queued = False
                return {"stopReason": "cancelled"}
            session.turn_gen += 1
            gen = session.turn_gen
            # Active from here on, so Stop also works while files are read
            # or a slow built-in command (/compact) runs.
            self._active = session

        # Text streamed since history last grew: what an interruption would
        # otherwise lose (earlier rounds are already in history).
        state: Dict[str, Any] = {"segment": [], "hist_len": -1, "streamed": False}
        interrupted = False
        try:
            stop_reason = self._run_turn(session, params, state)
        except KeyboardInterrupt:
            interrupted = True
            stop_reason = "cancelled"

        # A cancel may have scheduled its interrupt just as the turn ended;
        # take it here, never somewhere that would lose the reply.
        while True:
            try:
                with self._turn_lock:
                    self._active = None
                    cancelled = session.cancelled_gen == gen
                if cancelled and not interrupted:
                    self._absorb_interrupt()
                    stop_reason = "cancelled"
                break
            except KeyboardInterrupt:
                interrupted = True
                stop_reason = "cancelled"

        if interrupted:
            self._recover(session.agent, state["segment"])
        self._drain(session, gen)
        session.save()
        return {"stopReason": stop_reason}

    def _run_turn(self, session: Session, params: Dict[str, Any], state: Dict[str, Any]) -> str:
        text = prompt_to_text(params.get("prompt") or [])
        if not text.strip():
            return "end_turn"
        reply = self._builtin_command(session, text)
        if reply is not None:
            self._say(session, reply)
            return "end_turn"
        text = self._expand_custom_command(session, text)
        if session.title == "New chat":
            session.title = text.strip().splitlines()[0][:60]

        agent = session.agent

        def on_token(token: str) -> None:
            if not token:
                return
            if len(agent.history) != state["hist_len"]:
                state["hist_len"] = len(agent.history)
                state["segment"].clear()
            state["segment"].append(token)
            state["streamed"] = True
            self._say(session, token)

        def on_question(_questions: List[Dict[str, Any]]) -> str:
            return "ask_user_question is not available in the editor. Ask in your reply instead."

        on_tool_call = None
        if getattr(agent, "remote", False):
            counter = itertools.count(1)

            def on_tool_call(name: str, arguments: Dict[str, Any], _detail: str = "") -> None:
                arguments = arguments if isinstance(arguments, dict) else {}
                self.update(session.id, {
                    "sessionUpdate": "tool_call",
                    "toolCallId": f"remote-{next(counter)}-{uuid.uuid4().hex[:6]}",
                    "title": tool_title(name, arguments),
                    "kind": tool_kind(name),
                    "status": "completed",
                    "rawInput": arguments,
                    "locations": tool_locations(arguments, session.cwd),
                })

        result = agent.ask_turn(
            text,
            on_tool_call=on_tool_call,
            on_approval=lambda action, detail: self._approve(session, action, detail),
            on_token=on_token,
            on_ask_question=on_question,
        )
        agent.last_turn = result
        stop = getattr(result, "stop_reason", "final")
        reply_text = getattr(result, "text", "") or ""
        if not state["streamed"]:
            if reply_text:
                self._say(session, reply_text)
        elif stop != "final" and reply_text and reply_text != "".join(state["segment"]):
            # Errors and limits end the turn with a message nobody streamed.
            self._say(session, "\n\n" + reply_text)
        # agent.py also ends with "max_iterations" on model errors and refusal
        # streaks; only a spent iteration budget is max_turn_requests.
        budget = getattr(agent, "max_iterations", None)
        if stop == "max_iterations" and budget is not None and getattr(result, "turns", 0) >= budget:
            return "max_turn_requests"
        return "end_turn"

    def _say(self, session: Session, text: str) -> None:
        self.update(session.id, {"sessionUpdate": "agent_message_chunk", "content": _text_block(text)})

    @staticmethod
    def _recover(agent: Any, segment: List[str]) -> None:
        """Keep history well formed after an interrupted turn, without doubling it."""
        history = getattr(agent, "history", None) or []
        last = history[-1] if history else None
        if last and last.get("role") == "assistant" and not last.get("tool_calls"):
            return  # the reply was already recorded (or no turn ever started)
        agent.recover_from_interruption("".join(segment))

    def _drain(self, session: Session, gen: int) -> None:
        """Wait for tool calls still running on worker threads; give up on stragglers."""
        deadline = time.monotonic() + DRAIN_SECONDS
        with session.cond:
            while any(g == gen for g in session.inflight.values()):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                session.cond.wait(remaining)
            leftovers = [call_id for call_id, g in session.inflight.items() if g == gen]
            for call_id in leftovers:
                # Reported failed now; their own late updates are dropped.
                self.update(session.id, {"sessionUpdate": "tool_call_update", "toolCallId": call_id, "status": "failed"})
                session.abandoned.add(call_id)

    @staticmethod
    def _absorb_interrupt() -> None:
        try:
            for _ in range(50):
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass

    @staticmethod
    def _split_command(text: str) -> tuple:
        name, _, args = text.strip()[1:].partition(" ")
        return name.lower(), args.strip()

    def _builtin_command(self, session: Session, text: str) -> Optional[str]:
        """Run a built-in slash command and return its reply (None: not one)."""
        if not text.strip().startswith("/"):
            return None
        name, args = self._split_command(text)
        agent = session.agent
        if name == "clear":
            dropped = agent.clear_history()
            session.save()
            return f"Context cleared. Dropped {dropped} message(s); memory and tasks kept."
        if name == "compact":
            return str(agent.compact())
        if name == "model":
            model = agent.model
            if args:
                model.select_model(args)
            return f"Model: {model.model_name}"
        if name == "tasks":
            return agent.render_tasks()
        return None

    @staticmethod
    def _expand_custom_command(session: Session, text: str) -> str:
        """/name args -> the .commands/name.md template, as the CLI does."""
        if not text.strip().startswith("/"):
            return text
        name, args = AcpServer._split_command(text)
        template = session.custom_commands.get(name)
        return template.replace("$ARGUMENTS", args) if template is not None else text

    # ---- tool instrumentation

    def _instrument(self, session: Session) -> None:
        """Wrap the agent's tool runner so each call shows up in the editor."""
        agent = session.agent
        if getattr(agent, "remote", False):
            return  # tools run in the daemon; on_prompt reports its tool_use events
        original = agent._execute_tool
        counter = itertools.count(1)

        def emit(call_id: str, update: Dict[str, Any]) -> None:
            # Under cond, so a turn that gave up on this call cannot be
            # answered first and then followed by this update.
            with session.cond:
                if call_id not in session.abandoned:
                    self.update(session.id, update)

        def run_tool(name: str, arguments: Dict[str, Any]) -> str:
            arguments = arguments if isinstance(arguments, dict) else {}
            with self._turn_lock:
                gen = session.turn_gen
                cancelled = session.cancelled
            if cancelled:
                # Later calls in a batch after Stop, or reads started early.
                return "Cancelled by the user before this tool call ran."
            call_id = f"call-{next(counter)}-{uuid.uuid4().hex[:6]}"
            kind = tool_kind(name)
            with session.cond:
                session.inflight[call_id] = gen
            previous = getattr(self._local, "call", None)
            try:
                emit(
                    call_id,
                    {
                        "sessionUpdate": "tool_call",
                        "toolCallId": call_id,
                        "title": tool_title(name, arguments),
                        "kind": kind,
                        "status": "in_progress",
                        "rawInput": arguments,
                        "locations": tool_locations(arguments, session.cwd),
                    },
                )
                tracker = getattr(getattr(agent, "tools", None), "changes", None)
                before = len(tracker.entries) if tracker is not None else 0
                # The approval callback runs inside `original`, on this thread.
                self._local.call = (call_id, name, kind, arguments)
                try:
                    result = original(name, arguments)
                except BaseException as exc:
                    emit(call_id, {"sessionUpdate": "tool_call_update", "toolCallId": call_id, "status": "failed"})
                    if not isinstance(exc, KeyboardInterrupt):
                        _log(f"tool {name} raised {exc!r}")
                    raise
                text = str(result)
                content: List[Dict[str, Any]] = []
                if tracker is not None:
                    content.extend(self._diffs(session, tracker.entries[before:]))
                shown = text if len(text) <= MAX_TOOL_OUTPUT else text[:MAX_TOOL_OUTPUT] + "\n... (truncated)"
                if shown:
                    content.append({"type": "content", "content": _text_block(shown)})
                emit(
                    call_id,
                    {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": call_id,
                        "status": "failed" if text.startswith(FAILED_PREFIXES) else "completed",
                        "content": content,
                    },
                )
                if name in TASK_TOOLS:
                    emit(call_id, {"sessionUpdate": "plan", "entries": plan_entries(agent.tasks)})
                return result
            finally:
                self._local.call = previous
                # Only now: the closing update above is already out.
                with session.cond:
                    session.inflight.pop(call_id, None)
                    session.cond.notify_all()

        agent._execute_tool = run_tool

    @staticmethod
    def _diffs(session: Session, entries: List[Any]) -> List[Dict[str, Any]]:
        out = []
        for entry in entries:
            if not (entry.pre_text or entry.post_text):
                continue
            path = Path(entry.path)
            if not path.is_absolute():
                path = session.cwd / path
            out.append(
                {
                    "type": "diff",
                    "path": str(path.resolve()),
                    "oldText": entry.pre_text or None,
                    "newText": entry.post_text or "",
                }
            )
        return out

    def _approve(self, session: Session, action: str, detail: str) -> bool:
        if session.cancelled:
            return False
        call = getattr(self._local, "call", None)
        if call:
            call_id, name, kind, arguments = call
        else:
            call_id, name, kind, arguments = uuid.uuid4().hex, action, tool_kind(action), {}
        # "Always" covers one tool for edits, but one exact command for
        # anything that executes: allowing `pytest` must not allow `rm -rf`.
        scope = (action, _main_argument(arguments)) if kind == "execute" else (action, "")
        if scope in session.always_allow:
            return True
        options = [{"optionId": "allow-once", "name": "Allow", "kind": "allow_once"}]
        # No "always" for irreversible actions: each one gets its own prompt.
        offer_always = not detail.startswith("IRREVERSIBLE")
        if offer_always:
            label = f"Always allow `{scope[1]}`" if scope[1] else f"Always allow {action}"
            options.append({"optionId": "allow-always", "name": label, "kind": "allow_always"})
        options.append({"optionId": "reject-once", "name": "Reject", "kind": "reject_once"})
        result = self.request(
            "session/request_permission",
            {
                "sessionId": session.id,
                "toolCall": {
                    "toolCallId": call_id,
                    "title": tool_title(name, arguments),
                    "kind": kind,
                    "status": "pending",
                    "content": [{"type": "content", "content": _text_block(detail)}],
                },
                "options": options,
            },
        )
        if session.cancelled:
            return False
        outcome = (result or {}).get("outcome") or {}
        if outcome.get("outcome") != "selected":
            return False
        option = outcome.get("optionId")
        if option == "allow-always" and offer_always:
            session.always_allow.add(scope)
            return True
        # Anything unrecognised is a refusal (the spec: SHOULD NOT approve).
        return option == "allow-once"


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run the agent as an ACP server over stdio.")
    parser.add_argument("--log", help="also write the JSON-RPC traffic to this file")
    args = parser.parse_args(argv)

    # Keep the real stdin/stdout for the protocol, then point fd 0 at the null
    # device and fd 1 at stderr: child processes and stray prints can neither
    # eat our input nor write into the protocol stream.
    proto_in = os.fdopen(os.dup(0), "rb")
    proto_out = os.fdopen(os.dup(1), "wb")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    # Imports (agent, config, ...) live next to this script, wherever the
    # editor starts it from.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    log_file = open(args.log, "a", encoding="utf-8") if args.log else None
    try:
        AcpServer(proto_in, proto_out, log_file=log_file).serve()
    finally:
        if log_file:
            log_file.close()


if __name__ == "__main__":
    main()
