from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import os
import re
import yaml

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


DEFAULT_MODEL_NAME = "qwen3:8b"  # any installed Ollama model is used if this one is missing
DEFAULT_MODE = "coding"
DEFAULT_MAX_CONTEXT_TURNS = 1000
DEFAULT_MAX_ITERATIONS = 1000
DEFAULT_MAX_AUTO_SKILLS = 5
DEFAULT_SKILL_PROMPT_CHARS = 25000
DEFAULT_COMMAND_TIMEOUT = 3600
DEFAULT_REQUEST_TIMEOUT = 600
DEFAULT_LIST_OUTPUT_LIMIT = 0
DEFAULT_RESTRICT_TO_PROJECT = True
DEFAULT_MEMORY_MAX_LESSONS = 200
DEFAULT_COMPACT_THRESHOLD = 40
DEFAULT_LOOP_MAX_CYCLES = 10
DEFAULT_LOOP_INTERVAL_SECONDS = 0.0
DEFAULT_REASONING_ENABLED = True
DEFAULT_ROUTING_MODE = "single"
DEFAULT_CONFIG_FILE = "config.yaml"
#: "default" = ask before edits, "accept-edits", "plan" (Claude Code modes).
PERMISSION_MODES = ("default", "accept-edits", "plan")
DEFAULT_PERMISSION_MODE = "accept-edits"
DEFAULT_SKILLS_ROOT = Path(__file__).parent.resolve() / "skills"


@dataclass
class Config:
    model_name: str = DEFAULT_MODEL_NAME
    mode: str = DEFAULT_MODE
    max_context_turns: int = DEFAULT_MAX_CONTEXT_TURNS
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    max_auto_skills: int = DEFAULT_MAX_AUTO_SKILLS
    skill_prompt_chars: int = DEFAULT_SKILL_PROMPT_CHARS
    command_timeout: int = DEFAULT_COMMAND_TIMEOUT
    request_timeout: int = DEFAULT_REQUEST_TIMEOUT
    list_output_limit: int = DEFAULT_LIST_OUTPUT_LIMIT
    include_ignored_files: bool = True
    restrict_to_project: bool = DEFAULT_RESTRICT_TO_PROJECT
    project_root: Path = Path.cwd()
    skills_root: Optional[Path] = DEFAULT_SKILLS_ROOT
    mcp_servers: dict[str, dict] = field(default_factory=dict)
    memory_path: Optional[Path] = None
    memory_max_lessons: int = DEFAULT_MEMORY_MAX_LESSONS
    compact_threshold: int = DEFAULT_COMPACT_THRESHOLD
    loop_max_cycles: int = DEFAULT_LOOP_MAX_CYCLES
    loop_interval_seconds: float = DEFAULT_LOOP_INTERVAL_SECONDS
    reasoning_enabled: bool = DEFAULT_REASONING_ENABLED
    routing_mode: str = DEFAULT_ROUTING_MODE
    fast_model: str = ""
    reasoning_model: str = ""
    commandcode_api_key: str = ""
    deepseek_api_key: str = ""
    lmarena_api_key: str = ""
    custom_model_url: str = ""
    custom_model_key: str = ""
    #: Env var names children (run_command, jobs, hooks) may inherit even though
    #: they look secret. Everything matching TOKEN|SECRET|PASSWORD|KEY|CREDENTIAL
    #: is otherwise stripped. See core/safe_env.py.
    env_passthrough: list[str] = field(default_factory=list)
    #: Web panel bind address. Loopback by default; 0.0.0.0 exposes the panel.
    web_host: str = "127.0.0.1"
    #: Daemon (core/daemon.py): bind address, port, session cap, approval wait (seconds).
    daemon_host: str = "127.0.0.1"
    daemon_port: int = 8766
    daemon_max_sessions: int = 8
    daemon_approval_timeout: int = 300
    #: Web panel and ACP server run their sessions in the daemon instead of in-process.
    daemon_connect: bool = False
    #: Verification (verify.py): roll back edits that break a parseable file.
    verify_rollback: bool = True
    #: Memory: MEMORY.md index + topic files (memory.py); memory_dir "" = <project>/.agent/memory.
    memory_index: bool = True
    memory_dir: str = ""
    #: Instruction files (core/rules.py) and .agent/rules path-scoped rules.
    instruction_files: tuple = ("CLAUDE.md", "AGENTS.md", "GEMINI.md", ".agentrules", "AGENT.md")
    instruction_import_hops: int = 4
    instructions_from_home: bool = True
    path_rules: bool = True
    #: Hooks: output longer than this is saved to a file; global hooks from ~/.autononymous/settings.json.
    hook_output_max_chars: int = 3000
    global_hooks: bool = True
    #: Command sandbox (core/sandbox.py): auto | off | read-only | workspace-write.
    sandbox_mode: str = "auto"
    #: Language-server diagnostics (core/lsp.py): off | on (also at git_commit).
    lsp_diagnostics: str = "off"
    lsp_timeout: float = 20.0
    #: tree-sitter parsing/outlines when tree-sitter-language-pack is installed: auto | off.
    verify_treesitter: str = "auto"
    #: Tool discovery: auto | on | off (core/tool_search.py).
    tool_discovery: str = "auto"
    tool_discovery_threshold: int = 12
    #: Skill bodies share min(skill_budget_tokens, skill_budget_percent * window) tokens.
    skill_budget_tokens: int = 20000
    skill_budget_percent: float = 0.15
    #: Subagent caps (config.yaml `subagents:` section).
    subagent_max_concurrent: int = 4
    subagent_max_depth: int = 2
    #: Shadow-git checkpoints before mutating tool batches (core/checkpoints.py).
    checkpoints: bool = True
    #: Where shadow repositories live; "" means ~/.autononymous/history.
    checkpoint_dir: str = ""
    checkpoint_timeout: int = 60
    #: Loop detection (core/loop_detection.py): same call repeated, repeated text.
    loop_detection: bool = True
    loop_tool_repeat: int = 5
    #: Optional cheap-model judgement call after turn 30. Off by default (it costs calls).
    loop_llm_check: bool = False
    loop_check_model: str = ""
    #: Context window override in tokens; 0 = per-model table / server probe.
    context_window: int = 0
    #: write_file/apply_patch refuse files the model has not read (core/edit_engine.py).
    require_read_before_edit: bool = True
    # Settable from /config (Claude Code style settings panel).
    permission_mode: str = DEFAULT_PERMISSION_MODE
    auto_use_skills: bool = True
    typing_animation: bool = True
    typing_cps: int = 120
    #: The config.yaml this Config came from; /config writes back to it.
    config_path: Optional[Path] = None


def _load_from_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            return {}
        return data
    except Exception:
        # If config loading fails, fall back to defaults.
        return {}


def _get_int(yaml_cfg: dict, key: str, env_name: str, default: int) -> int:
    value = os.environ.get(env_name)
    if value is None:
        value = yaml_cfg.get(key)
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _get_bool(yaml_cfg: dict, key: str, env_name: str, default: bool) -> bool:
    value = os.environ.get(env_name)
    if value is None:
        value = yaml_cfg.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _load_dotenv_local(project_dir: Path) -> None:
    """
    Fill os.environ from a .env.local file (KEY=VALUE per line, # comments,
    blank lines ignored) sitting next to config.yaml. Never overrides a
    variable that's already set — a real environment variable (e.g. one set
    with setx) still wins. .env.local is git-ignored; this exists because
    Windows env vars set with setx only reach processes started fresh AFTER
    the call, in a terminal also opened after it — an already-running shell
    (or one spawned from an IDE that predates the setx call) never sees it,
    which is a common, confusing failure mode. A file read at process start
    has no such inheritance gotcha.
    """
    path = project_dir / ".env.local"
    if not path.is_file():
        return
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass


def resolve_config_path() -> Path:
    """$AI_AGENT_CONFIG, else config.yaml next to the code (a source checkout;
    it is never packaged), else ~/.autononymous/config.yaml.

    The last is returned even before it exists, so /config saves there rather
    than into the install folder. A config.yaml in the working directory is
    not read: in someone else's repo it would be that project's own file, and
    a project's config could start arbitrary MCP commands.
    """
    explicit = os.environ.get("AI_AGENT_CONFIG", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    beside_code = Path(__file__).parent.resolve() / DEFAULT_CONFIG_FILE
    if beside_code.is_file():
        return beside_code
    from core.trust import home_dir

    return (home_dir() / DEFAULT_CONFIG_FILE).resolve()


def load_config(
    config_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
    skills_root: Optional[Path] = None,
) -> Config:
    """
    Load configuration from (in order of precedence):
    - Explicit function arguments
    - Environment variables (including ones filled from .env.local)
    - YAML config file
    - Built-in defaults
    """
    if config_path is None:
        config_path = resolve_config_path()

    from core.trust import home_dir

    # Keys next to the config file first, then the user's own; a variable that
    # is already set (by either, or the real environment) is never replaced.
    for folder in dict.fromkeys((Path(config_path).resolve().parent, home_dir().resolve())):
        _load_dotenv_local(folder)

    yaml_cfg = _load_from_yaml(config_path)

    model_name = (
        os.environ.get("AI_AGENT_MODEL", "").strip()
        or (yaml_cfg.get("model_name") or "").strip()
        or DEFAULT_MODEL_NAME
    )

    max_turns = _get_int(
        yaml_cfg,
        "max_context_turns",
        "AI_AGENT_MAX_TURNS",
        DEFAULT_MAX_CONTEXT_TURNS,
    )
    max_iterations = _get_int(
        yaml_cfg,
        "max_iterations",
        "AI_AGENT_MAX_ITERATIONS",
        DEFAULT_MAX_ITERATIONS,
    )
    max_auto_skills = _get_int(
        yaml_cfg,
        "max_auto_skills",
        "AI_AGENT_MAX_AUTO_SKILLS",
        DEFAULT_MAX_AUTO_SKILLS,
    )
    skill_prompt_chars = _get_int(
        yaml_cfg,
        "skill_prompt_chars",
        "AI_AGENT_SKILL_PROMPT_CHARS",
        DEFAULT_SKILL_PROMPT_CHARS,
    )
    command_timeout = _get_int(
        yaml_cfg,
        "command_timeout",
        "AI_AGENT_COMMAND_TIMEOUT",
        DEFAULT_COMMAND_TIMEOUT,
    )
    request_timeout = _get_int(
        yaml_cfg,
        "request_timeout",
        "AI_AGENT_REQUEST_TIMEOUT",
        DEFAULT_REQUEST_TIMEOUT,
    )
    list_output_limit = _get_int(
        yaml_cfg,
        "list_output_limit",
        "AI_AGENT_LIST_OUTPUT_LIMIT",
        DEFAULT_LIST_OUTPUT_LIMIT,
    )
    include_ignored_files = _get_bool(
        yaml_cfg,
        "include_ignored_files",
        "AI_AGENT_INCLUDE_IGNORED_FILES",
        True,
    )
    restrict_to_project = _get_bool(
        yaml_cfg,
        "restrict_to_project",
        "AI_AGENT_RESTRICT_TO_PROJECT",
        DEFAULT_RESTRICT_TO_PROJECT,
    )
    reasoning_enabled = _get_bool(
        yaml_cfg,
        "reasoning_enabled",
        "AI_AGENT_REASONING",
        DEFAULT_REASONING_ENABLED,
    )
    routing_mode = (
        os.environ.get("AI_AGENT_ROUTING_MODE", "").strip().lower()
        or str(yaml_cfg.get("routing_mode") or "").strip().lower()
        or DEFAULT_ROUTING_MODE
    )
    if routing_mode not in {"single", "hybrid", "relay"}:
        routing_mode = DEFAULT_ROUTING_MODE
    fast_model = (
        os.environ.get("AI_AGENT_FAST_MODEL", "").strip()
        or str(yaml_cfg.get("fast_model") or "").strip()
    )
    reasoning_model = (
        os.environ.get("AI_AGENT_REASONING_MODEL", "").strip()
        or str(yaml_cfg.get("reasoning_model") or "").strip()
    )
    mode = (
        os.environ.get("AI_AGENT_MODE", "").strip()
        or (yaml_cfg.get("mode") or "").strip()
        or DEFAULT_MODE
    )
    memory_max_lessons = _get_int(
        yaml_cfg,
        "memory_max_lessons",
        "AI_AGENT_MEMORY_MAX_LESSONS",
        DEFAULT_MEMORY_MAX_LESSONS,
    )
    compact_threshold = _get_int(
        yaml_cfg,
        "compact_threshold",
        "AI_AGENT_COMPACT_THRESHOLD",
        DEFAULT_COMPACT_THRESHOLD,
    )
    loop_max_cycles = _get_int(
        yaml_cfg,
        "loop_max_cycles",
        "AI_AGENT_LOOP_MAX_CYCLES",
        DEFAULT_LOOP_MAX_CYCLES,
    )
    _loop_interval_raw = (
        os.environ.get("AI_AGENT_LOOP_INTERVAL")
        or yaml_cfg.get("loop_interval_seconds")
    )
    try:
        loop_interval_seconds = (
            float(_loop_interval_raw)
            if _loop_interval_raw is not None
            else DEFAULT_LOOP_INTERVAL_SECONDS
        )
    except (TypeError, ValueError):
        loop_interval_seconds = DEFAULT_LOOP_INTERVAL_SECONDS
    memory_path_str = (
        os.environ.get("AI_AGENT_MEMORY_PATH")
        or yaml_cfg.get("memory_path")
    )
    memory_path = (
        Path(memory_path_str).expanduser().resolve() if memory_path_str else None
    )
    raw_mcp_servers = yaml_cfg.get("mcp_servers") or {}
    mcp_servers = (
        {name: server for name, server in raw_mcp_servers.items() if isinstance(server, dict)}
        if isinstance(raw_mcp_servers, dict)
        else {}
    )

    if project_root is None:
        project_root_str = (
            os.environ.get("AI_AGENT_PROJECT_ROOT")
            or yaml_cfg.get("project_root")
        )
        if project_root_str:
            project_root = Path(project_root_str).expanduser().resolve()
        else:
            project_root = Path.cwd()

    if skills_root is None:
        skills_root_str = (
            os.environ.get("AI_AGENT_SKILLS_ROOT")
            or yaml_cfg.get("skills_root")
        )
        if skills_root_str:
            skills_root = Path(skills_root_str).expanduser()
            if not skills_root.is_absolute():
                skills_root = project_root / skills_root
            skills_root = skills_root.resolve()
        elif DEFAULT_SKILLS_ROOT.exists():
            skills_root = DEFAULT_SKILLS_ROOT
        else:
            skills_root = None

    commandcode_api_key = (
        os.environ.get("COMMANDCODE_API_KEY", "").strip()
        or str(yaml_cfg.get("commandcode_api_key") or "").strip()
    )
    if commandcode_api_key:
        os.environ["COMMANDCODE_API_KEY"] = commandcode_api_key

    deepseek_api_key = (
        os.environ.get("DEEPSEEK_API_KEY", "").strip()
        or str(yaml_cfg.get("deepseek_api_key") or "").strip()
    )
    if deepseek_api_key:
        os.environ["DEEPSEEK_API_KEY"] = deepseek_api_key

    lmarena_api_key = (
        os.environ.get("LMARENA_API_KEY", "").strip()
        or str(yaml_cfg.get("lmarena_api_key") or "").strip()
    )
    if lmarena_api_key:
        os.environ["LMARENA_API_KEY"] = lmarena_api_key

    custom_model_url = (
        os.environ.get("CUSTOM_MODEL_URL", "").strip()
        or str(yaml_cfg.get("custom_model_url") or "").strip()
    )
    if custom_model_url:
        os.environ["CUSTOM_MODEL_URL"] = custom_model_url

    custom_model_key = (
        os.environ.get("CUSTOM_MODEL_KEY", "").strip()
        or str(yaml_cfg.get("custom_model_key") or "").strip()
    )
    if custom_model_key:
        os.environ["CUSTOM_MODEL_KEY"] = custom_model_key

    permission_mode = (
        os.environ.get("AI_AGENT_PERMISSION_MODE", "").strip().lower()
        or str(yaml_cfg.get("permission_mode") or "").strip().lower()
        or DEFAULT_PERMISSION_MODE
    )
    if permission_mode not in PERMISSION_MODES:
        permission_mode = DEFAULT_PERMISSION_MODE

    raw_passthrough = yaml_cfg.get("env_passthrough") or []
    if isinstance(raw_passthrough, str):
        raw_passthrough = [part for part in re.split(r"[,\s]+", raw_passthrough) if part]
    env_passthrough = [str(name).strip() for name in raw_passthrough if str(name).strip()]
    from core.safe_env import set_passthrough

    set_passthrough(env_passthrough)

    web_host = (
        os.environ.get("AI_AGENT_WEB_HOST", "").strip()
        or str(yaml_cfg.get("web_host") or "").strip()
        or "127.0.0.1"
    )

    verify_rollback = _get_bool(yaml_cfg, "verify_rollback", "AI_AGENT_VERIFY_ROLLBACK", True)
    memory_index = _get_bool(yaml_cfg, "memory_index", "AI_AGENT_MEMORY_INDEX", True)
    memory_dir = str(os.environ.get("AI_AGENT_MEMORY_DIR") or yaml_cfg.get("memory_dir") or "")
    import memory as _memory

    _memory.configure(memory_index, memory_dir)
    raw_files = os.environ.get("AI_AGENT_INSTRUCTION_FILES") or yaml_cfg.get("instruction_files")
    if isinstance(raw_files, str):
        raw_files = [part.strip() for part in raw_files.split(",")]
    from core import rules as _rules

    instruction_files = tuple(str(f).strip() for f in (raw_files or []) if str(f).strip()) or _rules.DEFAULT_INSTRUCTION_FILES
    instruction_import_hops = max(0, _get_int(yaml_cfg, "instruction_import_hops", "AI_AGENT_INSTRUCTION_IMPORT_HOPS", 4))
    instructions_from_home = _get_bool(yaml_cfg, "instructions_from_home", "AI_AGENT_INSTRUCTIONS_FROM_HOME", True)
    path_rules = _get_bool(yaml_cfg, "path_rules", "AI_AGENT_PATH_RULES", True)
    _rules.configure(instruction_files, instruction_import_hops, instructions_from_home, path_rules)
    hook_output_max_chars = max(200, _get_int(yaml_cfg, "hook_output_max_chars", "AI_AGENT_HOOK_OUTPUT_MAX_CHARS", 3000))
    global_hooks = _get_bool(yaml_cfg, "global_hooks", "AI_AGENT_GLOBAL_HOOKS", True)
    import hooks as _hooks

    _hooks.configure(hook_output_max_chars, global_hooks)
    from core.sandbox import normalize_mode as _sandbox_mode

    sandbox_mode = _sandbox_mode(os.environ.get("AI_AGENT_SANDBOX_MODE") or yaml_cfg.get("sandbox_mode") or "auto")
    lsp_diagnostics = str(
        os.environ.get("AI_AGENT_LSP_DIAGNOSTICS") or yaml_cfg.get("lsp_diagnostics") or "off"
    ).strip().lower()
    if lsp_diagnostics not in ("on", "off"):
        lsp_diagnostics = "off"
    try:
        lsp_timeout = float(yaml_cfg.get("lsp_timeout", 20))
    except (TypeError, ValueError):
        lsp_timeout = 20.0
    verify_treesitter = str(
        os.environ.get("AI_AGENT_VERIFY_TREESITTER") or yaml_cfg.get("verify_treesitter") or "auto"
    ).strip().lower()
    import verify as _verify

    _verify.set_treesitter_mode(verify_treesitter)
    tool_discovery = str(
        os.environ.get("AI_AGENT_TOOL_DISCOVERY") or yaml_cfg.get("tool_discovery") or "auto"
    ).strip().lower()
    if tool_discovery not in ("auto", "on", "off"):
        tool_discovery = "auto"
    tool_discovery_threshold = max(1, _get_int(yaml_cfg, "tool_discovery_threshold", "AI_AGENT_TOOL_DISCOVERY_THRESHOLD", 12))
    skill_budget_tokens = max(0, _get_int(yaml_cfg, "skill_budget_tokens", "AI_AGENT_SKILL_BUDGET_TOKENS", 20000))
    try:
        skill_budget_percent = float(yaml_cfg.get("skill_budget_percent", 0.15))
    except (TypeError, ValueError):
        skill_budget_percent = 0.15
    sub_cfg = yaml_cfg.get("subagents") if isinstance(yaml_cfg.get("subagents"), dict) else {}
    subagent_max_concurrent = max(1, _get_int(sub_cfg, "max_concurrent", "AI_AGENT_SUBAGENTS_MAX_CONCURRENT", 4))
    subagent_max_depth = max(1, _get_int(sub_cfg, "max_depth", "AI_AGENT_SUBAGENTS_MAX_DEPTH", 2))
    checkpoints = _get_bool(yaml_cfg, "checkpoints", "AI_AGENT_CHECKPOINTS", True)
    checkpoint_dir = str(
        os.environ.get("AI_AGENT_CHECKPOINT_DIR") or yaml_cfg.get("checkpoint_dir") or ""
    ).strip()
    checkpoint_timeout = max(5, _get_int(yaml_cfg, "checkpoint_timeout", "AI_AGENT_CHECKPOINT_TIMEOUT", 60))
    from core.checkpoints import checkpoint_settings
    from pathlib import Path as _Path

    checkpoint_settings.enabled = checkpoints
    checkpoint_settings.timeout = checkpoint_timeout
    checkpoint_settings.root = _Path(checkpoint_dir).expanduser() if checkpoint_dir else None
    loop_detection = _get_bool(yaml_cfg, "loop_detection", "AI_AGENT_LOOP_DETECTION", True)
    loop_tool_repeat = max(2, _get_int(yaml_cfg, "loop_tool_repeat", "AI_AGENT_LOOP_TOOL_REPEAT", 5))
    loop_llm_check = _get_bool(yaml_cfg, "loop_llm_check", "AI_AGENT_LOOP_LLM_CHECK", False)
    loop_check_model = str(
        os.environ.get("AI_AGENT_LOOP_CHECK_MODEL") or yaml_cfg.get("loop_check_model") or ""
    ).strip()
    context_window = max(0, _get_int(yaml_cfg, "context_window", "AI_AGENT_CONTEXT_WINDOW", 0))
    require_read_before_edit = _get_bool(
        yaml_cfg, "require_read_before_edit", "AI_AGENT_REQUIRE_READ_BEFORE_EDIT", True
    )
    from core.edit_engine import set_require_read_before_edit

    set_require_read_before_edit(require_read_before_edit)

    return Config(
        verify_rollback=verify_rollback,
        sandbox_mode=sandbox_mode,
        memory_index=memory_index,
        memory_dir=memory_dir,
        instruction_files=instruction_files,
        instruction_import_hops=instruction_import_hops,
        instructions_from_home=instructions_from_home,
        path_rules=path_rules,
        hook_output_max_chars=hook_output_max_chars,
        global_hooks=global_hooks,
        lsp_diagnostics=lsp_diagnostics,
        lsp_timeout=lsp_timeout,
        verify_treesitter=verify_treesitter,
        tool_discovery=tool_discovery,
        tool_discovery_threshold=tool_discovery_threshold,
        skill_budget_tokens=skill_budget_tokens,
        skill_budget_percent=skill_budget_percent,
        subagent_max_concurrent=subagent_max_concurrent,
        subagent_max_depth=subagent_max_depth,
        checkpoints=checkpoints,
        checkpoint_dir=checkpoint_dir,
        checkpoint_timeout=checkpoint_timeout,
        loop_detection=loop_detection,
        loop_tool_repeat=loop_tool_repeat,
        loop_llm_check=loop_llm_check,
        loop_check_model=loop_check_model,
        context_window=context_window,
        require_read_before_edit=require_read_before_edit,
        env_passthrough=env_passthrough,
        web_host=web_host,
        daemon_host=(
            os.environ.get("AI_AGENT_DAEMON_HOST", "").strip()
            or str(yaml_cfg.get("daemon_host") or "").strip()
            or "127.0.0.1"
        ),
        daemon_port=_get_int(yaml_cfg, "daemon_port", "AI_AGENT_DAEMON_PORT", 8766),
        daemon_max_sessions=_get_int(yaml_cfg, "daemon_max_sessions", "AI_AGENT_DAEMON_MAX_SESSIONS", 8),
        daemon_approval_timeout=_get_int(
            yaml_cfg, "daemon_approval_timeout", "AI_AGENT_DAEMON_APPROVAL_TIMEOUT", 300
        ),
        daemon_connect=_get_bool(yaml_cfg, "daemon_connect", "AI_AGENT_DAEMON_CONNECT", False),
        permission_mode=permission_mode,
        auto_use_skills=_get_bool(yaml_cfg, "auto_use_skills", "AI_AGENT_AUTO_SKILLS", True),
        typing_animation=_get_bool(yaml_cfg, "typing_animation", "AI_AGENT_TYPING", True),
        typing_cps=_get_int(yaml_cfg, "typing_cps", "AI_AGENT_TYPING_CPS", 120),
        config_path=config_path.resolve(),
        model_name=model_name,
        mode=mode,
        max_context_turns=max_turns,
        max_iterations=max_iterations,
        max_auto_skills=max_auto_skills,
        skill_prompt_chars=skill_prompt_chars,
        command_timeout=command_timeout,
        request_timeout=request_timeout,
        list_output_limit=list_output_limit,
        include_ignored_files=include_ignored_files,
        restrict_to_project=restrict_to_project,
        project_root=project_root,
        skills_root=skills_root,
        mcp_servers=mcp_servers,
        memory_path=memory_path,
        memory_max_lessons=memory_max_lessons,
        compact_threshold=compact_threshold,
        loop_max_cycles=loop_max_cycles,
        loop_interval_seconds=loop_interval_seconds,
        reasoning_enabled=reasoning_enabled,
        routing_mode=routing_mode,
        fast_model=fast_model,
        reasoning_model=reasoning_model,
        commandcode_api_key=commandcode_api_key,
        deepseek_api_key=deepseek_api_key,
        lmarena_api_key=lmarena_api_key,
        custom_model_url=custom_model_url,
        custom_model_key=custom_model_key,
    )

