# Autononymous

> **For educational and legal use only.** User bears sole responsibility for compliance with applicable laws and third-party terms of service. The author assumes no responsibility or liability for any illegal use of this software by others.

A local, unrestricted AI coding agent with two interfaces — a terminal CLI and a
browser-based web panel — backed by your choice of model (local Ollama,
Anthropic Claude, DeepSeek, OpenRouter, a self-hosted lmarena2api instance, or
the multi-provider CommandCode AI gateway). Beyond plain chat it does
compiler-checked writes, draft/critique/
revise reflection, best-of-N sampling, and grep-based codebase search —
see [Code-quality & reasoning features](#code-quality--reasoning-features).

## Install

Needs Python 3.11+ and either [Ollama](https://ollama.com) or an API key for a
hosted model. Install with pipx or uv, which give the agent its own virtual
environment (don't `pip install` it into a shared Python):

```powershell
pipx install git+https://github.com/GiaoShou66/my-agent
# or: uv tool install git+https://github.com/GiaoShou66/my-agent
```

Then run it in the folder you want it to work on:

| Command | Starts |
|---------|--------|
| `autononymous` | the terminal agent (same options as `cli.py`) |
| `autononymous-web` | the browser web panel (open the tokenised URL it prints) |
| `autononymous-daemon` | the [daemon](#daemon-daemonpy) that shares sessions between clients |
| `autononymous-acp` | the [editor (ACP) server](#editor-integration-acp) |

Your settings live in `~/.autononymous/` (`$AUTONOMOUS_HOME` moves it):
`config.yaml` (start from [`config.example.yaml`](config.example.yaml); `/config`
saves here; `AI_AGENT_CONFIG` points at another file) and `.env.local` for API
keys, one `NAME=value` per line (see `.env.local.example`). A `config.yaml` in
the folder you open is never read: it would be that project's own file.

Pick a model:

- **Local:** install Ollama and run `ollama pull qwen3:8b` (the default model).
  If the configured model is missing, any installed Ollama chat model is used.
- **Hosted API:** put `DEEPSEEK_API_KEY=...` in `~/.autononymous/.env.local` and
  set `model_name: "deepseek:deepseek-chat"` in `~/.autononymous/config.yaml`
  (other providers: [Model backends](#model-backends)).

If neither is set up, the agent says so at startup and in `/doctor`.
Upgrade with `pipx upgrade autononymous` (`uv tool upgrade autononymous`);
remove with `pipx uninstall autononymous` (`uv tool uninstall autononymous`),
and delete `~/.autononymous` to drop settings, trusted folders and checkpoints.

## Quick Start (from a source checkout)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Run it
start_cli.bat          # terminal agent (Claude Code style CLI)
start_web_panel.bat    # browser web panel (open the tokenised URL it prints)
```

On macOS/Linux, use `start_cli.sh` / `start_web_panel.sh` (`chmod +x` them first).

`start_cli` does steps 1–2 for you on first run (creates `.venv`, installs
`requirements.txt`, and reinstalls when a dependency is missing). Run it from
any folder and the agent works on that folder; double-click it, or pass your
own options, and it behaves like `cli.py` (`start_cli.bat -C C:\my\project`,
`./start_cli.sh --model qwen3:8b`). To change settings, copy
`config.example.yaml` to `config.yaml` next to `cli.py` (that copy is yours:
it is git-ignored).

**Don't double-click `cli.py` or `web\server.py` directly** — without a venv
active they'll run under whatever Python is system-associated with `.py`
files, which usually lacks the dependencies and vanishes the console window
the instant it crashes. The `start_*` scripts activate the venv, install
missing dependencies, and keep the window open.

### Use `python -m pip`, not bare `pip`

If you ever see `Fatal error in launcher: Unable to create process...`, your
venv's `pip.exe` has a broken embedded path (common after renaming or moving
the project folder). Reinstall with:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`-m pip` goes through `python.exe` directly and ignores `pip.exe`'s broken
launcher stub entirely.

## Two interfaces

### CLI (`cli.py`)

An interactive terminal REPL. Type `/help` for the
full command list. Highlights:

| Category | Commands |
|---|---|
| Files & code | `/read /write /patch /delete /grep /outline /lines /syntax /diff /git /undo` |
| Reasoning | `/refine [rounds=N] <prompt>` (answer, then critique and revise), `/best [n=N] <prompt>` (sample N, keep the strongest) — see below |
| Memory (self-improvement) | `/memory /remember /reflect /forget /compact` — the agent keeps lessons across sessions in `.agent_memory.json` |
| Planning | `/plan /approve /todo /task` — plan mode, edit approval, a task list |
| Sessions | `/save /resume /go /sessions /new /rename /delete-session`, `/export-sft [path]` (export sessions as SFT training data) — conversations persist to `.agent_sessions/` |
| Model & routing | `/model /models /routing /reasoning` |
| Autonomy | `/loop <goal>` (runs until done or max cycles), `/agent <task>` (spawns a subagent), `/continuous /iterate /autonomous /stream /autocorrect` |
| Media | `/image /audio /video /media /data` |
| Misc | `/upload /paste @file !command #note /hooks /mcp /status /review /commit` |

Tab-completes slash commands and keeps prompt history across sessions
(`pyreadline3` on Windows, stdlib `readline` elsewhere). **Ctrl-C during a
reply stops just that generation** — whatever text had already streamed is
kept, not lost — instead of killing the whole REPL.

### Headless (`cli.py -p`)

`-p/--print "prompt"` answers one prompt and exits, for scripts and CI. Piped
stdin is appended to the prompt (`git diff | python cli.py -p "review this"`);
`-p -` takes the whole prompt from stdin. The project folder is `-C PATH`
(`--project-path`; `-p` used to mean the project path and now means print).

| `--output-format` | stdout |
|---|---|
| `text` (default) | the answer |
| `json` | one object: `type`, `result`, `is_error`, `stop_reason`, `turns`, `tool_calls`, `session_id` |
| `stream-json` | one JSON event per line: `system` (init), `text` (each token), `tool_use`, then the `result` object |

`--json-schema schema.json` asks for a JSON reply matching the schema; the
parsed value is printed (`text`) or put in `structured_output`. It is checked
with `jsonschema` when installed, otherwise with a built-in checker (type,
required, properties, items, enum, additionalProperties). A reply that does
not match goes back to the model once with the errors; a second miss is an error.

Only the result goes to stdout; everything else goes to stderr. Nobody is there
to approve anything, so approval prompts are refused (set `permission_mode:
accept-edits` to let edits through), questions to the user are answered "decide
yourself", an untrusted folder's hooks stay off, and the run counts as
unattended (`sandbox_mode: auto` sandboxes commands). Each run is saved as a new
session. Exit codes: `0` answered, `1` the turn did not finish or the reply did
not match the schema, `2` bad arguments.

### Daemon (`daemon.py`)

`python daemon.py` keeps agent sessions alive in one process so several clients
can share them. It listens on `daemon_host`:`daemon_port` (`127.0.0.1:8766`;
`--port 0` picks a free one) and writes host, port, a random token and its pid to
`~/.autononymous/daemon.json`. As with the web panel, every request needs that
token (`X-Agent-Token` or `Authorization: Bearer`, or set
`AUTONOMOUS_DAEMON_TOKEN`) and a `Host` header naming this machine.
`python daemon.py --stdio` speaks the same protocol over stdin/stdout instead.

The protocol is JSON-RPC 2.0 (`POST /rpc`, or one message per line on stdio):
`initialize`, `session/new {cwd}`, `session/list`,
`session/send {sessionId, text, mode}`, `session/approve {sessionId, requestId, allow}`,
`session/events {sessionId, since}`, `session/close {sessionId}`. Events
(`turn_start`, `text`, `tool_use`, `approval_request`, `turn_end`, `idle`, ...)
stream from `GET /events?session=ID&since=N` as Server-Sent Events, or arrive
as `session/event` notifications on stdio. `core.daemon.DaemonClient` is a
small Python client that finds the daemon through `daemon.json`.

Messages sent while a turn runs:

- `mode: "followup"` (default) waits until the turn ends, then runs as the next turn.
- `mode: "steer"` goes into the running turn: it is added to the conversation
  right after the current batch of tool calls, so the model sees it before its
  next step. Steering that arrives after the last tool batch runs as a follow-up.

When a tool needs approval the turn sends `approval_request` and waits
`daemon_approval_timeout` (300) seconds for `session/approve`; no answer means
refused. At most `daemon_max_sessions` (8) sessions run at once. Untrusted
project hooks stay off. Extra RPCs for clients: `session/state` (history,
tasks, mode, plan mode, model), `session/update` (the same, plus `model`,
`routingMode`, `fastModel`, `reasoningModel`; history and tasks only between
turns), `session/command {name: clear|compact|tasks|models}`, and
`session/events` with `wait` (seconds, up to 30) to long-poll.

**Front ends as clients.** Start the daemon first, then:

- `python cli.py --connect` opens a plain session client: what you type while a
  turn runs steers it, what you type while idle is the next message, `/yes` and
  `/no` answer an approval, `/session` prints the id, `/quit` leaves the session
  running. `--session ID` joins an existing session instead of starting one.
  `cli.py --connect -p "..."` runs one headless turn in the daemon.
- `daemon_connect: true` makes the web panel and the ACP server run every
  conversation in the daemon (`core.remote.RemoteAgent`). Each one is a daemon
  session, so `cli.py --connect --session <id>` (ids from `session/list`) can
  join a conversation started in the browser or the editor.

What a connected front end cannot do: anything that needs the agent in its own
process. The full REPL commands, the web panel's memory and change list,
image description, the `/autonomous` wrappers and the editor's own MCP servers
are not available through the daemon, and ACP lists tool calls by name and
arguments, without their output or diffs.

### Web Panel (`web/server.py`)

A Flask server with a browser chat UI (`web/index.html`, `index.js`,
`styles.css`). Run `start_web_panel.bat` and open the URL it prints:
`http://127.0.0.1:5000/?token=...` (see [Security](#security)).
Supports chat, streaming, file upload, mode/model switching, and the
autonomous task runner, over a JSON/SSE API (`/api/chat`, `/api/chat/stream`,
`/api/upload`, `/api/autonomous/<command>`, `/api/routing`, `/api/clear`,
`/api/modes`, `/api/models`, ...).

- **Stop button** cancels an in-flight reply (streaming keeps whatever text
  already arrived; autonomous mode has no partial output to keep, so it just
  stops).
- **Settings → Routing Mode**: switch between a single model and hybrid
  (separate fast/reasoning model pickers) live, without restarting the
  server — writes through `/api/routing`.
- **Theme toggle** (sidebar moon/sun icon) flips light/dark, saved in
  `localStorage`. **Sidebar toggle** collapses the sidebar away on desktop;
  on narrow/mobile widths it's the usual off-canvas slide-in instead.
- When the agent needs you to choose between options, it can end a reply
  with a fenced ` ```ask ` (single choice, click to send) or ` ```ask-multi `
  (checkboxes + Submit, sent as the chosen options joined with `, `) block —
  see `SYSTEM_PROMPT` in `agent.py` for the exact format.
- "New chat" / switching conversations clears the server's conversation
  state (`/api/clear`) so old context, including anything the model said
  about itself earlier, doesn't bleed into the next conversation. Resuming
  an older conversation does **not** yet replay its history back into the
  live agent — only the newest conversation's turns are ever live on the
  server at once.

> There is a second, separate web backend in this repo, `webui.py`
> (Starlette-based). It is currently **not usable** — its frontend files
> (`web/app.js`, `web/style.css`) were overwritten when the Flask panel's
> files were added to the same `web/` directory under different names. Use
> `web/server.py` via `start_web_panel.bat`, not `webui.py`, until that's
> sorted out.

## Model backends

Set `model_name` in `config.yaml`:

| Backend | `model_name` example | Key |
|---|---|---|
| Ollama (local, default) | `llama3.1:8b` | none |
| Anthropic Claude | `claude-3-5-sonnet-20241022` | `ANTHROPIC_API_KEY` |
| CommandCode AI (gateway to DeepSeek, Kimi, GPT, GLM, Qwen, Gemini, Grok, Mistral, ...) | `commandcode:deepseek/deepseek-v4-pro` | `COMMANDCODE_API_KEY` |
| DeepSeek (direct) | `deepseek:deepseek-chat` or `deepseek:deepseek-reasoner` | `DEEPSEEK_API_KEY` |
| Zhipu GLM (z.ai) | `glm:glm-4.6` | `ZAI_API_KEY` (or `ZHIPUAI_API_KEY`) |
| MiniMax | `minimax:MiniMax-M2` | `MINIMAX_API_KEY` |
| Qwen (Alibaba DashScope) | `dashscope:qwen-plus` | `DASHSCOPE_API_KEY` |
| Kimi (Moonshot) | `kimi:kimi-k2-0905-preview` | `MOONSHOT_API_KEY` |
| xAI Grok | `grok:grok-4` | `XAI_API_KEY` |
| Meta Muse (Meta Model API, US-only preview) | `muse:muse-spark-1.1` | `META_API_KEY` |
| Meta Llama API | `meta:Llama-4-Maverick-17B-128E-Instruct-FP8` | `LLAMA_API_KEY` |
| OpenRouter (470+ models) | `openrouter:anthropic/claude-3.5-sonnet` | `OPENROUTER_API_KEY` |
| [lmarena2api](https://github.com/deanxv/lmarena2api) (self-hosted, LMArena models) | `lmarena:claude-3-5-sonnet-20241022` | `LMARENA_API_KEY` |
| Groq (free tier) | `groq:llama-3.3-70b-versatile` | `GROQ_API_KEY` |
| Cerebras (free tier) | `cerebras:llama3.1-8b` | `CEREBRAS_API_KEY` |
| Mistral AI (free tier) | `mistral:mistral-small-latest` | `MISTRAL_API_KEY` |
| Cohere (free tier) | `cohere:command-r-plus-08-2024` | `COHERE_API_KEY` |
| Pollinations.ai (free, no key required) | `pollinations:openai` | `POLLINATIONS_API_KEY` (optional) |
| Google AI Studio / Gemini (free tier) | `gemini:gemini-2.5-flash-lite` | `GEMINI_API_KEY` |
| Cloudflare Workers AI (free tier) | `cloudflare:@cf/meta/llama-3.1-8b-instruct` | `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` |
| [Ollama Cloud](https://docs.ollama.com/cloud) (hosted) | `ollama-cloud:gpt-oss:120b-cloud` | `OLLAMA_API_KEY` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (local) | `llamacpp:local` | none (`LLAMACPP_API_KEY` if started with `--api-key`) |
| Strata (local) | `strata:<model-id>` | none (`STRATA_API_KEY` if started with `--api-key`) |
| Custom OpenAI-compatible endpoint | any name, with `custom_model_url` set | `CUSTOM_MODEL_KEY` |

> `claude-*` model ids routed through **CommandCode** only work via its
> `/messages` endpoint, not `/chat/completions` — they'll 400 through this
> gateway. Use `claude-*` directly (Anthropic Claude row above) instead.

> **lmarena2api** is a server you run yourself (see its README for the
> Docker command and the `LA_COOKIE`/`CF_CLEARANCE` values it needs from
> lmarena.ai) — this agent just talks to it as an OpenAI-compatible
> endpoint. It defaults to `http://localhost:10088/v1`; that default lives
> in `models.py` (`_LMArenaBackend`) — set the `LMARENA_BASE_URL`
> environment variable (or `.env.local`) if you run it on a different
> host/port, and use whichever model id its README currently lists as
> supported.

> **llama.cpp / Strata** are local OpenAI-compatible servers you start
> yourself; both default to `http://127.0.0.1:8080/v1`. Override with
> `LLAMACPP_BASE_URL` / `STRATA_BASE_URL` (and run one on another port if
> you use both at once). Start `llama-server` with `--jinja`, or it ignores
> tool definitions and the agent can chat but not act:
> `llama-server -m model.gguf --jinja --port 8080`. llama-server answers
> with whatever model it loaded, so any id after `llamacpp:` works. Running
> servers' models show up in the model list automatically.

**Hybrid routing**: set `routing_mode: hybrid` plus `fast_model` and
`reasoning_model` in `config.yaml` to automatically route short/simple
messages to a fast model and long/complex ones (keyword- and length-based
heuristic, no extra classifier call) to a stronger one — exactly one model
handles any given turn. See `/routing` in the CLI or the routing dropdowns
in the web panel.

**Relay routing**: `routing_mode: relay` uses the same fast/reasoning
config and the same complexity check, but for a complex turn the reasoning
model first produces an internal text-only draft (no tool calls), which
gets handed to the fast model as extra context before it produces the
actual reply — so the fast model's answer is informed by the reasoning
model's analysis instead of being replaced by it. A simple turn still just
uses the fast model alone, same as hybrid. This costs one extra model call
on complex turns.

### API keys — never in `config.yaml`

`config.yaml` has no `*_api_key` fields at all — its template,
`config.example.yaml`, is git-tracked, and a real key pasted into a
git-tracked file stays in git history permanently even after the line is
edited again. Every backend reads its key straight from the environment
instead. Put keys in **`.env.local`** (next to the config file or in
`~/.autononymous/`, already in `.gitignore`, loaded automatically on
startup; a variable that is already set wins). `.env.local`
isn't committed to the repo, so it doesn't exist until you create it — copy
`.env.local.example` to `.env.local` and fill in only what you use:

```
COMMANDCODE_API_KEY=your-key-here
ANTHROPIC_API_KEY=your-key-here
DEEPSEEK_API_KEY=your-key-here
OPENROUTER_API_KEY=your-key-here
LMARENA_API_KEY=your-api-secret-here
LMARENA_BASE_URL=http://localhost:10088/v1
GROQ_API_KEY=your-key-here
CEREBRAS_API_KEY=your-key-here
MISTRAL_API_KEY=your-key-here
COHERE_API_KEY=your-key-here
POLLINATIONS_API_KEY=your-key-here
GEMINI_API_KEY=your-key-here
CLOUDFLARE_ACCOUNT_ID=your-account-id-here
CLOUDFLARE_API_TOKEN=your-token-here
OLLAMA_API_KEY=your-key-here
```

A value already set in your shell environment always takes precedence over
`.env.local`.

## Code-quality & reasoning features

These run inside the normal agent loop (`agent.py`) in both interfaces, no
separate setup:

- **Compiler-in-the-loop** (`verify.py`) — right after `write_file` or
  `apply_patch`, the written file is syntax-checked (Python compiled to
  bytecode in memory, JSON/YAML parsed, JavaScript via `node --check`; none
  of it executes the file) and any error is fed back to the model on the
  next step. `Agent.compiler_in_loop` (default `True`) turns it off.
- **Reflection** (`reasoning.py`, `/refine` in the CLI) — draft, critique,
  revise, repeated until the critic approves or the round budget runs out.
- **Best-of-N** (`reasoning.py`, `/best` in the CLI) — sample several
  independent answers and have the model pick the strongest; text-only, no
  tool calls during sampling.
- **Grep search** (`tools.grep_search`, the agent's `grep_search` tool and
  CLI `/grep`) — text/regex search across the project with file paths, line
  numbers, and snippets. Prefer concrete tokens (symbol names, error text)
  over vague natural-language queries.
- **SFT export** (`sft_export.py`, `/export-sft [path]`) — turns saved
  sessions into a standard chat-SFT JSONL file (`{"messages": [...]}` per
  line) for an actual external fine-tuning pipeline. Tool-call turns and
  placeholder/error replies are filtered out; this project doesn't train
  models itself.

## Keyboard shortcuts (CLI)

The terminal REPL carries Claude Code's default keybindings (`keybindings.py`, needs `prompt_toolkit`). Type `?` on an empty prompt, or `/keys`, to list them.

| Keys | Action |
|------|--------|
| Enter | Submit |
| `\` Enter · Ctrl+J · Alt+Enter | Newline |
| Esc | Interrupt the agent while it works (keys typed meanwhile are kept) |
| Ctrl+B | Move the running shell command (agent tool call or `!cmd`) to the background |
| Esc Esc | Clear input; on empty input, rewind to an earlier message |
| Ctrl+C / Ctrl+D | Clear input; press twice on empty input to exit |
| Ctrl+L | Redraw screen |
| Ctrl+R | Reverse-search history |
| Shift+Tab · Alt+M | Cycle permission mode: ask before edits → accept edits → plan |
| Alt+P / Alt+T / Alt+O | Model picker / thinking toggle / fast model toggle |
| Ctrl+T / Ctrl+O | Task list / full transcript |
| Ctrl+G · Ctrl+X Ctrl+E | Edit prompt in `$VISUAL` / `$EDITOR` (notepad on Windows) |
| Ctrl+S | Stash prompt (restored after the next submit) |
| Ctrl+_ | Undo |
| Alt+V (Windows) · Ctrl+V | Paste clipboard image/files/text |
| Tab | Complete `/commands` and `@files` |

**Background commands.** Like Claude Code's Bash tool, `run_command` takes `run_in_background`: the agent decides per command — dev servers, watchers and long builds go to the background and return a job id at once; anything whose result it needs now runs in the foreground. It reads a job's new output with `command_output` and stops it with `kill_command`; when a background job finishes, the agent is told on its next turn. You can push a running foreground command to the background yourself with Ctrl+B, and manage jobs with `/jobs`, `/jobs <id>` (new output) and `/jobs kill <id>`. Esc/Ctrl+C stop foreground commands only; background jobs are stopped when the CLI exits.

Not ported: Ctrl+X Ctrl+K (kill background agents) — subagents here run in the foreground. Without `prompt_toolkit` or a real terminal, the CLI falls back to plain readline input.

## Settings panel (`/config`)

Like Claude Code's `/config`: type `/config` to open a settings panel. Up/Down (or `j`/`k`, Ctrl+P/N) moves, Space toggles a switch, cycles a choice or opens an editor for a number/text, `/` searches, Enter or Esc closes. Each change applies to the running session at once and is written to `config.yaml` — only that line changes, so comments stay. Settings marked `(restart)` (e.g. `restrict_to_project`, `request_timeout`) are saved but take effect next start. If an `AI_AGENT_*` environment variable sets the same key, it still wins at startup and the panel says so.

Without the panel: `/config list` shows everything, `/config <key>` shows one setting, `/config <key> <value>` sets it, e.g. `/config permission_mode plan` or `/config typing_cps 300`. New keys it can save: `permission_mode` (default / accept-edits / plan for new chats), `auto_use_skills`, `typing_animation`, `typing_cps`.

## Editor integration (ACP)

`acp_server.py` lets editors that speak the [Agent Client Protocol](https://agentclientprotocol.com) (v1) run this agent in their own chat panel: Zed, JetBrains IDEs, Neovim (CodeCompanion, avante.nvim), Emacs (agent-shell). Cursor and Antigravity do not host third-party ACP agents; run `start_cli` in their terminal instead.

What the editor gets: streamed replies, each tool call with an icon, file location and a diff for edits, Allow / Always allow / Reject prompts (no "always" for irreversible actions such as deleting files), the task list as a plan, a mode picker (Ask / Accept edits / Plan, the same modes as Shift+Tab), Stop (cancels the turn and the running command), saved conversations you can reopen (`.agent_sessions/`), MCP servers configured in the editor, and the slash commands `/clear`, `/compact`, `/model`, `/tasks` plus your `.commands/*.md`.

Run `start_cli` once first so `.venv` exists, then point the editor at the venv's Python and `acp_server.py` (absolute paths). Zed, in `settings.json`:

```json
{
  "agent_servers": {
    "AI Agent": {
      "command": "C:/path/to/Autononymous/.venv/Scripts/python.exe",
      "args": ["C:/path/to/Autononymous/acp_server.py"]
    }
  }
}
```

On Linux/macOS the Python is `.venv/bin/python`. The project the editor has open is the agent's project; `config.yaml` (model, keys, MCP servers) is read as usual. To debug, add `"--log", "C:/path/to/acp.log"` to `args`: it records every JSON-RPC message (prompts and file contents included, so delete it afterwards). stdout carries only protocol messages; everything else goes to stderr, which editors show in their agent log.

Not supported yet: image and audio prompts, `ask_user_question` (the agent asks in its reply instead), and editing through the editor's unsaved buffers (files are written to disk and the editor reloads them).

## Security

The agent can run shell commands and edit files, so the defaults are locked down.

**Web panel.** It binds to `127.0.0.1` only (`web_host` in `config.yaml`, or
`AI_AGENT_WEB_HOST`). At startup it generates a random token and prints it in the
URL; open that exact URL once and the token is kept in an HttpOnly cookie (the
page then redirects so it leaves the address bar). Every `/api/*` call needs the
token, as that cookie, an `X-Agent-Token` header, or `Authorization: Bearer`.
Requests whose `Host` header is not `localhost`/`127.0.0.1`/`::1` are rejected
(DNS-rebinding guard) and CORS allows only the panel's own origin. The panel also
applies `permission_mode` (`plan`, `default` = ask before edits, `accept-edits`).
Setting `web_host` to `0.0.0.0` exposes it to your network over plain HTTP: the
Host check is then skipped and the token is the only protection. Port:
`AI_AGENT_WEB_PORT` (default 5000).

**Trusted folders.** A project's `.agent/settings.json` hooks run shell commands
automatically, so they load only from folders you have trusted. The CLI asks once
(`Trust this folder and run its hooks? [y/N]`; no terminal means no); the ACP
server asks through an editor permission prompt on the first message; the web
panel cannot ask and simply skips them. Trust is remembered in
`~/.autononymous/trusted_folders.json`, a JSON list of folder paths (trusting a
folder trusts everything under it). Edit that file to add or revoke. Set
`AUTONOMOUS_HOME` to keep it elsewhere.

**Secrets stay out of child processes.** `run_command`, background jobs, hooks and
`run_python` get a copy of the environment without any variable whose name
contains `TOKEN`, `SECRET`, `PASSWORD`, `KEY` or `CREDENTIAL` (case-insensitive),
or whose value looks like a private key. To let specific names through, list them:

```yaml
env_passthrough: [GITHUB_TOKEN, AWS_PROFILE]
```

**Other guards.** The git tools pass arguments as a list and never go through a
shell, so a file name or commit message cannot inject commands. `http_request` is
read-only only for `GET` and `HEAD`; any other method is a write, blocked in plan
mode and subject to approval. Subagents inherit plan mode and the approval
setting of the agent that started them.

## Editing, undo and long sessions

**Edits.** `apply_patch` must match exactly once (add surrounding lines, or pass
`replace_all`). It tries the exact text, then the text with curly quotes, dashes
and special spaces folded to ASCII, then line by line ignoring trailing
whitespace; a miss is reported with the closest lines and their numbers, and a
fuzzy match is never applied. CRLF/LF and a BOM are kept, and writes are atomic
(temp file + replace, retried when Windows has the file briefly locked). An
existing file must have been read, and be unchanged since, before
`write_file`/`apply_patch` will change it (`require_read_before_edit`).

**Checkpoints, `/undo`, `/rewind`.** Before every batch of file-changing tool
calls the project is snapshotted into a private git repository under
`~/.autononymous/history/<project>` (`checkpoint_dir`); your own `.git` is never
touched. `/undo [file]` steps back one change at a time. `/rewind` (or `Esc Esc`
on an empty prompt) goes back to before an earlier message and restores the
files and the conversation together; `/rewind N --files` or `--conversation`
does one half. A rewind is itself snapshotted first. Needs `git`; files ignored
by your `.gitignore` and anything outside the project folder are not covered.
`.bak` files are no longer written. Turn off with `checkpoints: false`.

**Context window.** `context_window` (tokens, `0` = automatic) overrides a
per-model table; a llama.cpp server is asked for its real `n_ctx`. The same
value is sent to Ollama as `num_ctx` (table values are capped at 32768 unless you
set it, because Ollama allocates memory for all of it). Auto-compaction triggers
at `compact_at_percent` of the window and no longer needs persistent memory.
It cuts only at a plain user message, and if the summary comes back empty or the
context would not shrink, history is kept and auto-compaction stops for the
session. Token counts are estimated as 0.33 per ASCII character and 1.5 per
other character.

**Loop detection.** `loop_detection` (on) stops the same tool call with the same
arguments `loop_tool_repeat` (5) times in a row, and a 50-character passage of
prose repeated 10 times (code fences ignored). In `/loop` and `/autonomous` the
model is told to change strategy; interactively you are asked. `loop_llm_check`
(off) adds a cheap-model judgement after turn 30 (`loop_check_model`, default
`fast_model`), halting above 90% confidence. Tool-call arguments that are not
valid JSON are reported back to the model instead of becoming `{}`.

## Subagents, sandbox, verification and tool discovery

### Subagents

`spawn_agent` runs a subagent in the background by default (`run_in_background: true`) and returns an id at once. When it finishes, a notice rides on your next message; `agent_result` fetches the answer (`wait: true` blocks until it is done). `run_in_background: false` blocks and returns the answer directly, as before.

- `isolation: worktree` gives the subagent its own git worktree under `.autononymous/wt/<id>` (uncommitted edits to tracked files are carried over). Its edits never touch your checkout; the result includes the diff, and `apply_agent` merges it back (`git apply`, then `--3way`) or throws it away (`discard: true`). A conflicting apply keeps the worktree so nothing is lost.
- `resume_from: <id>` continues a finished subagent with its history.
- Caps: `subagents.max_concurrent` (default 4) background subagents at once, `subagents.max_depth` (default 2) levels of subagents spawning subagents.
- A subagent is never looser than its parent: plan mode, approval and sandbox mode carry down; a background subagent has nobody to ask, so anything that needs approval is refused.

### Command sandbox

`sandbox_mode` limits where `run_command`, background jobs and the `run_python` worker can write:

| Mode | Commands may write to |
|------|----------------------|
| `off` | anywhere you can |
| `read-only` | a private temp dir only |
| `workspace-write` | the project and a private temp dir; `.git` and `.autononymous` stay read-only |
| `auto` (default) | `workspace-write` in every session |

The private temp dir is `~/.autononymous/sandbox-tmp/<hash>`; `TEMP`, `TMP` and `TMPDIR` point at it.

Backends, none of which are installed for you:

- **Windows**: built in (ctypes, no dependencies). Commands run on a restricted token (`CreateRestrictedToken` with `DISABLE_MAX_PRIVILEGE | LUA_TOKEN | WRITE_RESTRICTED`) whose restricting SIDs are a per-workspace synthetic SID kept in `~/.autononymous/sandbox.json`, Everyone and your logon SID. The project and temp dir get an inheritable ACE that lets that SID write; `.git` and `.autononymous` get a deny ACE. The first sandboxed command in a big project takes a moment while Windows propagates that ACE. Each command runs in a Job Object that kills everything it started when it ends. The command shares the agent's console (a restricted process cannot create one of its own); an agent started without a console allocates a hidden one.
- **Linux**: `bwrap` (bubblewrap, e.g. `apt install bubblewrap`): `/` bound read-only, project and temp writable, `--unshare-pid`.
- **macOS**: `sandbox-exec` with a deny-by-default profile that allows writes only under the project and temp dir.

When containment is requested but no backend works, commands are refused (fail closed) rather than run unsandboxed. `restrict_to_project: true` forces workspace-write containment for shell and Python, even if `sandbox_mode` is set to `off`. While the sandbox is on, deleting a file through a symlink or junction inside the project is refused.

| Capability | Enforcement point |
|------------|-------------------|
| Agent file tools | `restrict_to_project`, tool metadata and per-call approval |
| Shell / Python writes | OS sandbox (`sandbox_mode`); fails closed if unavailable |
| Shell / Python reads and egress | Host permissions / network policy; not constrained by this sandbox |
| HTTP tools | Public-address preflight, redirect revalidation, response byte cap; mutating methods require approval |
| MCP tools | Explicit approval required for every call until effects are classified |
| Desktop / GUI control | Tool-specific confirmation callback |

Not covered yet: **network egress is not blocked** by the OS sandbox, and reads are not limited (a command can read anything you can). HTTP DNS checks run immediately before each request but do not pin the validated address into the transport connection; use an egress proxy or connection-pinning transport for a hard DNS-rebinding guarantee. MCP servers run outside the shell sandbox; external MCP calls now require an explicit approval callback. The agent's file tools use approval, plan mode and `restrict_to_project`. On Windows, a project folder whose ACL grants write only through `OWNER RIGHTS` (what Python's `mkdir(mode=0o700)` creates) is not writable from the sandbox; normal folders inherit an ACE for your user and work.

### Verification

Three tiers check what the agent writes:

1. **Always**: Python, JSON and YAML are parsed after every write; JavaScript with `node --check` when Node is installed. An edit that turns a file that parsed into one that does not is **rolled back** byte for byte, and the model is told why (`verify_rollback: true`). An already broken file may stay broken.
2. **tree-sitter** (optional, `pip install tree-sitter-language-pack`): the same rollback rule for about 20 more languages (JS/TS, Go, Rust, Java, C/C++, Ruby, PHP, C#, ...), and symbol outlines (`get_outline`) for non-Python files. `verify_treesitter: off` disables it.
3. **Language server** (optional): `get_diagnostics` asks pyright, `ruff server` or `typescript-language-server` (whichever is on `PATH`) for type and lint errors in the files you changed, keeping only diagnostics inside the project. Language servers are slow to start, so this runs only when asked, or after `git_commit` with `lsp_diagnostics: on`. `lsp_timeout` (default 20 s) bounds each run.

### Tool discovery and skills

With more than `tool_discovery_threshold` (12) tools in total, which is always the case with the built-ins, only the core tools are sent to the model: file read/write/patch, grep, list, `run_command` and the task list, plus `search_tools`, `load_tools` and `read_skill`. The model finds the rest by describing what it needs (`search_tools("fetch a web page")`, BM25 over names, hints and descriptions) and loads them with `load_tools`. Loaded tools are appended in load order, so the tool list only ever grows at the end and a provider's prompt cache stays valid. MCP tools are discovered the same way. `tool_discovery: off` sends every tool every time (the old behaviour); `on` forces discovery even with few tools.

Skills are listed in the prompt by name and description only; `read_skill` returns the full instructions. Skills selected for a request (named, or matched automatically) are still inlined, but their bodies share a budget of `min(skill_budget_tokens, skill_budget_percent × context window)` tokens (20 000 and 15 % by default). When the selection is over budget, the largest skill is listed as name-only until it fits.

## Hooks, instructions and memory

### Hooks

Hooks are shell commands listed in `.agent/settings.json` (project, trusted folders only) and `~/.autononymous/settings.json` (every project, `global_hooks: true`; global hooks run first). Events: `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `UserPromptSubmit`, `Stop`, `SessionStart`, `SessionEnd`, `PreCompact`, `PostCompact`, `SubagentStart`, `SubagentStop`, `PermissionDenied`, `PermissionRequest`, `ConfigChange`.

- A `PreToolUse` hook may return `permissionDecision` `allow`, `deny` or `ask`. `ask` forces the approval prompt even where the call would have run on its own; with nobody to answer (no approver attached), the call is refused.
- `PermissionRequest` runs only at the moment a person would be asked. `allow` answers the prompt, `deny` refuses; anything else asks as usual. It replaces the prompt and nothing more: plan mode, a `PreToolUse` deny, path containment and the permission rules still win.
- Output longer than `hook_output_max_chars` (3000) is saved under `~/.autononymous/hook-output/<session>/` and the model gets a preview plus the file path, instead of the whole text.

### Instruction files

`instruction_files` (`CLAUDE.md`, `AGENTS.md`, `GEMINI.md`, `.agentrules`, `AGENT.md`) are read from `~` and `~/.autononymous` (`instructions_from_home`), the repository root, and every folder from the root down to the working directory; the most specific comes last. A token `@path/to/file.md` imports that file, followed up to `instruction_import_hops` (4) levels; cycles are skipped. Set `AUTONOMOUS_USER_HOME` to read the home files from somewhere else.

Path-scoped rules live in `.agent/rules/*.md`. A rule whose front matter has `paths: ["src/**/*.py"]` joins the system prompt the first time a matching file is read or edited; a rule without `paths` is always on. Rule text sits in the dynamic part of the system prompt, so it survives compaction. Turn off with `path_rules: false`.

### Memory

With `memory_index: true`, memory is a `MEMORY.md` index in `<project>/.agent/memory` (`memory_dir`), one line per entry, sent in every prompt capped at 200 lines / 25 KB. `remember` with a `topic` appends to a topic file (`<topic>.md`) and links it from the index; `read_memory` opens a topic file. Lessons from the old `.agent_memory.json` move into `MEMORY.md` on first load. `MEMORY.md` is only rewritten when lessons change during the session, so hand edits are kept.

## Configuration

Everything lives in `config.yaml`: `~/.autononymous/config.yaml` for an
installed agent, or the `config.yaml` next to `cli.py` in a source checkout
(`AI_AGENT_CONFIG` overrides both). Start from `config.example.yaml`. Key sections:

- **Model & routing**: `model_name`, `routing_mode`, `fast_model`,
  `reasoning_model`, `reasoning_enabled`
- **Limits**: `max_context_turns`, `max_iterations`, `command_timeout`,
  `request_timeout`
- **Memory**: `memory_path`, `memory_max_lessons`, `compact_threshold`, `memory_index`, `memory_dir`
- **Instructions & hooks**: `instruction_files`, `instruction_import_hops`, `instructions_from_home`,
  `path_rules`, `global_hooks`, `hook_output_max_chars` (see [Hooks, instructions and memory](#hooks-instructions-and-memory))
- **Autonomous features**: `enable_auto_continuation`, `enable_iteration`,
  `enable_loops`, `enable_task_decomposition`, `enable_self_correction`,
  `enable_streaming`, plus their `max_*` / timeout counterparts
- **Security**: `web_host`, `env_passthrough` (see [Security](#security))
- **Daemon**: `daemon_host`, `daemon_port`, `daemon_max_sessions`, `daemon_approval_timeout`, `daemon_connect`
  (see [Daemon](#daemon-daemonpy))
- **Editing & sessions**: `require_read_before_edit`, `checkpoints`, `checkpoint_dir`,
  `checkpoint_timeout`, `context_window`, `loop_detection`, `loop_tool_repeat`,
  `loop_llm_check`, `loop_check_model` (see [Editing, undo and long sessions](#editing-undo-and-long-sessions))
- **MCP servers**: `mcp_servers` — stdio or remote tool servers the agent
  connects to at startup (filesystem access is enabled by default)

## Project layout

```
Autononymous/
├── __init__.py                                  # Package entry: autononymous / -web / -daemon / -acp launchers
├── cli.py                                       # Terminal REPL
├── agent.py                                     # Core agent loop, tool dispatch, hooks/memory wiring
├── models.py                                    # Model backends (Ollama, Anthropic, hosted APIs), hybrid routing
├── acp_server.py                                # Agent Client Protocol server for editors (Zed, JetBrains, ...)
├── daemon.py                                    # Shared-session daemon (wraps core/daemon.py)
├── webui.py                                     # Starlette web backend — currently broken, see above
├── web/
│   ├── server.py                                # Flask web backend (start_web_panel.bat/.sh) — the working one
│   └── index.html, index.js, styles.css
├── core/
│   ├── turn.py, context.py, tokens.py           # Turn lifecycle, context window, token estimate
│   ├── tool_def.py, tools_registry.py           # Tool definitions and registry
│   ├── tool_dispatcher.py, tool_handlers.py     # Tool routing and handlers
│   ├── streaming_executor.py                    # Run read-only tools while the reply streams
│   ├── permissions.py, trust.py                 # Tool permissions, trusted project folders
│   ├── sandbox.py, sandbox_win.py, safe_env.py  # Command sandbox, scrubbed child env
│   ├── edit_engine.py, checkpoints.py           # Exact-match edits, shadow-git checkpoints
│   ├── loop_detection.py                        # Spot an agent going in circles
│   ├── background.py                            # Background shell commands
│   ├── subagents.py, worktree.py                # Background subagents, git worktree isolation
│   ├── tool_search.py                           # BM25 tool discovery (search_tools / load_tools)
│   ├── headless.py                              # cli.py -p: one prompt, text/json/stream-json
│   ├── daemon.py, remote.py                     # Daemon (JSON-RPC, HTTP/SSE) and its client
│   ├── rules.py                                 # Instruction files, @imports, .agent/rules
│   ├── lsp.py                                   # Minimal LSP client for get_diagnostics
│   └── exceptions.py, logger.py
├── agentic/                                     # Technique library: reasoning, search, memory, training
├── autonomous.py                                # /continuous, /iterate, /autonomous, /stream, /autocorrect
├── reasoning.py                                 # Reflection loop + best-of-N
├── verify.py                                    # Syntax checks, tree-sitter outlines, edit rollback
├── tools.py                                     # File, git, shell, grep/outline tools
├── memory.py                                    # Persistent cross-session memory
├── sessions.py                                  # Save/resume conversations
├── hooks.py                                     # PreToolUse/PostToolUse/UserPromptSubmit/Stop hooks
├── skills.py                                    # Claude-style SKILL.md loading
├── skills/                                      # Bundled skill definitions
├── mcp_client.py                                # MCP server connections
├── media.py                                     # Image/audio/video analysis
├── data_analysis.py                             # CSV/TSV/JSON data profiler
├── settings_panel.py                            # /config settings panel
├── keybindings.py                               # Prompt keyboard shortcuts
├── diffutil.py                                  # Shared diff computation
├── sft_export.py                                # Saved sessions -> chat-SFT JSONL
├── config.py                                    # Settings loading and defaults
├── config.example.yaml                          # Settings template (copy to config.yaml)
├── .env.local.example                           # API key template (copy to .env.local)
├── pyproject.toml                               # Packaging: pipx/uv install, console scripts
├── requirements.txt                             # Dependencies
├── start_cli.bat/.sh, start_web_panel.bat/.sh   # Run from a source checkout
├── docs/                                        # Audit notes, Claude Code techniques
└── LICENSE                                      # MIT
```

## Troubleshooting

**`[WinError 5] Access is denied` on `.agent_sessions\*.json.tmp`** — a
transient Windows file lock (antivirus scan, or two agent processes saving
the same session at once). Session saves retry automatically with backoff;
if it persists, check for and close duplicate running `cli.py`/`web/server.py`
instances (`tasklist /FI "IMAGENAME eq python.exe"`).

**`Fatal error in launcher`** — see "Use `python -m pip`, not bare `pip`"
above.

**`402 Payment Required` from Ollama** — you selected a `:cloud`-suffixed
model (e.g. `deepseek-v4-pro:cloud`), which routes through Ollama's paid
hosted tier, not your local install. Switch to a model you've actually
pulled (`ollama list`) or to CommandCode AI.

**Web panel: `ModuleNotFoundError: No module named 'flask'`** — your venv's
dependencies didn't install; run
`.venv\Scripts\python.exe -m pip install -r requirements.txt` manually.

## License

[MIT](LICENSE)
