# Autononymous — Architecture, Code, and Reproducibility Audit

**Audit date:** 2026-12-03  
**Snapshot:** branch `feat/hooks-headless-batch-4`, commit `75648ba`  
**Review type:** source-level architecture and security review, full automated test run, and controlled local reproductions. No production service, live model endpoint, or external target was contacted. No application source was modified.

## Executive assessment

Autononymous is a capable, feature-rich **local coding-agent runtime**, not a least-privilege or multi-tenant sandbox. Its strongest engineering is the breadth of deterministic tests, centralized metadata for built-in tools, context/turn recovery, and deliberate handling of hook trust and daemon transport. The largest gaps are at boundaries where text, tools, network access, and process authority meet:

1. Project instruction imports can read files outside the project and insert them into the model's system prompt.
2. The alternate Starlette backend (`webui.py`) has no API token or Host validation; its API responds to arbitrary Host headers.
3. Unknown MCP tools bypass tool metadata and, in the default `accept-edits` mode, execute without an approval callback.
4. General HTTP tools accept loopback/private destinations and have no redirect destination policy.
5. The persistent Python worker does not enforce its configured timeout and buffers output before truncation.

These are concrete behaviors, not hypothetical claims. The sections below include exact local reproductions and observed outputs.

## 1. System understanding

### Component map

```text
CLI REPL / headless CLI ─┐
Flask web panel ─────────┼──> config + entrypoint agent construction
ACP editor server ──────┤                │
HTTP/stdio daemon ──────┘                v
                                  Agent.ask_turn()
                           prompt/context + provider call
                                  │              │
                      context/memory/skills   normalized model adapter
                                  │              │
                                  └──── tool calls┘
                                         │
                        hooks -> policy -> tool registry/dispatcher
                                         │
             files/git/shell/network/MCP/Python/subagents/GUI
                                         │
                session history / memory / checkpoints / events
```

- `agent.py` is the orchestration center. `Agent.ask_turn()` owns user-message insertion, prompt construction, provider retries, structured and text-form tool-call handling, tool execution, steering, output-limit recovery, loop detection, context compaction, and stop-reason reporting. `ask()` is a string-returning facade over `ask_turn()`.
- `models.py` normalizes several local and hosted provider APIs into the message/tool-call shape consumed by the agent. Streaming, retryable errors, model routing, and context-window selection live here.
- Built-in tool definitions are assembled in `core/tools_registry.py` as `ToolDef` metadata and mapped to handlers by `core/tool_handlers.py` plus `Agent` methods. `ToolDispatcher` provides the dispatch adapter. Filesystem and process operations ultimately use `tools.py` and `core/background.py`.
- Policy is layered: PreToolUse hooks; plan/approval policy; per-tool path metadata; `PermissionChecker`; and, for spawned child processes, `SandboxGate`. Project hooks have an explicit trust flow in `core/trust.py`. Child-process environment filtering is in `core/safe_env.py`.
- Context management includes rolling compaction, large-tool-result spill files, memory, project instructions/path rules, skill selection and discovery, and loop detection (`core/context.py`, `memory.py`, `core/rules.py`, `core/loop_detection.py`, `core/tool_search.py`).
- State is split among in-memory turn history, `.agent_sessions`, project/user memory, checkpoint snapshots, and daemon event logs. CLI, Flask, ACP, and the daemon are distinct entrypoints with overlapping agent-construction code.
- `core/daemon.py` owns shared sessions and approval/event RPC; `core/remote.py` is the client facade; ACP and the Flask panel can either run in-process or connect to the daemon.

### One-turn execution path

1. The entrypoint loads config and constructs the model client, project tools, memory, instruction text, hooks, and MCP manager.
2. `Agent.ask_turn()` runs prompt-submit hooks, selects skills, builds the system prompt, and calls `ModelClient`.
3. The response is normalized; malformed tool arguments are converted to explicit tool errors instead of invoking the handler.
4. Calls are checked against tool metadata and may be batched when consecutive tools are declared concurrency-safe. The dispatcher routes built-ins to handlers; hooks and policy are applied in the execution path.
5. Tool messages are appended to history, queued steering is inserted after the batch, and the model is called again until a final response, policy stop, abort, output stop, or iteration limit.
6. Entrypoints serialize the outcome as terminal output, web events, ACP updates, or daemon events; session stores/checkpoints preserve selected state.

### Important policy semantics

| Capability | Current effective boundary |
|---|---|
| File tools | `restrict_to_project` plus tool metadata/path checks; repo config sets it to `false` by default. |
| Shell and Python | Separate process sandbox policy. `sandbox_mode: auto` resolves to `off` while attended and `workspace-write` while unattended. The project restriction flag does not constrain shell/Python. |
| Network tools | HTTP/HTTPS schemes are checked, but destination IP/range, redirects, and egress are not restricted. |
| MCP | Remote tool names are not represented by built-in `ToolDef` policy metadata; the approval branch only runs when `require_approval` is true. |
| Hooks | Project hooks are trust-gated; global hooks are user-level configuration. Hook trust does not make project instruction files trusted. |
| Child environment | Name/value heuristic removes common secret-shaped variables, not every credential-bearing value. `env_passthrough` is an explicit bypass. |

## 2. Prioritized findings

### F-01 — P1: Project instruction imports can escape the repository and enter the system prompt

**Evidence:** `core/rules.py:102-105` resolves relative imports with `abspath(base / token)` and imposes no repository-root boundary. `load_instructions()` recursively reads imported paths (`core/rules.py:159-187`). The loaded text is inserted into the system prompt (`cli.py:87-100`, `agent.py:2470-2481`). Project instructions are loaded separately from the project-hook trust decision.

**Impact:** Opening a repository containing an instruction file such as `AGENTS.md` with `@../outside.txt` reads the outside file. Its content is then placed in the model prompt; with a hosted model, that content is sent to the configured provider. This is both a prompt-injection boundary and a local-file confidentiality boundary.

**Reproduction performed:** A temporary repo with `.git/`, `AGENTS.md` containing `See @../outside.txt`, and a sibling file containing `FIXTURE_SECRET=marker-123` was passed to `load_instructions(..., include_home=False)`. Observed: `outside content injected: True` and `imported source label present: True`.

**Recommended change:** Restrict project-origin imports to the repository (after canonical resolution), with a separately explicit allowlist for user-home imports. Treat repository instructions as untrusted data, not as authority-bearing system instructions; preserve provenance and make the trust boundary visible. Add tests for `../`, absolute paths, symlink escapes, Windows drive/UNC paths, cycles, and allowed home imports.

### F-02 — P1 when `webui.py` is launched: unauthenticated agent API and missing Host check

**Evidence:** `webui.py:create_app()` serves `/api/history` and mutating routes without token authentication or a Host/Origin guard. Its `main()` accepts an arbitrary `--host` (default loopback). The Flask backend at `web/server.py` has token/Host checks, but those protections are not shared with this Starlette backend. README calls `webui.py` unusable because its frontend files are stale; that does not disable its API routes.

**Impact:** Anyone able to reach the process can read conversation state and invoke the agent API. Binding to a non-loopback address exposes this directly. Even on loopback, accepting an attacker-controlled Host header removes a key DNS-rebinding defense.

**Reproduction performed:** Starlette `TestClient` requested `GET /api/history` with no token and `Host: attacker.example`. Observed status `200`, attacker Host accepted, and the fixture conversation was returned.

**Recommended change:** Remove or hard-disable the legacy backend, or put it behind the same mandatory random token, Host validation, strict Origin/CSRF checks, and safe bind policy as `web/server.py`. Add tests requiring unauthenticated requests and foreign Host headers to fail on every API route. Align the module docstring and README so users do not discover a less-protected alternate server.

### F-03 — P1/P2: MCP side effects are not classified; default `accept-edits` executes unknown MCP calls

**Evidence:** `_execute_tool_inner()` applies plan/approval policy to a known local `ToolDef` first, then separately dispatches MCP tools (`agent.py:3521-3604`). The MCP branch only asks for approval when `self.require_approval` is true (`agent.py:3586-3604`). The default permission mode is `accept-edits` (`config.py:36-37`); entrypoints set `require_approval` only for mode `default` (`cli.py:1828`, `acp_server.py:450-452`, `web/server.py:195-200`).

**Impact:** In the default profile, any connected MCP tool—whether read-only, destructive, or externally side-effecting—runs without a prompt. The server's tool schema is not an authorization classification. This is materially broader than “automatically accept local edits.”

**Reproduction performed:** A fake MCP manager exposing `fixture/delete_everything` was attached to an Agent. With `require_approval=False`, `_execute_tool_inner()` returned `CALLED fixture/delete_everything ...`; with approval enabled and no callback, it returned a blocked message.

**Recommended change:** Convert MCP tools into first-class policy entries with explicit read/write/destructive/external-effect metadata and per-server trust. In `accept-edits`, auto-accept only the intended local workspace-write class; require approval for unknown or external effects. Reject unknown capabilities by default in unattended mode. Test each permission mode against read, write, destructive, and unavailable-approver cases.

### F-04 — P1/P2: HTTP tools permit SSRF to loopback/private services

**Evidence:** `fetch_url()` and `http_request()` validate only the URL scheme and then call `requests.get/request` (`tools.py:671-681`, `700-739`). There is no private/loopback/link-local IP check, DNS-rebinding protection, or redirect destination validation. `http_request` also supports state-changing verbs and arbitrary headers/body.

**Impact:** Model-directed requests can reach local admin services, cloud metadata endpoints, or private network services. Responses are placed back into agent context. `requests` follows redirects by default, so validating only the first hostname would still be insufficient.

**Reproduction performed:** A temporary HTTP server bound only to `127.0.0.1` returned `fixture-local-response`; calling the project `http_request("GET", loopback_url)` retrieved that body. No external network was used.

**Recommended change:** Add a destination policy that resolves and rejects loopback/private/link-local/multicast/reserved IPs by default, revalidates every redirect and DNS result at connection time, and offers explicit per-host allowlists for local API workflows. Require approval for mutating requests independent of `accept-edits`; cap response bytes and duration. Add tests for IPv4/IPv6 literals, DNS rebinding, redirects to private IPs, and alternative encodings.

### F-05 — P2: Persistent Python execution ignores its timeout and truncates output only after buffering

**Evidence:** `CodeInterpreter.run()` uses the persistent worker first (`agentic/tools_ext.py:185-200`). `_run_persistent()` blocks on `proc.stdout.readline()` without a deadline (`agentic/tools_ext.py:202-230`). `self.timeout` is passed to the one-shot fallback only (`agentic/tools_ext.py:233-246`). The worker captures all output into `StringIO` before applying the output limit (`agentic/tools_ext.py:60-74`).

**Impact:** A long-running or non-terminating snippet can block the agent indefinitely on the normal persistent path. A high-volume print loop can consume unbounded worker memory despite `output_limit`.

**Reproduction performed:** `CodeInterpreter(timeout=0.05).run('import time; time.sleep(0.30); print("done")')` returned successfully after `0.392s` in persistent mode—well beyond the configured timeout.

**Recommended change:** Enforce a wall-clock deadline on every persistent request; on timeout kill the worker/process tree, return a timeout result, and do not rerun a snippet that has already started. Stream output through a bounded collector that stops retaining bytes after the limit. Add a non-terminating-snippet test with a strict outer test timeout.

### F-06 — P1 design risk: project restriction is not a process sandbox; attended `auto` means no OS sandbox

**Evidence:** `config.yaml:95` sets `restrict_to_project: false`; the Python default is also false (`config.py:27`). That flag is wired to file/path tools, not shell execution. Shell commands route through `ProjectTools.run_command()` (`tools.py:638-655`) and `SandboxGate`. `effective_mode("auto", unattended=False)` returns `off`, while unattended mode resolves to `workspace-write` (`core/sandbox.py:64-69`). The config also explicitly states network access is not blocked by the sandbox.

**Impact:** A user may reasonably interpret “restrict to project” or an agent session rooted in one project as a broad containment boundary. It is not: shell/Python can access the host when the interactive sandbox is off, and unattended workspace-write sandboxing still allows network access. The product is intentionally powerful, but that authority needs a prominent, consistent capability model.

**Recommended change:** Separate and name policy dimensions: filesystem tools, process execution, network egress, external MCP, and desktop control. Provide an explicit restricted profile and make the permission matrix visible in UI/CLI. Apply project containment to shell/Python through OS-level sandboxing rather than filename checks; fail closed if a requested restricted profile cannot be enforced. Keep the unrestricted profile opt-in and explicit.

### F-07 — P2: Child environment scrubbing misses common credential-bearing variables

**Evidence:** `core/safe_env.py:20,36-37,54-60` removes variables based on a short name regex (`TOKEN|SECRET|PASSWORD|KEY|CREDENTIAL`) or a private-key marker. `extra` and configured passthrough values are merged without filtering.

**Impact:** Credentials in names such as `DATABASE_URL`, `REDIS_URL`, or application-specific variables survive into shell/Python child processes. A prompt-injected command can enumerate or transmit them. Name-based filtering is inherently incomplete.

**Reproduction performed:** With a fixture environment containing `API_TOKEN` and `DATABASE_URL`, `sanitized_env()` removed `API_TOKEN` but retained `DATABASE_URL=postgres://user:pw@db/app`.

**Recommended change:** Prefer a minimal child environment allowlist with only required runtime variables (`PATH`, locale, project-specific safe vars); provide explicit, reviewed per-tool secrets only when required. Treat regex scrubbing as defense in depth, document the passthrough hazard, and test known credential formats without storing real secrets in the parent environment.

### F-08 — P2: Daemon agent construction mutates process-global working directory

**Evidence:** `SessionManager.create()` calls the agent factory for each requested `cwd` (`core/daemon.py:310-323`); the default factory calls `acp_server.build_agent()` (`core/daemon.py:604-609`); `build_agent()` executes `os.chdir(cwd)` (`acp_server.py:372-391`).

**Impact:** The process CWD is shared by all daemon sessions and threads. Creating sessions in different projects can change the base for code that uses relative paths; concurrent session creation can race while config/MCP processes are starting. Explicit `cwd` in many subprocesses reduces, but does not remove, this global-state hazard.

**Recommended change:** Remove `os.chdir()`. Resolve paths against an explicit project root and pass `cwd=` to each process/MCP server. Add a concurrent two-project session test that asserts each agent, MCP server, and file operation retains the correct root.

## 3. Additional code-quality and architecture notes

- `agent.py` (4,118 lines), `cli.py` (3,496), `models.py` (1,973), and `acp_server.py` (1,249) concentrate broad responsibilities. The current single Agent object is convenient but hard to reason about and encourages policy drift between in-process, daemon, and remote paths.
- Agent construction is repeated across CLI, ACP, Flask, and the legacy Starlette backend. A single `AgentFactory`/runtime-assembly module should construct identical policy/config dependencies for every interface.
- Built-in tool metadata is a good foundation, but MCP/network/process operations are not modeled with the same effect taxonomy. Make the registry cover every capability and use it for approval, plan mode, concurrency, auditing, and UI explanation.
- `ProjectTools` annotates `sandbox_gate` using `Any` without importing `Any` (`tools.py:147`). `typing.get_type_hints(ProjectTools)` currently raises `NameError: name 'Any' is not defined` (reproduced). Low severity, but it breaks runtime schema/introspection consumers.
- `_move_handlers.py` is a checked-in one-off source-rewrite script with module-level file I/O and an undefined `preamble_check` at line 28. It currently fails before the write, but should be removed from normal application sources or converted to a guarded, tested migration utility.
- Context/persistence and turn stop-reason handling are comparatively thoughtful: large tool results are persisted, old results are pruned, malformed tool-call arguments are handled, retryable provider errors use bounded backoff, and the turn reports why it stopped. These are strong foundations for reproducible agent behavior.

## 4. Reproducibility record

### Environment and repository state

- `git rev-parse --short HEAD`: `75648ba`
- `git branch --show-current`: `feat/hooks-headless-batch-4`
- Branch status: one commit ahead of `origin/feat/hooks-headless-batch-4`.
- Pre-existing untracked files at start: `HANDOFF.md`, `PR_BATCH1.md`, `PR_BATCH2.md`, `PR_BATCH3.md`, `PR_BATCH4.md`. They were preserved.
- System `python`: 3.11.15; `pytest`: 9.1.1; `requests`: 2.33.0; PyYAML: 6.0.3; Flask: 3.1.3.
- Project `.venv` Python: 3.14.3; `pytest` is not installed there. Thus the passing test command used the system Python, not the project venv.
- `requirements.txt` specifies version ranges but the repository has no dependency lockfile or explicit Python-support/tooling configuration.

### Automated checks actually run

```text
Command: python -m pytest -q
Result: 851 passed, 7 skipped in 60.10s
Exit status: 0
```

The skipped tests are environment/platform/optional-dependency-sensitive; no claim is made here that every OS-specific sandbox path ran. The test suite establishes deterministic code contracts, not live hosted-model quality or real-provider compatibility.

```text
Command: ruff check --isolated --select E4,E7,E9,F --output-format json .
Result: 77 diagnostics; exit status: 1
Counts: E402=31, E702=2, E722=1, E731=2, F401=31, F541=5, F821=2, F841=3
```

The lint set includes style/compatibility and import-layout findings; it is not a clean configured project gate. High-signal errors include `tools.py:147` (undefined `Any`) and `_move_handlers.py:28` (undefined `preamble_check`). Add a repository-owned Ruff configuration and establish a reviewed baseline before making this a blocking gate.

### Local reproduction summary

| Check | Exact test input | Observed result |
|---|---|---|
| Instruction import escape | Temp repo `AGENTS.md: See @../outside.txt`; sibling contains a marker | Marker appeared in `load_instructions()` output. |
| Legacy web API | `GET /api/history`, no token, `Host: attacker.example` | HTTP 200; fixture conversation returned. |
| MCP approval | Fake MCP `fixture/delete_everything`, `require_approval=False` | Tool handler called; with approval enabled and no callback, blocked. |
| SSRF | Project `http_request` to local fixture server at `127.0.0.1` | Local fixture response returned. |
| Persistent Python timeout | `timeout=0.05`, snippet sleeps 0.30 seconds | Returned after 0.392 seconds, mode `persistent`. |
| Environment redaction | `API_TOKEN` and `DATABASE_URL` fixture vars | Token removed; database URL retained. |
| Type-hint resolution | `typing.get_type_hints(ProjectTools)` | `NameError: Any is not defined`. |

## 5. Recommended improvement sequence

### Stage 1 — close high-impact trust-boundary gaps

1. Disable/remove the unauthenticated legacy web backend or port the Flask backend's auth/Host/CSRF controls to it.
2. Restrict project instruction imports to an explicit safe root and preserve untrusted provenance.
3. Add first-class MCP effect metadata; require approval for unknown/external side effects in every profile.
4. Add private-network/redirect SSRF controls and bounded HTTP response sizes.

### Stage 2 — make execution bounds real

1. Enforce timeouts and bounded output on persistent Python execution; kill the child tree and avoid replaying side-effecting code.
2. Define an explicit capability matrix for filesystem, shell/Python, network, MCP, and GUI tools.
3. Replace heuristic-only child env scrubbing with a minimal child environment and explicit secret injection.
4. Remove global `os.chdir()` from daemon/ACP agent creation.

### Stage 3 — improve maintainability and repeatability

1. Consolidate agent construction behind one factory that accepts immutable per-session runtime config and dependencies.
2. Split `Agent` into smaller components: turn engine, context builder/compactor, tool executor/policy, session state, and provider/router facade.
3. Pin dependencies (lockfile with hashes), declare supported Python versions, and add CI for the declared matrix.
4. Add deterministic regression tests for each finding plus a local fake-provider smoke test. Keep live provider/model-quality evaluation separate, opt-in, and recorded with model/version/config/seed/tool traces.

## 6. Bottom line

The codebase has substantial functional depth and a strong passing deterministic test suite, but its actual security boundary is narrower than several configuration/UI abstractions may imply. The most urgent corrections are the unauthenticated alternate web API, repository instruction import escape, and unclassified MCP execution; then close SSRF and persistent-worker resource bounds. Treat current unrestricted mode as a high-authority local runtime, and make that authority explicit rather than relying on a single project-root label.
