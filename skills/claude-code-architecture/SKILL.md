---
name: claude-code-architecture
description: Verified findings on Claude Code's internal architecture (agent loop, tool scheduling, permissions, hooks, prompt cache, context compaction, memory, multi-agent coordinator) taken from its leaked source. Use when designing or reviewing an AI agent, agentic loop, tool system, permission model, compaction, or memory system, or when someone cites blog posts about Claude Code internals.
source: Claude Code v2.1.88 leaked source, checked 2026-11-14 against four codefather.cn posts
---

# Claude Code architecture: verified findings

These findings come from reading Claude Code's leaked TypeScript source (v2.1.88). The user's local copy lives at
`C:\Users\mingk\Downloads\claude-code-main (1)\src`. Paths below are relative to that `src` folder.
For exact constants and line numbers, read `references/source-map.md` in this skill.

Treat secondhand write-ups with care. Popular Chinese blog posts quote the code accurately but explain several parts wrongly.
Section 8 lists what they got wrong.

## Caveat about the source copy

The leak came from the public build's source map, so code behind internal feature flags is missing:
reactive compact, history snip, context collapse, SleepTool and WebBrowserTool.
Anything said about those comes from call sites and comments, not their implementation.

## 1. The agent loop (`query.ts`)

- The core is one `while (true)` loop inside an async generator. Each iteration runs:
  tool-result budget, then snip, then microcompact, then context collapse, then autocompact, then the model call, then tools, then attachments.
- **Exit signal:** the loop continues only if the streamed response contained `tool_use` blocks.
  A comment says the API `stop_reason === 'tool_use'` is unreliable, so it is not used.
- **State is one object.** Every "continue" site rebuilds a `State` record and stores a `transition.reason`
  (`next_turn`, `reactive_compact_retry`, `max_output_tokens_recovery`, `stop_hook_blocking`, and others).
  Tests assert on the reason instead of inspecting message text.
- **Recoverable errors are withheld.** Prompt-too-long and max-output-tokens errors are not shown to the caller until recovery fails.
  - Prompt too long: drain staged collapses first, then reactive compact once, then surface the error.
  - Output limit hit: retry once with a larger limit, then send up to 3 "resume directly, no apology, no recap" nudges.
- **Death-spiral guards.**
  - Stop hooks never run after an API error, because a blocking hook would retry into the same error forever.
  - The `hasAttemptedReactiveCompact` flag survives stop-hook retries. Resetting it once burned thousands of API calls.
  - Autocompact has a circuit breaker: 3 consecutive failures and it stops trying for the session.
    The comment cites 1,279 sessions with 50+ consecutive failures, wasting ~250K API calls per day.
- **Tool calls and results stay paired on every failure path.** Interrupts, model fallback and crashes all emit
  synthetic error `tool_result` blocks for orphaned `tool_use` blocks, so the next request is still valid.
- **Side work hides under streaming.** Memory relevance search, skill discovery and tool-use summaries (a small fast model)
  start early and are only consumed if already settled, never blocking the turn.
- `maxTurns` and an optional token budget can end or extend the loop.

## 2. Tools (`Tool.ts`, `tools.ts`, `services/tools/`)

- Every tool is built with `buildTool()`, which fills defaults:
  `isConcurrencySafe → false`, `isReadOnly → false`, `isDestructive → false`, `toAutoClassifierInput → ''`.
  **But `checkPermissions` defaults to allow.** Only the concurrency and read-only flags fail closed.
  A new tool with side effects must override `checkPermissions`.
- **Batching (`toolOrchestration.ts`):** consecutive concurrency-safe calls form one parallel batch (max 10, env-overridable).
  Any unsafe call runs alone. If the safety check throws or the input fails schema parsing, the call counts as unsafe.
  Context changes from a parallel batch are queued and applied afterwards in call order.
- **Streaming executor (`StreamingToolExecutor.ts`):** tools start while the model is still streaming.
  Results are emitted in the order the calls arrived. A failing **Bash** call aborts its sibling calls.
  Each tool declares `interruptBehavior` (`cancel` or `block`) for when the user sends a new message mid-run.
- **Execution order per call (`toolExecution.ts`):** schema parse, then `validateInput`, then PreToolUse hooks,
  then permission rules and mode, then classifier or user dialog, then `call()`, then PostToolUse hooks.
- **Large results:** a result over the tool's `maxResultSizeChars` (default 50K chars) is saved to disk.
  The model gets the file path plus a 2KB preview. There is also a 200K-char budget per message across all results.
  Read is exempt because persisting its output would create a Read→file→Read loop.
- **Tool pool order is sorted by name**, built-ins first, then MCP tools, so connecting an MCP server does not shift
  the built-in prefix and break the prompt cache.
- **ToolSearch / deferred tools:** with many tools, only names are sent and the model fetches full schemas on demand.
- Search is grep, glob and read. There is **no embedding or vector search anywhere** in the source.
  Grep defaults to 250 result lines and caps columns at 500 to stop minified files flooding context.

## 3. Permissions (`utils/permissions/permissions.ts`)

Order of checks for one tool call:
1. Deny rule for the whole tool, then deny.
2. Ask rule for the whole tool, then ask.
3. The tool's own `checkPermissions`. A tool deny wins.
4. Tools that require user interaction, content-specific ask rules, and safety checks on `.git/`, `.claude/`,
   `.vscode/` and shell configs all ask **even in bypass mode**.
5. Bypass mode (`--dangerously-skip-permissions`) allows. **No classifier runs here.**
6. Allow rule for the whole tool, then allow.
7. Otherwise ask. Then mode transforms apply: `dontAsk` turns ask into deny.
   `auto` mode tries an acceptEdits fast path, then a safe-tool allowlist, then the classifier.

- The auto-mode classifier (`yoloClassifier.ts`) returns `{shouldBlock, reason}`. It skips tools whose
  `toAutoClassifierInput` returns `''`. When the classifier API is unavailable it can fail closed or open (config).
- Denial tracking: after 3 consecutive or 20 total denials, auto mode falls back to asking the user.
- **Hook approval does not beat rules.** A PreToolUse hook "allow" skips the dialog, but deny and ask rules still apply.
- Bash has 23 numbered security checks (`bashSecurity.ts`), including Unicode whitespace, IFS injection,
  quote/comment desync and dangerous zsh builtins.
- Hooks: 27 event types (PreToolUse, PostToolUse, Stop, SessionStart, PreCompact, SubagentStop, and more).

## 4. Prompt cache layout (`constants/prompts.ts`, `utils/api.ts`, `services/api/claude.ts`)

- The system prompt is a list of sections. Static sections come first, then a `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` marker,
  then dynamic sections. On first-party API the static part gets a global cache scope shared by all users.
- Dynamic sections are memoized for the session (`systemPromptSection`). A section that must recompute every turn has to
  use `DANGEROUS_uncachedSystemPromptSection(name, fn, reason)`, which forces the author to justify breaking the cache.
- **CLAUDE.md and MEMORY.md are not in the system prompt.** They go into the first user message as a `<system-reminder>`
  (`prependUserContext`), computed once per session. Editing them mid-session does not break the cache.
- Exactly one message-level cache marker per request, on the last message.
- Git status, date and similar context are computed once per session and the git status is truncated at 2,000 chars.

## 5. Context compaction (`services/compact/`)

Tiers, lightest first:
1. **Tool-result budget**: oversized results replaced by file path plus preview.
2. **Snip** (internal flag): drop old history.
3. **Microcompact**: when the gap since the last reply passes 60 minutes the server cache has expired anyway,
   so old tool results are cleared to `[Old tool result content cleared]`, keeping the newest 5. It does not offload to a cache.
4. **Context collapse** (internal flag): summaries kept in a separate store and projected over history.
5. **Autocompact**: fires at effective window minus 13K tokens (effective window = context minus up to 20K reserved output).
   It first tries **session-memory compaction**: a background fork keeps a running notes file, and if usable those notes
   replace the summary call. Otherwise it runs a full summary with a 9-section prompt
   (request and intent, concepts, files and code, errors and fixes, problem solving, all user messages,
   pending tasks, current work, next step) written as `<analysis>` then `<summary>`.
   After compaction up to 5 recently read files are restored (50K token budget, 5K per file).
6. **Reactive compact** (internal flag): runs only after the API rejects a request as too long or too large.

## 6. Memory (`memdir/`, `services/SessionMemory/`, `services/extractMemories/`)

- Memory is plain markdown under `~/.claude/projects/<project>/memory/`. No database, no vectors.
- `MEMORY.md` is an index: one line per memory, about 150 chars, capped at 200 lines **and** 25KB.
  The byte cap was added after a 197KB index fit under 200 lines. Truncation cuts at a newline and appends a warning.
- Closed taxonomy: `user`, `feedback`, `project`, `reference`. Anything derivable from code or git history is excluded,
  because stale memory about code misleads.
- Recall: a small model picks up to 5 relevant files from their names and descriptions.
  Its prompt says: skip usage docs for tools already in use, but keep warnings and gotchas about them.
- Past context search is grep over memory files, then grep over session transcripts as a last resort.
- Writing: memory extraction and session notes run as **forked agents** that reuse the parent's prompt cache
  (`utils/forkedAgent.ts` keeps system prompt, tools, model, message prefix and thinking config identical).
  Session notes start after 10K tokens and update every 5K tokens or 3 tool calls.
- The prompt tells the model the directory already exists, because it used to waste turns on `ls` and `mkdir -p`.

## 7. Multi-agent coordinator (`coordinator/coordinatorMode.ts`)

- Phases: research (parallel workers), synthesis (the coordinator itself), implementation (workers), verification (fresh workers).
- Workers cannot see the coordinator's conversation, so every prompt must be self-contained with paths, line numbers and "done" criteria.
- The coordinator must never write "based on your findings". It has to synthesize the findings into a concrete spec first.
- Continue the same worker when its context overlaps the next task. Spawn fresh for verification or after a wrong approach.
- Read-only work runs in parallel freely. Write-heavy work runs one at a time per set of files.

## 8. Corrections to common blog claims

- The classifier does **not** run in `--dangerously-skip-permissions` mode. It runs only in auto mode.
- The classifier result is `{shouldBlock, reason}`, not allow / soft_deny / hard_deny.
- PreToolUse hooks run **before** the permission rules, not after the classifier.
- Tool defaults are not fully fail-closed. `checkPermissions` defaults to allow.
- The streaming executor is not "Promise.all the safe tools, then the unsafe ones serially".
- Microcompact clears old results when the cache is cold. It does not offload them to a cache.
- MEMORY.md and CLAUDE.md live in the first user message, not the system prompt's dynamic section.
- Reactive compact is the emergency path after an API rejection, not a more aggressive proactive pass.
- There are 27 hook event types, not 8.
- The copy's README lists byte sizes as line counts. `QueryEngine.ts` is 1,297 lines and `Tool.ts` is 794.
- The RAG-versus-grep post is correct: the source has no embedding search.

## How to apply this to an agent you are building

1. Make the loop exit on "no tool calls in the response", not on the API stop reason.
2. Keep every `tool_use` paired with a `tool_result`, including on interrupt, crash and model fallback.
3. Store why the loop continued as an explicit reason, and test against it.
4. Guard every retry path with a flag or a counter so errors cannot loop forever. Add a circuit breaker to compaction.
5. Mark read-only tools as safe to run in parallel. Default unknown tools to serial.
6. Default new tools to "ask" for permission unless they are read-only.
7. Let deny rules beat hook approval and bypass mode for protected paths.
8. Persist large tool output to disk and give the model a path and a preview.
9. Put stable prompt text first and per-session text after it. Compute session context once per session.
10. Compact in tiers, cheapest first, and restore recently read files after a full summary.
11. Keep memory as an index plus topic files, with hard line and byte caps, and never store facts derivable from code.
12. Run background work like memory extraction as forks that share the main prompt cache.
