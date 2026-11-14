# Techniques ported from Claude Code

A map from the techniques found in the Claude Code source tree
(`claude-code-main`) to where they now live in this project. Every item below
is implemented and covered by `tests/test_context_techniques.py` and
`tests/test_context_loop.py`.

## Context management

| Technique | Claude Code source | Here |
|---|---|---|
| Oversized tool results persisted to disk, preview left in context | `services/toolResultStorage.ts` | `core/context.py:persist_tool_result`, called from `Agent._spill_large_result` |
| Content-hashed file names, so a repeat write reuses the file and two threads writing the same text cannot collide | `utils/toolResultStorage.ts` (`generatePreview`) | `persist_tool_result` names files `<tool>-<sha1>.txt` |
| Per-request budget over tool results, newest kept, oldest replaced with a pointer | `services/compact/microCompact.ts` (`TIME_BASED_MC_CLEARED_MESSAGE`) | `core/context.py:apply_tool_result_budget`, applied in `Agent._messages_for_model` so history itself is never mutated |
| Time-based microcompact: once the prompt cache has expired, old tool results are cleared because they would be re-billed anyway | `services/compact/microCompact.ts` | `core/context.py:microcompact`, gated by `Agent._prompt_cache_is_cold` |
| Cached-microcompact state: a file re-read is answered with "unchanged" only while its earlier text is still verbatim in history | `services/compact/microCompact.ts` (`cachedMCState`) | `Agent.read_file_cached`, wired in through `core/tool_handlers.py:read_file` |
| Reactive compaction when the backend rejects the request as too long, one attempt per turn | `query.ts` (`PROMPT_TOO_LONG_ERROR_MESSAGE`) | `core/context.py:is_prompt_too_long`, `Agent._reactive_compact` |
| Structured compaction summary with an analysis scratchpad that is discarded | `services/compact/prompt.ts` (`BASE_COMPACT_PROMPT`, nine sections) | `core/context.py:SUMMARY_SECTIONS`, `summary_instruction`, `parse_summary` |
| Post-compaction file restoration: files read just before compaction are re-injected so the model does not have to re-read them | `services/compact/compact.ts` (`createPostCompactFileAttachments`) | `core/context.py:read_files_to_restore`, `restoration_message`, attached in `Agent.compact` |
| Memory capped by lines and bytes, oldest dropped first, with a note saying so | `utils/claudemd.ts` (`MAX_MEMORY_CHARACTER_COUNT`) | `core/context.py:cap_memory_text`, applied in `AgentMemory.render_for_prompt` |
| Old persisted results pruned on startup | `services/toolResultStorage.ts` | `core/context.py:prune_old_results`, called from `Agent.__post_init__` |

## Loop behaviour

| Technique | Claude Code source | Here |
|---|---|---|
| Finish reason surfaced by every backend, then stripped before the message is stored | `services/api/claude.ts` (`stop_reason`) | `models.py:tag_finish`, read by `core/context.py:hit_output_limit` |
| Output token limit recovery: a truncated reply is resumed, bounded, and the last attempt is told to wrap up | `query.ts` (`MAX_OUTPUT_TOKENS_RECOVERY_LIMIT`) | `core/context.py:recovery_nudge`, applied in `Agent.ask_turn` |
| A tool call is never treated as a truncated reply | `query.ts` | `hit_output_limit` returns false when `tool_calls` is present |
| A backend failure is recognised and never fed to a Stop hook, so a hook cannot loop on an error | `query.ts` (`API_ERROR_MESSAGE_PREFIX`) | `core/context.py:is_api_error` |
| Consecutive rounds of all-refused tool calls stop the turn with an explanation | `query.ts` (max consecutive denials) | `Agent.max_denial_streak` in `ask_turn` |
| A permission denial names the tool, the reason, and what to do instead | `utils/permissions/permissions.ts` | `Agent._execute_tool_inner` |

## Delegation and prompt caching

| Technique | Claude Code source | Here |
|---|---|---|
| A delegated task must stand alone: lazy phrasing and trivially short tasks are refused with a message the model can act on | `coordinator/coordinatorMode.ts` | `core/context.py:check_delegated_task`, enforced in `core/tool_handlers.py:spawn_agent` |
| System prompt ordered stable-first so a prefix cache survives per-turn changes | `utils/api.ts` (cache breakpoints) | `Agent._build_system_prompt` |
| Tool schemas sorted, built-ins before MCP tools, so the tool list is a stable prefix | `utils/api.ts` | `Agent._tool_schemas` |
