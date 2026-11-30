# Source map: where each finding lives

Root: `C:\Users\mingk\Downloads\claude-code-main (1)\src`. Line numbers are from v2.1.88.

## Agent loop
| What | Where |
|---|---|
| `queryLoop` and its `while (true)` | `query.ts:241`, `query.ts:307` |
| Loop `State` type with `transition` reason | `query.ts:204` |
| "Rules of thinking" comment | `query.ts:151` |
| `MAX_OUTPUT_TOKENS_RECOVERY_LIMIT = 3` | `query.ts:164` |
| Compaction order: budget, snip, microcompact, collapse, autocompact | `query.ts:379` to `query.ts:468` |
| `stop_reason` is unreliable, `tool_use` blocks are the exit signal | `query.ts:554` |
| Error withholding while streaming | `query.ts:788` to `query.ts:825` |
| Prompt-too-long recovery: collapse drain, then reactive compact | `query.ts:1062` to `query.ts:1183` |
| Max-output-tokens escalate and resume nudges | `query.ts:1188` to `query.ts:1256` |
| Stop hooks skipped after API errors | `query.ts:1258` |
| Reactive-compact guard kept across stop-hook retries | `query.ts:1292` |
| Synthetic tool results for orphaned tool calls | `query.ts:123` (`yieldMissingToolResultBlocks`) |
| Memory prefetch consumed only if settled | `query.ts:1599` |
| Next-turn state rebuild | `query.ts:1715` |

## Tools
| What | Where |
|---|---|
| `TOOL_DEFAULTS` and `buildTool` | `Tool.ts:757`, `Tool.ts:783` |
| `maxResultSizeChars`, `shouldDefer`, `alwaysLoad`, `interruptBehavior` | `Tool.ts:416` to `Tool.ts:466` |
| Read/write batch partition, max concurrency 10 | `services/tools/toolOrchestration.ts:8`, `:91` |
| Queued context modifiers applied in order | `services/tools/toolOrchestration.ts:30` |
| Streaming executor, order preserved | `services/tools/StreamingToolExecutor.ts:34` |
| Bash error aborts siblings | `services/tools/StreamingToolExecutor.ts:359` |
| Per-call pipeline: validateInput, PreToolUse, call, PostToolUse | `services/tools/toolExecution.ts:683`, `:800`, `:1207`, `:1483` |
| Hook allow still checked against rules | `services/tools/toolHooks.ts:332`, `:372` |
| Tool pool sorted by name | `tools.ts:362` |
| Large result persistence, 2KB preview | `utils/toolResultStorage.ts:109`, `:137` |
| 50K default result size, 200K per message | `constants/toolLimits.ts:13`, `:49` |
| Grep head limit 250, max columns 500 | `tools/GrepTool/GrepTool.ts:108`, `:338` |

## Permissions
| What | Where |
|---|---|
| Rule and mode chain (steps 1a to 3) | `utils/permissions/permissions.ts:1158` |
| Bypass mode allow | `utils/permissions/permissions.ts:1262` |
| dontAsk and auto-mode transforms | `utils/permissions/permissions.ts:473` to `:530` |
| Classifier fail closed or open when unavailable | `utils/permissions/permissions.ts:843` |
| Denial limits 3 consecutive, 20 total | `utils/permissions/denialTracking.ts:12` |
| `classifyYoloAction` | `utils/permissions/yoloClassifier.ts:1012` |
| Bash security check IDs (23) | `tools/BashTool/bashSecurity.ts:77` |
| Hook event list (27) | `entrypoints/sdk/coreTypes.ts:25` |

## Prompt and cache
| What | Where |
|---|---|
| `getSystemPrompt`, static then boundary then dynamic | `constants/prompts.ts:444`, `:560` |
| `SYSTEM_PROMPT_DYNAMIC_BOUNDARY` | `constants/prompts.ts:114` |
| Memoized vs `DANGEROUS_uncached` sections | `constants/systemPromptSections.ts:20`, `:32` |
| Cache scope split | `utils/api.ts:321` (`splitSysPromptPrefix`) |
| CLAUDE.md as first user message | `utils/api.ts:449` (`prependUserContext`), `context.ts:155` |
| One cache marker per request | `services/api/claude.ts:3078` |
| Git status truncation 2,000 chars | `context.ts:20` |

## Compaction
| What | Where |
|---|---|
| Buffers: autocompact 13K, warning 20K, reserved output 20K | `services/compact/autoCompact.ts:30`, `:62` |
| Circuit breaker, 3 failures | `services/compact/autoCompact.ts:68`, `:257` |
| Session-memory compaction tried first | `services/compact/autoCompact.ts:288` |
| Time-based microcompact: 60 min gap, keep 5 | `services/compact/timeBasedMCConfig.ts:30`, `microCompact.ts:253` |
| Compactable tool list | `services/compact/microCompact.ts:41` |
| 9-section summary prompt | `services/compact/prompt.ts:68` |
| Post-compact file restore budgets | `services/compact/compact.ts:122` |

## Memory
| What | Where |
|---|---|
| 200 lines and 25KB caps, truncation with warning | `memdir/memdir.ts:34`, `:57` |
| "Directory already exists" guidance | `memdir/memdir.ts:116` |
| Four-type taxonomy and save rules | `memdir/memdir.ts:199`, `memdir/memoryTypes.ts` |
| Grep-based past-context search | `memdir/memdir.ts:375` |
| Relevance selector prompt, up to 5 files | `memdir/findRelevantMemories.ts:18` |
| Prefetch at turn start | `utils/attachments.ts:2361` |
| Session notes thresholds 10K, 5K, 3 tool calls | `services/SessionMemory/sessionMemoryUtils.ts:32` |
| End-of-turn memory extraction fork | `services/extractMemories/extractMemories.ts`, `query/stopHooks.ts:142` |
| Cache-safe fork params | `utils/forkedAgent.ts` |

## Coordinator
| What | Where |
|---|---|
| Phases table and concurrency rules | `coordinator/coordinatorMode.ts:198` |
| "Always synthesize" and worker prompt rules | `coordinator/coordinatorMode.ts:251` |
| Continue vs spawn table | `coordinator/coordinatorMode.ts:280` |

## Blog posts that were checked
- https://www.codefather.cn/post/2039551862717313025
- https://www.codefather.cn/post/2039963868477812738
- https://www.codefather.cn/post/2038945885362089985
- https://www.codefather.cn/post/2101210731851673601
