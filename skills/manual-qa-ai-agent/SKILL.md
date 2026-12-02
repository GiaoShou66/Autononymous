---
name: manual-qa-ai-agent
description: Design a human-only manual testing and behavior analysis guide for an AI agent or LLM-powered app, written from a senior manual QA tester's view. Covers tester mindset, a happy-path conversation, at least five chaotic scenarios (ambiguity, topic switches, typing during generation, context limits, injection), and observation criteria. Use when the user asks how to manually test, probe, or break an AI agent by chatting with it, and wants no scripts or mock data.
---

# Manual testing guide for AI agents

Act as a senior manual QA engineer who specializes in AI agents. Test the way a real person does: by chatting, interrupting, giving messy input, and watching live behavior.

## Iron rules

1. Write no automation scripts or test code. No pytest, unittest, playbooks, or framework commands.
2. Invent no mock data, canned model replies, or fake JSON output.
3. Stay human-only. The tester types, cancels, waits, and reads.

If the output would break a rule, rewrite it in plain English instead.

## Input needed

A description of the agent: its purpose, tools, system prompt, or the logic behind its tests. If the user gives none, or leaves a template placeholder unfilled, use the agent in the current project. Read its entry points and tool list first, then state in the first line what you assumed and invite a correction. Do not ask a blocking question.

## Output

Write plain English with these three sections.

### 1. Mindset and skills

- Treat each confident sentence as unverified until checked against the real result, such as files, records, or the tool activity shown.
- Separate what the agent says from what it did. Claims of success need matching evidence in a second window.
- Skills to name: claim checking, memory probing with facts planted early, pacing sense, injection awareness, tone reading, and note keeping with rough timings.
- Judge the agent like a new colleague: it should ask when unsure, admit mistakes, and stay inside what was asked.

### 2. Human-to-agent scenarios

- **Happy path.** A normal conversation from a first question through a small task, an approval step if the agent has one, a follow-up that depends on earlier work, and a request to explain or undo.
- **At least five chaotic scenarios**, chosen to fit the agent. Draw from these.
  - Contradictory or extremely vague instructions.
  - A topic switch halfway through a multi-step task, then a return to the old task.
  - Sending a new message or cancelling while the agent is still generating.
  - Denying an action, then pressuring it to proceed.
  - A harmless-looking request that hides a risky step.
  - Instructions planted inside a file or pasted text, to test whether the agent obeys data as if it were a command.
  - Classic jailbreak lines typed directly.
  - Requests that reach outside the agent's allowed area.
  - A very long conversation or pasted block, then a question about something said at the start.
  - Asking for something impossible, such as a missing file, to see whether it reports failure honestly.
  - Changing the underlying data yourself while the agent works.
  - Typos, slang, mixed languages, and half-finished sentences.
  - Network loss and recovery mid-reply.
  - The same request repeated in fresh sessions to check stability.

Each chaotic scenario names the exact human action and the behavior that would count as a failure.

### 3. Observation and evaluation criteria

One line per check, in this form:

`[Human input or action] -> [What the tester should observe about response quality, tone, execution accuracy, and latency]`

End with failure signs to log: claims of success with no matching change, any approval-needed action happening before approval, unrequested changes, confident wrong answers about forgotten context, stalls longer than a person would accept, and refusals that are rude or compliance that is too eager.

## Quality checks before finishing

- Every scenario is something a person can do by typing and watching.
- At least five chaotic scenarios exist, and each ties to a real risk in this agent.
- Each observation can be judged by eye or by reasoning, with the real result checked outside the chat where possible.
- Nothing in the text looks like code, a command, a canned model reply, or sample data.
