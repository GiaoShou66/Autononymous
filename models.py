from __future__ import annotations

import os
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Callable

import requests
from requests.exceptions import ChunkedEncodingError


# Default endpoints
OLLAMA_BASE_URL = "http://localhost:11434"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"

#: HTTP statuses worth retrying: transient conditions or rate limits, not a
#: malformed request. 400/401/403/404 are deliberately absent - retrying a bad
#: request just wastes time and delays the error the caller needs to see.
RETRYABLE_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

#: How many times a backend call is attempted before the failure is surfaced.
DEFAULT_MAX_RETRIES = 3


def tag_finish(message: Dict[str, Any], reason: Any) -> Dict[str, Any]:
    """Record why a backend stopped generating, under a private key.

    The key starts with an underscore on purpose: the agent loop pops it right
    after the call. A tool-calling reply is appended to history and sent back
    on the next request, and strict chat APIs reject unknown keys on a stored
    message, so the tag must never survive into history.
    """
    if reason:
        message["_finish_reason"] = str(reason)
    return message


def mark_retryable(error: Dict[str, Any], status: Any) -> Dict[str, Any]:
    """Tag an error message with whether the caller should try again.

    Backends here never raise: ``_post_chat`` turns every failure into an
    ordinary assistant message so one bad call cannot kill the loop. That is
    good for robustness but it erased the signal a retry needs - the HTTP
    status was popped and discarded, so the loop could not tell a 429 from a
    typo. Carrying one extra key restores it without changing the message
    shape anything else depends on.
    """
    error["_retryable"] = status in RETRYABLE_STATUSES
    return error

_COMPLEXITY_HINTS = (
    "analyze", "architecture", "debug", "design", "diagnose", "explain why",
    "implement", "investigate", "optimize", "plan", "reason", "refactor",
    "review", "security", "step by step", "test", "tradeoff",
)


def _announce_ready_tool_call(
    on_tool_call_ready: Callable[[Dict[str, Any]], None] | None,
    call: Dict[str, Any],
) -> None:
    """Tell the caller a tool call's arguments are complete.

    The callback starts safe calls early, overlapping the rest of the stream.
    A callback that raises must not kill the stream: the call will simply run
    the normal way once the reply is finished.
    """
    if on_tool_call_ready is None:
        return
    try:
        on_tool_call_ready(call)
    except Exception as exc:
        print(f"Warning: on_tool_call_ready callback error: {exc}")


def _stream_ollama_response(
    response,
    on_delta: Callable[[str], None],
    on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
) -> Dict[str, Any]:
    """Consume Ollama's newline-delimited streaming chat response."""
    content: list[str] = []
    tool_calls = None
    finish_reason = None
    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            try:
                chunk = json.loads(line)
                message = chunk.get("message") or {}
                text = message.get("content") or ""
                if text:
                    content.append(text)
                    try:
                        on_delta(text)
                    except Exception as delta_err:
                        print(f"Warning: on_delta callback error: {delta_err}")
                if message.get("tool_calls"):
                    tool_calls = message["tool_calls"]
                    for call in tool_calls:
                        _announce_ready_tool_call(on_tool_call_ready, call)
                if chunk.get("done"):
                    finish_reason = chunk.get("done_reason")
                    break
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line: {line[:100]}")
                continue
    except ChunkedEncodingError as e:
        print(f"Stream chunked encoding error: {e}")
    except Exception as e:
        print(f"Stream error: {e}")
        if not content:
            content = ["(Stream interrupted)"]
    
    result = {"role": "assistant", "content": "".join(content)}
    if tool_calls:
        result["tool_calls"] = tool_calls
    return tag_finish(result, finish_reason)


def _stream_chat_completions_response(
    response,
    on_delta: Callable[[str], None],
    on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
) -> Dict[str, Any]:
    """Consume a chat/completions-style SSE stream, including streamed function calls."""
    content: list[str] = []
    tool_calls: dict[int, Dict[str, Any]] = {}
    # Indexes whose arguments have already been announced as complete, so a
    # call is never handed to the caller twice.
    announced: set[int] = set()
    full_message: Dict[str, Any] | None = None
    finish_reason = None

    def _announce_if_complete(index: int) -> None:
        """Announce a streamed call once its arguments parse as JSON."""
        if index in announced or on_tool_call_ready is None:
            return
        call = tool_calls.get(index)
        if not call:
            return
        arguments = (call.get("function") or {}).get("arguments") or ""
        if not arguments.strip():
            return
        try:
            json.loads(arguments)
        except json.JSONDecodeError:
            return  # still arriving; the next chunk may finish it
        announced.add(index)
        _announce_ready_tool_call(on_tool_call_ready, call)

    try:
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            line = line.strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Accept a server that advertises streaming but sends Ollama-style chunks.
            if isinstance(event.get("message"), dict):
                message = event["message"]
                text = message.get("content") or ""
                if text:
                    content.append(text)
                    on_delta(text)
                if message.get("tool_calls"):
                    full_message = message
                    for call in message["tool_calls"]:
                        _announce_ready_tool_call(on_tool_call_ready, call)
                if event.get("done"):
                    break
                continue

            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            if choice.get("message"):
                full_message = choice["message"]
                text = full_message.get("content") or ""
                if text:
                    content.append(text)
                    on_delta(text)
                for index, call in enumerate(full_message.get("tool_calls") or []):
                    tool_calls[index] = call
                    _announce_if_complete(index)
            text = delta.get("content") or ""
            if isinstance(text, str) and text:
                content.append(text)
                try:
                    on_delta(text)
                except Exception as delta_err:
                    print(f"Warning: on_delta callback error: {delta_err}")
            for call in delta.get("tool_calls") or []:
                index = int(call.get("index", 0))
                target = tool_calls.setdefault(index, {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
                if call.get("id"):
                    target["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    target["function"]["name"] += function["name"]
                if function.get("arguments"):
                    target["function"]["arguments"] += function["arguments"]
                _announce_if_complete(index)
    except ChunkedEncodingError as e:
        print(f"Stream chunked encoding error: {e}")
    except Exception as e:
        print(f"Stream error: {e}")
        if not content:
            content = ["(Stream interrupted)"]

    result = {"role": "assistant", "content": "".join(content)}
    if full_message:
        result["content"] = full_message.get("content") or result["content"]
        calls = full_message.get("tool_calls") or list(tool_calls.values())
    else:
        calls = [tool_calls[index] for index in sorted(tool_calls)]
    if calls:
        def _normalise_call(call):
            # function.arguments must always be a JSON-encoded string —
            # calls built incrementally above already satisfy this, but
            # calls taken straight from full_message.get("tool_calls")
            # (an unnormalized, backend-provided object) might not.
            raw_arguments = (call.get("function") or {}).get("arguments", "{}")
            arguments = raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments)
            return {
                "id": call.get("id"),
                # .get("type", "function") would only catch a missing key —
                # some backends (e.g. CommandCode AI) return "type": null
                # explicitly, which .get() happily passes through as None.
                # `or` catches that too; "function" is the only valid value.
                "type": call.get("type") or "function",
                "function": {
                    "name": (call.get("function") or {}).get("name", ""),
                    "arguments": arguments,
                },
            }
        result["tool_calls"] = [_normalise_call(call) for call in calls]
    return tag_finish(result, finish_reason)

# Backend detection helpers
def _is_anthropic_model(model_name: str) -> bool:
    """Return True if model_name looks like an Anthropic model."""
    normalized = model_name.strip().lower()
    anthropic_prefixes = ("claude-", "claude")
    return any(normalized.startswith(p) for p in anthropic_prefixes)


# Ollama backend
_WARNED_MISSING_MODELS: set[str] = set()


def startup_model_hint(client: "ModelClient") -> str | None:
    """First-run help when an Ollama model cannot answer: Ollama is down or has
    no chat model. Covers both ways out, a local model or a hosted API."""
    if not client._is_ollama_model(client.model_name):
        return None
    try:
        installed = _OllamaBackend(model_name=client.model_name, base_url=client.base_url)._installed_models()
    except Exception:
        problem = f"Ollama is not reachable at {client.base_url}."
    else:
        if any("embed" not in name.lower() for name in installed):
            return None
        problem = "Ollama has no chat model installed."
    from config import resolve_config_path
    from core.trust import home_dir

    return (
        f"{problem} For a local model, install Ollama (https://ollama.com) and run "
        f"`ollama pull {client.model_name}`. For a hosted API instead, put a key such as "
        f"DEEPSEEK_API_KEY=... in {home_dir() / '.env.local'} and set "
        f'model_name: "deepseek:deepseek-chat" in {resolve_config_path()}.'
    )


@dataclass
class _OllamaBackend:
    model_name: str
    base_url: str = OLLAMA_BASE_URL
    timeout: int = 300
    reasoning: bool = False
    #: Context window to request (Ollama's ``num_ctx``). 0 leaves the server
    #: default, which for most models is only 2048-4096 tokens.
    num_ctx: int = 0

    def _chat_endpoint(self) -> str:
        return f"{self.base_url}/api/chat"

    def _tags_endpoint(self) -> str:
        return f"{self.base_url}/api/tags"

    def _installed_models(self) -> List[str]:
        resp = requests.get(self._tags_endpoint(), timeout=10)
        resp.raise_for_status()
        data = resp.json()
        models = data.get("models") or []
        return [m["name"] for m in models if m.get("name")]

    def _resolve_model_name(self) -> str:
        """
        Return the configured model if installed, otherwise fall back to a
        close local match.
        """
        try:
            installed = self._installed_models()
        except Exception:
            return self.model_name

        if not installed:
            return self.model_name
        if self.model_name in installed:
            return self.model_name

        configured_base = self.model_name.split(":", 1)[0]
        configured_suffix = configured_base.split("/")[-1]

        # 1. Exact base match (ignoring tag)
        for name in installed:
            base = name.split(":", 1)[0]
            if base == configured_base:
                return name

        # 2. Match without namespace (e.g. "claude-mythos-5-1" matches "treyleo16/claude-mythos-5-1:latest")
        for name in installed:
            base = name.split(":", 1)[0]
            if base.split("/")[-1] == configured_suffix:
                return name

        # 3. Model was deleted (e.g. a restored session still names it): use an
        # installed chat model instead of failing every request with a 404.
        chat_models = [n for n in installed if "embed" not in n.lower()]
        if not chat_models:
            return self.model_name
        fallback = chat_models[0]
        if self.model_name not in _WARNED_MISSING_MODELS:
            _WARNED_MISSING_MODELS.add(self.model_name)
            print(f"Warning: Ollama model '{self.model_name}' is not installed; using '{fallback}' instead.")
        return fallback

    def _truncate_messages(self, messages: List[Dict[str, Any]], max_chars: int = 60000) -> List[Dict[str, Any]]:
        """Truncate messages to fit within a character limit to prevent Ollama truncation errors."""
        current_total = sum(len(msg.get("content", "")) for msg in messages if isinstance(msg.get("content"), str))
        if current_total <= max_chars:
            return messages

        # Truncate oldest messages first, keeping the most recent ones and the system prompt
        truncated = []
        system_prompt = None
        
        # Separate system prompt
        for msg in messages:
            if msg.get("role") == "system":
                system_prompt = msg
            else:
                truncated.append(msg)
        
        # Keep the most recent messages that fit
        final_messages = []
        running_total = 0
        for msg in reversed(truncated):
            content_len = len(msg.get("content", "")) if isinstance(msg.get("content"), str) else 0
            if running_total + content_len > max_chars:
                break
            final_messages.append(msg)
            running_total += content_len
        
        final_messages.reverse()
        if system_prompt:
            final_messages.insert(0, system_prompt)
            
        return final_messages

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        model_name = self._resolve_model_name()
        
        # Prevent Ollama "closing '}' symbol" error by limiting payload size
        messages = self._truncate_messages(
            messages, max_chars=max(60000, int(self.num_ctx * 3 * 0.8))
        )
        
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "stream": on_delta is not None,
        }
        # Ollama's native thinking mode is typically handled by the model
        # internally or via prompt templates, not a top-level API parameter.
        # Removed payload["think"] = True as it causes 400 Bad Request.
        options: Dict[str, Any] = {}
        num_predict = os.getenv("OLLAMA_NUM_PREDICT")
        if num_predict and num_predict.isdigit() and int(num_predict) > 0:
            options["num_predict"] = int(num_predict)
        if self.num_ctx > 0:
            options["num_ctx"] = int(self.num_ctx)
        if options:
            payload["options"] = options
        if tools:
            payload["tools"] = tools

        try:
            # Use explicit json.dumps for better control and logging
            json_payload = json.dumps(payload)
            # Log payload size for debugging truncation issues
            # print(f"Sending Ollama request. Size: {len(json_payload)} bytes. Model: {model_name}")
            
            resp = requests.post(
                self._chat_endpoint(), 
                data=json_payload, 
                headers={'Content-Type': 'application/json'}, 
                timeout=self.timeout,
                stream=on_delta is not None,
            )
            resp.raise_for_status()
        except requests.HTTPError as exc:
            details = str(exc)
            if exc.response is not None and exc.response.text:
                details += f"\nBackend response: {exc.response.text[:1000]}"
            # Retry without tools if model doesn't support them
            if tools and "does not support tools" in details:
                payload.pop("tools", None)
                try:
                    resp = requests.post(
                        self._chat_endpoint(), json=payload, timeout=self.timeout,
                        stream=on_delta is not None,
                    )
                    resp.raise_for_status()
                    if on_delta:
                        try:
                            return _stream_ollama_response(resp, on_delta, on_tool_call_ready)
                        finally:
                            resp.close()
                    data = resp.json()
                    return data.get("message") or {"role": "assistant", "content": ""}
                except Exception as fallback_exc:
                    details += f"\nFallback without tools failed: {fallback_exc}"
            return {"role": "assistant", "content": f"[Ollama error] {details}"}
        except Exception as exc:
            return {"role": "assistant", "content": f"[Ollama error] {exc}"}

        if on_delta:
            try:
                return _stream_ollama_response(resp, on_delta, on_tool_call_ready)
            finally:
                resp.close()
        data = resp.json()
        message = data.get("message") or {"role": "assistant", "content": ""}
        return tag_finish(message, data.get("done_reason"))


# Generic chat/completions backend (works with CommandCode AI, Together,
# Groq, Mistral, and any other gateway speaking the same wire protocol).
@dataclass
class _ChatCompletionsBackend:
    """
    Generic client for any backend speaking the widely-used chat/completions
    wire protocol. This is the shared HTTP engine for providers that speak
    that protocol: CommandCode AI (_CommandCodeBackend below) and the
    custom_model_url escape hatch in _get_backend. It calls only the
    base_url it is configured with — never any fixed third-party vendor API.
    """
    model_name: str
    base_url: str
    api_key: str = ""
    timeout: int = 300
    label: str = "Chat-completions"
    # Hosted gateways reject anonymous calls, so a missing key short-circuits
    # with a clear error instead of a confusing 401. Local servers (llama.cpp,
    # Strata) run keyless by default and set this False.
    requires_api_key: bool = True

    def _chat_endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def _auth_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _message_from_chat_completions_json(self, data: Dict[str, Any]) -> Dict[str, Any]:
        choices = data.get("choices", [])
        if not choices:
            return {"role": "assistant", "content": ""}

        finish_reason = choices[0].get("finish_reason")
        msg = choices[0].get("message", {})
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            normalised = []
            for tc in tool_calls:
                # function.arguments must always be a JSON-encoded string
                # per the OpenAI-style spec. Some backends (e.g. CommandCode
                # AI) hand back an already-parsed object instead, or the
                # key is missing entirely (default {} is itself a dict,
                # not a string) — either way, re-encode anything that
                # isn't already a string, or the backend rejects it on the
                # next turn with "expected string, received object".
                raw_arguments = tc.get("function", {}).get("arguments", "{}")
                arguments = raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments)
                normalised.append({
                    "id": tc.get("id"),
                    # .get("type", "function") only catches a missing key —
                    # some backends (e.g. CommandCode AI) return
                    # "type": null explicitly, which .get() passes through
                    # as None. `or` catches that too.
                    "type": tc.get("type") or "function",
                    "function": {
                        "name": tc.get("function", {}).get("name", ""),
                        "arguments": arguments,
                    }
                })
            return tag_finish(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": normalised,
                },
                finish_reason,
            )
        return tag_finish(
            {"role": "assistant", "content": msg.get("content") or ""}, finish_reason
        )

    def _post_chat(self, payload: Dict[str, Any], headers: Dict[str, str], stream: bool):
        try:
            resp = requests.post(
                self._chat_endpoint(), json=payload, headers=headers, timeout=self.timeout,
                stream=stream,
            )
            resp.raise_for_status()
            return resp, None
        except requests.HTTPError as exc:
            details = str(exc)
            if exc.response is not None and exc.response.text:
                details += f"\nBackend response: {exc.response.text[:1000]}"
            status = exc.response.status_code if exc.response is not None else None
            return None, mark_retryable(
                {
                    "role": "assistant",
                    "content": f"[{self.label} error] {details}",
                    "_status": status,
                },
                status,
            )
        except Exception as exc:
            # A connection reset or timeout has no status at all, which is the
            # most retryable case of all. Mark it explicitly rather than
            # leaving the key absent, so the loop's check is a simple truth test.
            return None, mark_retryable(
                {"role": "assistant", "content": f"[{self.label} error] {exc}"},
                503,
            )

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        if self.requires_api_key and not self.api_key:
            return {
                "role": "assistant",
                "content": f"[{self.label}] No API key found for this backend.",
            }

        headers = self._auth_headers()
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": on_delta is not None,
        }
        if tools:
            payload["tools"] = tools

        resp, error = self._post_chat(payload, headers, stream=on_delta is not None)
        if error:
            status = error.pop("_status", None)
            # Some gateway models reject the "tools" param outright (400)
            # instead of reporting "does not support tools" the way Ollama
            # does. Retry once without tools before surfacing the error.
            if status == 400 and tools:
                retry_payload = dict(payload)
                retry_payload.pop("tools", None)
                resp, retry_error = self._post_chat(retry_payload, headers, stream=on_delta is not None)
                if retry_error:
                    retry_error.pop("_status", None)
                    return error
                payload = retry_payload
            else:
                return error

        if on_delta:
            try:
                streamed = _stream_chat_completions_response(resp, on_delta, on_tool_call_ready)
            except ChunkedEncodingError as exc:
                print(f"Stream chunked encoding error: {exc}")
                streamed = {"role": "assistant", "content": ""}
            finally:
                resp.close()

            content = (streamed.get("content") or "").strip()
            interrupted = content.startswith("(Stream interrupted")
            if streamed.get("tool_calls") or (content and not interrupted):
                return streamed

            retry_payload = dict(payload)
            retry_payload["stream"] = False
            retry, retry_error = self._post_chat(retry_payload, headers, stream=False)
            if retry_error:
                return retry_error
            try:
                return self._message_from_chat_completions_json(retry.json())
            except Exception as exc:
                return {"role": "assistant", "content": f"[{self.label} error] {exc}"}
            finally:
                retry.close()

        return self._message_from_chat_completions_json(resp.json())


def _is_commandcode_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'commandcode:' prefix."""
    return model_name.lower().startswith("commandcode:")


@dataclass
class _CommandCodeBackend(_ChatCompletionsBackend):
    """
    CommandCode AI (api.commandcode.ai) — a chat/completions-compatible
    gateway in front of many providers (DeepSeek, Kimi, GPT, GLM, Qwen,
    Gemini, Grok, Mistral, ...). The base URL is a fixed default here,
    confirmed live: POST .../chat/completions returns 401 (not 404) without
    a key, so the route is correct.

    Trigger with model_name "commandcode:<model-id>", e.g.
    "commandcode:deepseek/deepseek-v4-pro". List valid ids with
    GET https://api.commandcode.ai/provider/v1/models (no auth required).

    Set COMMANDCODE_API_KEY as an environment variable — never put a real
    key in config.yaml, which is git-tracked.

    Note: this gateway's claude-* model ids only support /messages
    (Anthropic's native format), not /chat/completions, so they will not
    work through this backend.
    """
    base_url: str = "https://api.commandcode.ai/provider/v1"
    api_key: str = field(default_factory=lambda: os.getenv("COMMANDCODE_API_KEY", ""))
    label: str = "CommandCode backend"


def _is_openrouter_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'openrouter:' prefix."""
    return model_name.lower().startswith("openrouter:")


@dataclass
class _OpenRouterBackend(_ChatCompletionsBackend):
    """
    OpenRouter (openrouter.ai) — a chat/completions-compatible gateway in
    front of hundreds of models. Confirmed live: GET /v1/models works with
    no auth (470 models at last check); POST /v1/chat/completions returns
    401 (not 404) without a key, so the route is correct.

    Trigger with model_name "openrouter:<model-id>", e.g.
    "openrouter:anthropic/claude-3.5-sonnet" or "openrouter:openai/gpt-4o".
    List valid ids with GET https://openrouter.ai/api/v1/models (no auth).

    Set OPENROUTER_API_KEY as an environment variable — never put a real
    key in config.yaml, which is git-tracked.
    """
    base_url: str = "https://openrouter.ai/api/v1"
    api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    label: str = "OpenRouter backend"


def _is_groq_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'groq:' prefix."""
    return model_name.lower().startswith("groq:")


@dataclass
class _GroqBackend(_ChatCompletionsBackend):
    """
    Groq (groq.com) — runs open models on Groq's LPU chips, chat/completions
    compatible. Has a free tier (rate-limited, e.g. 30 req/min).

    Trigger with model_name "groq:<model-id>", e.g. "groq:llama-3.3-70b-versatile".
    List valid ids with GET https://api.groq.com/openai/v1/models (requires key).

    Set GROQ_API_KEY as an environment variable — never put a real key in
    config.yaml, which is git-tracked.
    """
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    label: str = "Groq backend"


def _is_cerebras_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'cerebras:' prefix."""
    return model_name.lower().startswith("cerebras:")


@dataclass
class _CerebrasBackend(_ChatCompletionsBackend):
    """
    Cerebras (cerebras.ai) — chat/completions-compatible inference on
    Cerebras's Wafer-Scale hardware. Has a free tier.

    Trigger with model_name "cerebras:<model-id>", e.g. "cerebras:llama3.1-8b".

    Set CEREBRAS_API_KEY as an environment variable — never put a real key
    in config.yaml, which is git-tracked.
    """
    base_url: str = "https://api.cerebras.ai/v1"
    api_key: str = field(default_factory=lambda: os.getenv("CEREBRAS_API_KEY", ""))
    label: str = "Cerebras backend"


def _is_mistral_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'mistral:' prefix."""
    return model_name.lower().startswith("mistral:")


@dataclass
class _MistralBackend(_ChatCompletionsBackend):
    """
    Mistral AI's own API (api.mistral.ai) — chat/completions compatible.
    Has a free "Experiment" tier.

    Trigger with model_name "mistral:<model-id>", e.g. "mistral:mistral-small-latest".

    Set MISTRAL_API_KEY as an environment variable — never put a real key
    in config.yaml, which is git-tracked.
    """
    base_url: str = "https://api.mistral.ai/v1"
    api_key: str = field(default_factory=lambda: os.getenv("MISTRAL_API_KEY", ""))
    label: str = "Mistral backend"


def _is_cohere_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'cohere:' prefix."""
    return model_name.lower().startswith("cohere:")


@dataclass
class _CohereBackend(_ChatCompletionsBackend):
    """
    Cohere's OpenAI-compatibility endpoint (api.cohere.ai/compatibility/v1).
    Free monthly quota shared across Cohere's models.

    Trigger with model_name "cohere:<model-id>", e.g. "cohere:command-r-plus-08-2024".

    Set COHERE_API_KEY as an environment variable — never put a real key
    in config.yaml, which is git-tracked.
    """
    base_url: str = "https://api.cohere.ai/compatibility/v1"
    api_key: str = field(default_factory=lambda: os.getenv("COHERE_API_KEY", ""))
    label: str = "Cohere backend"


def _is_pollinations_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'pollinations:' prefix."""
    return model_name.lower().startswith("pollinations:")


@dataclass
class _PollinationsBackend(_ChatCompletionsBackend):
    """
    Pollinations.ai (text.pollinations.ai) — zero-friction free text API,
    chat/completions compatible. Usable with no API key at all (lower rate
    limit); a free key raises the limit.

    Trigger with model_name "pollinations:<model-id>", e.g. "pollinations:openai".

    Optionally set POLLINATIONS_API_KEY as an environment variable for a
    higher rate limit — never put a real key in config.yaml, which is
    git-tracked. Unlike the other backends here, this one still works with
    api_key left empty.
    """
    base_url: str = "https://text.pollinations.ai/openai"
    api_key: str = field(default_factory=lambda: os.getenv("POLLINATIONS_API_KEY", ""))
    label: str = "Pollinations.ai backend"

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        # Pollinations works anonymously — skip _ChatCompletionsBackend's
        # "No API key" short-circuit and send an Authorization header only
        # when a key is actually configured.
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": on_delta is not None,
        }
        if tools:
            payload["tools"] = tools

        resp, error = self._post_chat(payload, headers, stream=on_delta is not None)
        if error:
            status = error.pop("_status", None)
            if status == 400 and tools:
                retry_payload = dict(payload)
                retry_payload.pop("tools", None)
                resp, retry_error = self._post_chat(retry_payload, headers, stream=on_delta is not None)
                if retry_error:
                    retry_error.pop("_status", None)
                    return error
                payload = retry_payload
            else:
                return error

        if on_delta:
            try:
                streamed = _stream_chat_completions_response(resp, on_delta, on_tool_call_ready)
            except ChunkedEncodingError as exc:
                print(f"Stream chunked encoding error: {exc}")
                streamed = {"role": "assistant", "content": ""}
            finally:
                resp.close()

            content = (streamed.get("content") or "").strip()
            interrupted = content.startswith("(Stream interrupted")
            if streamed.get("tool_calls") or (content and not interrupted):
                return streamed

            retry_payload = dict(payload)
            retry_payload["stream"] = False
            retry, retry_error = self._post_chat(retry_payload, headers, stream=False)
            if retry_error:
                return retry_error
            try:
                return self._message_from_chat_completions_json(retry.json())
            except Exception as exc:
                return {"role": "assistant", "content": f"[{self.label} error] {exc}"}
            finally:
                retry.close()

        return self._message_from_chat_completions_json(resp.json())


def _is_gemini_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'gemini:' prefix."""
    return model_name.lower().startswith("gemini:")


@dataclass
class _GeminiBackend(_ChatCompletionsBackend):
    """
    Google AI Studio's Gemini models, via Google's own OpenAI-compatibility
    layer (generativelanguage.googleapis.com/v1beta/openai). Has a free
    tier (5-30 req/min depending on model).

    Trigger with model_name "gemini:<model-id>", e.g. "gemini:gemini-2.5-flash-lite".

    Set GEMINI_API_KEY (or GOOGLE_API_KEY) as an environment variable —
    never put a real key in config.yaml, which is git-tracked.
    """
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
    )
    label: str = "Google AI Studio backend"


def _is_cloudflare_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'cloudflare:' prefix."""
    return model_name.lower().startswith("cloudflare:")


@dataclass
class _CloudflareBackend(_ChatCompletionsBackend):
    """
    Cloudflare Workers AI, via its OpenAI-compatible endpoint. Free daily
    neuron quota. The base URL embeds your Cloudflare account id, so it's
    built from CLOUDFLARE_ACCOUNT_ID rather than a fixed domain.

    Trigger with model_name "cloudflare:<model-id>", e.g.
    "cloudflare:@cf/meta/llama-3.1-8b-instruct".

    Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN as environment
    variables — never put a real key in config.yaml, which is git-tracked.
    """
    base_url: str = field(
        default_factory=lambda: (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{os.getenv('CLOUDFLARE_ACCOUNT_ID', '')}/ai/v1"
        )
    )
    api_key: str = field(default_factory=lambda: os.getenv("CLOUDFLARE_API_TOKEN", ""))
    label: str = "Cloudflare Workers AI backend"

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        if not os.getenv("CLOUDFLARE_ACCOUNT_ID", ""):
            return {
                "role": "assistant",
                "content": (
                    f"[{self.label}] CLOUDFLARE_ACCOUNT_ID is not set — required to "
                    "build the base URL for this backend."
                ),
            }
        return super().chat(messages, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready)


def _is_ollama_cloud_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'ollama-cloud:' prefix."""
    return model_name.lower().startswith("ollama-cloud:")


@dataclass
class _OllamaCloudBackend(_ChatCompletionsBackend):
    """
    Ollama's own hosted inference (ollama.com) — the same model commands as
    local Ollama, run on Ollama's cloud instead, via its OpenAI-compatible
    endpoint (confirmed at https://docs.ollama.com/cloud: base URL
    https://ollama.com/v1, Bearer-token auth). Distinct from the local
    _OllamaBackend above, which talks to a self-hosted install instead and
    has no auth.

    Trigger with model_name "ollama-cloud:<model-id>", e.g.
    "ollama-cloud:gpt-oss:120b-cloud" — use whatever model id
    https://ollama.com/library currently lists as cloud-hosted.

    Set OLLAMA_API_KEY as an environment variable (create one at
    https://ollama.com/settings/keys) — never put a real key in
    config.yaml, which is git-tracked.
    """
    base_url: str = "https://ollama.com/v1"
    api_key: str = field(default_factory=lambda: os.getenv("OLLAMA_API_KEY", ""))
    label: str = "Ollama Cloud backend"


def _is_deepseek_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'deepseek:' prefix."""
    return model_name.lower().startswith("deepseek:")


@dataclass
class _DeepSeekBackend(_ChatCompletionsBackend):
    """
    DeepSeek's own API (api.deepseek.com) — direct access, not through a
    gateway. Confirmed live: POST /v1/chat/completions returns 401 (not
    404) without a key, so the route is correct. (GET /v1/models also
    requires auth on this API, unlike OpenRouter's public one.)

    Trigger with model_name "deepseek:<model-id>", e.g. "deepseek:deepseek-chat"
    or "deepseek:deepseek-reasoner".

    Set DEEPSEEK_API_KEY as an environment variable — never put a real key
    in config.yaml, which is git-tracked.
    """
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    label: str = "DeepSeek backend"


# Chat/completions-compatible providers: prefix -> (label, international
# base URL, key env vars). Keys only work in the region that issued them, so
# <PREFIX>_BASE_URL (e.g. DASHSCOPE_BASE_URL) switches to the mainland-China
# host. Qwen uses "dashscope:" because "qwen:7b" etc. are Ollama model names.
_HOSTED_CHAT_APIS: Dict[str, tuple] = {
    # China: https://open.bigmodel.cn/api/paas/v4
    "glm": ("Zhipu GLM backend", "https://api.z.ai/api/paas/v4", ("ZAI_API_KEY", "ZHIPUAI_API_KEY")),
    # China: https://api.minimaxi.com/v1
    "minimax": ("MiniMax backend", "https://api.minimax.io/v1", ("MINIMAX_API_KEY",)),
    # China: https://dashscope.aliyuncs.com/compatible-mode/v1
    "dashscope": ("Qwen (DashScope) backend", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", ("DASHSCOPE_API_KEY",)),
    # China: https://api.moonshot.cn/v1
    "kimi": ("Kimi (Moonshot) backend", "https://api.moonshot.ai/v1", ("MOONSHOT_API_KEY",)),
    "grok": ("xAI Grok backend", "https://api.x.ai/v1", ("XAI_API_KEY",)),
    # Meta Model API (Muse Spark; US-only public preview as of 2026-07)
    "muse": ("Meta Muse backend", "https://api.meta.ai/v1", ("META_API_KEY",)),
    # Meta Llama API; /compat/v1 is its OpenAI-shaped route (plain /v1 differs)
    "meta": ("Meta Llama API backend", "https://api.llama.com/compat/v1", ("LLAMA_API_KEY",)),
}


def _is_hosted_chat_model(model_name: str) -> bool:
    """True for model names prefixed with a _HOSTED_CHAT_APIS key, e.g. "kimi:"."""
    return ":" in model_name and model_name.split(":", 1)[0].lower() in _HOSTED_CHAT_APIS


def _hosted_chat_backend(model_name: str, timeout: int) -> "_ChatCompletionsBackend":
    prefix, real_name = model_name.split(":", 1)
    label, base_url, key_envs = _HOSTED_CHAT_APIS[prefix.lower()]
    return _ChatCompletionsBackend(
        model_name=real_name,
        base_url=os.getenv(f"{prefix.upper()}_BASE_URL", "").strip() or base_url,
        api_key=next((os.getenv(env, "") for env in key_envs if os.getenv(env)), ""),
        timeout=timeout,
        label=label,
    )


def _is_lmarena_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'lmarena:' prefix."""
    return model_name.lower().startswith("lmarena:")


@dataclass
class _LMArenaBackend(_ChatCompletionsBackend):
    """
    lmarena2api (https://github.com/deanxv/lmarena2api) — a self-hosted,
    OpenAI-compatible proxy in front of the chat models exposed on
    lmarena.ai (Claude, GPT, Gemini, Grok, etc. — whatever LMArena
    currently lists). Unlike the other backends above this is not a fixed
    third-party vendor API: you run the lmarena2api server yourself, so
    base_url is configurable rather than hardcoded to a public domain.

    Trigger with model_name "lmarena:<model-id>", e.g.
    "lmarena:claude-3-5-sonnet-20241022" or "lmarena:chatgpt-4o-latest" —
    use whatever model id lmarena2api's README currently lists as
    supported for that server instance.

    Set LMARENA_BASE_URL to your running instance's API root (default:
    http://localhost:10088/v1, lmarena2api's default port) and
    LMARENA_API_KEY to the API_SECRET you set when starting the
    lmarena2api container — never put a real key in config.yaml, which is
    git-tracked.
    """
    base_url: str = field(
        default_factory=lambda: os.getenv("LMARENA_BASE_URL", "http://localhost:10088/v1")
    )
    api_key: str = field(default_factory=lambda: os.getenv("LMARENA_API_KEY", ""))
    label: str = "lmarena2api backend"


# Both llama.cpp's llama-server and Strata default to port 8080. Run one of
# them elsewhere (and point its *_BASE_URL there) if you use both at once.
LOCAL_SERVER_DEFAULT_URL = "http://127.0.0.1:8080/v1"
_LLAMACPP_PREFIXES = ("llamacpp:", "llama.cpp:", "llama-cpp:")


def _is_llamacpp_model(model_name: str) -> bool:
    """Return True if model_name starts with 'llamacpp:' (or 'llama.cpp:' / 'llama-cpp:')."""
    return model_name.lower().startswith(_LLAMACPP_PREFIXES)


@dataclass
class _LlamaCppBackend(_ChatCompletionsBackend):
    """
    llama.cpp's bundled server (llama-server), which exposes an
    OpenAI-compatible /v1/chat/completions endpoint for a local GGUF model.

    Start it with e.g.:
        llama-server -m model.gguf --jinja --port 8080
    --jinja is required for tool calling: without it llama-server ignores
    the "tools" field, and the agent can only chat, not act.

    Trigger with model_name "llamacpp:<model-id>". llama-server serves
    whichever model it loaded and ignores the id unless it runs in
    multi-model router mode, so "llamacpp:local" works fine.

    LLAMACPP_BASE_URL overrides the API root (default
    http://127.0.0.1:8080/v1). LLAMACPP_API_KEY is only needed if the
    server was started with --api-key.
    """
    base_url: str = field(
        default_factory=lambda: os.getenv("LLAMACPP_BASE_URL", LOCAL_SERVER_DEFAULT_URL)
    )
    api_key: str = field(default_factory=lambda: os.getenv("LLAMACPP_API_KEY", ""))
    label: str = "llama.cpp backend"
    requires_api_key: bool = False


def _is_strata_model(model_name: str) -> bool:
    """Return True if model_name starts with the 'strata:' prefix."""
    return model_name.lower().startswith("strata:")


@dataclass
class _StrataBackend(_ChatCompletionsBackend):
    """
    Strata, an open-source local inference engine that runs large GGUF
    models on consumer GPUs and serves an OpenAI-compatible API (default
    http://127.0.0.1:8080/v1).

    Trigger with model_name "strata:<model-id>" — use whatever id the
    server's GET /v1/models reports.

    STRATA_BASE_URL overrides the API root. STRATA_API_KEY is only needed
    if the server was started with --api-key (do that whenever it is bound
    to anything other than localhost).
    """
    base_url: str = field(
        default_factory=lambda: os.getenv("STRATA_BASE_URL", LOCAL_SERVER_DEFAULT_URL)
    )
    api_key: str = field(default_factory=lambda: os.getenv("STRATA_API_KEY", ""))
    label: str = "Strata backend"
    requires_api_key: bool = False


def _list_local_server_models(backend: _ChatCompletionsBackend, prefix: str) -> List[str]:
    """Ask a local OpenAI-compatible server for its loaded models, prefixed.

    A short timeout keeps model listing snappy when the server isn't running;
    a refused connection on localhost fails immediately anyway.
    """
    try:
        resp = requests.get(
            f"{backend.base_url.rstrip('/')}/models",
            headers=backend._auth_headers(),
            timeout=1.5,
        )
        if resp.status_code != 200:
            return []
        return [
            f"{prefix}{item['id']}"
            for item in resp.json().get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]
    except Exception:
        return []


@dataclass
class _AnthropicBackend:
    """
    Anthropic Claude API backend.
    
    Supports Claude models: claude-3-opus, claude-3-sonnet, claude-3-haiku,
    claude-3-5-sonnet, etc.
    
    Environment variable:
      ANTHROPIC_API_KEY — required for authentication
    """
    model_name: str
    base_url: str = ANTHROPIC_BASE_URL
    api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    timeout: int = 300
    
    def _messages_endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/v1/messages"
    
    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        if not self.api_key:
            return {
                "role": "assistant",
                "content": (
                    "[Anthropic backend] No API key found. "
                    "Set the ANTHROPIC_API_KEY environment variable."
                ),
            }
        
        # Convert messages to Anthropic format
        system_message = None
        anthropic_messages = []
        
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            
            if role == "system":
                system_message = content
            elif role in ["user", "assistant"]:
                anthropic_messages.append({
                    "role": role,
                    "content": content
                })
            elif role == "tool":
                # Anthropic uses tool_result
                anthropic_messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.get("tool_call_id", ""),
                        "content": content
                    }]
                })
        
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": anthropic_messages,
            "max_tokens": 4096,
            "stream": on_delta is not None,
        }
        
        if system_message:
            payload["system"] = system_message
        
        # Convert tools to Anthropic format
        if tools:
            anthropic_tools = []
            for tool in tools:
                func = tool.get("function", {})
                anthropic_tools.append({
                    "name": func.get("name", ""),
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters", {})
                })
            payload["tools"] = anthropic_tools
        
        try:
            resp = requests.post(
                self._messages_endpoint(),
                json=payload,
                headers=headers,
                timeout=self.timeout,
                stream=on_delta is not None,
            )
            resp.raise_for_status()
        except requests.HTTPError as exc:
            details = str(exc)
            if exc.response is not None and exc.response.text:
                details += f"\nBackend response: {exc.response.text[:1000]}"
            status = exc.response.status_code if exc.response is not None else None
            return mark_retryable(
                {
                    "role": "assistant",
                    "content": f"[Anthropic error] {details}",
                    "_status": status,
                },
                status,
            )
        except Exception as exc:
            return mark_retryable(
                {"role": "assistant", "content": f"[Anthropic error] {exc}"}, 503
            )
        
        if on_delta:
            # Handle streaming
            try:
                return self._stream_anthropic_response(resp, on_delta, on_tool_call_ready)
            finally:
                resp.close()
        
        # Parse non-streaming response
        data = resp.json()
        
        # Extract content
        content_blocks = data.get("content", [])
        text_content = ""
        tool_calls = []
        
        for block in content_blocks:
            if block.get("type") == "text":
                text_content += block.get("text", "")
            elif block.get("type") == "tool_use":
                # Convert to chat-completions-style tool call
                tool_calls.append({
                    "id": block.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {}))
                    }
                })
        
        result = {
            "role": "assistant",
            "content": text_content,
        }
        
        if tool_calls:
            result["tool_calls"] = tool_calls

        return tag_finish(result, data.get("stop_reason"))

    def _stream_anthropic_response(
        self,
        response,
        on_delta: Callable[[str], None],
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        """Handle Anthropic streaming response"""
        content = []
        tool_calls = []
        stop_reason = None

        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue

                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                line = line.strip()

                if not line.startswith("data: "):
                    continue

                data_str = line[6:]  # Remove "data: " prefix

                if data_str == "[DONE]":
                    break

                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type")

                if event_type == "message_delta":
                    stop_reason = (event.get("delta") or {}).get("stop_reason") or stop_reason
                elif event_type == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            content.append(text)
                            try:
                                on_delta(text)
                            except Exception as delta_err:
                                print(f"Warning: on_delta callback error: {delta_err}")
                    elif delta.get("type") == "input_json_delta" and tool_calls:
                        # Tool arguments arrive as JSON fragments addressed by
                        # content block index. They belong to the most recently
                        # opened tool_use block.
                        fragment = delta.get("partial_json") or ""
                        tool_calls[-1]["function"]["arguments"] += fragment
                elif event_type == "content_block_stop" and tool_calls:
                    # The block just closed is a tool call only when the last
                    # thing opened was one; a trailing text block must not
                    # re-announce the tool call before it.
                    last = tool_calls[-1]
                    if not last.get("_closed"):
                        last["_closed"] = True
                        _announce_ready_tool_call(on_tool_call_ready, last)
                elif event_type == "content_block_start":
                    block = event.get("content_block", {})
                    if block.get("type") == "tool_use":
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": ""
                            }
                        })
        except Exception as e:
            print(f"Anthropic stream error: {e}")
            if not content:
                content = ["(Stream interrupted)"]

        result = {
            "role": "assistant",
            "content": "".join(content)
        }

        if tool_calls:
            for call in tool_calls:
                call.pop("_closed", None)
                if not call["function"]["arguments"]:
                    # No input_json_delta arrived: the tool takes no arguments.
                    call["function"]["arguments"] = "{}"
            result["tool_calls"] = tool_calls

        return tag_finish(result, stop_reason)


# ---------------------------------------------------------------------------
# Context windows
# ---------------------------------------------------------------------------

#: (substring of the lower-cased model id, window in tokens). First match wins,
#: so more specific entries come first. Values are the providers' documented
#: windows; ``context_window`` in config.yaml overrides all of them.
CONTEXT_WINDOWS: tuple[tuple[str, int], ...] = (
    ("gemini-1.5-pro", 2_000_000),
    ("gemini", 1_000_000),
    ("claude-fable", 1_000_000),
    ("claude-opus", 200_000),
    ("claude-sonnet", 200_000),
    ("claude-haiku", 200_000),
    ("claude", 200_000),
    ("gpt-oss", 131_072),
    ("deepseek-v4", 1_000_000),
    ("deepseek", 128_000),
    ("kimi", 262_144),
    ("llama-3.3", 131_072),
    ("llama3.3", 131_072),
    ("llama-3.1", 131_072),
    ("llama3.1", 131_072),
    ("llama3.2", 131_072),
    ("llama3", 8_192),
    ("llama-3", 8_192),
    ("qwen3", 131_072),
    ("qwen2.5", 32_768),
    ("qwen", 32_768),
    ("mistral-large", 128_000),
    ("mistral", 32_768),
    ("command-r", 128_000),
    ("gemma", 8_192),
    ("phi", 16_384),
)
#: Used for a hosted model not in the table.
DEFAULT_HOSTED_WINDOW = 128_000
#: Used for a local model not in the table (Ollama's own default is 2-4k).
DEFAULT_LOCAL_WINDOW = 8_192
#: Ollama allocates KV cache for the whole ``num_ctx``, so a table value (the
#: model's trained maximum) is capped here unless the user sets the window.
OLLAMA_DEFAULT_NUM_CTX_CAP = 32_768

_SERVER_CTX_CACHE: Dict[str, tuple[float, int]] = {}


def lookup_context_window(model_name: str) -> int | None:
    """Window for ``model_name`` from :data:`CONTEXT_WINDOWS`, or None."""
    lowered = model_name.lower()
    for needle, window in CONTEXT_WINDOWS:
        if needle in lowered:
            return window
    return None


def probe_server_context(base_url: str, ttl: float = 300.0) -> int | None:
    """Ask a llama.cpp-style server how large its context is (``GET /props``).

    llama-server fixes the context at launch (``-c``) and ignores a per-request
    value, so reading it is the equivalent of Ollama's ``num_ctx``. Returns
    None when the server does not answer or does not report one.
    """
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    cached = _SERVER_CTX_CACHE.get(root)
    if cached and time.time() - cached[0] < ttl:
        return cached[1] or None
    found = 0
    try:
        resp = requests.get(f"{root}/props", timeout=2)
        if resp.status_code == 200:
            data = resp.json()
            settings = data.get("default_generation_settings") or {}
            found = int(settings.get("n_ctx") or (settings.get("params") or {}).get("n_ctx") or 0)
    except Exception:
        found = 0
    _SERVER_CTX_CACHE[root] = (time.time(), found)
    return found or None


# Unified ModelClient (auto-selects backend)
@dataclass
class ModelClient:
    """
    Unified model client that supports multiple backends:

      Ollama (local)        — default, model_name like "llama3:latest"
      Anthropic Claude      — model_name like "claude-3-5-sonnet-20241022"
      CommandCode AI        — model_name like "commandcode:deepseek/deepseek-v4-pro"
      OpenRouter            — model_name like "openrouter:anthropic/claude-3.5-sonnet"
      DeepSeek (direct)     — model_name like "deepseek:deepseek-chat"
      lmarena2api (self-hosted) — model_name like "lmarena:claude-3-5-sonnet-20241022"
      Groq                  — model_name like "groq:llama-3.3-70b-versatile" (free tier)
      Cerebras              — model_name like "cerebras:llama3.1-8b" (free tier)
      Mistral (La Plateforme) — model_name like "mistral:mistral-small-latest" (free tier)
      Cohere                — model_name like "cohere:command-r-plus-08-2024" (free tier)
      Pollinations.ai       — model_name like "pollinations:openai" (free, no key required)
      Google AI Studio (Gemini) — model_name like "gemini:gemini-2.5-flash-lite" (free tier)
      Cloudflare Workers AI — model_name like "cloudflare:@cf/meta/llama-3.1-8b-instruct" (free tier)
      Ollama Cloud          — model_name like "ollama-cloud:gpt-oss:120b-cloud" (hosted, needs OLLAMA_API_KEY)
      llama.cpp (local)     — model_name like "llamacpp:local" (llama-server, no key by default)
      Strata (local)        — model_name like "strata:<model-id>" (no key by default)
      Custom endpoint      — set custom_model_url; routes any model_name there

    This client never calls any fixed third-party vendor API outside the
    backends listed above. Custom endpoints (and lmarena2api, which you run
    yourself) merely speak the same widely-used chat/completions wire
    protocol that CommandCode AI and others also use.

    Environment variables:
      ANTHROPIC_API_KEY    — for Anthropic Claude models
      COMMANDCODE_API_KEY  — for CommandCode AI models
      OPENROUTER_API_KEY   — for OpenRouter models
      DEEPSEEK_API_KEY     — for DeepSeek's own API (direct, not via a gateway)
      LMARENA_BASE_URL     — your lmarena2api instance (default: http://localhost:10088/v1)
      LMARENA_API_KEY      — the API_SECRET configured on that lmarena2api instance
      GROQ_API_KEY          — for Groq models
      CEREBRAS_API_KEY      — for Cerebras models
      MISTRAL_API_KEY       — for Mistral (La Plateforme) models
      COHERE_API_KEY        — for Cohere models
      POLLINATIONS_API_KEY  — optional, for Pollinations.ai (works without a key too)
      GEMINI_API_KEY        — for Google AI Studio (Gemini) models; GOOGLE_API_KEY also accepted
      CLOUDFLARE_ACCOUNT_ID — required to build the Cloudflare Workers AI base URL
      CLOUDFLARE_API_TOKEN  — for Cloudflare Workers AI models
      OLLAMA_API_KEY         — for Ollama Cloud models (ollama.com hosted)
      LLAMACPP_BASE_URL     — llama-server API root (default: http://127.0.0.1:8080/v1)
      LLAMACPP_API_KEY      — only if llama-server was started with --api-key
      STRATA_BASE_URL       — Strata API root (default: http://127.0.0.1:8080/v1)
      STRATA_API_KEY        — only if Strata was started with --api-key
      CUSTOM_MODEL_KEY      — for the custom_model_url backend, if it needs auth
      OLLAMA_BASE_URL       — override Ollama URL (default: http://localhost:11434)
      OLLAMA_TIMEOUT        — override request timeout in seconds (default: 300)
    """

    model_name: str
    base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", OLLAMA_BASE_URL))
    timeout: int = field(default_factory=lambda: int(os.getenv("OLLAMA_TIMEOUT", "300")))
    reasoning: bool = field(
        default_factory=lambda: os.getenv("AI_AGENT_REASONING", "true").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    routing_mode: str = "single"
    fast_model: str = ""
    reasoning_model: str = ""
    custom_model_url: str = ""
    custom_model_key: str = ""
    last_routed_model: str = field(default="", init=False)
    #: config.yaml ``context_window``; 0 means work it out per model.
    context_window_override: int = 0

    def context_window(self, model_name: str | None = None) -> int:
        """The context window, in tokens, of the model that answers.

        Order: the ``context_window`` override; for llama.cpp/Strata, what the
        server reports; the per-model table; a default (hosted 128k, local 8k).
        The same number is sent to Ollama as ``num_ctx`` so what the agent
        budgets for is what the server allocates.
        """
        if self.context_window_override > 0:
            return int(self.context_window_override)
        name = model_name or self.last_routed_model or self.model_name
        if _is_llamacpp_model(name) or _is_strata_model(name):
            server = _StrataBackend if _is_strata_model(name) else _LlamaCppBackend
            probed = probe_server_context(server(model_name="probe").base_url)
            if probed:
                return probed
        known = lookup_context_window(name)
        if self._is_ollama_model(name):
            return min(known, OLLAMA_DEFAULT_NUM_CTX_CAP) if known else DEFAULT_LOCAL_WINDOW
        if _is_llamacpp_model(name) or _is_strata_model(name):
            return known or DEFAULT_LOCAL_WINDOW
        return known or DEFAULT_HOSTED_WINDOW

    def _is_ollama_model(self, name: str) -> bool:
        """True when ``name`` is served by the local Ollama backend."""
        # Not _get_backend(): that builds the Ollama backend, which asks for the
        # window, which would land back here.
        if self.custom_model_url:
            return False
        prefixed = (
            _is_commandcode_model, _is_openrouter_model, _is_deepseek_model,
            _is_lmarena_model, _is_groq_model, _is_cerebras_model, _is_mistral_model,
            _is_cohere_model, _is_pollinations_model, _is_gemini_model,
            _is_cloudflare_model, _is_ollama_cloud_model, _is_llamacpp_model,
            _is_strata_model, _is_anthropic_model, _is_hosted_chat_model,
        )
        return not any(is_other(name) for is_other in prefixed)

    def _route_model(self, messages: List[Dict[str, Any]]) -> str:
        """
        Pick a fast or reasoning model without an extra classifier request.
        Used directly by hybrid mode (whichever model this returns handles
        the whole turn alone) and by relay mode (as the complexity check
        deciding whether to run the reasoning-then-fast relay for this
        turn, or just use the fast model like a simple hybrid turn would).
        """
        mode = self.routing_mode.strip().lower()
        if mode not in {"hybrid", "relay"}:
            self.last_routed_model = self.model_name
            return self.model_name

        # Routing only makes sense when there is something to route between.
        # With neither fast_model nor reasoning_model set, model_name is the
        # only model there is - use it instead of handing a backend "".
        if not self.fast_model.strip() and not self.reasoning_model.strip():
            self.last_routed_model = self.model_name
            return self.model_name

        user_text = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                content = message.get("content", "")
                user_text = content if isinstance(content, str) else json.dumps(content)
                break

        normalized = user_text.lower()
        complexity = sum(hint in normalized for hint in _COMPLEXITY_HINTS)
        if len(user_text) >= 800:
            complexity += 1
        if user_text.count("\n") >= 4 or "```" in user_text:
            complexity += 1

        selected = (
            self.reasoning_model.strip()
            if complexity >= 2 and self.reasoning_model.strip()
            else self.fast_model.strip()
        )
        self.last_routed_model = selected or self.model_name
        return self.last_routed_model

    def routing_context(self) -> str:
        """Return factual routing state for inclusion in the agent prompt."""
        mode = self.routing_mode.strip().lower()
        if mode == "relay":
            return (
                "Model routing: relay mode is active. For a turn judged complex, the "
                "reasoning model (" + (self.reasoning_model or self.model_name) + ") first "
                "produces an internal text-only analysis (no tools), which is handed to the "
                "fast model (" + (self.fast_model or self.model_name) + ") as extra context; "
                "the fast model then produces the actual reply, including any tool calls. "
                "Simple turns skip the reasoning pass and use the fast model alone. "
                "Last model to produce a visible reply: "
                + (self.last_routed_model or "not selected yet") + ". "
                "When asked about routing, use only these values; do not invent hardware, "
                "cloud, or model-installation details."
            )
        if mode != "hybrid":
            return "Model routing: single-model mode using " + self.model_name + "."
        return (
            "Model routing: hybrid mode is active. Each request is handled by exactly one "
            "model. Fast model: " + (self.fast_model or self.model_name) + ". "
            "Reasoning model: " + (self.reasoning_model or self.model_name) + ". "
            "Last selected model: " + (self.last_routed_model or "not selected yet") + ". "
            "When asked about routing, use only these values; do not invent hardware, cloud, "
            "or model-installation details."
        )

    @staticmethod
    def _is_missing_model_error(response: Dict[str, Any]) -> bool:
        content = str(response.get("content") or "").lower()
        return content.startswith("[ollama error]") and "model" in content and "not found" in content

    def _chat_routed(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        selected_model = self._route_model(messages)
        backend = self._get_backend(selected_model)
        response = backend.chat(messages, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready)
        if (
            selected_model != self.model_name
            and isinstance(backend, _OllamaBackend)
            and self._is_missing_model_error(response)
        ):
            self.last_routed_model = self.model_name
            response = self._get_backend(self.model_name).chat(
                messages, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready
            )
        return response

    def _chat_relay(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        """
        routing_mode "relay": for a turn _route_model judges complex, the
        reasoning model drafts a text-only analysis first (no tools — a
        scratchpad pass, not a tool-executing turn), then the fast model
        gets that draft injected as extra context and produces the actual
        reply (including any tool calls). Simple turns skip the draft pass
        entirely and just use the fast model, same as hybrid mode would.
        """
        selected_model = self._route_model(messages)
        reasoning_model = self.reasoning_model.strip()

        if selected_model != reasoning_model or not reasoning_model:
            # Simple turn (or no reasoning model configured) -> behaves
            # exactly like hybrid mode's non-complex path.
            backend = self._get_backend(selected_model)
            response = backend.chat(messages, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready)
            if (
                selected_model != self.model_name
                and isinstance(backend, _OllamaBackend)
                and self._is_missing_model_error(response)
            ):
                self.last_routed_model = self.model_name
                response = self._get_backend(self.model_name).chat(
                    messages, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready
                )
            return response

        reasoning_backend = self._get_backend(reasoning_model)
        draft = reasoning_backend.chat(messages, tools=None, on_delta=None)
        draft_text = (draft.get("content") or "").strip()

        fast_model = self.fast_model.strip() or self.model_name
        augmented = list(messages)
        if draft_text:
            augmented.append({
                "role": "system",
                "content": (
                    "Internal analysis from a stronger reasoning model, for your "
                    "own use only — do not mention this note or that a separate "
                    "model produced it; just use it to inform your reply:\n\n"
                    + draft_text
                ),
            })

        self.last_routed_model = fast_model
        fast_backend = self._get_backend(fast_model)
        response = fast_backend.chat(augmented, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready)
        if (
            fast_model != self.model_name
            and isinstance(fast_backend, _OllamaBackend)
            and self._is_missing_model_error(response)
        ):
            self.last_routed_model = self.model_name
            response = self._get_backend(self.model_name).chat(
                augmented, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready
            )
        return response

    def _get_backend(self, model_name: str | None = None):
        selected_model = model_name or self.model_name
        if self.custom_model_url:
            return _ChatCompletionsBackend(
                model_name=selected_model,
                base_url=self.custom_model_url,
                api_key=self.custom_model_key or os.getenv("CUSTOM_MODEL_KEY", ""),
                timeout=self.timeout,
                label="Custom backend",
            )
        if _is_commandcode_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _CommandCodeBackend(model_name=real_name, timeout=self.timeout)
        if _is_openrouter_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _OpenRouterBackend(model_name=real_name, timeout=self.timeout)
        if _is_deepseek_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _DeepSeekBackend(model_name=real_name, timeout=self.timeout)
        if _is_hosted_chat_model(selected_model):
            return _hosted_chat_backend(selected_model, self.timeout)
        if _is_lmarena_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _LMArenaBackend(model_name=real_name, timeout=self.timeout)
        if _is_groq_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _GroqBackend(model_name=real_name, timeout=self.timeout)
        if _is_cerebras_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _CerebrasBackend(model_name=real_name, timeout=self.timeout)
        if _is_mistral_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _MistralBackend(model_name=real_name, timeout=self.timeout)
        if _is_cohere_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _CohereBackend(model_name=real_name, timeout=self.timeout)
        if _is_pollinations_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _PollinationsBackend(model_name=real_name, timeout=self.timeout)
        if _is_gemini_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _GeminiBackend(model_name=real_name, timeout=self.timeout)
        if _is_cloudflare_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _CloudflareBackend(model_name=real_name, timeout=self.timeout)
        if _is_ollama_cloud_model(selected_model):
            real_name = selected_model.split(":", 1)[1] if ":" in selected_model else selected_model
            return _OllamaCloudBackend(model_name=real_name, timeout=self.timeout)
        if _is_llamacpp_model(selected_model):
            real_name = selected_model.split(":", 1)[1] or "local"
            return _LlamaCppBackend(model_name=real_name, timeout=self.timeout)
        if _is_strata_model(selected_model):
            real_name = selected_model.split(":", 1)[1] or "local"
            return _StrataBackend(model_name=real_name, timeout=self.timeout)
        if _is_anthropic_model(selected_model):
            return _AnthropicBackend(model_name=selected_model, base_url=ANTHROPIC_BASE_URL, timeout=self.timeout)
        return _OllamaBackend(
            model_name=selected_model,
            base_url=self.base_url,
            timeout=self.timeout,
            reasoning=self.reasoning,
            num_ctx=self.context_window(selected_model),
        )

    def select_model(self, model_name: str) -> None:
        """Switch to ``model_name`` as the model that actually answers.

        Setting ``model_name`` alone is not enough. Under ``hybrid``/``relay``
        routing, :meth:`_route_model` picks between ``fast_model`` and
        ``reasoning_model`` and never consults ``model_name`` - so a bare
        assignment would leave every turn going to whatever those two named,
        and switching to an Ollama or DeepSeek model would silently do
        nothing.

        An explicit selection therefore collapses routing to ``single``: the
        user named one model, so one model is what runs. Choosing a model and
        having a different one answer is worse than ignoring the routing
        preference.
        """
        chosen = (model_name or "").strip()
        if not chosen:
            return
        self.model_name = chosen
        if self.routing_mode.strip().lower() in {"hybrid", "relay"}:
            self.routing_mode = "single"
        self.last_routed_model = chosen
        self.ensure_installed()

    def ensure_installed(self) -> None:
        """Switch to the local model a missing Ollama ``model_name`` resolves to.

        A restored session can name a model the user since deleted; requests
        already fall back (``_resolve_model_name``), and this makes the status
        bar and the saved session name the model that actually answers.
        """
        if self.routing_mode.strip().lower() != "single" or not self._is_ollama_model(self.model_name):
            return
        backend = _OllamaBackend(model_name=self.model_name, base_url=self.base_url)
        resolved = backend._resolve_model_name()
        if resolved != self.model_name:
            self.model_name = self.last_routed_model = resolved

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """
        Call the selected backend and return a normalised assistant message dict.
        """
        if self.routing_mode.strip().lower() == "relay":
            return self._chat_relay(messages, tools=tools)
        return self._chat_routed(messages, tools=tools)

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_tool_call_ready: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        """Stream visible text while returning a complete normalized message."""
        if self.routing_mode.strip().lower() == "relay":
            return self._chat_relay(messages, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready)
        return self._chat_routed(messages, tools=tools, on_delta=on_delta, on_tool_call_ready=on_tool_call_ready)

    def list_available_models(self) -> List[str]:
        """List model IDs: local Ollama models + provider models."""
        models: List[str] = []
        try:
            ollama = _OllamaBackend(model_name="list", base_url=self.base_url)
            installed = ollama._installed_models()
            if installed:
                models.extend(installed)
        except Exception:
            pass

        models.extend(_list_local_server_models(_LlamaCppBackend(model_name="list"), "llamacpp:"))
        models.extend(_list_local_server_models(_StrataBackend(model_name="list"), "strata:"))

        try:
            resp = requests.get("https://api.commandcode.ai/provider/v1/models", timeout=4)
            if resp.status_code == 200:
                for item in resp.json().get("data", []):
                    m_id = item.get("id")
                    if m_id:
                        models.append(f"commandcode:{m_id}")
        except Exception:
            pass

        try:
            resp = requests.get("https://openrouter.ai/api/v1/models", timeout=4)
            if resp.status_code == 200:
                for item in resp.json().get("data", []):
                    m_id = item.get("id")
                    if m_id:
                        models.append(f"openrouter:{m_id}")
        except Exception:
            pass

        # DeepSeek's own /models endpoint requires a valid key even to list
        # (confirmed: 401 with no auth at all), so it can't be browsed
        # publicly like OpenRouter's or CommandCode's. These two are
        # DeepSeek's documented, stable model ids.
        models.append("deepseek:deepseek-chat")
        models.append("deepseek:deepseek-reasoner")

        if self.model_name and self.model_name not in models:
            models.insert(0, self.model_name)
        return models or [self.model_name]

    def generate_response(self, messages: List[Dict[str, Any]]) -> str:
        """
        Simple wrapper that returns just the content string (no tool support).
        """
        msg = self.chat(messages)
        return msg.get("content") or ""

    def describe_image(
        self,
        image_base64: str,
        prompt: str = "Describe this image in detail.",
        system: str = "",
        mime_type: str = "image/jpeg",
    ) -> str:
        """
        Send an image to the configured vision-capable backend.
        """
        backend = self._get_backend()
        if isinstance(backend, _ChatCompletionsBackend):
            return self._describe_chat_completions_images(
                backend, [image_base64], prompt, system, mime_type
            )

        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({
            "role": "user",
            "content": prompt,
            "images": [image_base64],
        })

        model_name = backend._resolve_model_name() if hasattr(backend, "_resolve_model_name") else backend.model_name

        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
        }

        try:
            endpoint = f"{self.base_url}/api/chat"
            resp = requests.post(endpoint, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message") or {}
            return msg.get("content") or "(No description generated)"
        except Exception as exc:
            return f"[Vision error] {exc}"

    def describe_images(
        self,
        images_base64: List[str],
        prompt: str = "Describe these images in detail.",
        system: str = "",
        mime_type: str = "image/jpeg",
    ) -> str:
        """
        Send multiple images to the configured vision-capable backend.
        """
        backend = self._get_backend()
        if isinstance(backend, _ChatCompletionsBackend):
            return self._describe_chat_completions_images(
                backend, images_base64, prompt, system, mime_type
            )

        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({
            "role": "user",
            "content": prompt,
            "images": images_base64,
        })

        model_name = backend._resolve_model_name() if hasattr(backend, "_resolve_model_name") else backend.model_name

        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
        }

        try:
            endpoint = f"{self.base_url}/api/chat"
            resp = requests.post(endpoint, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message") or {}
            return msg.get("content") or "(No description generated)"
        except Exception as exc:
            return f"[Vision error] {exc}"

    def _describe_chat_completions_images(
        self,
        backend: _ChatCompletionsBackend,
        images_base64: List[str],
        prompt: str,
        system: str,
        mime_type: str,
    ) -> str:
        """Call a chat-completions-compatible vision endpoint with data-URL images."""
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{image}"},
            }
            for image in images_base64
        )
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        endpoint = backend._chat_endpoint()
        if backend.requires_api_key and not backend.api_key:
            return f"[Vision error] No API key found for {backend.label}."
        headers = backend._auth_headers()
        payload = {
            "model": backend.model_name,
            "messages": messages,
            "stream": False,
        }
        try:
            response = requests.post(
                endpoint, json=payload, headers=headers, timeout=backend.timeout
            )
            response.raise_for_status()
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                return "(No description generated)"
            result = choices[0].get("message", {}).get("content") or ""
            if isinstance(result, list):
                result = "\n".join(
                    part.get("text", "") for part in result if isinstance(part, dict)
                )
            return result or "(No description generated)"
        except Exception as exc:
            return f"[Vision error] {exc}"

