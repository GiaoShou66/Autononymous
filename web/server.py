"""
Web Panel Backend Server
Connects the modern web UI to the AI agent
"""

from flask import Flask, request, jsonify, send_from_directory, Response, redirect
from flask_cors import CORS
import hmac
import secrets
import sys
import os
import re
import uuid
from pathlib import Path
import json
import time
from threading import Thread, Lock
from queue import Queue, Empty

# Add parent directory to path to import agent modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent import Agent
from config import load_config
from models import ModelClient, startup_model_hint
from skills import SkillRegistry
from tools import ProjectTools
from memory import AgentMemory
from autonomous import AutonomousAgent, AutonomousConfig
from mcp_client import MCPClientManager
from hooks import HookManager
from core.trust import load_project_settings
from media import analyze_media, encode_image_base64, get_image_info

# Attachments the "+" / paperclip buttons can upload inline into a message.
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}
MEDIA_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4", ".avi", ".mkv", ".mov", ".webm"}
UPLOAD_MAX_CHARS = 15_000

app = Flask(__name__, static_folder='.', static_url_path='')

PORT = int(os.environ.get("AI_AGENT_WEB_PORT", "5000"))
TOKEN_HEADER = "X-Agent-Token"
TOKEN_COOKIE = "agent_token"
#: Fresh per process start. Printed once in the startup URL; every /api/* call
#: must present it. Without it, any web page open in the user's browser could
#: drive an agent that can run shell commands (this server used to bind
#: 0.0.0.0 with CORS open to every origin and no auth at all).
WEB_TOKEN = secrets.token_urlsafe(32)
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_WILDCARD_HOSTS = {"", "0.0.0.0", "::"}

# Only the panel's own origin may call the API cross-origin. The panel itself
# is same-origin and needs no CORS at all; this just stops other sites reading
# responses or sending credentialed requests.
CORS(
    app,
    origins=[f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"],
    allow_headers=["Content-Type", TOKEN_HEADER, "X-Session-Id"],
)


def _configured_host() -> str:
    return (getattr(cfg, "web_host", None) or "127.0.0.1").strip()


def _hostname(host_header: str) -> str:
    """The hostname part of a Host header, without port or IPv6 brackets."""
    host = (host_header or "").strip().lower()
    if host.startswith("["):
        return host[1:].split("]", 1)[0]
    if host.count(":") == 1:
        host = host.split(":", 1)[0]
    return host


def _host_allowed(host_header: str) -> bool:
    """DNS-rebinding guard: only accept Host headers naming this machine.

    A rebinding attack points an attacker's domain at 127.0.0.1, so the browser
    treats the page as same-origin with us - but the Host header still carries
    the attacker's name, which is what gets rejected here. Binding to a
    wildcard address makes the set of valid names unknowable, so the check is
    skipped there (the token still applies) and the startup banner warns.
    """
    configured = _configured_host().lower()
    if configured in _WILDCARD_HOSTS:
        return True
    return _hostname(host_header) in (_LOOPBACK_HOSTS | {configured})


def _presented_token() -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get(TOKEN_HEADER) or request.cookies.get(TOKEN_COOKIE) or ""


def _token_ok(candidate: str) -> bool:
    return bool(candidate) and hmac.compare_digest(
        candidate.encode("utf-8"), WEB_TOKEN.encode("utf-8")
    )


@app.before_request
def _guard():
    """Host check on everything; token check on every /api/* route."""
    if not _host_allowed(request.host):
        return jsonify({'error': 'Invalid Host header'}), 403
    if request.method == 'OPTIONS':
        return None  # CORS preflight carries no credentials
    if request.path == '/' and _token_ok(request.args.get('token', '')):
        # Opened from the startup URL: remember the token in a cookie and drop
        # it from the address bar so it does not linger in history or Referer.
        response = redirect('/')
        response.set_cookie(
            TOKEN_COOKIE, WEB_TOKEN, httponly=True, samesite='Strict', path='/'
        )
        return response
    if request.path.startswith('/api/') and not _token_ok(_presented_token()):
        return jsonify({
            'error': 'Missing or invalid token. Open the URL printed at startup.'
        }), 401
    return None

# Global agent instance
agent = None
autonomous = None
cfg = None

# Pending ask_user_question() prompts: id -> Queue the frontend's answer is
# delivered through. A streaming request's worker thread blocks on its
# queue.get() until /api/chat/answer posts the user's picks.
_pending_questions: dict[str, Queue] = {}
_pending_questions_lock = Lock()

# Pending approval prompts: id -> Queue the browser's approve/deny decision is
# delivered through. Same shape as _pending_questions, and for the same reason:
# the agent's tool gate is synchronous and runs on the worker thread, so a
# destructive tool has to block that thread until a human answers. Without this
# the panel had no approver at all, which - now that the gate fails closed -
# would refuse every destructive call outright.
_pending_approvals: dict[str, Queue] = {}
_pending_approvals_lock = Lock()

# ---------------------------------------------------------------------------
# Per-conversation sessions
# ---------------------------------------------------------------------------
# agent.ask() mutates history plus the per-call approval/question callbacks, so
# two concurrent turns on ONE agent interleave their appends and corrupt the
# tool_calls/tool-result pairing (surfacing later as a backend 400, "tool
# message must follow tool_calls"). The old fix was a single global agent
# behind a single global lock, which also meant a second tab had to wait for
# the first conversation's whole turn - including however long it sat blocked
# waiting on a human to answer an approval prompt.
#
# Now each conversation owns an Agent and its own lock. Isolation is per
# session, so separate conversations run concurrently and still cannot corrupt
# each other. Requests without a session id share the "default" session, which
# keeps older clients (and the non-streaming /api/chat path) working unchanged.

_sessions: dict[str, dict] = {}
_sessions_lock = Lock()

#: Idle sessions kept before the least-recently-used one is dropped. Each Agent
#: holds a full message history, so an unbounded dict would grow for the life
#: of the process as the sidebar's conversations pile up.
SESSION_MAX = 16
#: Idle seconds after which a session is discarded even under the cap.
SESSION_TTL = 3600

#: Resources built once and shared by every Agent we construct. All four are
#: either stateless or explicitly re-entrant:
#:   tools   - ProjectTools.__post_init__ assigns the class-level
#:             ProjectTools.active_instance, so a second instance would
#:             silently take over path resolution; exactly one may exist.
#:   memory  - lessons and the rolling summary are project-level, not
#:             per-conversation, so sharing is the correct semantics.
#:   mcp     - MCPClientManager.start() returns early once its loop thread is
#:             running, so passing the same manager to each Agent is free.
#:   hooks   - HookManager.run() builds all its state locally.
_shared: dict = {}


def _new_agent() -> Agent:
    """Build an Agent for one conversation on top of the shared resources."""
    if getattr(cfg, "daemon_connect", False):
        # daemon_connect: the conversation runs in the daemon (python daemon.py),
        # where cli.py --connect --session <id> can join it.
        from core.remote import RemoteAgent

        new = RemoteAgent.connect(cfg.project_root)
    else:
        new = _build_agent()
    # Honour cfg.permission_mode like the CLI does. The web panel used to ignore
    # it, so "plan" and "default" (ask before edits) had no effect here.
    mode = getattr(cfg, "permission_mode", "accept-edits")
    new.plan_mode = mode == "plan"
    new.require_approval = mode == "default"
    return new


def _build_agent() -> Agent:
    model = ModelClient(
        model_name=_shared["model_name"],
        routing_mode=_shared["routing_mode"],
        fast_model=_shared["fast_model"],
        reasoning_model=_shared["reasoning_model"],
        context_window_override=getattr(cfg, "context_window", 0),
    )
    model.ensure_installed()  # config may name a deleted Ollama model
    return Agent(
        model=model,
        tools=_shared["tools"],
        skills=_shared["skills"],
        mode=_shared["mode"],
        max_context_turns=cfg.max_context_turns,
        max_iterations=cfg.max_iterations,
        restrict_to_project=cfg.restrict_to_project,
        max_auto_skills=cfg.max_auto_skills,
        skill_prompt_chars=cfg.skill_prompt_chars,
        mcp=_shared["mcp"],
        memory=_shared["memory"],
        compact_threshold=cfg.compact_threshold,
        loop_detection=getattr(cfg, "loop_detection", True),
        subagent_max_concurrent=getattr(cfg, "subagent_max_concurrent", 4),
        verify_rollback=getattr(cfg, "verify_rollback", True),
        lsp_diagnostics=getattr(cfg, "lsp_diagnostics", "off"),
        sandbox_mode=getattr(cfg, "sandbox_mode", "auto"),
        lsp_timeout=getattr(cfg, "lsp_timeout", 20.0),
        tool_discovery=getattr(cfg, "tool_discovery", "auto"),
        tool_discovery_threshold=getattr(cfg, "tool_discovery_threshold", 12),
        skill_budget_tokens=getattr(cfg, "skill_budget_tokens", 20000),
        skill_budget_percent=getattr(cfg, "skill_budget_percent", 0.15),
        subagent_max_depth=getattr(cfg, "subagent_max_depth", 2),
        loop_tool_repeat=getattr(cfg, "loop_tool_repeat", 5),
        loop_llm_check=getattr(cfg, "loop_llm_check", False),
        loop_check_model=getattr(cfg, "loop_check_model", ""),
        hooks=_shared["hooks"],
    )


def _evict_locked(now: float, reserve: int = 0) -> None:
    """Drop idle sessions. Caller must hold _sessions_lock.

    ``reserve`` is the number of slots the caller is about to consume, so a
    session created immediately after this call still ends up within the cap -
    evicting without it leaves the dict one entry over.

    Expired sessions go first, then least-recently-used ones, and only as many
    as needed: opening one extra conversation must not discard the others. A
    session whose lock is held is mid-turn - dropping it would pull the Agent
    out from under a running request - so it is skipped and left to a later
    call. "default" is never evicted; requests without a session id depend on
    it always existing.
    """
    limit = max(1, SESSION_MAX - reserve)

    for sid, entry in sorted(
        ((s, e) for s, e in _sessions.items() if s != "default"),
        key=lambda kv: kv[1]["last_used"],
    ):
        if len(_sessions) <= limit:
            return
        if entry["lock"].locked():
            continue
        if now - entry["last_used"] > SESSION_TTL:
            _sessions.pop(sid, None)

    for sid, entry in sorted(
        ((s, e) for s, e in _sessions.items() if s != "default"),
        key=lambda kv: kv[1]["last_used"],
    ):
        if len(_sessions) <= limit:
            return
        if entry["lock"].locked():
            continue
        _sessions.pop(sid, None)


def _request_session() -> dict:
    """Session for the current request.

    The id may arrive in a JSON body (POST), a ?session_id= query parameter, or
    an X-Session-Id header - GET endpoints carry no body, and the frontend uses
    the query/header form for those. Falling back to "default" keeps older
    clients working unchanged.
    """
    payload = None
    if request.method in ("POST", "PUT", "PATCH"):
        payload = request.get_json(silent=True)
    sid = _session_id_from(payload)
    if sid == "default":
        raw = (request.args.get("session_id")
               or request.args.get("conversation_id")
               or request.headers.get("X-Session-Id")
               or "")
        sid = str(raw).strip() or "default"
    return _session(sid)


def _session(session_id: str | None) -> dict:
    """Return the state dict for one conversation, creating it on first use."""
    sid = (session_id or "default").strip() or "default"
    now = time.time()
    with _sessions_lock:
        entry = _sessions.get(sid)
        if entry is None:
            _evict_locked(now, reserve=1)
            entry = {"agent": _new_agent(), "lock": Lock(), "autonomous": None,
                     "session_id": sid, "last_used": now}
            _sessions[sid] = entry
        entry["last_used"] = now
        return entry


def _session_id_from(payload: dict | None) -> str:
    """Session id for a request body, tolerating older clients that omit it."""
    if not isinstance(payload, dict):
        return "default"
    raw = payload.get("session_id") or payload.get("conversation_id") or ""
    return str(raw).strip() or "default"


def _format_question_answers(answers) -> str:
    """Render the frontend's answer list as the tool-result text the model reads."""
    if not isinstance(answers, list) or not answers:
        return "No questions had options; nothing was asked."
    parts = []
    for item in answers:
        if not isinstance(item, dict):
            continue
        question_text = str(item.get("question") or "")
        picks = item.get("picks")
        if isinstance(picks, list) and picks:
            answer_text = ", ".join(str(p) for p in picks)
        else:
            answer_text = "(skipped — no preference given)"
        parts.append(f"Q: {question_text}\nA: {answer_text}")
    return "\n\n".join(parts) if parts else "No questions had options; nothing was asked."

def initialize_agent():
    """Build the resources every conversation shares, then the default session.

    Only genuinely shareable things are built here. Per-conversation state
    (history, model selection, autonomous wrapper) is created lazily by
    _session() so a new conversation costs one Agent, not a new MCP server
    connection or a second ProjectTools.
    """
    global agent, autonomous, cfg

    cfg = load_config()

    # No terminal to ask on, so an untrusted folder simply gets no project
    # hooks. Trust it once from the CLI, or list it in trusted_folders.json.
    settings = load_project_settings(cfg.project_root)

    memory_path = cfg.memory_path or (cfg.project_root / ".agent_memory.json")

    _shared.update({
        # Exactly one ProjectTools may exist: its __post_init__ overwrites the
        # class-level active_instance that cli.py resolves paths through.
        "tools": ProjectTools(
            project_root=cfg.project_root,
            command_timeout=cfg.command_timeout,
            include_ignored_files=cfg.include_ignored_files,
            restrict_to_project=cfg.restrict_to_project,
        ),
        "skills": SkillRegistry(cfg.skills_root) if cfg.skills_root else None,
        "memory": AgentMemory.load(memory_path, max_lessons=cfg.memory_max_lessons),
        "hooks": HookManager(settings["hooks"], cfg.project_root),
        "mcp": MCPClientManager(cfg.mcp_servers, timeout=cfg.request_timeout),
        # Seed values for the per-session ModelClients.
        "model_name": cfg.model_name,
        "routing_mode": cfg.routing_mode,
        "fast_model": cfg.fast_model,
        "reasoning_model": cfg.reasoning_model,
        "mode": cfg.mode,
    })

    with _sessions_lock:
        _sessions.clear()

    default = _session("default")
    # Keep the module-level names bound to the default session so the
    # auxiliary endpoints (/api/skills, /api/memory, /api/changes, upload
    # ingestion, the autonomous commands) do not each need a session lookup.
    agent = default["agent"]
    autonomous = _autonomous("default")

    print(f"✓ Agent initialized with model: {cfg.model_name}")
    print(f"✓ Project root: {cfg.project_root}")
    print(f"✓ Mode: {cfg.mode}")


def _autonomous(session_id: str):
    """Autonomous wrapper for a session, built on that session's Agent."""
    entry = _session(session_id)
    if entry["autonomous"] is None:
        entry["autonomous"] = AutonomousAgent(
            entry["agent"],
            AutonomousConfig(
                enable_auto_continuation=True,
                enable_iteration=True,
                enable_loops=True,
                enable_task_decomposition=True,
                enable_self_correction=True,
                enable_streaming=True,
            ),
        )
    return entry["autonomous"]

@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    """Serve static files"""
    try:
        return send_from_directory('.', path)
    except Exception as e:
        print(f"Error serving {path}: {e}")
        return f"File not found: {path}", 404

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat requests (non-streaming; one session per conversation)."""
    try:
        data = request.json or {}
        message = data.get('message', '')
        mode = data.get('mode', 'claude-code')

        if not message:
            return jsonify({'error': 'No message provided'}), 400

        session = _session(_session_id_from(data))
        agent = session["agent"]

        # Switch mode if needed
        if mode != agent.mode:
            try:
                agent.set_mode(mode)
            except ValueError as e:
                return jsonify({'error': str(e)}), 400

        # Get response from agent
        try:
            # Per-session lock only: another conversation's turn must not
            # queue behind this one.
            with session["lock"]:
                response = agent.ask(message)
        except Exception as agent_error:
            print(f"Agent error: {agent_error}")
            import traceback
            traceback.print_exc()
            response = f"Sorry, I encountered an error: {str(agent_error)}"

        return jsonify({
            'response': response,
            'mode': agent.mode,
            'timestamp': time.time(),
        })
    
    except Exception as e:
        print(f"Error in chat: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat/stream', methods=['POST'])
def chat_stream():
    """Handle streaming chat requests (one session per conversation)."""
    try:
        data = request.json or {}
        message = data.get('message', '')
        mode = data.get('mode', 'claude-code')

        if not message:
            return jsonify({'error': 'No message provided'}), 400

        # Resolved here, in request scope, so the worker thread closes over
        # this conversation's agent and lock rather than a module global.
        session = _session(_session_id_from(data))
        agent = session["agent"]
        session_lock = session["lock"]

        # Switch mode if needed
        if mode != agent.mode:
            try:
                agent.set_mode(mode)
            except ValueError as e:
                return jsonify({'error': str(e)}), 400

        def generate():
            """
            Generator for SSE streaming. agent.ask(..., on_token=...) is
            synchronous, so it runs on a worker thread; tokens (and the
            full tool-execution loop) flow back through a queue. Driving
            agent.model.chat_stream(messages) directly as if it were a
            generator was the old approach here, but chat_stream() returns
            one complete message dict, not an iterator of text chunks —
            iterating it yielded its dict *keys* ("role", "content") as
            "chunks" instead of any real model output, and skipped tool
            calls entirely.
            """
            events = Queue()

            def on_token(token):
                if token:
                    events.put({'type': 'chunk', 'content': token})

            def on_ask_question(questions):
                """
                Tool callback for ask_user_question: pushes an ask_question
                event to the browser and blocks this worker thread until
                /api/chat/answer delivers the user's picks (or a 30-minute
                cap elapses), then returns the formatted answer text as the
                tool result so the agent loop can continue.
                """
                qid = uuid.uuid4().hex
                answer_queue = Queue()
                with _pending_questions_lock:
                    _pending_questions[qid] = answer_queue
                events.put({'type': 'ask_question', 'id': qid, 'questions': questions})
                try:
                    return answer_queue.get(timeout=1800)
                except Empty:
                    return (
                        "The user did not respond to this question in time. "
                        "Make a reasonable assumption, state it, and continue."
                    )
                finally:
                    with _pending_questions_lock:
                        _pending_questions.pop(qid, None)

            def on_approval(name, detail):
                """
                Approval callback for destructive/mutating tools: pushes an
                approval event to the browser and blocks this worker thread
                until /api/chat/approve delivers a yes/no.

                Denying on timeout is the only safe default - a prompt nobody
                answered is not consent, and silently proceeding is exactly the
                fail-open behaviour this callback exists to remove.
                """
                aid = uuid.uuid4().hex
                decision_queue = Queue()
                with _pending_approvals_lock:
                    _pending_approvals[aid] = decision_queue
                events.put({
                    'type': 'approval',
                    'id': aid,
                    'tool': name,
                    'detail': detail,
                })
                try:
                    return bool(decision_queue.get(timeout=600))
                except Empty:
                    return False
                finally:
                    with _pending_approvals_lock:
                        _pending_approvals.pop(aid, None)

            def worker():
                try:
                    # Held for the whole agent.ask() call, including any time
                    # blocked inside a callback waiting on the user. Scoped to
                    # this conversation: another conversation's turn runs
                    # concurrently instead of queueing behind this one.
                    with session_lock:
                        reply = agent.ask(
                            message,
                            on_token=on_token,
                            on_ask_question=on_ask_question,
                            on_approval=on_approval,
                        )
                    events.put({'type': 'done', 'reply': reply})
                except Exception as exc:
                    events.put({'type': 'error', 'message': str(exc)})
                finally:
                    events.put({'type': '__end__'})

            try:
                yield f"data: {json.dumps({'type': 'start'})}\n\n"

                Thread(target=worker, daemon=True).start()
                streamed_any = False
                final_reply = None
                while True:
                    # A short timeout lets us send SSE keepalive comments
                    # while the worker thread is blocked waiting on
                    # on_ask_question's answer_queue — otherwise an idle
                    # proxy/browser could close the connection mid-question.
                    try:
                        item = events.get(timeout=15)
                    except Empty:
                        yield ": keepalive\n\n"
                        continue
                    kind = item['type']
                    if kind == '__end__':
                        break
                    if kind == 'chunk':
                        streamed_any = True
                        yield f"data: {json.dumps(item)}\n\n"
                    elif kind == 'ask_question':
                        yield f"data: {json.dumps(item)}\n\n"
                    elif kind == 'approval':
                        yield f"data: {json.dumps(item)}\n\n"
                    elif kind == 'done':
                        final_reply = item.get('reply') or ''
                    elif kind == 'error':
                        yield f"data: {json.dumps(item)}\n\n"

                # Some backends (or tool-only turns) don't stream any
                # tokens — fall back to sending the full reply as one chunk.
                if not streamed_any and final_reply:
                    yield f"data: {json.dumps({'type': 'chunk', 'content': final_reply})}\n\n"

                yield f"data: {json.dumps({'type': 'end'})}\n\n"

            except GeneratorExit:
                # Client disconnected
                print("Client disconnected from stream")
            except Exception as gen_error:
                print(f"Generator error: {gen_error}")
                error_data = json.dumps({
                    'type': 'error',
                    'message': str(gen_error)
                })
                yield f"data: {error_data}\n\n"
        
        response = Response(generate(), mimetype='text/event-stream')
        response.headers['Cache-Control'] = 'no-cache'
        response.headers['X-Accel-Buffering'] = 'no'
        return response
    
    except Exception as e:
        print(f"Error in chat_stream: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat/answer', methods=['POST'])
def chat_answer():
    """
    Deliver the user's picks for a pending ask_user_question prompt (sent
    to the browser as an 'ask_question' SSE event) back to the worker
    thread blocked in on_ask_question(), unblocking it so the agent's
    tool-calling loop can continue.

    Body: {"id": "<question id from the SSE event>",
           "answers": [{"question": str, "picks": [str, ...] | null}, ...]}
    """
    try:
        data = request.json or {}
        qid = data.get('id')
        answers = data.get('answers')

        with _pending_questions_lock:
            answer_queue = _pending_questions.get(qid)

        if not qid or answer_queue is None:
            return jsonify({'error': 'Unknown or already-answered question id'}), 404

        answer_queue.put(_format_question_answers(answers))
        return jsonify({'success': True})
    except Exception as e:
        print(f"Error in chat_answer: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat/approve', methods=['POST'])
def chat_approve():
    """
    Deliver the user's yes/no for a pending approval prompt (sent to the
    browser as an 'approval' SSE event) back to the worker thread blocked in
    on_approval(), unblocking it so the agent can either run or refuse the
    tool call.

    Body: {"id": "<approval id from the SSE event>", "approved": bool}
    """
    try:
        data = request.json or {}
        aid = data.get('id')
        approved = bool(data.get('approved'))

        with _pending_approvals_lock:
            decision_queue = _pending_approvals.get(aid)

        if not aid or decision_queue is None:
            return jsonify({'error': 'Unknown or already-answered approval id'}), 404

        decision_queue.put(approved)
        return jsonify({'success': True})
    except Exception as e:
        print(f"Error in chat_approve: {e}")
        return jsonify({'error': str(e)}), 500

def _ingest_upload(path: Path, agent) -> str:
    """Turn an uploaded file into the text block injected into the chat."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        try:
            b64, mime = encode_image_base64(str(path))
            desc = agent.model.describe_image(
                image_base64=b64, prompt="Describe this image in detail.", mime_type=mime
            )
            meta = get_image_info(str(path))
            return f"[image] {meta}\n\nAI description:\n{desc}"
        except Exception as exc:
            return f"[image] {path.name} (vision analysis failed: {exc})"
    if ext in MEDIA_EXTS:
        try:
            return f"[media]\n{analyze_media(str(path))}"
        except Exception as exc:
            return f"[media] {path.name} (analysis failed: {exc})"
    try:
        body = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"[binary file] {path.name} ({path.stat().st_size} bytes) — not a text file; cannot inline."
    except OSError as exc:
        return f"[error reading {path.name}: {exc}]"
    truncated = ""
    if len(body) > UPLOAD_MAX_CHARS:
        truncated = f"\n...[truncated, {len(body) - UPLOAD_MAX_CHARS} more chars]"
        body = body[:UPLOAD_MAX_CHARS]
    return f"```\n{body}{truncated}\n```"

@app.route('/api/upload', methods=['POST'])
def upload():
    """Handle a file attachment from the "+" / paperclip buttons."""
    global cfg
    agent = _request_session()["agent"]

    uploaded_file = request.files.get('file')
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({'error': 'No file provided'}), 400

    try:
        safe_name = re.sub(r"[^\w.\-]+", "_", uploaded_file.filename) or "upload"
        uploads_dir = cfg.project_root / '.uploads'
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = uploads_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        uploaded_file.save(dest)

        block = _ingest_upload(dest, agent)
        return jsonify({
            'filename': safe_name,
            'block': f"[Uploaded file: {safe_name}]\n{block}",
        })
    except Exception as e:
        print(f"Error in upload: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/autonomous/<command>', methods=['POST'])
def autonomous_command(command):
    """Handle autonomous commands for the calling conversation."""
    session = _request_session()
    agent = session["agent"]
    # Must be this session's wrapper, not the default one: the wrapper holds
    # a reference to its own Agent, so a mismatched pair would run the
    # autonomous loop against the wrong conversation.
    autonomous = _autonomous(session["session_id"])

    try:
        data = request.json
        task = data.get('task', '')
        mode = data.get('mode')

        if not task:
            return jsonify({'error': 'No task provided'}), 400

        if mode and mode != agent.mode:
            try:
                agent.set_mode(mode)
            except ValueError as e:
                return jsonify({'error': str(e)}), 400

        if command == 'continuous':
            progress = []
            
            def on_progress(msg):
                progress.append(msg)
            
            result = autonomous.continuous_code(task, on_progress=on_progress)
            
            return jsonify({
                'result': result,
                'progress': progress,
            })
        
        elif command == 'iterate':
            iterations = []
            
            def on_iteration(iteration, result, score):
                iterations.append({
                    'iteration': iteration,
                    'score': score,
                    'length': len(result),
                })
            
            result = autonomous.iterative_generate(task, on_iteration=on_iteration)
            
            return jsonify({
                'result': result,
                'iterations': iterations,
            })
        
        elif command == 'decompose':
            completed_tasks = []
            
            def on_task_complete(task_obj):
                completed_tasks.append({
                    'id': task_obj.id,
                    'description': task_obj.description,
                    'status': task_obj.status.value,
                })
            
            result = autonomous.decompose_and_execute(task, on_task_complete=on_task_complete)
            
            return jsonify({
                'result': result['summary'],
                'tasks': completed_tasks,
            })
        
        else:
            return jsonify({'error': f'Unknown command: {command}'}), 400
    
    except Exception as e:
        print(f"Error in autonomous command: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/modes', methods=['GET'])
def get_modes():
    """Get available agent modes"""
    agent = _request_session()["agent"]
    
    try:
        return jsonify({
            'modes': agent.available_modes(),
            'current': agent.mode,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/mode', methods=['POST'])
def set_mode():
    """Set agent mode"""
    agent = _request_session()["agent"]
    
    try:
        data = request.json
        mode = data.get('mode')
        
        if not mode:
            return jsonify({'error': 'No mode provided'}), 400

        try:
            agent.set_mode(mode)
        except ValueError as e:
            return jsonify({'error': str(e)}), 400

        return jsonify({
            'mode': agent.mode,
            'success': True,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/skills', methods=['GET'])
def get_skills():
    """Get available skills"""
    agent = _request_session()["agent"]
    
    try:
        if not agent.skills:
            return jsonify({'skills': []})
        
        skills = [
            {
                'name': skill.name,
                'description': skill.description,
                'keywords': skill.keywords,
            }
            for skill in agent.skills.all()
        ]
        
        return jsonify({'skills': skills})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/memory', methods=['GET'])
def get_memory():
    """Get agent memory"""
    agent = _request_session()["agent"]
    if getattr(agent, "memory", None) is None:
        return jsonify({'lessons': [], 'rolling_summary': '', 'remote': True})

    try:
        return jsonify({
            'lessons': agent.memory.lessons,
            'rolling_summary': agent.memory.rolling_summary,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/changes', methods=['GET'])
def get_changes():
    """Get file changes made by agent"""
    agent = _request_session()["agent"]
    if getattr(agent.tools, "changes", None) is None:
        return jsonify({'changes': [], 'remote': True})

    try:
        changes = [
            {
                'action': entry.action,
                'path': entry.path,
                'details': entry.details,
                'timestamp': entry.timestamp,
            }
            for entry in agent.tools.changes.entries
        ]
        
        return jsonify({'changes': changes})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'ok',
        'agent_initialized': agent is not None,
        'model': cfg.model_name if cfg else None,
        'mode': agent.mode if agent else None,
    })

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get available models"""
    agent = _request_session()["agent"]

    try:
        if hasattr(agent.model, 'list_available_models'):
            models = agent.model.list_available_models()
        else:
            models = [cfg.model_name]

        return jsonify({
            'models': models,
            'current': agent.model.model_name,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model', methods=['POST'])
def set_model():
    """Switch the active chat model"""
    agent = _request_session()["agent"]

    try:
        data = request.json
        model_name = (data.get('model') or '').strip()

        if not model_name:
            return jsonify({'error': 'No model provided'}), 400

        # select_model, not a bare assignment: under relay/hybrid routing
        # model_name is never consulted, so assigning it alone leaves the
        # configured fast model answering every turn.
        agent.model.select_model(model_name)

        return jsonify({
            'model': agent.model.model_name,
            'routing_mode': agent.model.routing_mode,
            'success': True,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/config', methods=['GET'])
def get_config():
    """Get current configuration"""
    global cfg
    agent = _request_session()["agent"]
    
    try:
        return jsonify({
            'model': agent.model.model_name if agent else cfg.model_name,
            'mode': cfg.mode,
            'max_iterations': cfg.max_iterations,
            'max_context_turns': cfg.max_context_turns,
            'project_root': str(cfg.project_root),
            'routing_mode': agent.model.routing_mode if agent else cfg.routing_mode,
            'fast_model': agent.model.fast_model if agent else cfg.fast_model,
            'reasoning_model': agent.model.reasoning_model if agent else cfg.reasoning_model,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/clear', methods=['POST'])
def clear_chat():
    """
    Reset this conversation's history.

    Each conversation owns its own Agent now, so switching conversations in
    the sidebar no longer bleeds one chat's history into the next at the
    server level. This clears the current session's history, which is what
    the "new chat" button needs when it reuses an existing session id.
    """
    agent = _request_session()["agent"]

    try:
        dropped = agent.clear_history()
        return jsonify({'success': True, 'dropped': dropped})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/routing', methods=['POST'])
def set_routing():
    """Switch between single-model, hybrid (fast/reasoning), and relay (reasoning drafts, fast finalizes) routing."""
    agent = _request_session()["agent"]

    try:
        data = request.json or {}
        routing_mode = (data.get('routing_mode') or '').strip().lower()

        if routing_mode not in ('single', 'hybrid', 'relay'):
            return jsonify({'error': 'routing_mode must be "single", "hybrid", or "relay"'}), 400

        if routing_mode == 'single':
            model_name = (data.get('model') or '').strip()
            if not model_name:
                return jsonify({'error': 'No model provided'}), 400
            # select_model also refreshes last_routed_model, so /routing and
            # routing_context report the model that actually answers.
            agent.model.select_model(model_name)
            agent.model.routing_mode = 'single'
        else:
            fast_model = (data.get('fast_model') or '').strip()
            reasoning_model = (data.get('reasoning_model') or '').strip()
            if not fast_model or not reasoning_model:
                return jsonify({'error': f'{routing_mode} mode needs both fast_model and reasoning_model'}), 400
            agent.model.routing_mode = routing_mode
            agent.model.fast_model = fast_model
            agent.model.reasoning_model = reasoning_model

        return jsonify({
            'success': True,
            'routing_mode': agent.model.routing_mode,
            'model': agent.model.model_name,
            'fast_model': agent.model.fast_model,
            'reasoning_model': agent.model.reasoning_model,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    print(f"404 error: {request.path}")
    if request.path.startswith('/api/'):
        return jsonify({'error': 'Not found'}), 404
    return send_from_directory('.', 'index.html')

def main():
    """Main entry point"""
    print("=" * 60)
    print("AI Agent Web Panel")
    print("=" * 60)
    
    # Initialize agent
    print("\nInitializing agent...")
    initialize_agent()
    hint = startup_model_hint(ModelClient(model_name=_shared["model_name"]))
    if hint:
        print(f"\nWARNING: {hint}")

    # Start server
    print("\n" + "=" * 60)
    print("Server starting...")
    host = _configured_host()
    shown = "127.0.0.1" if host in _WILDCARD_HOSTS else host
    print(f"Web Panel: http://{shown}:{PORT}/?token={WEB_TOKEN}")
    print("Open that exact URL once; the token is kept in a cookie after that.")
    print("=" * 60)
    if host not in _LOOPBACK_HOSTS:
        print(
            f"WARNING: web_host is '{host}', so other machines can reach this panel. "
            "The token is the only protection and traffic is unencrypted HTTP."
        )
    print("\nPress Ctrl+C to stop\n")

    app.run(host=host, port=PORT, debug=False, threaded=True)

if __name__ == '__main__':
    main()
