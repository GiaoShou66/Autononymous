"""Optional LSP diagnostics (tier 3 of verification).

A minimal stdio Language Server client: initialize, didOpen, wait for
``textDocument/publishDiagnostics``, shut down. It is only used when asked
(the ``get_diagnostics`` tool) or at a milestone (``git_commit`` when
``lsp_diagnostics`` is on), never after every edit: a language server takes
seconds to start and the instant checks in verify.py already catch syntax
errors.

Servers are looked up on PATH; nothing is installed. Diagnostics are filtered to
the workspace root, so a server that also reports on site-packages or
node_modules does not flood the model.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote, unquote, urlparse
from urllib.request import url2pathname

#: extension -> (language id, candidate commands, first one found on PATH wins)
SERVERS: Dict[str, Tuple[str, Sequence[Sequence[str]]]] = {
    ".py": ("python", (("pyright-langserver", "--stdio"), ("ruff", "server"))),
    ".js": ("javascript", (("typescript-language-server", "--stdio"),)),
    ".jsx": ("javascriptreact", (("typescript-language-server", "--stdio"),)),
    ".ts": ("typescript", (("typescript-language-server", "--stdio"),)),
    ".tsx": ("typescriptreact", (("typescript-language-server", "--stdio"),)),
}
SEVERITY = {1: "error", 2: "warning", 3: "info", 4: "hint"}
#: Extra commands, e.g. from tests or config: extension -> command list.
OVERRIDES: Dict[str, Sequence[str]] = {}


def path_to_uri(path: Path) -> str:
    resolved = Path(os.path.realpath(path))
    posix = resolved.as_posix()
    if not posix.startswith("/"):
        posix = "/" + posix  # C:/x -> /C:/x
    return "file://" + quote(posix, safe="/:")


def uri_to_path(uri: str) -> Optional[Path]:
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    return Path(os.path.realpath(url2pathname(unquote(parsed.path))))


def find_server(path: Path) -> Optional[List[str]]:
    suffix = path.suffix.lower()
    if suffix in OVERRIDES:
        return list(OVERRIDES[suffix])
    entry = SERVERS.get(suffix)
    if not entry:
        return None
    for command in entry[1]:
        exe = shutil.which(command[0])
        if exe:
            return [exe, *command[1:]]
    return None


def language_id(path: Path) -> str:
    entry = SERVERS.get(path.suffix.lower())
    return entry[0] if entry else "plaintext"


def _frame(message: Dict[str, Any]) -> bytes:
    body = json.dumps(message).encode("utf-8")
    return b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body


def _read_message(stream) -> Optional[Dict[str, Any]]:
    length = None
    while True:
        line = stream.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":", 1)[1])
    if length is None:
        return None
    body = stream.read(length)
    return json.loads(body.decode("utf-8")) if body else None


def collect(command: Sequence[str], root: Path, files: Sequence[Path], timeout: float = 20.0) -> Dict[Path, List[Dict[str, Any]]]:
    """Run one server over ``files`` and return diagnostics per file (workspace only)."""
    proc = subprocess.Popen(
        list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        cwd=str(root),
    )
    inbox: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

    def pump() -> None:
        try:
            while True:
                message = _read_message(proc.stdout)
                inbox.put(message)
                if message is None:
                    return
        except (OSError, ValueError):
            inbox.put(None)

    threading.Thread(target=pump, daemon=True).start()

    def send(message: Dict[str, Any]) -> None:
        try:
            proc.stdin.write(_frame(message))
            proc.stdin.flush()
        except OSError:
            pass

    wanted = {Path(os.path.realpath(f)): f for f in files}
    results: Dict[Path, List[Dict[str, Any]]] = {}
    deadline = time.monotonic() + timeout
    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "processId": os.getpid(), "rootUri": path_to_uri(root),
            "capabilities": {"textDocument": {"publishDiagnostics": {}}},
            "workspaceFolders": [{"uri": path_to_uri(root), "name": root.name}],
        }})
        initialized = False
        opened = False
        while time.monotonic() < deadline:
            try:
                message = inbox.get(timeout=0.2)
            except queue.Empty:
                continue
            if message is None:
                break
            if "id" in message and "method" in message:  # server -> client request
                reply = {"jsonrpc": "2.0", "id": message["id"], "result": None}
                send(reply)
                continue
            if message.get("id") == 1 and not initialized:
                initialized = True
                send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
                for real, original in wanted.items():
                    text = original.read_text(encoding="utf-8", errors="replace")
                    send({"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {
                        "textDocument": {"uri": path_to_uri(original), "languageId": language_id(original),
                                         "version": 1, "text": text}}})
                opened = True
            elif message.get("method") == "textDocument/publishDiagnostics":
                params = message.get("params") or {}
                target = uri_to_path(str(params.get("uri", "")))
                if target is None or not _inside(target, root):
                    continue  # outside the workspace: not ours to report
                results[target] = list(params.get("diagnostics") or [])
                if opened and all(real in results for real in wanted):
                    break
    finally:
        send({"jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": None})
        send({"jsonrpc": "2.0", "method": "exit"})
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
    return results


def _inside(path: Path, root: Path) -> bool:
    try:
        Path(os.path.realpath(path)).relative_to(Path(os.path.realpath(root)))
    except ValueError:
        return False
    return True


def format_diagnostics(root: Path, results: Dict[Path, List[Dict[str, Any]]], limit: int = 40) -> str:
    lines: List[str] = []
    real_root = Path(os.path.realpath(root))
    for path in sorted(results):
        for diag in results[path]:
            start = (diag.get("range") or {}).get("start") or {}
            where = f"{start.get('line', 0) + 1}:{start.get('character', 0) + 1}"
            severity = SEVERITY.get(diag.get("severity", 1), "error")
            code = f" [{diag['code']}]" if diag.get("code") not in (None, "") else ""
            message = " ".join(str(diag.get("message", "")).split())[:300]
            try:
                shown = path.relative_to(real_root).as_posix()
            except ValueError:
                shown = str(path)
            lines.append(f"{shown}:{where} {severity}{code}: {message}")
    if not lines:
        return "No diagnostics."
    extra = len(lines) - limit
    out = lines[:limit] + ([f"...and {extra} more"] if extra > 0 else [])
    return "\n".join(out)


def diagnostics_for(root: Path, files: Sequence[Path], timeout: float = 20.0) -> str:
    """Diagnostics text for ``files``, grouped by the server that handles them."""
    root = Path(root)
    groups: Dict[Tuple[str, ...], List[Path]] = {}
    skipped: List[str] = []
    for f in files:
        command = find_server(f)
        if command is None:
            skipped.append(f.suffix or f.name)
            continue
        groups.setdefault(tuple(command), []).append(f)
    if not groups:
        wanted = ", ".join(sorted(set(skipped))) or "these files"
        return (
            f"No language server found for {wanted}. Install pyright (Python) or "
            "typescript-language-server (JS/TS) and put it on PATH."
        )
    merged: Dict[Path, List[Dict[str, Any]]] = {}
    for command, group in groups.items():
        try:
            merged.update(collect(command, root, group, timeout=timeout))
        except OSError as exc:
            return f"Could not start {command[0]}: {exc}"
    return format_diagnostics(root, merged)
