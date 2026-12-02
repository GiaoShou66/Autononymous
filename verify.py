"""Compiler-in-the-loop: cheap static checks run on files the agent just wrote.

Nothing here executes the file's code. Python is compiled to bytecode in
memory (never imported or run), JSON/YAML are parsed, and JavaScript is
checked with `node --check`, which parses without running.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

MAX_ERROR_CHARS = 1500


def check_file(path: Path) -> Optional[str]:
    """Return a short error description if `path` fails its checker, else None.

    Unknown extensions and unreadable files return None: no checker means
    nothing to report, not a failure.
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".py":
            return _check_python(path)
        if suffix == ".json":
            return _check_json(path)
        if suffix in {".yaml", ".yml"}:
            return _check_yaml(path)
        if suffix in {".js", ".mjs", ".cjs"}:
            return _check_node(path)
    except OSError:
        return None
    return None


def _check_python(path: Path) -> Optional[str]:
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        compile(source, str(path), "exec", dont_inherit=True)
    except SyntaxError as exc:
        line = (exc.text or "").rstrip()
        where = f"line {exc.lineno}" if exc.lineno else "unknown line"
        detail = f"SyntaxError: {exc.msg} ({where})"
        return f"{detail}\n    {line}" if line else detail
    return None


def _check_json(path: Path) -> Optional[str]:
    try:
        json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return f"JSON error: {exc.msg} (line {exc.lineno}, column {exc.colno})"
    return None


def _check_yaml(path: Path) -> Optional[str]:
    try:
        import yaml
    except ImportError:
        return None
    try:
        yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    except yaml.YAMLError as exc:
        return f"YAML error: {str(exc)[:MAX_ERROR_CHARS]}"
    return None


def _check_node(path: Path) -> Optional[str]:
    node = shutil.which("node")
    if not node:
        return None
    try:
        proc = subprocess.run(
            [node, "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return (proc.stderr or proc.stdout).strip()[:MAX_ERROR_CHARS] or "JavaScript syntax error"
    return None


# ---------------------------------------------------------------------------
# Tier 2: tree-sitter (optional: pip install tree-sitter-language-pack)
# ---------------------------------------------------------------------------

#: File extension -> tree-sitter grammar name.
TREE_SITTER_LANGUAGES = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript", ".ts": "typescript", ".tsx": "tsx", ".go": "go", ".rs": "rust",
    ".java": "java", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".rb": "ruby", ".php": "php", ".cs": "c_sharp", ".kt": "kotlin", ".swift": "swift",
    ".sh": "bash", ".json": "json", ".css": "css", ".html": "html",
}
#: Node types that define a named symbol, per the usual grammar naming.
_SYMBOL_HINTS = ("function", "method", "class", "struct", "interface", "enum", "trait", "impl", "module")
_treesitter_mode = "auto"
_parsers: dict = {}


def set_treesitter_mode(mode: str) -> None:
    """``auto`` uses tree-sitter when installed; ``off`` never does."""
    global _treesitter_mode
    _treesitter_mode = "off" if str(mode).strip().lower() in ("off", "false", "no", "0") else "auto"


def treesitter_parser(path: Path):
    """A parser for ``path``'s language, or None (not installed / off / unsupported)."""
    if _treesitter_mode == "off":
        return None
    language = TREE_SITTER_LANGUAGES.get(path.suffix.lower())
    if language is None:
        return None
    if language not in _parsers:
        try:
            from tree_sitter_language_pack import get_parser

            _parsers[language] = get_parser(language)
        except Exception:
            _parsers[language] = None
    return _parsers[language]


def _first_error(node):
    """The first ERROR or MISSING node in document order, or None."""
    if not node.has_error:
        return None
    if node.type == "ERROR" or node.is_missing:
        return node
    for child in node.children:
        found = _first_error(child)
        if found is not None:
            return found
    return node  # has_error but no leaf to point at: the node itself


def treesitter_error(path: Path, text: str) -> Optional[str]:
    """First syntax error tree-sitter finds in ``text``; None if clean or unavailable."""
    parser = treesitter_parser(path)
    if parser is None:
        return None
    tree = parser.parse(text.encode("utf-8", errors="replace"))
    bad = _first_error(tree.root_node)
    if bad is None:
        return None
    row, col = bad.start_point
    what = f"missing {bad.type}" if bad.is_missing else "unexpected syntax"
    snippet = text.splitlines()[row].strip()[:120] if row < len(text.splitlines()) else ""
    return f"syntax error: {what} (line {row + 1}, column {col + 1})" + (f"\n    {snippet}" if snippet else "")


def parses(path: Path, text: str) -> Optional[bool]:
    """Does ``text`` parse as ``path``'s language? None when nothing can tell.

    Python, JSON and YAML use their own parsers (always available); other
    languages need tree-sitter.
    """
    suffix = path.suffix.lower()
    if suffix == ".py":
        try:
            compile(text, str(path), "exec", dont_inherit=True)
        except (SyntaxError, ValueError):
            return False
        return True
    if suffix == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError:
            return False
        return True
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml

            yaml.safe_load(text)
        except ImportError:
            return None
        except Exception:
            return False
        return True
    if treesitter_parser(path) is None:
        return None
    return treesitter_error(path, text) is None


def parse_regression(path: Path, before: Optional[str], after: str) -> Optional[str]:
    """If the file parsed before an edit and no longer does, say how it broke.

    This is the rule behind the automatic rollback: an edit may leave a file
    that was already broken broken, but it may not break one that was fine.
    """
    if before is None or parses(path, before) is not True:
        return None
    if parses(path, after) is not False:
        return None
    if path.suffix.lower() == ".py":
        try:
            compile(after, str(path), "exec", dont_inherit=True)
        except SyntaxError as exc:
            where = f"line {exc.lineno}" if exc.lineno else "unknown line"
            return f"SyntaxError: {exc.msg} ({where})"
    return treesitter_error(path, after) or "the file no longer parses"


def outline(path: Path, text: str) -> Optional[str]:
    """Symbol outline from tree-sitter, or None when it cannot be built."""
    parser = treesitter_parser(path)
    if parser is None:
        return None
    tree = parser.parse(text.encode("utf-8", errors="replace"))
    lines: list = []

    def visit(node, depth: int) -> None:
        kind = node.type
        if any(hint in kind for hint in _SYMBOL_HINTS) and not kind.endswith(("_body", "_list", "_clause")):
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                label = kind.replace("_definition", "").replace("_declaration", "").replace("_item", "")
                lines.append(f"{'  ' * depth}{label}: {name_node.text.decode('utf-8', 'replace')} (line {node.start_point[0] + 1})")
                depth += 1
        for child in node.children:
            visit(child, depth)

    visit(tree.root_node, 0)
    if not lines:
        return f"No symbols found in {path.name}."
    return f"Outline of {path.name}:\n" + "\n".join(lines[:300])
