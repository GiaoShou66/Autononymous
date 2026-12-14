"""Instruction files and path-scoped rules.

Instruction files (``CLAUDE.md``, ``AGENTS.md``, ``GEMINI.md`` and the older
``.agentrules`` / ``AGENT.md``) are read, in this order:

1. the home directory (``~``) and ``~/.autononymous``: your own rules for every project
2. the repository root (the nearest folder above the project with a ``.git``)
3. every folder from the repository root down to the working directory

so the most specific file comes last and wins a conflict. A file may import
another with an ``@path`` token (relative to the importing file, ``~``
allowed), up to ``max_hops`` levels deep; cycles and repeats are skipped.

Path-scoped rules live in ``.agent/rules/*.md``. A rule may start with YAML
front matter::

    ---
    paths: ["src/**/*.py", "tests/**"]
    ---
    Use pytest fixtures, never unittest.

A rule with ``paths`` becomes active the first time a matching file is read or
edited; a rule without ``paths`` is always active.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_INSTRUCTION_FILES: Tuple[str, ...] = (
    "CLAUDE.md", "AGENTS.md", "GEMINI.md", ".agentrules", "AGENT.md",
)
MAX_FILE_CHARS = 40_000
RULES_DIR = Path(".agent") / "rules"

#: Set from config.yaml by configure().
INSTRUCTION_FILES: Tuple[str, ...] = DEFAULT_INSTRUCTION_FILES
IMPORT_HOPS = 4
FROM_HOME = True
PATH_RULES = True


def configure(files: Sequence[str] = DEFAULT_INSTRUCTION_FILES, hops: int = 4,
              from_home: bool = True, path_rules: bool = True) -> None:
    global INSTRUCTION_FILES, IMPORT_HOPS, FROM_HOME, PATH_RULES
    INSTRUCTION_FILES = tuple(f for f in files if str(f).strip()) or DEFAULT_INSTRUCTION_FILES
    IMPORT_HOPS = max(0, int(hops))
    FROM_HOME = bool(from_home)
    PATH_RULES = bool(path_rules)


def user_home() -> Path:
    """The user's home folder (``AUTONOMOUS_USER_HOME`` overrides it, for tests)."""
    override = os.environ.get("AUTONOMOUS_USER_HOME")
    return Path(override) if override else Path.home()


def load_configured(project_root: Path, cwd: Optional[Path] = None) -> str:
    """``load_instructions`` with the config.yaml settings."""
    return load_instructions(project_root, cwd, user_home(), INSTRUCTION_FILES, IMPORT_HOPS, FROM_HOME)

# @path: at a word boundary, not part of an e-mail address, not inside backticks.
_IMPORT = re.compile(r"(?<![\w`])@((?:~|\.{1,2})?[\w./\\~-]*[\w-]\.?[\w-]*)")
_FENCE = re.compile(r"```.*?```", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]*`")


def find_repo_root(start: Path) -> Path:
    """Nearest ancestor (or ``start`` itself) holding ``.git``; ``start`` if none."""
    start = Path(os.path.abspath(start))
    for folder in (start, *start.parents):
        if (folder / ".git").exists():
            return folder
    return start


def _read(path: Path) -> Optional[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if len(text) > MAX_FILE_CHARS:
        text = text[:MAX_FILE_CHARS].rstrip() + "\n...[file truncated]"
    return text


def find_imports(text: str) -> List[str]:
    """``@path`` tokens outside code. ``user@example.com`` is not an import."""
    stripped = _INLINE_CODE.sub("", _FENCE.sub("", text))
    found: List[str] = []
    for match in _IMPORT.finditer(stripped):
        token = match.group(1).rstrip(".")
        if token and ("/" in token or "\\" in token or "." in token) and token not in found:
            found.append(token)
    return found


def _resolve_import(token: str, base: Path, home: Path) -> Path:
    """Resolve an import without losing the trust root of its source file."""
    candidate = home / token[1:].lstrip("/\\") if token.startswith("~") else base / token
    return Path(candidate).resolve(strict=False)


def _label(path: Path, home: Path, repo: Path) -> str:
    for anchor, prefix in ((repo, ""), (home, "~/")):
        try:
            return prefix + path.relative_to(anchor).as_posix()
        except ValueError:
            continue
    return str(path)


def instruction_paths(
    project_root: Path,
    cwd: Optional[Path] = None,
    home: Optional[Path] = None,
    names: Sequence[str] = DEFAULT_INSTRUCTION_FILES,
    include_home: bool = True,
) -> List[Path]:
    """Every instruction file that exists, in load order (least specific first)."""
    home = Path(home) if home else user_home()
    project_root = Path(os.path.abspath(project_root))
    cwd = Path(os.path.abspath(cwd)) if cwd else project_root
    repo = find_repo_root(project_root)
    folders: List[Path] = []
    if include_home:
        from core.trust import home_dir

        folders += [home, home_dir()]
    folders.append(repo)
    try:
        rel = cwd.relative_to(repo)
        current = repo
        for part in rel.parts:
            current = current / part
            folders.append(current)
    except ValueError:
        if project_root != repo:
            folders.append(project_root)
        if cwd != project_root:
            folders.append(cwd)
    seen: Set[str] = set()
    paths: List[Path] = []
    for folder in folders:
        for name in names:
            path = folder / name
            key = os.path.normcase(os.path.abspath(path))
            if key in seen or not path.is_file():
                continue
            seen.add(key)
            paths.append(path)
    return paths


def load_instructions(
    project_root: Path,
    cwd: Optional[Path] = None,
    home: Optional[Path] = None,
    names: Sequence[str] = DEFAULT_INSTRUCTION_FILES,
    max_hops: int = 4,
    include_home: bool = True,
) -> str:
    """All instruction files plus their ``@path`` imports, as one prompt section body."""
    home = Path(home) if home else user_home()
    repo = find_repo_root(Path(project_root))
    blocks: List[str] = []
    loaded: Set[str] = set()

    repo_root = repo.resolve(strict=False)
    home_root = home.resolve(strict=False)
    from core.trust import home_dir
    config_home_root = home_dir().resolve(strict=False)

    def is_under(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def add(path: Path, depth: int, via: str = "", trust_root: Optional[Path] = None) -> None:
        resolved = path.resolve(strict=False)
        if trust_root is not None and not is_under(resolved, trust_root):
            return
        key = os.path.normcase(str(resolved))
        if key in loaded or not path.is_file():
            return
        loaded.add(key)
        text = _read(resolved)
        if not text:
            return
        heading = f"# From {_label(resolved, home, repo)}" + (f" (imported by {via})" if via else "")
        blocks.append(f"{heading}\n{text}")
        if depth >= max_hops:
            return
        for token in find_imports(text):
            # Imports inherit the root of their source. A project file cannot
            # cross into home (or elsewhere); home rules remain home-scoped.
            inherited_root = trust_root
            if inherited_root is None:
                inherited_root = next((root for root in (repo_root, config_home_root, home_root)
                                       if is_under(resolved, root)), repo_root)
            add(_resolve_import(token, resolved.parent, home), depth + 1,
                _label(resolved, home, repo), inherited_root)

    for path in instruction_paths(project_root, cwd, home, names, include_home):
        resolved = path.resolve(strict=False)
        root = next((anchor for anchor in (repo_root, config_home_root, home_root)
                     if is_under(resolved, anchor)), repo_root)
        add(resolved, 0, trust_root=root)
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Path-scoped rules
# ---------------------------------------------------------------------------


def glob_to_regex(pattern: str) -> "re.Pattern[str]":
    """Glob with ``**`` (any depth), ``*`` (within a segment) and ``?``."""
    pattern = pattern.strip().replace("\\", "/")
    if pattern.startswith("./"):
        pattern = pattern[2:]
    out = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    if "/" not in pattern:
        out = "(?:.*/)?" + out  # a bare "*.py" matches at any depth
    return re.compile(out + r"\Z", re.IGNORECASE if os.name == "nt" else 0)


def _front_matter(text: str) -> Tuple[Dict[str, object], str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    for end in range(1, len(lines)):
        if lines[end].strip() == "---":
            header = "\n".join(lines[1:end])
            body = "\n".join(lines[end + 1:]).strip()
            try:
                import yaml

                data = yaml.safe_load(header) or {}
            except Exception:
                data = {}
            return (data if isinstance(data, dict) else {}), body
    return {}, text


@dataclass
class Rule:
    name: str
    path: Path
    body: str
    patterns: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._regexes = [glob_to_regex(p) for p in self.patterns]

    @property
    def always(self) -> bool:
        return not self.patterns

    def matches(self, relpath: str) -> bool:
        rel = relpath.replace("\\", "/").lstrip("/")
        return any(rx.match(rel) for rx in self._regexes)


class RuleSet:
    """``.agent/rules/*.md`` of one project, and which of them are active."""

    def __init__(self, root: Path, rules: Iterable[Rule] = ()) -> None:
        self.root = Path(os.path.abspath(root))
        self.rules: List[Rule] = list(rules)
        self.active: List[str] = [r.name for r in self.rules if r.always]

    @classmethod
    def load(cls, root: Path) -> "RuleSet":
        folder = Path(root) / RULES_DIR
        rules: List[Rule] = []
        if folder.is_dir():
            for path in sorted(folder.glob("*.md")):
                text = _read(path)
                if not text:
                    continue
                meta, body = _front_matter(text)
                raw = meta.get("paths")
                patterns = [raw] if isinstance(raw, str) else [str(p) for p in raw or [] if str(p).strip()]
                if body:
                    rules.append(Rule(path.stem, path, body, patterns))
        return cls(root, rules)

    def _relative(self, path: "str | Path") -> Optional[str]:
        target = Path(path)
        if not target.is_absolute():
            target = self.root / target
        try:
            return Path(os.path.abspath(target)).relative_to(self.root).as_posix()
        except ValueError:
            return None

    def activate_for(self, path: "str | Path") -> List[Rule]:
        """Activate the rules whose ``paths`` match ``path``; return the newly active ones."""
        rel = self._relative(path)
        if rel is None:
            return []
        fresh = [r for r in self.rules if r.name not in self.active and r.matches(rel)]
        self.active.extend(r.name for r in fresh)
        return fresh

    def render(self) -> str:
        chosen = [r for r in self.rules if r.name in self.active]
        if not chosen:
            return ""
        parts = [f"### {r.name}" + (f" (applies to {', '.join(r.patterns)})" if r.patterns else "")
                 + f"\n{r.body}" for r in chosen]
        return "## Project rules (.agent/rules)\n" + "\n\n".join(parts)
