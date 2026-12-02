"""Tool discovery: send a small core set of tools and let the model look up the rest.

Every tool schema rides in every request. With ~50 tools plus whatever MCP
servers add, that is a lot of tokens the model rarely needs, and a long tool
list makes weaker models pick worse. When discovery is on, only the core tools
(read / write / patch / grep / list / run_command / tasks) are sent, plus
``search_tools`` and ``load_tools``. The model searches by description, loads
what it needs, and the loaded schemas are appended to the request from then on.

The order is stable on purpose: core tools sorted by name, then the loaded ones
in the order they were loaded. A provider that caches the prompt prefix keeps
its cache, because a load only ever appends.

Search is BM25 over each tool's name, ``search_hint`` and description.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple

#: Always sent when discovery is on.
CORE_TOOLS: Tuple[str, ...] = (
    "read_file",
    "read_lines",
    "write_file",
    "apply_patch",
    "grep_search",
    "list_files",
    "run_command",
    "add_task",
    "update_task",
    "list_tasks",
)
#: The discovery tools themselves; never hidden.
DISCOVERY_TOOLS: Tuple[str, ...] = ("search_tools", "load_tools", "read_skill")
#: Discovery turns on automatically above this many tools in total.
DEFAULT_THRESHOLD = 12

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by for from in is it of on or that the this to with".split())


def tokenize(text: str) -> List[str]:
    """Lower-cased words; snake_case and camelCase are split into their parts."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text or "")
    words = _WORD.findall(spaced.lower().replace("_", " ").replace("-", " "))
    return [w for w in words if w not in _STOP]


class ToolIndex:
    """BM25 over a set of tools. ``docs`` maps name -> (hint, description)."""

    K1 = 1.5
    B = 0.75

    def __init__(self, docs: Dict[str, Tuple[str, str]]) -> None:
        self.names = list(docs)
        self._tokens: Dict[str, List[str]] = {}
        for name, (hint, description) in docs.items():
            # Name counts triple and the hint double: they say what the tool is
            # for far more precisely than the long description does.
            self._tokens[name] = (
                tokenize(name) * 3 + tokenize(hint) * 2 + tokenize(description)
            )
        self._tf = {name: Counter(tokens) for name, tokens in self._tokens.items()}
        lengths = [len(t) for t in self._tokens.values()] or [1]
        self._avg = sum(lengths) / len(lengths)
        df: Counter = Counter()
        for counts in self._tf.values():
            df.update(counts.keys())
        n = len(self._tokens)
        self._idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def search(self, query: str, limit: int = 8) -> List[Tuple[str, float]]:
        terms = tokenize(query)
        if not terms:
            return []
        scored: List[Tuple[str, float]] = []
        for name in self.names:
            counts = self._tf[name]
            length = len(self._tokens[name]) or 1
            score = 0.0
            for term in terms:
                freq = counts.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.K1 * (1 - self.B + self.B * length / self._avg)
                score += self._idf.get(term, 0.0) * freq * (self.K1 + 1) / denom
            if score > 0:
                scored.append((name, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[: max(1, limit)]


def schema_name(schema: Dict[str, Any]) -> str:
    return str((schema.get("function") or {}).get("name") or "")


def schema_description(schema: Dict[str, Any]) -> str:
    return str((schema.get("function") or {}).get("description") or "")


def first_sentence(text: str, limit: int = 140) -> str:
    flat = " ".join((text or "").split())
    cut = flat.find(". ")
    if 0 < cut < limit:
        return flat[: cut + 1]
    return flat[:limit] + ("..." if len(flat) > limit else "")


def select_schemas(
    all_schemas: Sequence[Dict[str, Any]],
    loaded: Iterable[str],
    core: Sequence[str] = CORE_TOOLS,
) -> List[Dict[str, Any]]:
    """The schemas to send: core (by name), discovery tools, then loaded in order."""
    by_name = {schema_name(s): s for s in all_schemas}
    fixed = sorted(n for n in set(core) | set(DISCOVERY_TOOLS) if n in by_name)
    chosen = list(fixed)
    for name in loaded:
        if name in by_name and name not in chosen:
            chosen.append(name)
    return [by_name[n] for n in chosen]
