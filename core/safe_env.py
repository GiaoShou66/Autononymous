"""Sanitized environment for child processes.

The agent loads API keys from ``.env.local`` into ``os.environ``. Anything it
spawns (``run_command``, background jobs, hooks, ``run_python``) would inherit
them, so a prompt-injected ``printenv`` or ``curl -d "$(env)"`` leaks every key.
Children get a scrubbed copy instead.

A variable is dropped when its NAME contains TOKEN, SECRET, PASSWORD, KEY or
CREDENTIAL (case-insensitive), or when its VALUE looks like a private key.
``env_passthrough`` (config.yaml) lists names to keep anyway; matching is
case-insensitive because Windows environment names are.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, Mapping

SENSITIVE_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|KEY|CREDENTIAL", re.IGNORECASE)
PRIVATE_KEY_VALUE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")

_passthrough: frozenset[str] = frozenset()


def set_passthrough(names: Iterable[str] | None) -> None:
    """Set the process-wide allowlist (called once from config loading)."""
    global _passthrough
    _passthrough = frozenset(str(n).strip().upper() for n in (names or ()) if str(n).strip())


def get_passthrough() -> frozenset[str]:
    return _passthrough


def is_sensitive(name: str, value: str) -> bool:
    return bool(SENSITIVE_NAME.search(name) or PRIVATE_KEY_VALUE.search(value or ""))


def sanitized_env(
    extra: Mapping[str, str] | None = None,
    base: Mapping[str, str] | None = None,
    passthrough: Iterable[str] | None = None,
) -> dict[str, str]:
    """Return a copy of ``base`` (default ``os.environ``) without secrets.

    ``extra`` is merged last and is never filtered: it holds values the caller
    chose deliberately (e.g. ``AGENT_PROJECT_DIR``, ``PYTHONIOENCODING``).
    """
    allowed = _passthrough
    if passthrough is not None:
        allowed = allowed | {str(n).strip().upper() for n in passthrough}
    source = os.environ if base is None else base
    env = {
        name: value
        for name, value in source.items()
        if name.upper() in allowed or not is_sensitive(name, value)
    }
    if extra:
        env.update(extra)
    return env
