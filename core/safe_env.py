"""Sanitized environment for child processes.

The agent loads API keys from ``.env.local`` into ``os.environ``. Anything it
spawns (``run_command``, background jobs, hooks, ``run_python``) would inherit
them, so a prompt-injected ``printenv`` or ``curl -d "$(env)"`` leaks every key.
Children get a scrubbed copy instead.

Children receive a small runtime allowlist, not a copy of the parent process.
Credential-shaped names/values are also filtered. ``env_passthrough`` can add
explicit names; matching is case-insensitive because Windows environment names
are, and should be treated as granting those values to every child tool.
"""

from __future__ import annotations

import os
import re
from typing import Iterable, Mapping

SENSITIVE_NAME = re.compile(
    r"TOKEN|SECRET|PASSWORD|KEY|CREDENTIAL|DATABASE_URL|REDIS_URL|DSN|PRIVATE",
    re.IGNORECASE,
)
PRIVATE_KEY_VALUE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
SAFE_DEFAULT_NAMES = frozenset({
    "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
    "TEMP", "TMP", "TMPDIR", "LANG", "TERM", "PYTHONIOENCODING",
    "AGENT_PROJECT_DIR", "GIT_TERMINAL_PROMPT", "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL",
    "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL",
})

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
    """Return a minimal child environment plus explicitly reviewed passthroughs.

    ``extra`` is subject to the same filtering as inherited values. Callers
    should use safe, non-secret names for runtime metadata.
    """
    allowed = _passthrough
    if passthrough is not None:
        allowed = allowed | {str(n).strip().upper() for n in passthrough}
    source = os.environ if base is None else base
    env = {
        name: value
        for name, value in source.items()
        if name.upper() in allowed or (
            (name.upper() in SAFE_DEFAULT_NAMES or name.upper().startswith("LC_"))
            and not is_sensitive(name, value)
        )
    }
    if extra:
        env.update({
            name: value for name, value in extra.items()
            if name.upper() in allowed or (
                (name.upper() in SAFE_DEFAULT_NAMES or name.upper().startswith("LC_"))
                and not is_sensitive(name, value)
            )
        })
    return env
