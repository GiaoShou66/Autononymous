"""Make the project root importable from tests/.

pytest inserts the *test file's* directory into ``sys.path`` (rootdir-relative
conftest insertion handles the root only when a conftest lives there), so
``import agent`` from ``tests/`` would fail without this. Keeping it here means
tests run the real modules rather than a path-hacked copy.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_real_ollama_models(monkeypatch):
    """Model selection checks Ollama's installed list; the user's real models must not leak into tests."""
    import models

    monkeypatch.setattr(models._OllamaBackend, "_installed_models", lambda self: [])


@pytest.fixture(autouse=True, scope="session")
def _isolated_autonomous_home(tmp_path_factory):
    """Keep trusted-folder and checkpoint state out of the real ~/.autononymous."""
    import os

    home = tmp_path_factory.mktemp("autonomous_home")
    previous = os.environ.get("AUTONOMOUS_HOME")
    os.environ["AUTONOMOUS_HOME"] = str(home)
    # Instruction files in the real home folder (~/AGENTS.md ...) must not leak into tests.
    os.environ["AUTONOMOUS_USER_HOME"] = str(home)
    yield home
    if previous is None:
        os.environ.pop("AUTONOMOUS_HOME", None)
    else:
        os.environ["AUTONOMOUS_HOME"] = previous
