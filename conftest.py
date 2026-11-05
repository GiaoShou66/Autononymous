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
