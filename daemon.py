"""Start the Autononymous agent daemon (see core/daemon.py).

    python daemon.py              # HTTP/SSE on daemon_host:daemon_port
    python daemon.py --port 0     # any free port (written to ~/.autononymous/daemon.json)
    python daemon.py --stdio      # JSON-RPC over stdin/stdout
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.daemon import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
