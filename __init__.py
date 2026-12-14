"""
autononymous

A local AI coding agent: terminal CLI, web panel, daemon and editor (ACP)
server. The ``main_*`` functions are the installed console scripts.
"""

import os
import sys

__all__ = ["__version__"]

__version__ = "0.1.0"

# shortcut: bare module names (agent, cli, tools, ...) only resolve inside our
# own process; move to a real package with relative imports before publishing
# to PyPI. Launchers import those bare names only, never autononymous.<module>,
# so no module is ever loaded twice under two names.
_HERE = os.path.dirname(os.path.abspath(__file__))
if sys.path[:1] != [_HERE]:
    sys.path.insert(0, _HERE)


def main_cli() -> None:
    import cli

    cli.app()


def main_web() -> None:
    from web.server import main

    main()


def main_daemon() -> None:
    from core.daemon import main

    sys.exit(main())


def main_acp() -> None:
    from acp_server import main

    main()

