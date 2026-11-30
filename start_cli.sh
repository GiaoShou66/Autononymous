#!/usr/bin/env bash
# Start the agent's terminal UI (cli.py).
#
#   ./start_cli.sh                     work on the folder you ran this from
#   ./start_cli.sh -p ~/my/project     any cli.py options are passed through
#
# First run creates .venv and installs requirements.txt.

set -u
CALLER_DIR="$PWD"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Set up in this folder; run the agent from the caller's folder so relative
# paths in config.yaml (e.g. the filesystem MCP server's ".") mean the project.
cd "$SCRIPT_DIR" || exit 1
export PYTHONUTF8=1

venv_python() {
    # Linux/macOS layout, or Git Bash on Windows.
    if [ -x .venv/bin/python ]; then
        echo .venv/bin/python
    elif [ -x .venv/Scripts/python.exe ]; then
        echo .venv/Scripts/python.exe
    fi
}

PY="$(venv_python)"
if [ -z "$PY" ]; then
    BASE="$(command -v python3 || command -v python || true)"
    if [ -z "$BASE" ]; then
        echo "Python 3 not found. Install it first." >&2
        exit 1
    fi
    echo "Creating virtual environment in .venv ..."
    "$BASE" -m venv .venv || { echo "Could not create .venv." >&2; exit 1; }
    PY="$(venv_python)"
fi

if ! "$PY" -c "import typer, rich, prompt_toolkit, yaml, requests" 2>/dev/null; then
    echo "Installing dependencies ..."
    "$PY" -m pip install -r requirements.txt || { echo "Installing dependencies failed." >&2; exit 1; }
fi

PY="$SCRIPT_DIR/$PY"
cd "$CALLER_DIR" || exit 1

# No arguments and started from another folder: work on that folder.
if [ $# -eq 0 ] && [ "$CALLER_DIR" != "$SCRIPT_DIR" ]; then
    exec "$PY" "$SCRIPT_DIR/cli.py" --project-path "$CALLER_DIR"
fi
exec "$PY" "$SCRIPT_DIR/cli.py" "$@"
