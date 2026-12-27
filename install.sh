#!/bin/bash
# install.sh: set up qcode from this folder (a git clone) and create the `qcode` command.
#   1. makes a venv (./venv) with prompt_toolkit, the only dependency
#   2. writes a launcher script (default ~/bin/qcode) that runs this folder's run.py with the venv's Python
# Usage: ./install.sh [--name NAME] [--bin DIR] [--config-home DIR] [--force]
#   --name NAME         command name to create (default: qcode)
#   --bin DIR           folder for the launcher (default: ~/bin)
#   --config-home DIR   keep this copy's config, sessions and history in DIR instead of ~/.qcode (sets QCODE_HOME)
#   --force             replace an existing launcher with the same name
set -euo pipefail

NAME=qcode
BIN="$HOME/bin"
CONFIG_HOME=""
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="${2:?--name needs a value}"; shift 2 ;;
    --bin) BIN="${2:?--bin needs a value}"; shift 2 ;;
    --config-home) CONFIG_HOME="${2:?--config-home needs a value}"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) sed -n 2,10p "$0"; exit 0 ;;
    *) echo "install.sh: unknown option $1 (try --help)" >&2; exit 2 ;;
  esac
done

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$BIN/$NAME"

# Python 3.11 or newer: Homebrew's first, then whatever is on PATH.
PY=""
for c in /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 /usr/local/bin/python3.11 python3.12 python3.11 python3; do
  p="$(command -v "$c" 2>/dev/null || true)"
  [ -n "$p" ] && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null && { PY="$p"; break; }
done
if [ -z "$PY" ]; then
  echo "install.sh: Python 3.11 or newer not found. Install it first:  brew install python@3.11" >&2
  exit 1
fi

if [ -e "$LAUNCHER" ] && [ "$FORCE" != 1 ]; then
  echo "install.sh: $LAUNCHER already exists. Use --force to replace it, or --name to pick another command name." >&2
  exit 1
fi

echo "Using $PY"
[ -x "$DIR/venv/bin/python" ] || "$PY" -m venv "$DIR/venv"
"$DIR/venv/bin/pip" install --quiet prompt_toolkit

mkdir -p "$BIN"
{
  echo '#!/bin/bash'
  echo "# $NAME: terminal coding agent (code: $DIR). Written by install.sh."
  echo '# Homebrew first on PATH, so MCP servers started with npx, uvx, python3 ... are found.'
  echo 'export PATH="/opt/homebrew/bin:$PATH"'
  [ -n "$CONFIG_HOME" ] && echo "export QCODE_HOME=\"$CONFIG_HOME\""
  echo "exec \"$DIR/venv/bin/python\" -I \"$DIR/run.py\" \"\$@\""
} > "$LAUNCHER"
chmod +x "$LAUNCHER"

echo "Created $LAUNCHER"
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo "Note: $BIN is not on your PATH. Add this line to ~/.zshrc, then open a new terminal:"
     echo "  export PATH=\"$BIN:\$PATH\"" ;;
esac
PATH="/opt/homebrew/bin:$PATH" command -v npx >/dev/null 2>&1 || echo "Note: npx (Node) not found; the default MCP servers need it:  brew install node"
echo "Run it:  $NAME     (the first run writes the default config; check it with: $NAME --version)"
echo "Cloud models (groq, openrouter, deepseek) need an API key: $NAME asks for it the first time you pick one, and saves it in its own keys.env."
