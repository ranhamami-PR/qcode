"""qcode: a terminal coding agent that works with any model you set in a config file."""
import subprocess
from pathlib import Path

__version__ = "0.2.0"       # bump it when you change qcode; the banner and --version show it, followed by the git commit when there is one


def build():
    """'0.2.0 (8285314)': the version plus the short git commit of this folder (just the version when it is not a git checkout)."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(Path(__file__).resolve().parent), capture_output=True, text=True, timeout=2)
        commit = out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        commit = ""
    return "%s (%s)" % (__version__, commit) if commit else __version__
