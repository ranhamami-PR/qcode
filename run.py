#!/usr/bin/env python3
"""Launcher. Run it with:  python3 -I run.py   (-I keeps the current folder, which holds files the model touches, off sys.path)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qcode.main import main  # noqa: E402

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
