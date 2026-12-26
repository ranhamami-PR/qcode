#!/bin/bash
# qcode PreToolUse hook: refuse bash commands that delete files with rm. Exit 2 = block (stderr goes to the model).
cmd=$(python3 -c 'import sys,json; print(json.load(sys.stdin)["tool_input"].get("command",""))')
case "$cmd" in
  *"rm "*) echo "policy: deleting files with rm is not allowed here" >&2; exit 2;;
esac
exit 0
