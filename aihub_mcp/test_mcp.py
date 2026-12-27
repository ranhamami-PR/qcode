#!/usr/bin/env python3
"""Test the AI Hub MCP server over stdio - with a specific model to avoid hub hang."""
import json
import subprocess
import sys
import os

SERVER = os.path.join(os.path.dirname(__file__), "server.py")

def main():
    proc = subprocess.Popen(
        [sys.executable, SERVER],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )

    messages = [
        # 1) initialize
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0.0.1"}
        }},
        # notifications/initialized (notification, no id)
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        # 2) tools/list
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        # 3) models.ask with a specific model
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "models.ask",
            "arguments": {
                "prompt": "Reply with exactly: OK",
                "models": ["ollama:gpt-oss:20b"]
            }
        }},
    ]

    # Write all messages
    for msg in messages:
        proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()

    # Read responses
    responses = []
    for _ in range(3):
        line = proc.stdout.readline()
        if not line:
            break
        responses.append(line)

    proc.stdin.close()
    proc.wait(timeout=10)

    print("=== STDOUT ===")
    for r in responses:
        try:
            obj = json.loads(r)
            print(json.dumps(obj, indent=2))
        except:
            print(r)
        print()

    print("=== STDERR ===")
    stderr = proc.stderr.read()
    print(stderr if stderr else "(empty)")

if __name__ == "__main__":
    main()