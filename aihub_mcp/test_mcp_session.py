#!/usr/bin/env python3
"""Test the AI Hub MCP server over stdio - with session continuation."""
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
        # 3) models.ask - first turn
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "models.ask",
            "arguments": {
                "prompt": "My name is Alice. Reply with exactly: OK",
                "models": ["ollama:gpt-oss:20b"]
            }
        }},
        # 4) models.ask - second turn with session_id (continuation)
        # We'll parse the session_id from response 3 at runtime
    ]

    # Write first batch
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

    # Parse session_id from response 3
    session_id = None
    try:
        resp3 = json.loads(responses[2])
        text = resp3["result"]["content"][0]["text"]
        for line in text.split("\n"):
            if line.startswith("session_id:"):
                session_id = line.split()[1]
                break
    except Exception as e:
        print("Failed to parse session_id: %s" % e)

    print("=== STDOUT (first 3 responses) ===")
    for r in responses:
        try:
            obj = json.loads(r)
            print(json.dumps(obj, indent=2))
        except:
            print(r)
        print()

    if session_id:
        print("=== Testing session continuation with session_id: %s ===" % session_id)
        # Send continuation request
        proc.stdin.write(json.dumps({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "models.ask",
                "arguments": {
                    "prompt": "What is my name?",
                    "models": ["ollama:gpt-oss:20b"],
                    "session_id": session_id
                }
            }
        }) + "\n")
        proc.stdin.flush()

        # Read continuation response
        line = proc.stdout.readline()
        if line:
            try:
                obj = json.loads(line)
                print(json.dumps(obj, indent=2))
            except:
                print(line)
        else:
            print("(no response)")
        print()

    proc.stdin.close()
    proc.wait(timeout=10)

    print("=== STDERR ===")
    stderr = proc.stderr.read()
    print(stderr if stderr else "(empty)")

if __name__ == "__main__":
    main()