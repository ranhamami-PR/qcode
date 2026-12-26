#!/usr/bin/env python3
"""A scripted MCP server for the qcode tests. Run as a program it speaks MCP over stdio (newline-delimited JSON-RPC);
the same Logic class is used by the HTTP test server in run_tests.py.
Environment: FAKE_MCP_MODE = comma list of: noisy (print junk on stdout first), slow_init (wait 3 s before answering initialize),
no_tools (no tools capability), badinit (answer initialize with an error)."""
import json
import os
import sys
import time

BASE_TOOLS = [
    {"name": "echo", "description": "Echo the text back.", "inputSchema": {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
     "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "add", "description": "Add two numbers.", "inputSchema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}},
    {"name": "fail", "description": "Always reports an error.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "slow", "description": "Sleeps for the given seconds.", "inputSchema": {"type": "object", "properties": {"seconds": {"type": "number"}}}},
    {"name": "big", "description": "Returns 100000 characters.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "pic", "description": "Returns an image and some text.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "crash", "description": "Kills the server process.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "grow", "description": "Adds a tool called extra and announces it.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "status", "description": "Did the client answer my ping?", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "weird name!", "description": "A tool whose name needs cleaning.", "inputSchema": {"properties": {"x": {"type": "string"}}}},
    {"name": "structured", "description": "Only structured content.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "env", "description": "Report two environment variables.", "inputSchema": {"type": "object", "properties": {}}},
]
PROMPTS = [{"name": "review", "description": "Review a file", "arguments": [{"name": "file", "required": True}, {"name": "style"}]},
           {"name": "plain", "description": "A prompt without arguments"}]


class Logic:
    def __init__(self, mode=""):
        self.mode = set(filter(None, mode.split(",")))
        self.tools = list(BASE_TOOLS)
        self.ping_ok = False
        self.initialized = False
        self.session_calls = 0

    def handle(self, msg):
        """Return the list of messages to send back (responses first). Blocks for the slow tool."""
        if "method" not in msg:                       # a response to something we sent (our ping)
            if msg.get("id") == "srv-ping" and "result" in msg:
                self.ping_ok = True
            return []
        m, rid, p = msg["method"], msg.get("id"), msg.get("params") or {}
        if rid is None:                               # notification
            if m == "notifications/initialized":
                self.initialized = True
                return [{"jsonrpc": "2.0", "id": "srv-ping", "method": "ping"}]
            return []

        def ok(result):
            return {"jsonrpc": "2.0", "id": rid, "result": result}

        def err(code, text):
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": text}}
        if m == "initialize":
            if "slow_init" in self.mode:
                time.sleep(3)
            if "badinit" in self.mode:
                return [err(-32000, "refusing to initialize")]
            caps = {"prompts": {}, "resources": {}}
            if "no_tools" not in self.mode:
                caps["tools"] = {"listChanged": True}
            return [ok({"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": caps,
                        "serverInfo": {"name": "fake", "version": "1"}, "instructions": "Fake server for tests."})]
        if m == "ping":
            return [ok({})]
        if m == "tools/list":
            if "no_tools" in self.mode:
                return [err(-32601, "Method not found")]
            if p.get("cursor") == "page2":
                return [ok({"tools": self.tools[5:]})]
            return [ok({"tools": self.tools[:5], "nextCursor": "page2"})]
        if m == "tools/call":
            n, a = p.get("name"), p.get("arguments") or {}
            self.session_calls += 1
            if n == "echo":
                return [ok({"content": [{"type": "text", "text": "echo: " + str(a.get("text"))}]})]
            if n == "add":
                return [ok({"content": [{"type": "text", "text": str(a["a"] + a["b"])}]})]
            if n == "fail":
                return [ok({"isError": True, "content": [{"type": "text", "text": "it failed on purpose"}]})]
            if n == "slow":
                time.sleep(float(a.get("seconds", 1)))
                return [ok({"content": [{"type": "text", "text": "slept"}]})]
            if n == "big":
                return [ok({"content": [{"type": "text", "text": "x" * 100000}]})]
            if n == "pic":
                return [ok({"content": [{"type": "image", "mimeType": "image/png", "data": "QUJD" * 100}, {"type": "text", "text": "caption"}]})]
            if n == "crash":
                os._exit(3)
            if n == "grow":
                self.tools.append({"name": "extra", "description": "Added later.", "inputSchema": {"type": "object", "properties": {}}})
                return [ok({"content": [{"type": "text", "text": "grown"}]}), {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}]
            if n == "status":
                return [ok({"content": [{"type": "text", "text": "ping answered: %s" % self.ping_ok}]})]
            if n == "weird name!":
                return [ok({"content": [{"type": "text", "text": "weird ok"}]})]
            if n == "structured":
                return [ok({"content": [], "structuredContent": {"answer": 42}})]
            if n == "env":
                return [ok({"content": [{"type": "text", "text": json.dumps({"secret": os.environ.get("QCODE_TEST_SECRET"), "passed": os.environ.get("PASSED_VAR")})}]})]
            return [err(-32602, "Unknown tool: %s" % n)]
        if m == "prompts/list":
            return [ok({"prompts": PROMPTS})]
        if m == "prompts/get":
            if p.get("name") == "review":
                a = p.get("arguments") or {}
                return [ok({"messages": [{"role": "user", "content": {"type": "text", "text": "Please review %s in %s style." % (a.get("file"), a.get("style", "default"))}}]})]
            if p.get("name") == "plain":
                return [ok({"messages": [{"role": "user", "content": {"type": "text", "text": "Plain prompt text."}}]})]
            return [err(-32602, "Unknown prompt")]
        if m == "resources/list":
            return [ok({"resources": [{"uri": "fake://readme", "name": "readme", "mimeType": "text/plain"}]})]
        if m == "resources/read":
            if p.get("uri") == "fake://readme":
                return [ok({"contents": [{"uri": "fake://readme", "mimeType": "text/plain", "text": "README CONTENT"}]})]
            return [err(-32002, "Resource not found")]
        return [err(-32601, "Method not found: %s" % m)]


def main():
    logic = Logic(os.environ.get("FAKE_MCP_MODE", ""))
    if "noisy" in logic.mode:
        sys.stdout.write("Fake MCP server starting up (this line is not JSON)\n")
        sys.stdout.flush()
    sys.stderr.write("fake server log line\n")
    sys.stderr.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        try:
            outs = logic.handle(msg)
        except Exception as e:          # like a real server: answer with an error instead of dying
            outs = [{"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": "internal error: %r" % (e,)}}] if "id" in msg and "method" in msg else []
        for out in outs:
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
