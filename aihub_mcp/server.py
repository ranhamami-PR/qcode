#!/usr/bin/env python3
"""AI Hub MCP server: exposes AI Hub models as MCP tools over stdio.

Tools:
  models.list    - list all models with their status
  models.ask     - ask one or more models a question
  models.compare - ask several models the same question, return side-by-side

Environment:
  AIHUB_HOST  - AI Hub host (default: 10.100.102.138)
  AIHUB_PORT  - AI Hub port (default: 8800)

Stdlib only, Python 3.11+. Speaks newline-delimited JSON-RPC (MCP protocol 2025-06-18).
"""
import json
import os
import sys
import urllib.request
import urllib.error

HOST = os.environ.get("AIHUB_HOST", "10.100.102.138")
PORT = os.environ.get("AIHUB_PORT", "8800")
BASE = "http://%s:%s" % (HOST, PORT)
PROTOCOL = "2025-06-18"

TOOLS = [
    {
        "name": "models.list",
        "description": "List all AI Hub models with their availability, vision capability, and cloud/local status.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },
    {
        "name": "models.ask",
        "description": "Ask one or more AI Hub models a question. Use models.list to see available model IDs. "
                       "Vision images can only be sent to models with vision capability. "
                       "Pass session_id to continue a conversation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The question or prompt to send"},
                "models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Model IDs to ask (e.g. ['ollama:qwen4:35b-a3b', 'apfel']). Omit to use all enabled models."
                },
                "session_id": {"type": "string", "description": "Session ID to continue a previous conversation"},
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Up to 4 data URIs (data:image/...;base64,...). Only sent to vision-capable models."
                }
            },
            "required": ["prompt"]
        }
    },
    {
        "name": "models.compare",
        "description": "Ask several AI Hub models the same question and return their answers side-by-side. "
                       "Useful for comparing model responses. Use models.list to see available model IDs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The question or prompt to send to all models"},
                "models": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Model IDs to compare (e.g. ['ollama:qwen4:35b-a3b', 'apfel']). Omit to use all enabled models."
                },
                "images": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Up to 4 data URIs. Only sent to vision-capable models."
                }
            },
            "required": ["prompt", "models"]
        }
    }
]

# Models with no `available` flag in /api/tools (hub bug) but that answer fine
# when named explicitly; the hub only rejects them if they are truly broken.
KNOWN_ALIASES = {}  # e.g. {"apfel": "apple"} if a rename is ever needed


def api_get(path):
    """GET from AI Hub, return parsed JSON."""
    url = BASE + path
    req = urllib.request.Request(url)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %d from %s: %s" % (e.code, url, e.read().decode("utf-8", "replace")[:200]))
    except urllib.error.URLError as e:
        raise RuntimeError("Cannot reach AI Hub at %s: %s" % (BASE, e.reason))


def api_post(path, data):
    """POST to AI Hub, return parsed JSON (stream:false) or raw lines."""
    url = BASE + path
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode("utf-8")
            # If the response is newline-delimited JSON lines, parse them
            if "\n" in raw.strip():
                return [json.loads(line) for line in raw.strip().split("\n") if line.strip()]
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %d from %s: %s" % (e.code, url, e.read().decode("utf-8", "replace")[:200]))
    except urllib.error.URLError as e:
        raise RuntimeError("Cannot reach AI Hub at %s: %s" % (BASE, e.reason))


def tool_list(_arguments):
    """models.list: return all models."""
    tools = api_get("/api/tools")
    lines = []
    for t in tools:
        flags = []
        if t.get("available"):
            flags.append("available")
        if t.get("enabled"):
            flags.append("enabled")
        if t.get("vision"):
            flags.append("vision")
        if t.get("cloud"):
            flags.append("cloud")
        else:
            flags.append("local")
        lines.append("%-30s %s" % (t["id"], " | ".join(flags)))
    return "\n".join(lines)


def tool_ask(args):
    """models.ask: ask one or more models."""
    prompt = args.get("prompt")
    models = args.get("models")  # None = use hub default (all enabled)
    session_id = args.get("session_id")
    images = args.get("images")

    # Fetch model metadata to check vision capability
    all_tools = {t["id"]: t for t in api_get("/api/tools")}

    # Warn if sending images to non-vision models
    if images and models:
        for mid in models:
            t = all_tools.get(mid)
            if t and not t.get("vision"):
                return "Warning: model '%s' does not support vision. Images will be ignored." % mid

    payload = {"prompt": prompt, "stream": False}
    if models:
        payload["tools"] = models
    if session_id:
        payload["session_id"] = session_id
    if images:
        payload["images"] = images

    result = api_post("/api/ask", payload)

    # Format the answer
    parts = []
    if "session_id" in result:
        parts.append("session_id: %s (turn %s)" % (result["session_id"], result.get("turn_id", "?")))
    for ans in result.get("answers", []):
        parts.append("=== %s (%.1fs)%s\n%s" % (
            ans.get("label", ans["tool"]),
            ans.get("ms", 0) / 1000,
            " ERROR: " + ans["error"] if ans.get("error") else "",
            ans.get("text", "")
        ))
    return "\n\n".join(parts) if parts else json.dumps(result, indent=2)


def tool_compare(args):
    """models.compare: ask several models the same question."""
    prompt = args.get("prompt")
    models = args.get("models", [])
    images = args.get("images")

    if not models:
        return "Error: models.compare requires a list of model IDs."

    # Fetch model metadata to check vision capability
    all_tools = {t["id"]: t for t in api_get("/api/tools")}

    # Warn if sending images to non-vision models
    if images:
        non_vision = [mid for mid in models if all_tools.get(mid) and not all_tools[mid].get("vision")]
        if non_vision:
            return "Warning: models %s do not support vision. Remove them or remove the images." % ", ".join(non_vision)

    results = []
    for mid in models:
        t = all_tools.get(mid)
        if not t:
            results.append("=== %s\nModel not found." % mid)
            continue
        if not t.get("available"):
            results.append("=== %s\nModel unavailable." % mid)
            continue

        payload = {"prompt": prompt, "tools": [mid], "stream": False}
        if images:
            payload["images"] = images

        try:
            result = api_post("/api/ask", payload)
            for ans in result.get("answers", []):
                results.append("=== %s (%.1fs)%s\n%s" % (
                    ans.get("label", ans["tool"]),
                    ans.get("ms", 0) / 1000,
                    " ERROR: " + ans["error"] if ans.get("error") else "",
                    ans.get("text", "")
                ))
        except RuntimeError as e:
            results.append("=== %s\nError: %s" % (mid, e))

    return "\n\n".join(results)


def handle(msg):
    """Handle a JSON-RPC message. Return list of response messages."""
    if "method" not in msg:
        return []  # response to a server-initiated request; ignore

    method = msg["method"]
    rid = msg.get("id")
    params = msg.get("params") or {}

    if rid is None:
        # notification
        return []

    def ok(result):
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    def err(code, text):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": text}}

    if method == "initialize":
        return [ok({
            "protocolVersion": params.get("protocolVersion", PROTOCOL),
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "aihub-mcp", "version": "1.0"},
            "instructions": "AI Hub MCP server. Use models.list to see available models, then models.ask or models.compare."
        })]

    if method == "ping":
        return [ok({})]

    if method == "tools/list":
        return [ok({"tools": TOOLS})]

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}

        if name == "models.list":
            try:
                text = tool_list(arguments)
                return [ok({"content": [{"type": "text", "text": text}]})]
            except Exception as e:
                return [ok({"isError": True, "content": [{"type": "text", "text": str(e)}]})]

        if name == "models.ask":
            try:
                text = tool_ask(arguments)
                return [ok({"content": [{"type": "text", "text": text}]})]
            except Exception as e:
                return [ok({"isError": True, "content": [{"type": "text", "text": str(e)}]})]

        if name == "models.compare":
            try:
                text = tool_compare(arguments)
                return [ok({"content": [{"type": "text", "text": text}]})]
            except Exception as e:
                return [ok({"isError": True, "content": [{"type": "text", "text": str(e)}]})]

        return [err(-32602, "Unknown tool: %s" % name)]

    return [err(-32601, "Method not found: %s" % method)]


def main():
    sys.stderr.write("aihub-mcp server starting (hub=%s)\n" % BASE)
    sys.stderr.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as e:
            sys.stderr.write("bad JSON: %s\n" % e)
            sys.stderr.flush()
            continue

        try:
            outs = handle(msg)
        except Exception as e:
            outs = [{"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": "internal error: %r" % (e,)}}] \
                if "id" in msg and "method" in msg else []

        for out in outs:
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()