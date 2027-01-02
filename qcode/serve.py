"""qcode as an MCP server: another qcode (or any MCP client, Claude Code included) can hand this agent a job and get its answer.

  qcode --serve                              stdio: the client starts it, e.g.  {"command": "qcode", "args": ["--serve"]}
  qcode --serve --http 8765 --token-env KEY  streamable HTTP on 127.0.0.1:8765 (or --host 0.0.0.0 to reach it from another machine)

One tool, ask_agent(prompt, session): runs the prompt as a full agent turn (its own model, tools, skills, folder) and returns the
final answer. The same session name continues the same conversation; no name = a fresh conversation. Nobody is there to answer a
permission question, so by default the served agent can only read and search; --mode auto-edit or --mode yolo gives it more.
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .agent import Agent
from .ui import UI

PROTOCOL = "2025-06-18"
TOOL = {
    "name": "ask_agent",
    "description": "Give a job to a qcode coding agent running on another machine or folder and get its final answer. It can read files, "
                   "search, run sub-agents and (if its owner allowed it) edit files and run commands. Use the same `session` to continue a "
                   "conversation with it.",
    "inputSchema": {"type": "object", "properties": {
        "prompt": {"type": "string", "description": "The task or question, with all the context it needs"},
        "session": {"type": "string", "description": "Optional name: calls with the same name share one conversation"}},
        "required": ["prompt"]},
}


class Server:
    def __init__(self, cfg, env, cwd, model=None, hooks=True):
        self.cfg, self.env, self.cwd, self.model, self.hooks = cfg, env, cwd, model, hooks
        self.sessions = {}
        self.lock = threading.Lock()          # one job at a time: a local model serves one request at a time anyway
        self.ui = UI(interactive=False, show_thinking=False, tool_lines=cfg["ui"]["tool_output_lines"],
                     out=sys.stderr, err=sys.stderr, chatter_to_err=True)

    def agent(self, session):
        a = self.sessions.get(session) if session else None
        if a is None:
            a = Agent(self.cfg, self.env, self.ui, self.cwd, self.model)
            a.no_session = True               # served conversations are not written to ~/.qcode/sessions
            if not self.hooks:
                a.hooks.enabled = False
                a.hooks.scan()
            a.start_mcp()
            a.session_start("startup")
            if session:
                self.sessions[session] = a
        return a

    def ask(self, prompt, session=""):
        """(text, is_error)"""
        if not prompt.strip():
            return "the prompt is empty", True
        with self.lock:
            a = self.agent(session)
            n = len(a.messages)
            status = a.run_turn(prompt)
            answer = next((m["content"] for m in reversed(a.messages[n:]) if m.get("role") == "assistant" and not m.get("tool_calls")
                           and str(m.get("content") or "").strip()), "")
            if status != "ok":
                return "%s%s" % (a.turn_error or status, ("\n\n(partial answer)\n" + answer) if answer else ""), True
            return answer, False

    # ------------------------------------------------------------------ JSON-RPC
    def handle(self, msg):
        """One JSON-RPC message -> the reply dict, or None for notifications."""
        method, rid = msg.get("method"), msg.get("id")
        if rid is None:
            return None                       # notifications/initialized, notifications/cancelled: nothing to do
        try:
            if method == "initialize":
                res = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {}}, "serverInfo": {"name": "qcode", "version": __version__},
                       "instructions": "qcode agent: call ask_agent with a self-contained prompt."}
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": [TOOL]}
            elif method == "tools/call":
                p = msg.get("params") or {}
                if p.get("name") != TOOL["name"]:
                    return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "unknown tool %r" % p.get("name")}}
                args = p.get("arguments") or {}
                text, err = self.ask(str(args.get("prompt", "")), str(args.get("session") or ""))
                res = {"content": [{"type": "text", "text": text}], "isError": err}
            else:
                return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found: %s" % method}}
        except Exception as e:        # a crash in one job must not kill the server
            res = {"content": [{"type": "text", "text": "qcode server error: %s" % e}], "isError": True} if method == "tools/call" else None
            if res is None:
                return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": str(e)}}
        return {"jsonrpc": "2.0", "id": rid, "result": res}


def serve_stdio(server):
    out = sys.stdout
    sys.stdout = sys.stderr                   # anything printed by accident must not corrupt the protocol stream
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        for m in (msg if isinstance(msg, list) else [msg]):
            reply = server.handle(m) if isinstance(m, dict) else None
            if reply is not None:
                out.write(json.dumps(reply, ensure_ascii=False) + "\n")
                out.flush()
    return 0


def serve_http(server, host, port, token):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body=b"", ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if token and self.headers.get("Authorization", "") != "Bearer " + token:
                return self._send(401, b'{"error":"bad or missing bearer token"}')
            try:
                msg = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._send(400, b'{"error":"not JSON"}')
            replies = [r for r in (server.handle(m) for m in (msg if isinstance(msg, list) else [msg]) if isinstance(m, dict)) if r is not None]
            if not replies:
                return self._send(202)
            self._send(200, json.dumps(replies[0] if not isinstance(msg, list) else replies, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            self._send(405, b"")              # no server-initiated stream

        def do_DELETE(self):
            self._send(200, b"")

    httpd = ThreadingHTTPServer((host, port), H)
    print("qcode: serving MCP on http://%s:%d/  (mode %s, folder %s)" % (host, port, server.cfg["permissions"]["mode"], server.cwd), file=sys.stderr)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def run(a, cfg, env, cwd):
    """Called by main() for --serve."""
    token = os.environ.get(a.token_env, "") if a.token_env else ""
    if a.token_env and not token:
        print("qcode: --token-env %s: that variable is not set" % a.token_env, file=sys.stderr)
        return 2
    server = Server(cfg, env, cwd, a.model, hooks=not a.no_hooks)
    if a.http is None:
        return serve_stdio(server)
    if a.host not in ("127.0.0.1", "localhost", "::1") and not token:
        print("qcode: refusing to listen on %s without a token (add --token-env NAME)" % a.host, file=sys.stderr)
        return 2
    return serve_http(server, a.host, a.http, token)
