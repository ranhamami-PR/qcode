"""MCP (Model Context Protocol) client for qcode: connects to MCP servers over stdio or streamable HTTP and gives the agent their
tools, prompts and resources.

Server definitions use the .mcp.json format Claude Code uses:
  {"mcpServers": {"files": {"command": "npx", "args": ["-y", "pkg"], "env": {"KEY": "${KEY}"}},
                  "remote": {"type": "http", "url": "https://host/mcp", "headers": {"Authorization": "Bearer ${TOKEN}"}}}}
Not supported: the legacy 'sse' transport and OAuth sign-in (put a token in headers instead), sampling and elicitation requests from servers.
"""
import atexit
import collections
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__
from . import config as cfgmod
from .tools import ToolError

PROTOCOL = "2025-06-18"
CLIENT_INFO = {"name": "qcode", "version": __version__}
# the only variables a stdio server inherits from qcode's own environment (secrets are NOT among them; give a server what it needs in "env")
BASE_ENV = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TERM", "TMPDIR", "TZ", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "no_proxy", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class McpError(Exception):
    def __init__(self, msg, code=None):
        super().__init__(msg)
        self.code = code


# ------------------------------------------------------------------------------------------------ configuration
def expand(value, env, missing=None):
    """${VAR} and ${VAR:-default} in a string; unknown variables become '' and are added to the missing list."""
    def rep(m):
        v = env.get(m.group(1))
        if v:
            return v
        if m.group(2) is not None:
            return m.group(2)
        if missing is not None:
            missing.append(m.group(1))
        return ""
    return ENV_REF.sub(rep, value)


def normalize(name, raw, env):
    """A server table from json/toml -> {"type", "command", "args", "env", "url", "headers", "missing"}. Raises McpError when unusable."""
    if not isinstance(raw, dict):
        raise McpError("the entry must be an object")
    missing = []
    kind = str(raw.get("type") or ("http" if raw.get("url") and not raw.get("command") else "stdio")).lower()
    if kind == "sse":
        raise McpError("the legacy 'sse' transport is not supported; if the server offers streamable HTTP use type = \"http\"")
    if kind == "stdio":
        cmd = raw.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            raise McpError("a stdio server needs command = \"...\"")
        args = raw.get("args", [])
        if not isinstance(args, list):
            raise McpError("args must be a list")
        e = raw.get("env", {})
        if not isinstance(e, dict):
            raise McpError("env must be a table")
        return {"type": "stdio", "command": expand(cmd, env, missing), "args": [expand(str(a), env, missing) for a in args],
                "env": {str(k): expand(str(v), env, missing) for k, v in e.items()}, "missing": missing}
    if kind in ("http", "streamable-http", "streamable_http"):
        url = raw.get("url")
        if not isinstance(url, str) or not re.match(r"^https?://", url):
            raise McpError("an http server needs url = \"https://...\"")
        h = raw.get("headers", {})
        if not isinstance(h, dict):
            raise McpError("headers must be a table")
        return {"type": "http", "url": expand(url, env, missing), "headers": {str(k): expand(str(v), env, missing) for k, v in h.items()},
                "missing": missing}
    raise McpError("unknown type %r (use stdio or http)" % kind)


def config_hash(raw):
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()[:16]


def _sources(cfg, cwd, home):
    """[(name, raw, origin, trusted)] in increasing priority; project files are never trusted."""
    mc = cfg.get("mcp", {})
    out, problems = [], []

    def from_json(path, trusted):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            problems.append("%s: %s" % (path, e))
            return
        servers = data.get("mcpServers") if isinstance(data, dict) else None
        if servers is None and isinstance(data, dict) and data and all(isinstance(v, dict) for v in data.values()):
            servers = data
        for n, raw in (servers or {}).items():
            out.append((n, raw, str(path), trusted))

    if mc.get("user_files", True):
        for p in (home / ".mcp.json", cfgmod.CONFIG_DIR / "mcp.json"):
            if p.is_file():
                from_json(p, True)
    for n, raw in (mc.get("servers") or {}).items():
        out.append((n, raw, cfg.get("_path", "config.toml"), True))
    for p in (cwd / ".mcp.json", cwd / ".qcode" / "mcp.json"):
        if p.is_file():
            from_json(p, False)
    return out, problems


# ------------------------------------------------------------------------------------------------ transports
class StdioTransport:
    def __init__(self, command, args, env, cwd):
        full = dict(env)
        path = full.get("PATH", "")
        full["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + path if path else "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        exe = shutil.which(command, path=full["PATH"]) or (command if "/" in command else None)
        if exe is None:
            raise McpError("command not found: %s" % command)
        try:
            self.proc = subprocess.Popen([exe] + list(args), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         env=full, cwd=str(cwd), start_new_session=True)
        except OSError as e:
            raise McpError("cannot start %s: %s" % (command, e))
        self.on_message = self.on_close = None
        self.stderr_tail = collections.deque(maxlen=25)
        self._wlock = threading.Lock()
        self.closed = False
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read(self):
        try:
            for raw in iter(self.proc.stdout.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith(("{", "[")):
                    continue                      # banners or logs on stdout are not protocol messages
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                for m in (msg if isinstance(msg, list) else [msg]):
                    if self.on_message and isinstance(m, dict):
                        self.on_message(m)
        finally:
            try:
                self.proc.wait(timeout=1)              # the server closed its output: reap it if it has exited (no zombie)
            except subprocess.TimeoutExpired:
                pass
            try:
                self.proc.stdout.close()
            except Exception:
                pass
            if self.on_close:
                self.on_close("the server process exited" + self.tail())

    def _read_err(self):
        try:
            for raw in iter(self.proc.stderr.readline, b""):
                self.stderr_tail.append(raw.decode("utf-8", "replace").rstrip())
        finally:
            try:
                self.proc.stderr.close()
            except Exception:
                pass

    def tail(self):
        t = [x for x in self.stderr_tail if x.strip()][-3:]
        return (": " + " | ".join(t)[:400]) if t else ""

    def send(self, msg, timeout=None):
        data = (json.dumps(msg, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        with self._wlock:
            try:
                self.proc.stdin.write(data)
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                raise McpError("the server is not running" + self.tail())

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        for sig, wait in ((signal.SIGTERM, 2), (signal.SIGKILL, 2)):
            try:
                os.killpg(self.proc.pid, sig)
            except OSError:
                pass                                   # already gone: still wait() below, so the exited process is reaped
            try:
                self.proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue


class HttpTransport:
    """Streamable HTTP: every message is a POST; the answer is JSON or an SSE stream holding the response."""

    def __init__(self, url, headers):
        self.url, self.headers = url, dict(headers)
        self.session_id = self.protocol = None
        self.on_message = self.on_close = None
        self.closed = False

    def send(self, msg, timeout=60):
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "User-Agent": "qcode/0.1"}
        h.update(self.headers)
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        if self.protocol:
            h["MCP-Protocol-Version"] = self.protocol
        req = urllib.request.Request(self.url, json.dumps(msg).encode("utf-8"), h, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            try:
                body = e.read().decode("utf-8", "replace")[:300]
            finally:
                e.close()
            if e.code in (401, 403):
                raise McpError("HTTP %d: the server wants authentication; put a token in headers (for example Authorization = \"Bearer ${TOKEN}\"). %s" % (e.code, body))
            if e.code == 404 and self.session_id:
                raise McpError("HTTP 404: the session expired; use /mcp restart")
            raise McpError("HTTP %d from %s: %s" % (e.code, self.url, body))
        except urllib.error.URLError as e:
            raise McpError("cannot reach %s: %s" % (self.url, e.reason))
        except (TimeoutError, OSError) as e:
            raise McpError("no answer from %s: %s" % (self.url, e))
        with resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
            if resp.status == 202:
                return
            ctype = resp.headers.get_content_type()
            if ctype == "text/event-stream":
                self._read_sse(resp)
            else:
                body = resp.read().decode("utf-8", "replace").strip()
                if body:
                    self._deliver(body)

    def _read_sse(self, resp):
        data = []
        for raw in resp:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line == "":
                if data:
                    self._deliver("\n".join(data))
                    data = []
            elif line.startswith("data:"):
                data.append(line[6:] if line.startswith("data: ") else line[5:])
        if data:
            self._deliver("\n".join(data))

    def _deliver(self, text):
        try:
            msg = json.loads(text)
        except ValueError:
            return
        for m in (msg if isinstance(msg, list) else [msg]):
            if self.on_message and isinstance(m, dict):
                self.on_message(m)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.session_id:
            try:
                req = urllib.request.Request(self.url, headers=dict(self.headers, **{"Mcp-Session-Id": self.session_id}), method="DELETE")
                urllib.request.urlopen(req, timeout=3).close()
            except Exception:
                pass


# ------------------------------------------------------------------------------------------------ JSON-RPC client
class McpClient:
    def __init__(self, name, transport, cwd):
        self.name, self.t, self.cwd = name, transport, Path(cwd)
        self._ids = itertools.count(1)
        self._pending = {}
        self._lock = threading.Lock()
        self.dirty = False                  # the server said its tool list changed
        self.closed_reason = None
        self.on_dead = None                 # called once with a reason when the connection is lost
        self.server_info, self.caps, self.instructions, self.protocol = {}, {}, "", PROTOCOL
        transport.on_message, transport.on_close = self._on_message, self._on_close

    def request(self, method, params=None, timeout=60):
        rid = next(self._ids)
        slot = {"event": threading.Event(), "result": None, "error": None}
        with self._lock:
            if self.closed_reason:
                raise McpError("the server is not running: " + self.closed_reason)
            self._pending[rid] = slot
        try:
            self.t.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params if params is not None else {}}, timeout=timeout)
            if not slot["event"].wait(timeout):
                try:
                    self.t.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": rid, "reason": "timeout"}})
                except McpError:
                    pass
                raise McpError("%s timed out after %ds" % (method, timeout))
        finally:
            with self._lock:
                self._pending.pop(rid, None)
        if slot["error"] is not None:
            e = slot["error"]
            raise McpError(e.get("message", "error") if isinstance(e, dict) else str(e), e.get("code") if isinstance(e, dict) else None)
        return slot["result"]

    def notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.t.send(msg)

    def initialize(self, timeout=30):
        res = self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {"roots": {}}, "clientInfo": CLIENT_INFO}, timeout=timeout) or {}
        self.server_info, self.caps = res.get("serverInfo") or {}, res.get("capabilities") or {}
        self.instructions, self.protocol = res.get("instructions") or "", res.get("protocolVersion") or PROTOCOL
        if isinstance(self.t, HttpTransport):
            self.t.protocol = self.protocol
        self.notify("notifications/initialized")
        return res

    def paged(self, method, key, timeout=30):
        out, cursor = [], None
        for _ in range(50):
            res = self.request(method, {"cursor": cursor} if cursor else {}, timeout=timeout) or {}
            out += res.get(key) or []
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return out

    # ------------------------------------------------------------------ incoming
    def _on_message(self, msg):
        if "method" in msg:
            if "id" in msg:
                self._server_request(msg)
            elif msg["method"] == "notifications/tools/list_changed":
                self.dirty = True
            return
        if "id" in msg:
            with self._lock:
                slot = self._pending.get(msg["id"])
            if slot:
                slot["result"], slot["error"] = msg.get("result"), msg.get("error")
                slot["event"].set()

    def _server_request(self, msg):
        m, rid = msg["method"], msg["id"]
        if m == "ping":
            reply = {"jsonrpc": "2.0", "id": rid, "result": {}}
        elif m == "roots/list":
            reply = {"jsonrpc": "2.0", "id": rid, "result": {"roots": [{"uri": self.cwd.resolve().as_uri(), "name": self.cwd.name or "root"}]}}
        else:   # sampling, elicitation, ...: not supported
            reply = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "qcode does not support %s" % m}}
        try:
            self.t.send(reply)
        except McpError:
            pass

    def _on_close(self, reason):
        if self.on_dead:
            try:
                self.on_dead(reason)       # first, so the server is already marked as failed when the waiting call gets its error
            except Exception:
                pass
        with self._lock:
            self.closed_reason = reason
            pending = list(self._pending.values())
        for slot in pending:
            slot["error"] = {"message": reason}
            slot["event"].set()

    def close(self):
        self.t.close()


# ------------------------------------------------------------------------------------------------ results -> text
def render_content(res):
    parts = []
    for c in res.get("content") or []:
        t = c.get("type")
        if t == "text":
            parts.append(c.get("text", ""))
        elif t in ("image", "audio"):
            parts.append("[%s (%s, about %d bytes) not shown]" % (t, c.get("mimeType", "?"), len(c.get("data", "")) * 3 // 4))
        elif t == "resource":
            r = c.get("resource") or {}
            parts.append(r["text"] if "text" in r else "[resource %s: binary data not shown]" % r.get("uri"))
        elif t == "resource_link":
            parts.append("[resource link: %s%s]" % (c.get("uri"), (" (%s)" % c["name"]) if c.get("name") else ""))
        else:
            parts.append(json.dumps(c, ensure_ascii=False)[:500])
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
    return "\n".join(parts)


def clean_schema(schema):
    s = dict(schema) if isinstance(schema, dict) else {}
    s.pop("$schema", None)
    if s.get("type") != "object":
        s = {"type": "object", "properties": s.get("properties", {}), "required": s.get("required", [])}
    s.setdefault("properties", {})
    return s


def public_name(server, tool, taken):
    base = "mcp__%s__%s" % (re.sub(r"[^A-Za-z0-9_-]", "_", server), re.sub(r"[^A-Za-z0-9_-]", "_", tool))
    name = base
    if len(name) > 64:
        name = base[:57] + "_" + hashlib.sha1(base.encode()).hexdigest()[:6]
    n = 2
    while name in taken:
        name = "%s_%d" % (base[:58], n)
        n += 1
    return name


# ------------------------------------------------------------------------------------------------ manager
class Server:
    def __init__(self, name, raw, origin, trusted, key):
        self.name, self.raw, self.origin, self.trusted, self.key = name, raw, origin, trusted, key
        self.conf = None
        self.state, self.error = "starting", ""
        self.launched = False               # a connect thread was started for this server
        self.client = self.transport = None
        self.tools, self.prompts, self.resources_ok = [], [], False

    def describe(self):
        c = self.conf
        if not c:
            return ""
        return ("%s %s" % (c["command"], " ".join(shlex.quote(a) for a in c["args"]))) if c["type"] == "stdio" else c["url"]


RESOURCE_TOOLS = [
    {"name": "mcp_list_resources", "description": "List the resources (files, documents, records) that the connected MCP servers offer.",
     "parameters": {"type": "object", "properties": {"server": {"type": "string", "description": "Only this server (optional)"}}, "required": []}},
    {"name": "mcp_read_resource", "description": "Read one resource from an MCP server by its URI.",
     "parameters": {"type": "object", "properties": {"server": {"type": "string"}, "uri": {"type": "string"}}, "required": ["server", "uri"]}},
]


class McpManager:
    def __init__(self, cfg, env, cwd, ui, home=None):
        self.cfg, self.env, self.ui = cfg, env, ui
        self.mc = cfg.get("mcp", {})
        self.cwd = Path(cwd).resolve()
        self.home = Path(home) if home else Path.home()
        self.servers, self.tool_map, self.problems = {}, {}, []
        self._lock = threading.Lock()
        self._threads = []
        self.started = False
        self.load()
        atexit.register(self.close)

    # ------------------------------------------------------------------ loading
    def _approved(self):
        try:
            return json.loads((cfgmod.CONFIG_DIR / "mcp_approved.json").read_text())
        except (OSError, ValueError):
            return {}

    def load(self):
        self.servers, self.problems = {}, []
        if not self.mc.get("enabled", True):
            return
        entries, probs = _sources(self.cfg, self.cwd, self.home)
        self.problems += probs
        approved = self._approved()
        for name, raw, origin, trusted in entries:
            if not re.match(r"^[A-Za-z0-9_.-]+$", str(name)):
                self.problems.append("%s: server name %r is not usable (letters, digits, . _ -)" % (origin, name))
                continue
            if name in self.servers and self.servers[name].trusted and not trusted:
                self.problems.append("%s: ignored the server %r because your own configuration already defines one" % (origin, name))
                continue
            key = "%s::%s" % (origin, name)
            s = Server(name, raw, origin, trusted, key)
            try:
                s.conf = normalize(name, raw, self.env)
            except McpError as e:
                s.state, s.error = "failed", str(e)
            else:
                if s.conf["missing"]:
                    s.error = "unset variables: %s" % ", ".join(sorted(set(s.conf["missing"])))
                s.state = self._initial_state(s, approved)
            self.servers[name] = s

    def _enabled_map(self):
        try:
            data = json.loads((cfgmod.CONFIG_DIR / "mcp_enabled.json").read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def is_enabled(self, name):
        """Servers are off unless you turned them on with /mcp enable (or [mcp] default_enabled = true)."""
        return bool(self._enabled_map().get(name, self.mc.get("default_enabled", False)))

    def _initial_state(self, s, approved):
        if not self.is_enabled(s.name):
            return "disabled"            # never started: costs no memory and none of its tools reach the model
        if not s.trusted and approved.get(s.key) != config_hash(s.raw):
            return "pending approval"
        return "starting"

    def _set_enabled(self, name, value):
        p = cfgmod.CONFIG_DIR / "mcp_enabled.json"
        data = self._enabled_map()
        data[name] = value
        cfgmod.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2))

    def enable(self, name):
        s = self.servers.get(name)
        if s is None:
            raise McpError("no server named %r" % name)
        self._set_enabled(name, True)
        if s.state == "disabled":
            s.launched, s.error = False, ""
            s.state = self._initial_state(s, self._approved())
            self.start()

    def disable(self, name):
        s = self.servers.get(name)
        if s is None:
            raise McpError("no server named %r" % name)
        self._set_enabled(name, False)
        self._stop(s)
        s.tools, s.prompts, s.client, s.transport, s.resources_ok, s.error, s.launched = [], [], None, None, False, "", False
        if s.conf is not None:
            s.state = "disabled"
        self._rebuild()


    def pending(self):
        return [s for s in self.servers.values() if s.state == "pending approval"]

    # ------------------------------------------------------------------ connecting
    def start(self):
        self.started = True
        for s in self.servers.values():
            if s.state == "starting" and not s.launched:
                s.launched = True
                t = threading.Thread(target=self._connect, args=(s,), daemon=True)
                self._threads.append(t)
                t.start()

    def _connect(self, s):
        timeout = int(self.mc.get("startup_timeout", 30))
        try:
            if s.conf["type"] == "stdio":
                env = {k: os.environ[k] for k in BASE_ENV if k in os.environ}
                env.update(s.conf["env"])
                s.transport = StdioTransport(s.conf["command"], s.conf["args"], env, self.cwd)
            else:
                s.transport = HttpTransport(s.conf["url"], s.conf["headers"])
            s.client = McpClient(s.name, s.transport, self.cwd)
            s.client.on_dead = lambda reason, srv=s: self._died(srv, reason)
            s.client.initialize(timeout=timeout)
            self._refresh(s, timeout)
            s.state, s.error = "ready", s.error if s.conf["missing"] else ""
        except Exception as e:
            tail = s.transport.tail() if isinstance(s.transport, StdioTransport) else ""
            s.state, s.error = "failed", str(e) + (tail if tail and tail not in str(e) else "")
            if s.client:
                s.client.close()
            elif s.transport:
                s.transport.close()
        finally:
            self._rebuild()

    def _died(self, s, reason):
        """The connection was lost while the server was in use (a crash, or a normal shutdown at exit)."""
        if s.state == "ready" and not (s.transport and s.transport.closed):
            s.state, s.error = "failed", reason
            self._rebuild()

    def _refresh(self, s, timeout=30):
        caps = s.client.caps
        s.tools, s.prompts = [], []
        try:
            s.tools = s.client.paged("tools/list", "tools", timeout)
        except McpError as e:
            if "tools" in caps:
                raise
        if "prompts" in caps:
            try:
                s.prompts = s.client.paged("prompts/list", "prompts", timeout)
            except McpError:
                pass
        s.resources_ok = "resources" in caps
        s.client.dirty = False

    def _rebuild(self):
        with self._lock:
            taken, new = set(), {}
            for s in self.servers.values():
                if s.state != "ready":
                    continue
                for t in s.tools:
                    if isinstance(t, dict) and t.get("name"):
                        pub = public_name(s.name, t["name"], taken)
                        taken.add(pub)
                        new[pub] = (s, t)
            self.tool_map = new

    def wait_ready(self, timeout=None):
        timeout = int(self.mc.get("startup_timeout", 30)) + 5 if timeout is None else timeout
        for t in list(self._threads):
            t.join(timeout)

    def restart(self, name=None):
        """Stop and start again one server (or all), keeping the definitions that were read at startup."""
        names = [name] if name else list(self.servers)
        for n in names:
            if n not in self.servers:
                raise McpError("no server named %r" % n)
        for n in names:
            self._stop(self.servers[n])
        approved = self._approved()
        for n in names:
            s = self.servers[n]
            s.tools, s.prompts, s.client, s.transport, s.resources_ok, s.error, s.launched = [], [], None, None, False, "", False
            if s.conf is None:
                s.state, s.error = "failed", "the definition is not usable (see /mcp reload after fixing the file)"
            else:
                s.state = self._initial_state(s, approved)
        self._rebuild()
        self.start()

    def reload(self):
        """Stop everything, read the .mcp.json files and the config again, start again."""
        self.close()
        self._threads = []
        self.load()
        self._rebuild()
        self.start()

    def approve(self, name):
        s = self.servers.get(name)
        if s is None or s.trusted:
            raise McpError("no server named %r is waiting for approval" % name)
        p = cfgmod.CONFIG_DIR / "mcp_approved.json"
        data = self._approved()
        data[s.key] = config_hash(s.raw)
        cfgmod.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2))
        if s.state == "pending approval":
            s.state = "starting"
            self.start()

    def _stop(self, s):
        if s.client:
            s.client.close()
        elif s.transport:
            s.transport.close()

    def close(self):
        for s in self.servers.values():
            try:
                self._stop(s)
            except Exception:
                pass

    # ------------------------------------------------------------------ what the agent sees
    def _refresh_dirty(self):
        for s in self.servers.values():
            if s.state == "ready" and s.client and s.client.dirty:
                try:
                    self._refresh(s, 10)
                except McpError:
                    pass
        self._rebuild()

    def specs(self):
        self._refresh_dirty()
        out = [{"name": pub, "description": "[MCP server %s] %s" % (s.name, (t.get("description") or t["name"])[:1500]),
                "parameters": clean_schema(t.get("inputSchema"))} for pub, (s, t) in sorted(self.tool_map.items())]
        if any(s.state == "ready" and s.resources_ok for s in self.servers.values()):
            out += RESOURCE_TOOLS
        return out

    def owns(self, name):
        return name in self.tool_map or name in ("mcp_list_resources", "mcp_read_resource")

    def preview(self, name, args):
        if name in self.tool_map:
            s, t = self.tool_map[name]
            return "MCP tool %s on server %s\n%s" % (t["name"], s.name, json.dumps(args, ensure_ascii=False, indent=2)[:1500])
        return "%s %s" % (name, json.dumps(args, ensure_ascii=False)[:500])

    def call(self, name, args):
        timeout = int(self.mc.get("call_timeout", 120))
        if name == "mcp_list_resources":
            return self._list_resources(args.get("server"), timeout)
        if name == "mcp_read_resource":
            s = self.servers.get(str(args.get("server", "")))
            if not s or s.state != "ready" or not s.resources_ok:
                raise ToolError("no connected server %r with resources" % args.get("server"))
            try:
                res = s.client.request("resources/read", {"uri": str(args.get("uri", ""))}, timeout=timeout) or {}
            except McpError as e:
                raise ToolError(str(e))
            return "\n".join(c["text"] if "text" in c else "[binary data (%s) not shown]" % c.get("mimeType", "?") for c in res.get("contents") or []) or "(empty)"
        if name not in self.tool_map:
            raise ToolError("unknown MCP tool %s (its server may have stopped: see /mcp)" % name)
        s, t = self.tool_map[name]
        if s.state != "ready":
            raise ToolError("the MCP server %s is not running (%s)" % (s.name, s.error or s.state))
        try:
            res = s.client.request("tools/call", {"name": t["name"], "arguments": args}, timeout=timeout) or {}
        except McpError as e:
            raise ToolError("MCP %s: %s" % (s.name, e))
        text = render_content(res)
        if res.get("isError"):
            raise ToolError(text or "the tool reported an error")
        return text or "(no output)"

    def _list_resources(self, only, timeout):
        lines = []
        for s in self.servers.values():
            if s.state != "ready" or not s.resources_ok or (only and s.name != only):
                continue
            try:
                for r in s.client.paged("resources/list", "resources", timeout):
                    lines.append("%s  %s  %s  %s" % (s.name, r.get("uri"), r.get("mimeType", ""), r.get("name") or r.get("description", "")))
            except McpError as e:
                lines.append("%s: %s" % (s.name, e))
        return "\n".join(lines) or "no resources"

    # ------------------------------------------------------------------ prompts as slash commands
    def prompt_items(self):
        """[(command name, hint, description, label)]"""
        out, taken = [], set()
        for s in self.servers.values():
            if s.state != "ready":
                continue
            for p in s.prompts:
                if not isinstance(p, dict) or not p.get("name"):
                    continue
                pub = public_name(s.name, p["name"], taken)
                taken.add(pub)
                hint = " ".join(("<%s>" if a.get("required") else "[%s]") % a.get("name", "?") for a in p.get("arguments") or [])
                out.append((pub, hint, p.get("description") or p["name"], "mcp prompt · %s" % s.name, s, p))
        return out

    def find_prompt(self, command):
        for item in self.prompt_items():
            if item[0] == command:
                return item
        return None

    def run_prompt(self, item, argstr):
        _, _, _, _, s, p = item
        spec = p.get("arguments") or []
        try:
            tokens = shlex.split(argstr)
        except ValueError:
            tokens = argstr.split()
        values, pos = {}, [a["name"] for a in spec]
        for tok in tokens:
            k, sep, v = tok.partition("=")
            if sep and k in pos:
                values[k] = v
                pos.remove(k)
            else:
                if not pos:
                    raise McpError("too many arguments (usage: %s)" % " ".join(("<%s>" if a.get("required") else "[%s]") % a["name"] for a in spec))
                values[pos.pop(0)] = tok
        missing = [a["name"] for a in spec if a.get("required") and a["name"] not in values]
        if missing:
            raise McpError("missing argument%s: %s" % ("s" if len(missing) > 1 else "", ", ".join(missing)))
        res = s.client.request("prompts/get", {"name": p["name"], "arguments": values}, timeout=int(self.mc.get("call_timeout", 120))) or {}
        out = []
        for m in res.get("messages") or []:
            c = m.get("content")
            text = c.get("text", "") if isinstance(c, dict) and c.get("type") == "text" else (render_content({"content": [c]}) if isinstance(c, dict) else str(c))
            out.append(text if m.get("role", "user") == "user" or len(res.get("messages")) == 1 else "[%s]\n%s" % (m.get("role"), text))
        return "\n\n".join(out)
