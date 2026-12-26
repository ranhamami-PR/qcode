"""The tools the model can call: read_file, write_file, edit_file, bash, glob, grep, web_fetch, todo_write."""
import difflib
import fnmatch
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".idea"}
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)


class ToolError(Exception):
    """A problem the model should see and can fix (bad path, text not found, ...)."""


class Context:
    """Working folder and per-session state shared by the tools."""

    def __init__(self, cwd):
        self.cwd = Path(cwd).expanduser().resolve()
        self.read_files = {}   # absolute path -> mtime when the model last read it (edits require a fresh read)
        self.todos = []
        self.cancel = None     # a threading.Event set when the user interrupts (lets sub-agent threads stop)
        self.spawn = None      # set by the Agent: runs a sub-agent for the task tool
        self.present_plan = None   # set by the Agent: shows a plan for approval (exit_plan_mode tool)
        self.pending_images = []   # pictures the model asked to see (view_image): sent with the next message
        self.can_see = None        # set by the Agent: returns True / False / None (unknown) for "can the current model see images"

    def resolve(self, p):
        path = Path(os.path.expanduser(str(p)))
        return (path if path.is_absolute() else self.cwd / path).resolve()

    def rel(self, p):
        try:
            return str(Path(p).resolve().relative_to(self.cwd)) or "."
        except ValueError:
            return str(p)


TOOLS = {}
WRITE_LOCK = threading.RLock()     # file changes by parallel sub-agents happen one at a time


def tool(name, description, properties, required, kind):
    """kind: read | write | exec | net (used by the permission rules)."""
    def deco(fn):
        TOOLS[name] = {"name": name, "description": description, "kind": kind, "fn": fn,
                       "parameters": {"type": "object", "properties": properties, "required": required}}
        return fn
    return deco


def specs(skip=()):
    return [{k: t[k] for k in ("name", "description", "parameters")} for t in TOOLS.values() if t["name"] not in skip]


def _arg(a, key, typ=str, default=None, required=False):
    if key not in a or a[key] is None:
        if required:
            raise ToolError("missing required argument %r" % key)
        return default
    v = a[key]
    try:
        if typ is bool:
            return v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        return typ(v)
    except (TypeError, ValueError):
        raise ToolError("argument %r must be %s" % (key, typ.__name__))


def _is_binary(data):
    return b"\0" in data[:8000]


# ----------------------------------------------------------------------------- read_file
@tool("read_file",
      "Read a text file. Returns lines prefixed with their line number. Use offset/limit for big files. "
      "You must read a file before you edit or overwrite it.",
      {"path": {"type": "string", "description": "File path (absolute, or relative to the working folder)"},
       "offset": {"type": "integer", "description": "First line to show, 1-based (default 1)"},
       "limit": {"type": "integer", "description": "Number of lines to show (default 2000)"}},
      ["path"], "read")
def read_file(a, ctx):
    p = ctx.resolve(_arg(a, "path", required=True))
    if not p.exists():
        raise ToolError("no such file: %s" % ctx.rel(p))
    if p.is_dir():
        names = sorted(os.listdir(p))[:200]
        return "%s is a directory with %d entries:\n%s" % (ctx.rel(p), len(names), "\n".join(names))
    data = p.read_bytes()
    if _is_binary(data):
        raise ToolError("%s looks like a binary file (%d bytes); not shown%s" % (
            ctx.rel(p), len(data), " (it is an image: use view_image)" if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".heic", ".tif", ".tiff") else ""))
    lines = data.decode("utf-8", "replace").splitlines()
    off = max(_arg(a, "offset", int, 1), 1)
    lim = max(_arg(a, "limit", int, 2000), 1)
    chunk = lines[off - 1: off - 1 + lim]
    ctx.read_files[str(p)] = p.stat().st_mtime
    if not lines:
        return "(empty file)"
    out = "\n".join("%6d\t%s" % (i, ln[:2000]) for i, ln in enumerate(chunk, off))
    if off - 1 + lim < len(lines):
        out += "\n[showing lines %d-%d of %d; use offset to read more]" % (off, off - 1 + len(chunk), len(lines))
    return out


# ----------------------------------------------------------------------------- write_file
def _need_fresh_read(p, ctx):
    if not p.exists():
        return
    key = str(p)
    if key not in ctx.read_files:
        raise ToolError("%s already exists: read it with read_file first" % ctx.rel(p))
    if abs(p.stat().st_mtime - ctx.read_files[key]) > 1e-6:
        raise ToolError("%s changed since you read it: read it again first" % ctx.rel(p))


def _write(p, text, ctx):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".qcode_tmp")
    tmp.write_text(text, encoding="utf-8")
    if p.exists():
        os.chmod(tmp, p.stat().st_mode & 0o777)
    os.replace(tmp, p)
    ctx.read_files[str(p)] = p.stat().st_mtime


@tool("write_file",
      "Create a new file or completely overwrite an existing one (read it first). Prefer edit_file for small changes.",
      {"path": {"type": "string"}, "content": {"type": "string", "description": "The whole new content of the file"}},
      ["path", "content"], "write")
def write_file(a, ctx):
    p = ctx.resolve(_arg(a, "path", required=True))
    content = _arg(a, "content", str, required=True)
    if p.is_dir():
        raise ToolError("%s is a directory" % ctx.rel(p))
    _need_fresh_read(p, ctx)
    existed = p.exists()
    _write(p, content, ctx)
    return "%s %s (%d bytes, %d lines)" % ("Overwrote" if existed else "Created", ctx.rel(p),
                                          len(content.encode("utf-8")), content.count("\n") + (0 if content.endswith("\n") or not content else 1))


# ----------------------------------------------------------------------------- edit_file
@tool("edit_file",
      "Replace exact text in a file (read it first). old_string must match the file exactly, including whitespace, "
      "and must be unique unless replace_all is true.",
      {"path": {"type": "string"},
       "old_string": {"type": "string", "description": "Exact text to replace"},
       "new_string": {"type": "string", "description": "Replacement text"},
       "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)"}},
      ["path", "old_string", "new_string"], "write")
def edit_file(a, ctx):
    p = ctx.resolve(_arg(a, "path", required=True))
    old = _arg(a, "old_string", str, required=True)
    new = _arg(a, "new_string", str, required=True)
    if not p.exists():
        raise ToolError("no such file: %s (use write_file to create it)" % ctx.rel(p))
    if old == new:
        raise ToolError("old_string and new_string are identical")
    if not old:
        raise ToolError("old_string is empty")
    _need_fresh_read(p, ctx)
    text = p.read_text(encoding="utf-8", errors="replace")
    n = text.count(old)
    if n == 0:
        raise ToolError("old_string not found in %s (check the exact text and whitespace; read the file again)" % ctx.rel(p))
    if n > 1 and not _arg(a, "replace_all", bool, False):
        raise ToolError("old_string appears %d times in %s: add surrounding lines to make it unique, or set replace_all" % (n, ctx.rel(p)))
    _write(p, text.replace(old, new) if n > 1 else text.replace(old, new, 1), ctx)
    return "Edited %s (%d replacement%s)" % (ctx.rel(p), n, "" if n == 1 else "s")


# ----------------------------------------------------------------------------- bash
def _clean_env():
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    env.update({"PAGER": "cat", "GIT_PAGER": "cat", "TERM": env.get("TERM", "dumb")})
    return env


class Cancelled(Exception):
    """A command was stopped because the user interrupted."""


def run_command(cmd, cwd, timeout=120, cancel=None):
    """Run a shell command with a clean environment. Returns (exit code, combined output, timed_out); the exit code is None
    when the command was killed because of the timeout. Used by the bash tool and by workflow shell steps."""
    p = subprocess.Popen(["/bin/bash", "-c", cmd], cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=_clean_env(), start_new_session=True, text=True, errors="replace")
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                out, _ = p.communicate(timeout=0.2 if cancel is not None else timeout)
                break
            except subprocess.TimeoutExpired:
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                if cancel is None or time.monotonic() >= deadline:
                    os.killpg(p.pid, signal.SIGKILL)
                    out, _ = p.communicate()
                    return None, out or "", True
    except Cancelled:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.communicate()
        raise
    except BaseException:  # Ctrl+C or any other interruption: do not leave the process running
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        raise
    return p.returncode, out or "", False


@tool("bash",
      "Run a shell command in the working folder and return its output (stdout and stderr together) and exit code. "
      "No interactive input is available. Default timeout 120 s, max 600 s.",
      {"command": {"type": "string"},
       "timeout": {"type": "integer", "description": "Seconds before the command is killed (default 120, max 600)"}},
      ["command"], "exec")
def bash(a, ctx):
    cmd = _arg(a, "command", str, required=True)
    timeout = min(max(_arg(a, "timeout", int, 120), 1), 600)
    try:
        code, out, timed_out = run_command(cmd, ctx.cwd, timeout, ctx.cancel)
    except Cancelled:
        raise ToolError("cancelled: the user interrupted")
    if timed_out:
        return (out + "\n[killed: timed out after %d s]" % timeout)[-30000:]
    if len(out) > 30000:
        out = "[... %d earlier characters cut ...]\n%s" % (len(out) - 30000, out[-30000:])
    if code:
        out += "\n[exit code %d]" % code
    return out if out.strip() else "(no output, exit code %d)" % code


# ----------------------------------------------------------------------------- glob / grep
def _ignored(path):
    return any(part in IGNORED_DIRS for part in path.parts)


@tool("glob",
      "Find files by name pattern, newest first. Examples: '**/*.py', 'src/*.js'.",
      {"pattern": {"type": "string"}, "path": {"type": "string", "description": "Folder to search (default: working folder)"}},
      ["pattern"], "read")
def glob(a, ctx):
    base = ctx.resolve(_arg(a, "path", str, ".") or ".")
    pat = _arg(a, "pattern", str, required=True)
    if not base.is_dir():
        raise ToolError("not a folder: %s" % ctx.rel(base))
    found = [p for p in base.glob(pat) if p.is_file() and not _ignored(p.relative_to(base))]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    if not found:
        return "no files match %r in %s" % (pat, ctx.rel(base))
    out = "\n".join(ctx.rel(p) for p in found[:200])
    return out + ("\n[%d more not shown]" % (len(found) - 200) if len(found) > 200 else "")


def _walk_files(base):
    for root, dirs, files in os.walk(base):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS]   # do not descend into .git, node_modules, ...
        for f in files:
            yield Path(root) / f


@tool("grep",
      "Search file contents with a regular expression. Returns path:line:text. Skips binary files, .git and node_modules.",
      {"pattern": {"type": "string", "description": "Python regular expression"},
       "path": {"type": "string", "description": "File or folder (default: working folder)"},
       "glob": {"type": "string", "description": "Only files whose name matches, e.g. '*.py'"},
       "ignore_case": {"type": "boolean"}},
      ["pattern"], "read")
def grep(a, ctx):
    try:
        rx = re.compile(_arg(a, "pattern", str, required=True), re.I if _arg(a, "ignore_case", bool, False) else 0)
    except re.error as e:
        raise ToolError("bad regular expression: %s" % e)
    base = ctx.resolve(_arg(a, "path", str, ".") or ".")
    name_glob = _arg(a, "glob", str)
    hits, scanned = [], 0
    for f in ([base] if base.is_file() else _walk_files(base)):
        if name_glob and not fnmatch.fnmatch(f.name, name_glob):
            continue
        try:
            if f.stat().st_size > 2_000_000:
                continue
            data = f.read_bytes()
        except OSError:
            continue
        if _is_binary(data):
            continue
        scanned += 1
        for i, line in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
            if rx.search(line):
                hits.append("%s:%d:%s" % (ctx.rel(f), i, line.strip()[:300]))
                if len(hits) >= 200:
                    return "\n".join(hits) + "\n[stopped at 200 matches]"
    return "\n".join(hits) if hits else "no matches (%d files searched)" % scanned


# ----------------------------------------------------------------------------- web_fetch
@tool("web_fetch",
      "Download a web page and return it as plain text (JavaScript-heavy pages are rendered when the Obscura browser is installed).",
      {"url": {"type": "string"}, "max_chars": {"type": "integer", "description": "Cut the text after this many characters (default 20000)"}},
      ["url"], "net")
def web_fetch(a, ctx):
    url = _arg(a, "url", str, required=True)
    if not re.match(r"^https?://", url):
        raise ToolError("url must start with http:// or https://")
    mx = max(_arg(a, "max_chars", int, 20000), 500)
    wt = Path.home() / "bin" / "webtext"
    if os.access(wt, os.X_OK):
        r = subprocess.run([str(wt), url, "-o", "-", "--max-chars", str(mx)], capture_output=True, text=True, timeout=150,
                           env=dict(os.environ, PATH="/opt/homebrew/bin:" + os.environ.get("PATH", "")))
        if r.returncode:
            raise ToolError((r.stderr or "webtext failed").strip()[:500])
        return r.stdout
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 qcode/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read(3_000_000).decode("utf-8", "replace")
    except Exception as e:
        raise ToolError("could not fetch %s: %s" % (url, e))
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"\s+", " ", re.sub(r"(?s)<[^>]+>", " ", raw)).strip()
    return text[:mx]


# ----------------------------------------------------------------------------- skill
@tool("skill",
      "Load the full instructions of one of the available skills (listed in the system prompt) by name, then follow them. "
      "Use it when the user's request matches a skill's description.",
      {"name": {"type": "string", "description": "Skill name exactly as listed"},
       "arguments": {"type": "string", "description": "Optional arguments for the skill (replace $ARGUMENTS in it)"}},
      ["name"], "read")
def skill(a, ctx):
    reg = getattr(ctx, "registry", None)
    name = _arg(a, "name", str, required=True)
    e = reg.skills.get(name) if reg else None
    if e is None or not e.model_invocable:
        names = sorted(k for k, v in (reg.skills.items() if reg else []) if v.model_invocable)
        raise ToolError("no skill named %r. Available: %s" % (name, ", ".join(names) or "none"))
    return reg.skill_text(e, _arg(a, "arguments", str, ""))


# ----------------------------------------------------------------------------- task (sub-agents)
@tool("task",
      "Hand a self-contained job to a sub-agent that works in its own empty conversation and returns only its final answer. "
      "The sub-agent sees nothing of this conversation, so put everything it needs in prompt. Several task calls in one reply run in parallel.",
      {"prompt": {"type": "string", "description": "The complete job description"},
       "agent": {"type": "string", "description": "Which sub-agent (listed in the system prompt); default general"},
       "description": {"type": "string", "description": "3 to 6 words naming the job, shown to the user"}},
      ["prompt"], "read")     # "read": the task itself needs no question; every tool call the sub-agent makes is checked on its own
def task(a, ctx):
    if ctx.spawn is None:
        raise ToolError("sub-agents are not available here")
    return ctx.spawn(_arg(a, "agent", str, "general") or "general", _arg(a, "prompt", str, required=True), _arg(a, "description", str, ""))


# ----------------------------------------------------------------------------- view_image
@tool("view_image",
      "Look at an image file (PNG, JPEG, GIF, WebP ...): a screenshot, a diagram, a photo, a picture you or a tool produced. The picture is shown to you in the next message. "
      "Only for models that can see images.",
      {"path": {"type": "string", "description": "Image file path (absolute, or relative to the working folder)"}},
      ["path"], "read")
def view_image(a, ctx):
    from . import images
    p = ctx.resolve(_arg(a, "path", required=True))
    if not p.is_file():
        raise ToolError("no such file: %s" % ctx.rel(p))
    if not images.is_image(p):
        raise ToolError("%s is not an image file (%s)" % (ctx.rel(p), ", ".join(images.EXTS)))
    if ctx.can_see is not None and ctx.can_see() is False:
        raise ToolError("the current model cannot see images (switch with /model to one that can, or set vision = true in its config)")
    try:
        images.encode(p)                                    # fail now, not on the next request
    except images.ImageError as e:
        raise ToolError(str(e))
    if str(p) not in ctx.pending_images:
        ctx.pending_images.append(str(p))
    return "Loaded %s (%d KB). It is shown to you in the next message." % (ctx.rel(p), p.stat().st_size // 1024)


# ----------------------------------------------------------------------------- exit_plan_mode
@tool("exit_plan_mode",
      "Only in plan mode: present your finished plan to the user for approval. Call it when you have looked around enough and the plan is complete "
      "(the steps, the files to change, how to check it worked). Nothing can be changed until the user approves.",
      {"plan": {"type": "string", "description": "The complete plan, in plain text, as a short numbered list"}},
      ["plan"], "read")
def exit_plan_mode(a, ctx):
    if ctx.present_plan is None:
        raise ToolError("not available here")
    return ctx.present_plan(_arg(a, "plan", str, required=True))


# ----------------------------------------------------------------------------- todo_write
@tool("todo_write",
      "Keep a short checklist for a multi-step task. Send the complete list every time.",
      {"todos": {"type": "array", "items": {"type": "object", "properties": {
          "content": {"type": "string"},
          "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}},
          "required": ["content", "status"]}}},
      ["todos"], "read")
def todo_write(a, ctx):
    todos = a.get("todos")
    if not isinstance(todos, list):
        raise ToolError("todos must be a list")
    clean = []
    for t in todos:
        if not isinstance(t, dict) or not t.get("content"):
            raise ToolError("each todo needs content and status")
        clean.append({"content": str(t["content"]), "status": t.get("status") if t.get("status") in ("pending", "in_progress", "completed") else "pending"})
    ctx.todos = clean
    return "Todo list updated (%d items)." % len(clean)


# ----------------------------------------------------------------------------- previews for permission prompts
def preview(name, a, ctx):
    """Text shown to the user when a tool needs permission."""
    try:
        if name == "bash":
            return "$ " + str(a.get("command", ""))
        if name == "web_fetch":
            return "fetch " + str(a.get("url", ""))
        if name in ("write_file", "edit_file"):
            p = ctx.resolve(a.get("path", ""))
            where = ctx.rel(p) + ("" if str(p).startswith(str(ctx.cwd)) else "   (OUTSIDE the working folder)")
            if name == "edit_file":
                old, new = str(a.get("old_string", "")).splitlines(), str(a.get("new_string", "")).splitlines()
                diff = list(difflib.unified_diff(old, new, "before", "after", lineterm="", n=2))[2:]
                return "edit %s\n%s" % (where, "\n".join(diff) if diff else "(no visible change)")
            new = str(a.get("content", ""))
            if p.exists():
                try:
                    cur = p.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    cur = []
                diff = list(difflib.unified_diff(cur, new.splitlines(), "current", "new", lineterm="", n=1))[2:]
                body = "\n".join(diff[:60]) + ("\n..." if len(diff) > 60 else "")
                return "overwrite %s\n%s" % (where, body or "(same content)")
            head = "\n".join("+ " + ln for ln in new.splitlines()[:25])
            return "create %s (%d bytes)\n%s%s" % (where, len(new.encode("utf-8")), head, "\n..." if new.count("\n") > 25 else "")
    except Exception:
        pass
    return "%s %s" % (name, a)
