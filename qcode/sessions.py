"""Saved sessions: every conversation is appended to a file under ~/.qcode/sessions/ as it happens, so it survives a crash and can be resumed.

One JSON object per line:
  {"t": "meta", ...}            id, created, cwd, model, title (later meta lines update fields)
  {"t": "msg", "m": {...}}      one message (user, assistant, tool); the system prompt is NOT saved (it is rebuilt when you resume)
  {"t": "reset", "msgs": [...]} the whole history was replaced (after /compact)
A half-written last line (crash while writing) is ignored when loading.
"""
import json
import os
import re
import secrets
import time
from pathlib import Path

from . import config as cfgmod


def sessions_dir():
    return cfgmod.CONFIG_DIR / "sessions"


def new_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def title_from(text, n=80):
    line = next((ln.strip() for ln in str(text).splitlines() if ln.strip()), "")
    return re.sub(r"\s+", " ", line)[:n]


class SessionStore:
    """The open file of the current conversation."""

    def __init__(self, path):
        self.path = Path(path)
        self.id = self.path.stem
        self.titled = False

    @classmethod
    def create(cls, cwd, model):
        d = sessions_dir()
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        s = cls(d / (new_id() + ".jsonl"))
        s._write({"t": "meta", "version": 1, "id": s.id, "created": time.time(), "cwd": str(cwd), "model": model})
        return s

    @classmethod
    def attach(cls, path):
        s = cls(path)
        meta, _ = read(path)
        s.titled = bool(meta.get("title"))
        return s

    def _write(self, obj):
        data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)

    def append(self, msg):
        self._write({"t": "msg", "m": msg})

    def reset(self, msgs):
        self._write({"t": "reset", "msgs": msgs})

    def meta(self, **fields):
        if "title" in fields:
            self.titled = True
        self._write(dict({"t": "meta"}, **fields))


def read(path):
    """(meta dict, list of messages) of one session file. Bad or half-written lines are skipped."""
    meta, msgs = {}, []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                t = obj.get("t")
                if t == "meta":
                    meta.update({k: v for k, v in obj.items() if k != "t"})
                elif t == "msg" and isinstance(obj.get("m"), dict):
                    msgs.append(obj["m"])
                elif t == "reset" and isinstance(obj.get("msgs"), list):
                    msgs = [m for m in obj["msgs"] if isinstance(m, dict)]
    except OSError:
        pass
    return meta, msgs


def repair(msgs):
    """Make a loaded history valid for a model: every tool call has a result right after it, and no result is left without its call.
    (A session can end in the middle of a turn: a crash, Ctrl+C, power loss.)"""
    out, i = [], 0
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "tool":
            i += 1                                  # a result with no call before it
            continue
        out.append(m)
        i += 1
        if m.get("role") == "assistant" and m.get("tool_calls"):
            wanted = [tc["id"] for tc in m["tool_calls"]]
            got = {}
            while i < len(msgs) and msgs[i].get("role") == "tool":
                got.setdefault(msgs[i].get("tool_call_id"), msgs[i])
                i += 1
            for tc in m["tool_calls"]:
                out.append(got.get(tc["id"]) or {"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"],
                                                 "content": "(no result: the session was interrupted before this tool finished)"})
    return out


class Info:
    def __init__(self, path, meta, msgs):
        self.path = Path(path)
        self.id = self.path.stem
        self.cwd = meta.get("cwd", "")
        self.model = meta.get("model", "")
        users = [m for m in msgs if m.get("role") == "user"]
        self.title = meta.get("title") or (title_from(users[0].get("content", "")) if users else "") or "(empty)"
        self.turns = len(users)
        self.messages = len(msgs)
        self.updated = self.path.stat().st_mtime if self.path.exists() else 0
        self.created = meta.get("created") or self.updated


def list_sessions(cwd=None, limit=200):
    """Sessions newest first; with cwd only those started in that folder."""
    d = sessions_dir()
    if not d.is_dir():
        return []
    files = sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for p in files[:limit * 3]:
        meta, msgs = read(p)
        if not msgs:
            continue
        if cwd is not None and meta.get("cwd") != str(cwd):
            continue
        out.append(Info(p, meta, msgs))
        if len(out) >= limit:
            break
    return out


def resolve(ref, cwd=None):
    """'latest', a full id or a unique prefix of one -> path. Raises KeyError (no match) or ValueError (several)."""
    d = sessions_dir()
    ref = str(ref).strip()
    if ref == "latest":
        found = list_sessions(cwd, limit=1)
        if not found:
            raise KeyError("no saved session%s" % (" in this folder" if cwd else ""))
        return found[0].path
    if not re.match(r"^[0-9a-f-]+$", ref):
        raise KeyError("%r is not a session id" % ref)
    hits = [p for p in d.glob("*.jsonl") if p.stem.startswith(ref)] if d.is_dir() else []
    if not hits:
        raise KeyError("no session starts with %s" % ref)
    if len(hits) > 1:
        raise ValueError("%d sessions start with %s: type more of the id" % (len(hits), ref))
    return hits[0]


def delete(path):
    Path(path).unlink()


def prune(keep_days):
    """Delete sessions not touched for keep_days days. Returns how many."""
    d = sessions_dir()
    if not keep_days or not d.is_dir():
        return 0
    cutoff, n = time.time() - keep_days * 86400, 0
    for p in d.glob("*.jsonl"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                n += 1
        except OSError:
            pass
    return n


def ago(ts):
    s = max(int(time.time() - ts), 0)
    for unit, size in (("d", 86400), ("h", 3600), ("min", 60)):
        if s >= size:
            return "%d%s ago" % (s // size, unit if unit != "min" else " min")
    return "just now"


def to_markdown(meta, msgs):
    """A readable transcript of a session."""
    out = ["# %s" % (meta.get("title") or "qcode session"), "",
           "- session: %s" % meta.get("id", ""), "- folder: %s" % meta.get("cwd", ""), "- model: %s" % meta.get("model", ""),
           "- started: %s" % time.strftime("%Y-%m-%d %H:%M", time.localtime(meta.get("created", 0))), ""]
    for m in msgs:
        role = m.get("role")
        if role == "user":
            out += ["## You", "", str(m.get("content", "")), ""]
        elif role == "assistant":
            if str(m.get("content", "")).strip():
                out += ["## qcode", "", str(m["content"]), ""]
            for tc in m.get("tool_calls") or []:
                out += ["> tool call: `%s` %s" % (tc["function"]["name"], str(tc["function"]["arguments"])[:300]), ""]
        elif role == "tool":
            body = str(m.get("content", ""))
            out += ["```", body[:1200] + ("\n[... cut ...]" if len(body) > 1200 else ""), "```", ""]
    return "\n".join(out)
