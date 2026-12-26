"""Hooks: your own commands that run at fixed points of the agent's work, so you can enforce rules and react without trusting the model.

Events: PreToolUse (before a tool runs: block it, approve it without asking, or force a question), PostToolUse (after it ran: add feedback),
UserPromptSubmit (before your message is sent: block it or add context), Stop / SubagentStop (the model or a sub-agent is about to finish:
make it continue), SessionStart (add context), PreCompact, Notification (a permission question is shown: e.g. send a desktop notification).

A hook is a shell command. It gets a JSON description of the event on stdin (the same fields Claude Code sends, so Claude hooks work) and answers with
  exit 0   fine; stdout may be JSON ({"decision": "block", "reason": "..."}, {"hookSpecificOutput": {"permissionDecision": "allow|deny|ask", ...}},
           {"additionalContext": "..."}), or, for UserPromptSubmit / SessionStart, plain text that becomes extra context
  exit 2   block: stderr is shown to the model (PreToolUse: the call is not made; PostToolUse: feedback; UserPromptSubmit: the message is dropped; Stop: keep working)
  other    a failing hook: a warning, the work goes on
Hooks can never override the built-in safety blocks (sudo, rm -rf /, secret files ...).

Where they come from: [[hooks.EVENT]] tables in the qcode config (your own: trusted); with [hooks] claude_compat = true also ~/.claude/settings.json;
and a project's .qcode/hooks.toml (or .claude/settings.json) which runs only after you approve it (/hooks approve), because it would otherwise run commands on
every tool call of a downloaded repository.
"""
import hashlib
import json
import os
import re
import signal
import subprocess
import tomllib
from pathlib import Path

from . import config as cfgmod
from . import tools as toolmod

EVENTS = ("PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop", "SubagentStop", "SessionStart", "PreCompact", "Notification")
CLAUDE_NAME = {"read_file": "Read", "write_file": "Write", "edit_file": "Edit", "bash": "Bash", "glob": "Glob", "grep": "Grep",
               "web_fetch": "WebFetch", "todo_write": "TodoWrite", "skill": "Skill", "task": "Task"}
PLAIN_TEXT_IS_CONTEXT = ("UserPromptSubmit", "SessionStart")


def approved_file():
    return cfgmod.CONFIG_DIR / "hooks_approved.json"


class Hook:
    def __init__(self, event, matcher, command, timeout, source, trusted):
        self.event, self.matcher, self.command, self.timeout, self.source, self.trusted = event, matcher or "", command, timeout, source, trusted
        self._rx = re.compile(self.matcher) if self.matcher and self.matcher != "*" else None

    def matches(self, tool):
        if self._rx is None or tool is None:
            return True
        return bool(self._rx.fullmatch(tool) or self._rx.fullmatch(CLAUDE_NAME.get(tool, tool)))


class Source:
    """One file (or the config) that defines hooks."""

    def __init__(self, label, path, trusted, hooks, digest=""):
        self.label, self.path, self.trusted, self.hooks, self.digest = label, path, trusted, hooks, digest


class HookResult:
    def __init__(self):
        self.block, self.reason, self.decision, self.context = False, "", None, ""
        self.warnings = []

    def merge(self, other):
        if other.block and not self.block:
            self.block, self.reason = True, other.reason
        order = {"deny": 3, "ask": 2, "allow": 1, None: 0}
        if order[other.decision] > order[self.decision]:
            self.decision = other.decision
            if other.decision == "deny" and not self.block:
                self.block, self.reason = True, other.reason
        self.context = (self.context + "\n" + other.context).strip() if other.context else self.context
        self.warnings += other.warnings


def _entries_from_toml_like(data, default_timeout, problems, label):
    """{"PreToolUse": [{"matcher": ..., "command": ..., "timeout": ...}]} -> [(event, matcher, command, timeout)]"""
    out = []
    for event, items in data.items():
        if event in ("enabled", "claude_compat", "timeout"):
            continue
        if event not in EVENTS:
            problems.append("%s: unknown hook event %r (known: %s)" % (label, event, ", ".join(EVENTS)))
            continue
        if not isinstance(items, list):
            problems.append("%s: [[hooks.%s]] must be a list of tables" % (label, event))
            continue
        for it in items:
            if not isinstance(it, dict) or not isinstance(it.get("command"), str) or not it["command"].strip():
                problems.append("%s: a %s hook needs command = \"...\"" % (label, event))
                continue
            t = it.get("timeout", default_timeout)
            if not isinstance(t, (int, float)) or not 1 <= t <= 600:
                problems.append("%s: timeout must be 1 to 600 seconds" % label)
                continue
            m = it.get("matcher", "")
            try:
                re.compile(m)
            except (re.error, TypeError):
                problems.append("%s: the matcher %r is not a valid regex" % (label, m))
                continue
            out.append((event, m, it["command"], t))
    return out


def _entries_from_claude_json(data, default_timeout, problems, label):
    out = []
    hooks = data.get("hooks") if isinstance(data, dict) else None
    if not isinstance(hooks, dict):
        return out
    for event, groups in hooks.items():
        if event not in EVENTS:
            continue                                         # a Claude event qcode does not have: not an error
        for g in groups if isinstance(groups, list) else []:
            m = g.get("matcher", "") if isinstance(g, dict) else ""
            for h in (g.get("hooks", []) if isinstance(g, dict) else []):
                if isinstance(h, dict) and h.get("type", "command") == "command" and isinstance(h.get("command"), str):
                    try:
                        re.compile(m)
                    except re.error:
                        problems.append("%s: the matcher %r is not a valid regex" % (label, m))
                        continue
                    out.append((event, m, h["command"], h.get("timeout", default_timeout)))
    return out


class HookManager:
    def __init__(self, cfg, cwd, home=None):
        self.hcfg = cfg.get("hooks", {})
        self.cwd = Path(cwd).resolve()
        self.home = Path(home) if home else Path.home()
        self.enabled = bool(self.hcfg.get("enabled", True))
        self.default_timeout = self.hcfg.get("timeout", 30)
        self.sources, self.problems = [], []
        self.session_id = ""
        self.scan()

    # ------------------------------------------------------------------ loading
    def scan(self):
        self.sources, self.problems = [], []
        if not self.enabled:
            return
        t = self.default_timeout
        entries = _entries_from_toml_like(self.hcfg, t, self.problems, "the qcode config")
        self.sources.append(Source("config", None, True, [Hook(e, m, c, tt, "config", True) for e, m, c, tt in entries]))
        compat = self.hcfg.get("claude_compat", False)
        files = [(self.cwd / ".qcode" / "hooks.toml", "project", False, "toml")]
        if compat:
            files = [(self.home / ".claude" / "settings.json", "claude", True, "json"),
                     (self.cwd / ".claude" / "settings.json", "project", False, "json")] + files
        for path, label, trusted, kind in files:
            if not path.is_file():
                continue
            try:
                raw = path.read_bytes()
                data = tomllib.loads(raw.decode("utf-8")) if kind == "toml" else json.loads(raw.decode("utf-8"))
            except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
                self.problems.append("%s: %s" % (path, e))
                continue
            probs = []
            ents = (_entries_from_toml_like if kind == "toml" else _entries_from_claude_json)(data, t, probs, str(path))
            self.problems += probs
            self.sources.append(Source(label, path, trusted, [Hook(e, m, c, tt, label, trusted) for e, m, c, tt in ents], hashlib.sha256(raw).hexdigest()[:16]))

    def _approved(self):
        try:
            return json.loads(approved_file().read_text())
        except (OSError, ValueError):
            return {}

    def is_active(self, src):
        return src.trusted or (src.path is not None and self._approved().get(str(src.path)) == src.digest)

    def pending(self):
        return [s for s in self.sources if s.hooks and not self.is_active(s)]

    def approve(self, which=None):
        done = []
        data = self._approved()
        for s in self.pending():
            if which in (None, "all", str(s.path), s.label):
                data[str(s.path)] = s.digest
                done.append(s)
        if done:
            cfgmod.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            approved_file().write_text(json.dumps(data, indent=2))
        return done

    def hooks_for(self, event, tool=None):
        return [h for s in self.sources if self.is_active(s) for h in s.hooks if h.event == event and h.matches(tool)]

    def any(self, event):
        return bool(self.hooks_for(event))

    # ------------------------------------------------------------------ running
    def payload(self, event, **fields):
        data = {"hook_event_name": event, "session_id": self.session_id, "cwd": str(self.cwd)}
        tool = fields.pop("tool", None)
        if tool:
            data["tool_name"] = CLAUDE_NAME.get(tool, tool)
            data["qcode_tool_name"] = tool
            ti = dict(fields.pop("tool_input", {}) or {})
            if "path" in ti and "file_path" not in ti:
                ti["file_path"] = ti["path"]                  # the Claude name, so hooks written for Claude Code work
            data["tool_input"] = ti
        data.update(fields)
        return data

    def run(self, event, tool=None, **fields):
        """Run every active hook of the event whose matcher fits the tool. Returns a HookResult."""
        res = HookResult()
        if not self.enabled:
            return res
        payload = self.payload(event, tool=tool, **fields)
        for h in self.hooks_for(event, tool):
            r = self._exec(h, payload)
            res.merge(r)
            if r.block:
                break
        return res

    def _exec(self, h, payload):
        r = HookResult()
        env = toolmod._clean_env()
        env.update({"QCODE_PROJECT_DIR": str(self.cwd), "CLAUDE_PROJECT_DIR": str(self.cwd), "QCODE_HOOK_EVENT": h.event})
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + env.get("PATH", "/usr/bin:/bin")
        try:
            p = subprocess.Popen(["/bin/bash", "-c", h.command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 cwd=str(self.cwd), env=env, start_new_session=True, text=True, errors="replace")
        except OSError as e:
            r.warnings.append("hook %s could not start: %s" % (h.command[:60], e))
            return r
        try:
            out, err = p.communicate(json.dumps(payload), timeout=h.timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            p.communicate()
            r.warnings.append("hook %s timed out after %ss (ignored)" % (h.command[:60], h.timeout))
            return r
        except BaseException:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                pass
            raise
        out, err = (out or "").strip(), (err or "").strip()
        if p.returncode == 2:
            r.block, r.reason = True, err or out or "blocked by a hook"
            return r
        if p.returncode != 0:
            first = (err or out).splitlines()[0][:160] if (err or out) else ""
            r.warnings.append("hook %s failed (exit %d)%s: the work goes on" % (h.command[:60], p.returncode, (": " + first) if first else ""))
            return r
        if out.startswith("{"):
            try:
                self._read_json(json.loads(out), r)
                return r
            except ValueError:
                pass
        if out and h.event in PLAIN_TEXT_IS_CONTEXT:
            r.context = out
        return r

    @staticmethod
    def _read_json(j, r):
        if not isinstance(j, dict):
            return
        if j.get("continue") is False:
            r.block, r.reason = True, str(j.get("stopReason") or j.get("reason") or "stopped by a hook")
        d = j.get("decision")
        if d == "block":
            r.block, r.reason = True, str(j.get("reason") or "blocked by a hook")
        elif d == "approve":
            r.decision = "allow"
        spec = j.get("hookSpecificOutput")
        if isinstance(spec, dict):
            pd = spec.get("permissionDecision")
            if pd in ("allow", "deny", "ask"):
                r.decision = pd
                if pd == "deny":
                    r.block, r.reason = True, str(spec.get("permissionDecisionReason") or "denied by a hook")
            if spec.get("additionalContext"):
                r.context = str(spec["additionalContext"])
        if j.get("additionalContext"):
            r.context = str(j["additionalContext"])
        if j.get("systemMessage"):
            r.warnings.append(str(j["systemMessage"]))
