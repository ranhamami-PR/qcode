"""Sub-agents: helpers the main model can hand a job to with the task tool. Each one works in its own empty conversation with its own
instructions and tool list, and only its final answer comes back, so a big search or a side job does not fill the main conversation.

An agent is a NAME.md file (the same format Claude Code uses):

    ---
    name: reviewer                      # optional, defaults to the file name
    description: Reviews a diff for bugs   # tells the main model when to use it
    tools: Read, Grep, Glob             # optional; omitted = every tool except task
    model: gemma4                       # optional name from [models]; anything else is ignored
    allow: Bash(git diff:*)             # optional (qcode only): tool rules that run without asking. Ignored for a project's agents.
    ---
    The instructions for the agent (its system prompt).

Folders: ~/.qcode/agents, ~/.claude/agents (with [agents] claude_compat), the same under the project (.qcode/agents, .claude/agents) and
[agents] dirs. Agents from the project folder cannot grant permissions (allow is ignored) and cannot replace one of your own.
Built in: general (all tools) and explore (read-only search).
"""
import re
from pathlib import Path

from . import config as cfgmod
from . import skills as skillmod

NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

GENERAL_PROMPT = """You are a sub-agent working for another assistant. Do exactly the job in the message you receive, using the tools you have. \
You cannot ask questions: make reasonable assumptions and say which. When you finish, reply with the result only: the facts the caller needs \
(file paths with line numbers, commands run and their outcome, what you changed). The caller sees nothing else you did."""

EXPLORE_PROMPT = """You are a read-only search agent. You can look at files and search them, but you cannot change anything. \
Find what the message asks for: read the relevant files, follow references, and answer with file paths and line numbers plus a short explanation. \
If you cannot find it, say what you searched. Reply with the findings only."""


class AgentDef:
    def __init__(self, name, description, prompt, tools=None, model=None, allow=(), source="builtin", trusted=True, path=None):
        self.name, self.description, self.prompt = name, description, prompt
        self.tools = tools                   # None = all; else a list of qcode tool names / patterns
        self.model, self.allow = model, list(allow)
        self.source, self.trusted, self.path = source, trusted, path


BUILTIN = [
    AgentDef("general", "Does a self-contained job with every tool: research, a multi-file search, a side task, a change.", GENERAL_PROMPT),
    AgentDef("explore", "Read-only search of the code: finds where something is defined or used and how it works. Cannot change anything.",
             EXPLORE_PROMPT, tools=["read_file", "glob", "grep", "web_fetch"]),
]


def map_tools(raw):
    """'Read, Grep, mcp__x__*' -> (['read_file', 'grep', 'mcp__x__*'], [unknown names])"""
    out, unknown = [], []
    for tok in skillmod.split_tools(raw):
        base = tok.split("(")[0]
        if base.lower() in skillmod.TOOL_NAMES:
            out.append(skillmod.TOOL_NAMES[base.lower()])
        elif base.startswith("mcp__") or base in ("read_file", "write_file", "edit_file", "bash", "glob", "grep", "web_fetch", "todo_write", "skill"):
            out.append(base)
        elif base.lower() != "task":      # a sub-agent never gets task unless allowed by depth; not an error
            unknown.append(tok)
    return out, unknown


class Registry:
    def __init__(self, cfg, cwd, home=None):
        self.acfg = cfg.get("agents", {})
        self.models = cfg.get("models", {})
        self.cwd = Path(cwd).resolve()
        self.home = Path(home) if home else Path.home()
        self.agents, self.problems = {}, []
        self.scan()

    @property
    def enabled(self):
        return bool(self.acfg.get("enabled", True))

    def _roots(self):
        roots = []
        if self.acfg.get("claude_compat", True):
            roots.append((self.home / ".claude" / "agents", "user", True))
        roots.append((cfgmod.CONFIG_DIR / "agents", "user", True))
        for d in self.acfg.get("dirs", []) or []:
            roots.append((Path(d).expanduser(), "extra", True))
        if self.acfg.get("claude_compat", True):
            roots.append((self.cwd / ".claude" / "agents", "project", False))
        roots.append((self.cwd / ".qcode" / "agents", "project", False))
        return roots

    def scan(self):
        self.agents, self.problems = {}, []
        if not self.enabled:
            return
        for d in BUILTIN:
            self.agents[d.name] = d
        for root, source, trusted in self._roots():
            if not root.is_dir():
                continue
            for f in sorted(root.glob("*.md")):
                if not f.name.startswith("."):
                    self._add(f, source, trusted)

    def _add(self, path, source, trusted):
        try:
            meta, body = skillmod.parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            self.problems.append("%s: %s" % (path, e))
            return
        name = meta.get("name") or path.stem
        if not NAME_OK.match(name):
            self.problems.append("%s: %r is not a usable agent name (letters, digits, - _)" % (path, name))
            return
        if not body.strip():
            self.problems.append("%s: no instructions" % path)
            return
        if not trusted and name in self.agents and self.agents[name].trusted:
            self.problems.append("%s: a project agent cannot replace %s (%s)" % (path, name, self.agents[name].source))
            return
        tools = None
        if meta.get("tools", "").strip() and meta["tools"].strip() != "*":
            tools, unknown = map_tools(meta["tools"])
            if unknown:
                self.problems.append("%s: tools not known to qcode were dropped: %s" % (path, ", ".join(unknown)))
            if not tools:
                self.problems.append("%s: none of its tools exist in qcode; the agent is not loaded" % path)
                return
        model = meta.get("model") or None
        if model and model not in self.models:
            model = None                      # a Claude alias such as "sonnet": use the current model
        allow = skillmod.split_tools(meta.get("allow", "")) if trusted else []
        self.agents[name] = AgentDef(name, meta.get("description") or skillmod.first_line(body), body.strip(), tools, model, allow, source, trusted, path)

    def get(self, name):
        if name in self.agents:
            return self.agents[name]
        low = str(name).lower()
        return next((d for k, d in self.agents.items() if k.lower() == low), None)

    def prompt_section(self, max_depth_left=True):
        if not self.enabled or not max_depth_left:
            return ""
        lines = ["", "Sub-agents. The task tool hands a self-contained job to a helper that works in its own empty conversation and returns only its "
                     "final answer. Use it for broad searches, side investigations and independent jobs, so the details stay out of this conversation. "
                     "Describe the job completely in prompt: the helper sees nothing of this conversation. Several task calls in the same reply run "
                     "in parallel, so issue independent jobs together. Do not use it for a one-step lookup you can do yourself."]
        lines += ["- %s: %s" % (d.name, d.description[:200]) for d in sorted(self.agents.values(), key=lambda d: d.name)]
        return "\n".join(lines) + "\n"
