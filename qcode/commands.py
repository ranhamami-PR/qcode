"""Slash commands (the '/' menu). Each command is registered with @command and shown, with its description, in the popup."""
import os
import time
from pathlib import Path

from . import config as cfgmod
from . import sessions
from . import tools as toolmod

REGISTRY = {}


class Command:
    def __init__(self, name, desc, fn, hint="", choices=None, aliases=()):
        self.name, self.desc, self.fn, self.hint, self.choices, self.aliases = name, desc, fn, hint, choices, aliases


def command(name, desc, hint="", choices=None, aliases=()):
    def deco(fn):
        cmd = Command(name, desc, fn, hint, choices, aliases)
        REGISTRY[name] = cmd
        for al in aliases:
            REGISTRY[al] = cmd
        return fn
    return deco


def lookup(name):
    return REGISTRY.get(name.lower())


def primary_commands():
    seen, out = set(), []
    for cmd in REGISTRY.values():
        if id(cmd) not in seen:
            seen.add(id(cmd))
            out.append(cmd)
    return sorted(out, key=lambda c: c.name)


def custom_items(app):
    """Custom commands, skills and MCP prompts: [(name, hint, description)]."""
    agent = getattr(app, "agent", None)
    reg = getattr(agent, "registry", None)
    out = []
    if reg is not None:
        out += [(e.name, e.hint, "%s  [%s]" % (e.desc, e.label)) for e in reg.invocable(reserved=set(REGISTRY))]
    mcp = getattr(agent, "mcp", None)
    if mcp is not None:
        out += [(n, h, "%s  [%s]" % (d, label)) for n, h, d, label, _s, _p in mcp.prompt_items()]
    return out


def slash_matches(text, app):
    """What the popup shows for the text typed so far: list of (insert, display, meta, start_position)."""
    if not text.startswith("/") or "\n" in text:
        return []
    if " " not in text:
        prefix = text[1:].lower()
        items = [(c.name, c.hint, c.desc, c.aliases) for c in primary_commands()] + [(n, h, d, ()) for n, h, d in custom_items(app)]
        starts = [i for i in items if i[0].lower().startswith(prefix) or any(a.startswith(prefix) for a in i[3])]
        contains = [i for i in items if i not in starts and prefix in i[0].lower()]
        return [("/" + n + " ", "/" + n + ((" " + h) if h else ""), d, -len(text)) for n, h, d, _ in starts + contains]
    name, _, arg = text[1:].partition(" ")
    cmd = lookup(name)
    if not cmd or not cmd.choices:
        return []
    out = []
    for ch in cmd.choices(app):
        value, meta = ch if isinstance(ch, tuple) else (ch, "")      # a choice may carry its own description
        if value.lower().startswith(arg.lower()):
            out.append((value, value, meta, -len(arg)))
    return out


def run(app, line):
    """Run '/name args'. Returns False if the name is not a command (so the text can be sent to the model instead)."""
    name, _, arg = line[1:].strip().partition(" ")
    cmd = lookup(name)
    if cmd is None:
        return False
    out = cmd.fn(app, arg.strip())
    if out:
        app.ui.say(out)
    return True


def _models(app):
    return list(app.cfg["models"])


# ------------------------------------------------------------------------------------------------ commands
@command("help", "List the commands and the keys", aliases=("?",))
def c_help(app, arg):
    lines = ["Commands (type / to open this list as a menu):"]
    for c in primary_commands():
        lines.append("  /%-12s %s" % (c.name + (" " + c.hint if c.hint else ""), c.desc))
    lines += ["", "Custom commands and skills from your folders are in the same menu (see /skills). Mention a file as @path to attach its contents.",
              "Keys:  Enter send · Alt+Enter (or Ctrl+J) new line · Shift+Tab change permission mode · Ctrl+C stop · Ctrl+D exit",
              "Type !command to run a shell command yourself. The model asks before it edits files or runs commands unless the mode allows it."]
    return "\n".join(lines)


@command("model", "Show the models, or switch to another one", "[name]", choices=_models)
def c_model(app, arg):
    if not arg:
        lines = ["Models in %s (current marked *):" % app.cfg["_path"]]
        for n, m in app.cfg["models"].items():
            lines.append("  %s %-14s %s via %s  (context %s)%s" % ("*" if n == app.agent.model_name else " ", n, m["model"], m["provider"], m.get("context_tokens", "default"),
                                                                 "  [missing key: %s]" % cfgmod.missing_key(m, app.agent.env) if cfgmod.missing_key(m, app.agent.env) else ""))
        return "\n".join(lines)
    try:
        app.agent.set_model(arg)
    except KeyError:
        return "no model named %r. Defined: %s" % (arg, ", ".join(app.cfg["models"]))
    out = "model is now %s (%s). The conversation continues with it." % (arg, app.agent.mcfg["model"])
    key = cfgmod.missing_key(app.agent.mcfg, app.agent.env)
    if key and not app.agent.ask_for_key():
        out += "\nWARNING: " + cfgmod.missing_key_help(key, app.cfg)
    return out


@command("clear", "Start a new conversation (the old one stays saved: /resume)", aliases=("new",))
def c_clear(app, arg):
    had = app.agent.store is not None
    app.agent.reset()
    app.agent.session_start("clear")
    return "new conversation%s" % ("; the previous one is saved, /resume brings it back" if had else "")


def _session_rows(app, everywhere=False):
    here = str(app.agent.ctx.cwd)
    infos = sessions.list_sessions(None if everywhere else here, limit=40)
    app.last_sessions = infos
    return infos


def _fmt_sessions(infos, here):
    lines = []
    home = str(Path.home())
    for i, s in enumerate(infos, 1):
        where = "" if s.cwd == here else "   [%s]" % s.cwd.replace(home, "~", 1)
        lines.append("  %2d  %-20s %-11s %3d msgs  %-8s %s%s" % (i, s.id, sessions.ago(s.updated), s.messages, (s.model or "?")[:8], s.title[:58], where))
    return lines


def _resume_choices(app):
    return [(s.id, "%s · %s" % (sessions.ago(s.updated), s.title[:60])) for s in sessions.list_sessions(str(app.agent.ctx.cwd), limit=20)]


@command("sessions", "List the saved conversations, or delete one", "[all|delete ID]", choices=lambda app: ["all", "delete"])
def c_sessions(app, arg):
    sub, _, rest = arg.partition(" ")
    if sub == "delete":
        try:
            path = sessions.resolve(rest.strip()) if rest.strip() else None
        except (KeyError, ValueError) as e:
            return str(e.args[0])
        if path is None:
            return "use: /sessions delete ID"
        if app.agent.store and path == app.agent.store.path:
            return "that is the conversation you are in; /clear first, then delete it"
        sessions.delete(path)
        return "deleted %s" % path.stem
    infos = _session_rows(app, everywhere=(sub == "all"))
    if not infos:
        return "no saved conversations%s" % ("" if sub == "all" else " in this folder (/sessions all shows every folder)")
    here = str(app.agent.ctx.cwd)
    return "\n".join(["Saved conversations %s (newest first):" % ("in all folders" if sub == "all" else "in " + here)] + _fmt_sessions(infos, here) +
                     ["Continue one with /resume NUMBER or /resume ID.   /sessions all   /sessions delete ID   /rename NAME   /export"])


@command("resume", "Continue a saved conversation", "[number|id]", choices=_resume_choices)
def c_resume(app, arg):
    if not arg:
        return c_sessions(app, "")
    ref = arg.strip()
    if ref.isdigit() and len(ref) <= 3:                       # a position in the list; longer digit strings are the start of an id (the date)
        rows = getattr(app, "last_sessions", None) or _session_rows(app)
        if not 1 <= int(ref) <= len(rows):
            return "there is no number %s in the list (see /sessions)" % ref
        ref = rows[int(ref) - 1].id
    try:
        meta, msgs = app.agent.resume(ref)
    except (KeyError, ValueError) as e:
        return str(e.args[0])
    return resume_notice(app, meta, msgs)


def resume_notice(app, meta, msgs):
    a = app.agent
    lines = ["Resumed %s: %d messages, started %s, model %s%s" % (
        meta["id"], len(msgs), time.strftime("%Y-%m-%d %H:%M", time.localtime(meta.get("created", 0))), a.model_name,
        "" if meta.get("model") in (None, a.model_name) else " (it was %s, which is not in the config)" % meta.get("model"))]
    if meta.get("cwd") and meta["cwd"] != str(a.ctx.cwd):
        lines.append("Note: it was started in %s; the tools now work in %s." % (meta["cwd"], a.ctx.cwd))
    u, ans = a.last_exchange()
    if u:
        lines.append("  you:   " + sessions.title_from(u, 150))
    if ans:
        lines.append("  qcode: " + sessions.title_from(ans, 150))
    return "\n".join(lines)


@command("rename", "Give this conversation a name (shown in the list of saved ones)", "NAME")
def c_rename(app, arg):
    if not arg:
        return "use: /rename NAME"
    if not app.agent.rename_session(arg):
        return "nothing to rename yet: the conversation is saved once you send the first message"
    return "renamed to: %s" % arg.strip()[:120]


@command("export", "Write this conversation as a readable Markdown file", "[file]")
def c_export(app, arg):
    st = app.agent.store
    if st is None:
        return "nothing to export yet"
    meta, msgs = sessions.read(st.path)
    meta.setdefault("id", st.id)
    target = app.agent.ctx.resolve(arg) if arg else app.agent.ctx.cwd / ("qcode-session-%s.md" % st.id)
    try:
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return "%s already exists: choose another name (/export NAME.md)" % target
    except OSError as e:
        return "cannot write %s: %s" % (target, e)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(sessions.to_markdown(meta, msgs))
    return "wrote %s" % target


@command("compact", "Summarize the conversation to free context", "[what to keep]")
def c_compact(app, arg):
    app.ui.info("asking the model for a summary...")
    return app.agent.compact(arg)


def _skill_names(app):
    reg = app.agent.registry
    return sorted(set(reg.skills) | set(reg.commands))


@command("skills", "List the skills and custom commands that were found, or show one", "[name]", choices=_skill_names)
def c_skills(app, arg):
    reg = app.agent.registry
    if arg:
        e = reg.find(arg)
        if not e:
            return "no skill or command named %r (see /skills)" % arg
        head = ["%s: %s (%s)" % (e.name, e.kind, e.source), "file: %s" % e.path, "description: %s" % e.desc]
        if e.hint:
            head.append("arguments: %s" % e.hint)
        if e.allowed_tools:
            head.append("allowed-tools: %s%s" % (", ".join(e.allowed_tools), "" if e.trusted else "   (ignored: it comes from the project folder)"))
        if e.model:
            head.append("model: %s" % e.model)
        head.append("the model can load it with the skill tool: %s" % ("yes" if e.kind == "skill" and e.model_invocable else "no"))
        return "\n".join(head) + "\n---\n" + "\n".join(e.body.splitlines()[:14])
    lines = []
    for title, table in (("Skills", reg.skills), ("Custom commands", reg.commands)):
        lines.append("%s (%d):" % (title, len(table)))
        for e in sorted(table.values(), key=lambda x: x.name):
            lines.append("  /%-24s %-9s %s" % (e.name, e.source, e.desc[:90]))
    clash = reg.shadowed_builtins(set(REGISTRY))
    if clash:
        lines.append("Hidden because a built-in command has the same name: %s" % ", ".join(clash))
    for p in reg.problems[:8]:
        lines.append("problem: %s" % p)
    lines.append("Type /name [arguments] to run one. /reload reads the folders again. Folders: ~/.qcode, ~/.claude, ./.qcode, ./.claude (skills/ and commands/) plus [skills] dirs in the config.")
    return "\n".join(lines)


def _mcp_choices(app):
    m = app.agent.mcp
    return (["tools", "reload", "restart"] + ["tools " + n for n in m.servers] + ["restart " + n for n in m.servers]
            + ["enable " + n for n, s in m.servers.items() if s.state == "disabled"]
            + ["disable " + n for n, s in m.servers.items() if s.state != "disabled"]
            + ["approve " + s.name for s in m.pending()])


@command("mcp", "MCP servers: status, enable/disable, tools, approve a project server, restart, reload", "[enable|disable|tools|approve|restart|reload] [name]", choices=_mcp_choices)
def c_mcp(app, arg):
    from .mcp import McpError
    m = app.agent.mcp
    sub, _, rest = arg.partition(" ")
    rest = rest.strip()
    try:
        if sub in ("enable", "disable"):
            if not rest:
                return "use: /mcp %s NAME   (or /mcp %s all)" % (sub, sub)
            for n in (list(m.servers) if rest in ("all", "*") else [rest]):
                getattr(m, sub)(n)
            if sub == "enable":
                m.wait_ready()
            return "%sd %s (saved: stays this way next time)" % (sub, rest)
        if sub == "approve":
            m.approve(rest)
            return "approved %s: starting it (the approval is tied to its exact definition; if the file changes you will be asked again)" % rest
        if sub == "restart":
            m.restart(rest or None)
            m.wait_ready()
            return "restarted %s" % (rest or "all servers")
        if sub == "reload":
            m.reload()
            m.wait_ready()
            app.ui.say("read the MCP definitions again")
        elif sub == "tools":
            lines = []
            for pub, (s, t) in sorted(m.tool_map.items()):
                if not rest or s.name == rest:
                    lines.append("  %-44s %s" % (pub, (t.get("description") or "").strip().splitlines()[0][:70] if (t.get("description") or "").strip() else ""))
            return "\n".join(lines) or "no MCP tools%s" % (" for %s" % rest if rest else "")
        elif sub:
            return "use: /mcp   /mcp enable|disable NAME|all   /mcp tools [server]   /mcp approve NAME   /mcp restart [NAME]   /mcp reload"
    except McpError as e:
        return str(e)
    if not m.servers:
        return ("No MCP servers are defined. Add them to ~/.mcp.json (the Claude Code format), ~/.qcode/mcp.json, a project .mcp.json "
                "(needs /mcp approve) or [mcp.servers.NAME] in the qcode config.%s" % ("".join("\nproblem: " + p for p in m.problems[:5])))
    lines = ["MCP servers (%d):" % len(m.servers)]
    for s in m.servers.values():
        kind = s.conf["type"] if s.conf else "?"
        if s.state == "ready":
            detail = "%d tools, %d prompts%s" % (len(s.tools), len(s.prompts), ", resources" if s.resources_ok else "")
        elif s.state == "disabled":
            detail = "off (no memory or tokens used). Turn on: /mcp enable %s" % s.name
        elif s.state == "pending approval":
            detail = "NOT STARTED: runs `%s`, from %s. If you trust it: /mcp approve %s" % (s.describe(), s.origin, s.name)
        else:
            detail = s.error or s.state
        lines.append("  %-14s %-17s %-6s %s" % (s.name, s.state, kind, detail))
        if s.state == "ready" and s.error:
            lines.append("  %-14s warning: %s" % ("", s.error))
    for p in m.problems[:6]:
        lines.append("problem: %s" % p)
    lines.append("Tool names look like mcp__server__tool; every MCP tool asks permission unless [permissions] allow has a pattern such as mcp__server__*. Prompts are commands in the / menu.")
    return "\n".join(lines)


@command("reload", "Read the skill and command folders again")
def c_reload(app, arg):
    app.agent.reload_skills()
    reg = app.agent.registry
    return "found %d skills and %d custom commands%s" % (len(reg.skills), len(reg.commands), ("; %d problems (see /skills)" % len(reg.problems)) if reg.problems else "")


def _wf_choices(app):
    reg = app.agent.workflows
    rows = [(n, (w.description or "workflow")[:70] + ("" if is_wf_approved(w) else "  [needs approval]")) for n, w in sorted(reg.workflows.items())]
    return rows + [("list", "show the workflows"), ("show", "show the steps of one"), ("approve", "approve a project workflow"),
                   ("runs", "recent runs"), ("resume", "continue a stopped run")]


def is_wf_approved(w):
    from .workflows import is_approved
    return is_approved(w)


def _wf_list(app):
    reg = app.agent.workflows
    if not reg.workflows and not reg.problems:
        return ("No workflows yet. A workflow is a TOML file of steps in ~/.qcode/workflows/NAME.toml (see the Workflows section of the README "
                "and qcode/examples/workflows/). Run one with /workflow NAME args.")
    lines = ["Workflows (%d):" % len(reg.workflows)]
    for n, w in sorted(reg.workflows.items()):
        note = "" if is_wf_approved(w) else "   [from the project folder: /workflow show %s, then /workflow approve %s]" % (n, n)
        lines.append("  %-16s %-8s %2d steps  %s%s" % (n, w.source, len(w.steps), (w.description or "")[:70], note))
    lines += ["problem: " + p for p in reg.problems[:8]]
    lines.append("Run one: /workflow NAME args   ·   /workflow show NAME   ·   /workflow runs   ·   qcode -w NAME args (from a script)")
    return "\n".join(lines)


@command("workflow", "Run a saved pipeline of steps (shell commands, model tasks, questions) with branches and retries",
         "[NAME args | list | show NAME | approve NAME | runs | resume RUN]", choices=_wf_choices, aliases=("wf",))
def c_workflow(app, arg):
    from . import workflows as W
    reg = app.agent.workflows
    sub, _, rest = arg.partition(" ")
    rest = rest.strip()
    if not arg or sub == "list":
        return _wf_list(app)
    if sub == "reload":
        reg.scan()
        return "found %d workflows" % len(reg.workflows)
    if sub in ("show", "approve"):
        wf = reg.find(rest)
        if not wf:
            return "no workflow named %r (see /workflow)" % rest
        if sub == "approve":
            if wf.trusted:
                return "%s is yours: it needs no approval" % wf.name
            W.approve(wf)
            return "approved %s (tied to this exact file: if it changes you will be asked again)" % wf.name
        return W.Runner.plan(wf) + ("" if W.is_approved(wf) else "\n[NOT APPROVED: it comes from the project folder. Read the commands above, then /workflow approve %s]" % wf.name)
    if sub == "runs":
        rows = W.list_runs(12)
        if not rows:
            return "no workflow runs yet"
        return "\n".join(["Recent runs (continue a stopped one with /workflow resume ID):"] +
                         ["  %-20s %-16s %-10s %2d steps  %s" % (r["id"], r["workflow"], r["status"], r["steps"], sessions.ago(r["updated"])) for r in rows])
    runner = W.Runner(app.agent, app.ui, interactive=True)
    if sub == "resume":
        try:
            path = W.resolve_run(rest or "latest")
        except (KeyError, ValueError) as e:
            return str(e.args[0])
        start = next((e for e in W.read_run(path) if e.get("t") == "start"), {})
        wf = reg.find(start.get("workflow", ""))
        if not wf:
            return "the workflow %r of that run is not available any more" % start.get("workflow")
        res = runner.run(wf, "", None, resume_path=path)
    else:
        name, args = (rest.partition(" ")[0], rest.partition(" ")[2]) if sub == "run" else (sub, rest)
        wf = reg.find(name)
        if not wf:
            return "no workflow named %r (see /workflow)" % name
        res = runner.run(wf, args)
    if res.status in ("usage", "blocked", "declined"):
        return res.error
    return None


def _hooks_choices(app):
    return [("approve", "approve a project's hooks"), ("reload", "read the hook files again")]


@command("hooks", "Show the hooks (your own commands that run before/after tool calls and more), approve a project's hooks", "[approve|reload]", choices=_hooks_choices)
def c_hooks(app, arg):
    h = app.agent.hooks
    if arg == "reload":
        h.scan()
    elif arg.split(" ")[0] == "approve":
        done = h.approve(arg.partition(" ")[2].strip() or None)
        return ("approved: %s (tied to the file's contents: a change asks again)" % ", ".join(str(s.path) for s in done)) if done else "no hooks are waiting for approval"
    if not h.enabled:
        return "hooks are turned off (hooks enabled = false in the config, or --no-hooks)"
    lines = []
    for s in h.sources:
        if not s.hooks:
            continue
        state = "" if h.is_active(s) else "   NOT RUNNING: from a project folder; read it, then /hooks approve"
        lines.append("%s%s%s" % (s.label, (" (" + str(s.path) + ")") if s.path else "", state))
        for k in s.hooks:
            lines.append("  %-16s %-14s %s" % (k.event, ("matcher " + k.matcher) if k.matcher else "all tools", k.command[:90]))
    lines += ["problem: " + p for p in h.problems[:8]]
    if not lines:
        return ("No hooks. Add [[hooks.PreToolUse]] (or another event) with matcher/command to the qcode config, or a project's .qcode/hooks.toml "
                "(needs /hooks approve). See the Hooks section of the README.")
    return "\n".join(["Hooks (they can never override the safety blocks):"] + lines)


def _agent_names(app):
    return [(n, d.description[:70]) for n, d in sorted(app.agent.agents.agents.items())] + [("reload", "read the agent files again")]


@command("agents", "List the sub-agents the model can start with the task tool, show one, or reload", "[name|reload]", choices=_agent_names, aliases=("list-agent", "list-agents"))
def c_agents(app, arg):
    reg = app.agent.agents
    if arg == "reload":
        reg.scan()
        app.agent.reload_skills()
        return "%d sub-agents" % len(reg.agents)
    if not reg.enabled:
        return "sub-agents are turned off ([agents] enabled = false in the config)"
    if arg:
        d = reg.get(arg)
        if not d:
            return "no sub-agent named %r (see /agents)" % arg
        return "%s  (%s%s)\ntools: %s\nmodel: %s\n%s%s\n\n%s" % (
            d.name, d.source, ", " + str(d.path) if d.path else "", ", ".join(d.tools) if d.tools else "all except task", d.model or "the current model",
            d.description, "\nallowed without asking: " + ", ".join(d.allow) if d.allow else "", d.prompt)
    lines = ["Sub-agents (the model starts them with the task tool; several in one reply run in parallel, max_parallel = %s):" % app.cfg["agents"]["max_parallel"]]
    for n, d in sorted(reg.agents.items()):
        lines.append("  %-14s %-8s %s" % (n, d.source, d.description[:100]))
    lines += ["problem: " + p for p in reg.problems[:8]]
    return "\n".join(lines)


@command("tools", "List the tools the model can use and whether each asks permission")
def c_tools(app, arg):
    lines = ["Tools (permission mode: %s):" % app.agent.perms.mode]
    for t in toolmod.TOOLS.values():
        lines.append("  %-11s %-6s %s" % (t["name"], t["kind"], app.agent.perms.describe(t["name"])))
    return "\n".join(lines)


@command("permissions", "Show or set the permission mode: ask, auto-edit, yolo or plan (read-only)", "[mode]", choices=lambda app: list(cfgmod.PERMISSION_MODES))
def c_permissions(app, arg):
    p = app.agent.perms
    if arg:
        if arg not in cfgmod.PERMISSION_MODES:
            return "mode must be one of: %s" % ", ".join(cfgmod.PERMISSION_MODES)
        p.set_mode(arg)
    return "permission mode: %s\n  allow: %s\n  deny: %s\n  allowed this session: %s" % (
        p.mode, ", ".join(sorted(p.allow)) or "-", ", ".join(sorted(p.deny)) or "-",
        ", ".join(sorted(p.session_tools | {"bash: " + c for c in p.session_cmds})) or "-")


@command("plan", "Plan mode: the model may only look, then presents a plan for you to approve", "[what to plan]")
def c_plan(app, arg):
    p = app.agent.perms
    if arg in ("off", "exit"):
        p.set_mode(p.before_plan if p.before_plan != "plan" else "ask")
        return "plan mode off: mode is %s" % p.mode
    p.set_mode("plan")
    if arg:
        from .main import send
        app.ui.info("plan mode: read-only until you approve a plan")
        send(app, arg)
        return None
    return "plan mode on: the model can only look (read, search, sub-agents) and must present a plan for you to approve. /plan off leaves it."


INIT_NEW = """Study this project and create the file {name} in the working folder: the instructions you would want at the start of every future session here.

How:
1. Look first, with glob, grep and read_file: README, the build and package files (pyproject.toml, package.json, Makefile, Cargo.toml, go.mod ...), the test and lint configuration, CI files, and the main source folders. Open a few central files to understand how the pieces fit.
2. Write {name} with write_file. Keep it short and concrete (about 20 to 60 lines), in this order, leaving out any part you cannot support from the files:
   - What the project is, in one or two sentences.
   - Commands: build, run, lint, the whole test suite, and how to run ONE test.
   - Architecture: the big picture and where things live, only what takes reading several files to learn.
   - Conventions and gotchas that are not obvious (naming, style, generated files, things that must never be edited by hand).
3. Never invent a command or a path you did not see in a file. Do not list every file, and do not repeat what the README already says; point to it instead.
4. When done, say in two or three lines what you wrote."""

INIT_UPDATE = """The file {name} already exists in the working folder: improve it instead of replacing it.

How: read {name}, then look at the project with glob, grep and read_file (README, build and package files, test configuration, CI, the main source folders) and check each statement against what you find.
Fix what is wrong or out of date, add the important commands (build, lint, the test suite, running one test) and the architecture notes that are missing, and shorten what is padding. Keep everything the user clearly wrote for a reason.
Use edit_file for small changes. Never invent a command or a path you did not see in a file. When done, say in two or three lines what you changed."""


@command("init", "Have the model study this folder and write the project instructions file (QCODE.md) that every future session reads", "[file name]")
def c_init(app, arg):
    from .agent import PROJECT_FILES
    a = app.agent
    if a.perms.mode == "plan":
        return "plan mode is read-only: leave it first (/plan off), then run /init"
    if arg and (("/" in arg) or arg.startswith(".") or not arg.endswith(".md")):
        return "give a plain file name ending in .md (for example QCODE.md or CLAUDE.md); it is written in the working folder"
    name = arg or next((n for n in PROJECT_FILES if (a.ctx.cwd / n).is_file()), PROJECT_FILES[0])
    exists = (a.ctx.cwd / name).is_file()
    app.ui.info("%s %s in %s" % ("improving" if exists else "creating", name, a.ctx.cwd))
    status = a.run_turn((INIT_UPDATE if exists else INIT_NEW).format(name=name))
    a.messages[0] = {"role": "system", "content": a.system_prompt()}        # the new file is part of the instructions from now on
    if status == "ok" and (a.ctx.cwd / name).is_file():
        return "%s is in place and is read at the start of every session in this folder (it is also used by Claude Code if it is named CLAUDE.md)." % name
    return None


@command("think", "Turn the model's thinking on or off (Ollama models)", "[off|on|low|medium|high]", choices=lambda app: ["off", "on", "low", "medium", "high"])
def c_think(app, arg):
    m = app.agent.mcfg
    if not arg:
        return "think = %r for %s" % (m.get("think", "(model default)"), app.agent.model_name)
    vals = {"off": False, "on": True, "low": "low", "medium": "medium", "high": "high"}
    if arg not in vals:
        return "use one of: off, on, low, medium, high"
    m["think"] = vals[arg]
    return "think = %r for %s (until you restart; edit the config to keep it)" % (m["think"], app.agent.model_name)


@command("thinking", "Show or hide the model's reasoning text", "[on|off]", choices=lambda app: ["on", "off"])
def c_thinking(app, arg):
    if arg in ("on", "off"):
        app.ui.show_thinking = arg == "on"
    return "showing the model's reasoning: %s" % ("yes" if app.ui.show_thinking else "no")


@command("status", "Show the model, folder, mode and context use")
def c_status(app, arg):
    a, m = app.agent, app.agent.mcfg
    used, limit = a.context_info()
    return ("model:    %s (%s, %s)\nserver:   %s\nfolder:   %s\nmode:     %s\ncontext:  %d / %d tokens (%d%%)\nmessages: %d\nsession:  %s\nconfig:   %s" % (
        a.model_name, m["model"], m["provider"], m["base_url"], a.ctx.cwd, a.perms.mode, used, limit,
        100 * used // max(limit, 1), len(a.messages) - 1,
        a.session_id or ("not saved (--no-session or disabled)" if a.no_session or not app.cfg.get("sessions", {}).get("enabled", True) else "none yet (saved once you send a message)"),
        app.cfg["_path"]))


@command("usage", "Tokens used in this session")
def c_usage(app, arg):
    from . import usage
    u = app.agent.usage_total
    total, per, tin, tout = usage.today()
    lines = ["this session: %s tokens (%s prompt, %s generated; the prompt count repeats the history on every step)" % (
        usage.fmt(u["prompt"] + u["completion"]), usage.fmt(u["prompt"]), usage.fmt(u["completion"])),
        "today: %s tokens (%s prompt, %s generated), resets in %dh" % (usage.fmt(total), usage.fmt(tin), usage.fmt(tout), usage.hours_left())]
    lines += ["  %-14s %s" % (m, usage.fmt(n)) for m, n in sorted(per.items(), key=lambda kv: -kv[1])]
    return "\n".join(lines)


@command("config", "Show where the configuration file is and what it contains")
def c_config(app, arg):
    c = app.cfg
    return ("config file: %s   (edit it, then restart or use /model)\ndefault model: %s\nmax_steps: %s\nui: %s\npermissions: %s\nmodels: %s" % (
        c["_path"], c["default_model"], c["max_steps"], c["ui"], c["permissions"], ", ".join(c["models"])))


@command("exit", "Quit qcode", aliases=("quit", "q"))
def c_exit(app, arg):
    app.running = False
    return ""
