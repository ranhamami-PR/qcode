"""qcode entry point: interactive terminal agent, or a single prompt with -p."""
import argparse
import os
import sys
from pathlib import Path

from . import __version__ as VERSION, build, commands
from . import config as cfgmod
from . import sessions
from . import skills as skillmod
from . import tools as toolmod
from . import usage
from . import workflows as wfmod
from .agent import Agent
from .ui import UI


class App:
    def __init__(self, cfg, env, ui, cwd, model=None):
        self.cfg, self.env, self.ui = cfg, env, ui
        self.agent = Agent(cfg, env, ui, cwd, model)
        self.running = True


def read_line_basic(app):
    """Fallback prompt without prompt_toolkit (no popup menu)."""
    try:
        import readline  # noqa: F401  (gives line editing and history to input())
    except ImportError:
        pass
    return input("› ")


def shell_escape(app, cmd):
    """!command : run a shell command yourself, no model involved."""
    try:
        out = toolmod.bash({"command": cmd}, app.agent.ctx)
    except KeyboardInterrupt:
        out = "(interrupted)"
    app.ui.say(out)


def start_hooks(app, a=None):
    """--no-hooks switches them off; otherwise run the SessionStart hooks."""
    if (a is not None and a.no_hooks) or getattr(app, "no_hooks", False):
        app.agent.hooks.enabled = False
        app.agent.hooks.scan()
    app.agent.session_start("resume" if app.agent.store is not None and len(app.agent.messages) > 1 else "startup")


BOX_ROWS = 7        # rows the box needs below its first line: input line, one spare line (prompt_toolkit keeps it), rule, 3 status lines, mode line


def cursor_row():
    """The terminal's cursor row (1 = top), asked with the standard 'report cursor position' query; None if the terminal does not answer."""
    import select
    import termios
    import tty
    try:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
    except (termios.error, OSError, ValueError):
        return None
    try:
        tty.setcbreak(fd)
        sys.stdout.write("\x1b[6n")
        sys.stdout.flush()
        buf = ""
        while "R" not in buf:
            if not select.select([fd], [], [], 0.4)[0]:
                return None
            buf += os.read(fd, 32).decode("ascii", "ignore")
        row = buf.split("[")[-1].split(";")[0]
        return int(row) if row.isdigit() else None
    except (OSError, ValueError):
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def pad_to_bottom(ui):
    """Move the cursor down so the input box ends at the bottom row of the window, like Claude Code: the conversation stays above it.
    (prompt_toolkit stretches its box to the bottom of the window, so without this the status lines would sit far below the input.)"""
    import shutil
    if not (sys.stdout.isatty() and sys.stdin.isatty() and getattr(ui, "interactive", False)):
        return
    row = cursor_row()
    rows = shutil.get_terminal_size((100, 24)).lines
    n = rows - BOX_ROWS - row if row else 0
    if n > 0:
        sys.stdout.write("\n" * n)
        sys.stdout.flush()


def interactive(app):
    ui, cfg = app.ui, app.cfg
    m = app.agent.mcfg
    ui.say(ui.c("1", "qcode %s" % build()) + "  ·  model " + ui.c("36", app.agent.model_name) +
           " (%s via %s)  ·  folder %s" % (m["model"], m["provider"], usage.short_path(app.agent.ctx.cwd)))
    ui.say(ui.c("2", "Type / for commands, !cmd for a shell command, Alt+Enter for a new line, Ctrl+D to exit. Config: %s" % cfg["_path"]))
    if getattr(app, "notice", None):
        ui.say(app.notice)
    session = None
    app.agent.start_mcp()
    start_hooks(app)
    try:
        from .ui import make_session
        session = make_session(app)
    except ImportError:
        ui.warn("prompt_toolkit is not installed: using a plain prompt without the '/' menu "
                "(install it with: pip install prompt_toolkit)")
    while app.running:
        try:
            if session:
                pad_to_bottom(ui)
                from prompt_toolkit.formatted_text import FormattedText
                line = session.prompt(getattr(session, "qcode_message", None) or FormattedText([("class:prompt", "› ")]))
            else:
                line = read_line_basic(app)
        except KeyboardInterrupt:
            continue
        except EOFError:
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            first = line[1:].split(None, 1)[0] if len(line) > 1 else ""
            if not first:
                commands.run(app, "/help")
                continue
            if "/" not in first:   # '/etc/hosts is odd' contains a slash in the first word: that is text, not a command
                if commands.lookup(first):
                    commands.run(app, line)
                    continue
                entry = app.agent.registry.find(first)
                if entry and entry.user_invocable:
                    app.agent.run_entry(entry, line[1 + len(first):].strip())
                elif app.agent.mcp.find_prompt(first):
                    run_mcp_prompt(app, app.agent.mcp.find_prompt(first), line[1 + len(first):].strip())
                else:
                    ui.warn("unknown command /%s. Type / to see the list." % first)
                continue
        if line.startswith("!"):
            shell_escape(app, line[1:].strip())
            continue
        send(app, line)
    ui.say(ui.c("2", "bye"))


def run_mcp_prompt(app, item, args):
    """/mcp__server__prompt args : fetch the prompt from the MCP server and send it as the user's message."""
    from .mcp import McpError
    try:
        text = app.agent.mcp.run_prompt(item, args)
    except McpError as e:
        app.ui.error("MCP prompt %s: %s" % (item[0], e))
        return
    app.ui.info("prompt from the MCP server %s" % item[4].name)
    send(app, text)


def send(app, line, extra_images=()):
    """A normal message: files mentioned as @path are attached; pictures (@photo.png, a dropped path, --image) are sent to a model that can see."""
    from . import images
    line, pics, problems = images.extract(line, app.agent.ctx)
    for p in problems:
        app.ui.warn("image skipped: " + p)
    for p in extra_images:
        if p not in pics:
            pics.append(p)
    line, attached = skillmod.attach_file_refs(line, app.agent.ctx)
    for a in attached:
        app.ui.info("attached %s" % a)
    for p in pics:
        app.ui.info("image %s" % Path(p).name)
    app.agent.run_turn(line, images=pics or None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qcode", description="Terminal coding agent for any model (Ollama, OpenAI-compatible APIs).")
    ap.add_argument("-p", "--print", dest="prompt", metavar="PROMPT",
                    help="run one prompt, print the answer and exit ('-' reads the prompt from stdin)")
    ap.add_argument("--stdin", action="store_true",
                    help="with -p: put the text piped into qcode in front of the prompt (cat file | qcode --stdin -p 'summarize')")
    ap.add_argument("-m", "--model", help="which [models.NAME] from the config to use")
    ap.add_argument("--config", help="config file (default %s)" % cfgmod.DEFAULT_PATH)
    ap.add_argument("--cwd", help="working folder (default: the current folder)")
    ap.add_argument("--mode", choices=cfgmod.PERMISSION_MODES, help="permission mode (overrides the config)")
    ap.add_argument("--yolo", action="store_true", help="same as --mode yolo")
    ap.add_argument("--list-models", action="store_true", help="show the models in the config and exit")
    ap.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the latest saved conversation of this folder")
    ap.add_argument("-r", "--resume", nargs="?", const="pick", metavar="ID",
                    help="continue a saved conversation: give its id (or the start of it), or nothing to pick from a list")
    ap.add_argument("-i", "--image", action="append", default=[], metavar="FILE", help="with -p: send this picture too (repeatable; the model must be able to see images)")
    ap.add_argument("--no-hooks", action="store_true", help="do not run any hooks")
    ap.add_argument("--no-session", action="store_true", help="do not save this conversation")
    ap.add_argument("--list-sessions", action="store_true", help="show the saved conversations of this folder and exit")
    ap.add_argument("-w", "--workflow", nargs="+", metavar="NAME [ARG...]",
                    help="run a workflow (a pipeline of steps run by code) with these arguments; exit code 0 = it succeeded, 1 = it failed")
    ap.add_argument("--yes", action="store_true", help="with -w: do not ask before running (needed when there is no terminal)")
    ap.add_argument("--var", action="append", default=[], metavar="NAME=VALUE", help="with -w: change one of the workflow's vars")
    ap.add_argument("--resume-run", metavar="RUN", help="continue a workflow run that stopped (its id, or 'latest')")
    ap.add_argument("--list-workflows", action="store_true", help="show the workflows found and exit")
    ap.add_argument("--serve", action="store_true", help="run as an MCP server other agents can call (tool ask_agent); stdio unless --http is given")
    ap.add_argument("--http", type=int, metavar="PORT", help="with --serve: listen for streamable HTTP on this port instead of stdio")
    ap.add_argument("--host", default="127.0.0.1", help="with --serve --http: address to listen on (default 127.0.0.1; anything else needs --token-env)")
    ap.add_argument("--token-env", metavar="NAME", help="with --serve --http: clients must send 'Authorization: Bearer $NAME'")
    ap.add_argument("--version", action="store_true")
    a = ap.parse_args(argv)
    if a.version:
        print("qcode " + build())
        return 0
    try:
        cfg = cfgmod.load(a.config)
    except cfgmod.ConfigError as e:
        print("qcode: configuration error: %s" % e, file=sys.stderr)
        return 2
    if cfg["_created"]:
        print("qcode: created the default configuration %s (edit it to choose your model)" % cfg["_path"], file=sys.stderr)
    if a.list_models:
        for n, m in cfg["models"].items():
            print("%s%-14s %-28s %s  %s" % ("*" if n == cfg["default_model"] else " ", n, m["model"], m["provider"], m["base_url"]))
        return 0
    if a.model and a.model not in cfg["models"]:
        print("qcode: no model %r in %s (defined: %s)" % (a.model, cfg["_path"], ", ".join(cfg["models"])), file=sys.stderr)
        return 2
    if a.yolo:
        cfg["permissions"]["mode"] = "yolo"
    elif a.mode:
        cfg["permissions"]["mode"] = a.mode
    cwd = Path(a.cwd).expanduser() if a.cwd else Path.cwd()
    if not cwd.is_dir():
        print("qcode: %s is not a folder" % cwd, file=sys.stderr)
        return 2
    env = cfgmod.load_env(cfg)
    if a.serve:
        from . import serve
        return serve.run(a, cfg, env, cwd)
    scfg = cfg.get("sessions", {})
    removed = sessions.prune(int(scfg.get("keep_days", 0))) if scfg.get("enabled", True) else 0
    wfmod.prune_runs(int(scfg.get("keep_days", 0)))
    if a.list_sessions:
        infos = sessions.list_sessions(str(cwd.resolve()), limit=40)
        print("\n".join(commands._fmt_sessions(infos, str(cwd.resolve()))) if infos else "no saved conversations in %s" % cwd.resolve())
        return 0
    if a.list_workflows:
        reg = wfmod.Registry(cfg, cwd)
        for n, w in sorted(reg.workflows.items()):
            print("%-16s %-8s %2d steps  %s%s" % (n, w.source, len(w.steps), w.description[:70], "" if wfmod.is_approved(w) else "   [needs approval]"))
        for p in reg.problems:
            print("problem:", p, file=sys.stderr)
        return 0
    if a.workflow or a.resume_run:
        if a.prompt is not None:
            print("qcode: use either -p or -w, not both", file=sys.stderr)
            return 2
        return run_workflow_cli(a, cfg, env, cwd)

    if a.prompt is not None:
        prompt = sys.stdin.read() if a.prompt == "-" else a.prompt
        if a.stdin and a.prompt != "-":   # opt-in only: reading stdin blocks forever when it is an open pipe with no data
            piped = sys.stdin.read()
            if piped.strip():
                prompt = piped.rstrip("\n") + "\n\n" + prompt
        ui = UI(interactive=False, show_thinking=False, tool_lines=cfg["ui"]["tool_output_lines"], chatter_to_err=True)
        app = App(cfg, env, ui, cwd, a.model)
        code = apply_session_flags(app, a, interactive_mode=False)
        if code:
            return code
        app.agent.start_mcp()
        start_hooks(app, a)
        first = prompt[1:].split(None, 1)[0] if prompt.startswith("/") and len(prompt) > 1 else ""
        entry = app.agent.registry.find(first) if first and "/" not in first else None
        if entry and entry.user_invocable:      # qcode -p "/mycommand some arguments"
            app.agent.run_entry(entry, prompt[1 + len(first):].strip())
            return 0
        if first.startswith("mcp__"):
            app.agent.mcp.wait_ready()
            item = app.agent.mcp.find_prompt(first)
            if item:
                run_mcp_prompt(app, item, prompt[1 + len(first):].strip())
                return 0
        pics = []
        for f in a.image:
            p = (cwd / Path(f).expanduser()).resolve() if not Path(f).expanduser().is_absolute() else Path(f).expanduser().resolve()
            if not p.is_file():
                print("qcode: no such image: %s" % f, file=sys.stderr)
                return 2
            pics.append(str(p))
        send(app, prompt, pics)
        return 0

    ui = UI(interactive=True, show_thinking=cfg["ui"]["show_thinking"], tool_lines=cfg["ui"]["tool_output_lines"])
    app = App(cfg, env, ui, cwd, a.model)
    if removed:
        ui.info("removed %d saved conversation%s older than %d days (keep_days in the config)" % (removed, "" if removed == 1 else "s", scfg["keep_days"]))
    code = apply_session_flags(app, a, interactive_mode=True)
    if code:
        return code
    app.no_hooks = a.no_hooks
    interactive(app)
    return 0


def run_workflow_cli(a, cfg, env, cwd):
    """qcode -w NAME args : run a workflow. Progress goes to stderr, the last step's output to stdout; exit code 0 / 1 / 2 / 130."""
    tty = sys.stdin.isatty() and sys.stderr.isatty()
    ui = UI(interactive=tty, show_thinking=False, tool_lines=cfg["ui"]["tool_output_lines"], out=sys.stderr, err=sys.stderr, chatter_to_err=True)
    app = App(cfg, env, ui, cwd, a.model)
    app.agent.start_mcp()
    start_hooks(app, a)
    overrides = {}
    for item in a.var:
        k, sep, v = item.partition("=")
        if not sep:
            print("qcode: --var needs NAME=VALUE (got %r)" % item, file=sys.stderr)
            return 2
        overrides[k] = v
    resume_path = None
    if a.resume_run:
        try:
            resume_path = wfmod.resolve_run(a.resume_run)
        except (KeyError, ValueError) as e:
            print("qcode: %s" % e.args[0], file=sys.stderr)
            return 2
        name = next((e for e in wfmod.read_run(resume_path) if e.get("t") == "start"), {}).get("workflow", "")
        args = []
    else:
        name, args = a.workflow[0], a.workflow[1:]
    reg = app.agent.workflows
    for p in reg.problems:
        print("qcode: workflow problem: %s" % p, file=sys.stderr)
    wf = reg.find(name)
    if wf is None:
        print("qcode: no workflow named %r (qcode --list-workflows shows them)" % name, file=sys.stderr)
        return 2
    res = wfmod.Runner(app.agent, ui, interactive=tty, assume_yes=a.yes).run(wf, args, overrides, resume_path)
    if res.status in ("usage", "blocked", "declined"):
        print("qcode: %s" % res.error, file=sys.stderr)
    elif res.output.strip():
        print(res.output.rstrip("\n"))
    return res.code


def apply_session_flags(app, a, interactive_mode):
    """--no-session, -c and -r. Returns an exit code when qcode should stop, else 0."""
    ag, ui = app.agent, app.ui
    if a.no_session:
        ag.no_session = True
    ref = None
    if a.cont:
        ref = "latest"
    elif a.resume == "pick":
        if not interactive_mode:
            ui.error("with -p give the id: qcode -r ID -p \"...\" (see qcode --list-sessions), or use -c for the latest")
            return 2
        ref = pick_session(app)
    elif a.resume:
        ref = a.resume
    if not ref:
        return 0
    try:
        meta, msgs = ag.resume(ref)
    except KeyError as e:
        if ref == "latest":
            ui.info("no saved conversation in this folder yet: starting a new one")
            return 0
        ui.error(str(e.args[0]))
        return 2
    except ValueError as e:
        ui.error(str(e.args[0]))
        return 2
    notice = commands.resume_notice(app, meta, msgs)
    if interactive_mode:
        app.notice = notice          # shown under the banner
    else:
        ui.say(notice)
    return 0


def pick_session(app):
    infos = sessions.list_sessions(str(app.agent.ctx.cwd), limit=15)
    if not infos:
        app.ui.info("no saved conversations in this folder yet: starting a new one")
        return None
    app.ui.say("Saved conversations in %s (newest first):" % app.agent.ctx.cwd)
    app.ui.say("\n".join(commands._fmt_sessions(infos, str(app.agent.ctx.cwd))))
    try:
        ans = input("Resume which? number or id (Enter = the newest, n = start a new one): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if ans.lower() in ("n", "new", "q"):
        return None
    if not ans:
        return infos[0].id
    if ans.isdigit() and 1 <= int(ans) <= len(infos):
        return infos[int(ans) - 1].id
    return ans
