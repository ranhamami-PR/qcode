"""Terminal output and input: streaming text, tool lines, permission prompts, and the interactive prompt with the '/' menu."""
import json
import os
import shutil
import sys
import threading
import time

DIM, BOLD, RED, GREEN, YELLOW, CYAN = "2", "1", "31", "32", "33", "36"


class UI:
    def __init__(self, interactive=True, show_thinking=False, tool_lines=12, color=None, out=None, err=None, chatter_to_err=False):
        self.interactive = interactive
        self.show_thinking = show_thinking
        self.tool_lines = tool_lines
        self.out = out or sys.stdout
        self.err = err or sys.stderr
        self.chat = self.err if chatter_to_err else self.out   # tool lines and notices go here
        self.color = (self.out.isatty() and "NO_COLOR" not in os.environ) if color is None else color
        self._bol = True            # is the cursor at the start of a line on self.out?
        self._waiting = False
        self._wait_thread = None
        self._thinking_open = False
        self.lock = threading.RLock()   # sub-agents print from other threads

    # ------------------------------------------------------------------ helpers
    def c(self, code, s):
        return "\x1b[%sm%s\x1b[0m" % (code, s) if self.color else s

    def _line(self, s, stream=None):
        stream = stream or self.chat
        with self.lock:
            if stream is self.out and not self._bol:
                self.out.write("\n")
            stream.write(s + "\n")
            stream.flush()
            if stream is self.out:
                self._bol = True

    # ------------------------------------------------------------------ streaming answer
    def text(self, s):
        if self._thinking_open:
            self.out.write("\n")
            self._thinking_open = False
        self.out.write(s)
        self.out.flush()
        self._bol = s.endswith("\n")

    def end_text(self):
        if not self._bol:
            self.out.write("\n")
            self.out.flush()
            self._bol = True

    def thinking(self, s):
        if not self.show_thinking:
            return
        self._thinking_open = True
        self.chat.write(self.c(DIM, s))
        self.chat.flush()
        if self.chat is self.out:
            self._bol = s.endswith("\n")

    def wait_start(self):
        """Show a hint while waiting for the first token (a cold 36 GB model can take a minute to load)."""
        if not self.interactive or self._waiting:
            return
        self._waiting = True
        self._wait_t0 = time.time()

        def spin():
            frames = "|/-\\"
            i = 0
            while self._waiting:
                dt = int(time.time() - self._wait_t0)
                hint = "  (the model may be loading)" if dt >= 5 else ""
                self.err.write("\r" + self.c(DIM, "%s waiting for the model %ds%s" % (frames[i % 4], dt, hint)) + "\x1b[K")
                self.err.flush()
                i += 1
                time.sleep(0.25)
        self._wait_thread = threading.Thread(target=spin, daemon=True)
        self._wait_thread.start()

    def wait_end(self):
        if self._waiting:
            self._waiting = False
            if self._wait_thread:
                self._wait_thread.join(timeout=1)
            self.err.write("\r\x1b[K")
            self.err.flush()

    # ------------------------------------------------------------------ notices
    def say(self, s):
        self._line(s)

    def info(self, s):
        self._line(self.c(DIM, s))

    def warn(self, s):
        self._line(self.c(YELLOW, s))

    def error(self, s):
        self._line(self.c(RED, "error: " + s))

    # ------------------------------------------------------------------ tools
    @staticmethod
    def summarize_call(name, a):
        if name == "bash":
            return str(a.get("command", "")).splitlines()[0][:120] if a.get("command") else ""
        if name in ("read_file", "write_file", "edit_file"):
            return str(a.get("path", ""))
        if name == "grep":
            return "%r in %s" % (a.get("pattern", ""), a.get("path", "."))
        if name == "glob":
            return str(a.get("pattern", ""))
        if name == "web_fetch":
            return str(a.get("url", ""))
        if name == "task":
            return "%s: %s" % (a.get("agent") or "general", str(a.get("description") or a.get("prompt", ""))[:90])
        return json.dumps(a, ensure_ascii=False)[:100]

    def tool_start(self, name, args):
        self._line(self.c(CYAN, "● " + name) + " " + self.summarize_call(name, args))

    def tool_result(self, name, result, ok):
        lines = str(result).splitlines() or ["(empty)"]
        shown = lines[: self.tool_lines]
        body = "\n".join("  " + ("⎿ " if i == 0 else "  ") + ln[:200] for i, ln in enumerate(shown))
        if len(lines) > len(shown):
            body += "\n    " + "… +%d lines" % (len(lines) - len(shown))
        self._line(self.c(DIM if ok else RED, body))

    def todos(self, todos):
        marks = {"pending": "☐", "in_progress": "◐", "completed": "☑"}
        self._line(self.c(DIM, "\n".join("  %s %s" % (marks.get(t["status"], "☐"), t["content"]) for t in todos)))

    def ask_secret(self, label):
        """Ask for a secret without echoing it. '' when there is no terminal, or the user presses Enter, Ctrl+C or Ctrl+D."""
        if not self.interactive:
            return ""
        import getpass
        try:
            return getpass.getpass("  " + label).strip()
        except (EOFError, KeyboardInterrupt):
            return ""

    def ask_plan(self, plan):
        """Show a plan and ask what to do. Returns ("y" run it and ask as usual | "a" run it with file edits allowed | "n" keep planning, feedback)."""
        self.wait_end()
        self._line(self.c(BOLD, "Plan:"))
        for ln in plan.splitlines():
            self._line("  " + ln)
        try:
            ans = input(self.c(YELLOW, "  Run this plan? ") + "[y]es, asking for each change / [a]uto-edit / [n]o, or type what to change: ").strip()
        except EOFError:
            return "n", ""
        low = ans.lower()
        if low in ("y", "yes"):
            return "y", ""
        if low in ("a", "auto", "auto-edit"):
            return "a", ""
        if low in ("", "n", "no"):
            return "n", ""
        return "n", ans

    def ask_permission(self, name, preview):
        """Returns ("y" | "a" | "n", feedback_text)."""
        if not self.interactive:
            return "n", ("no permission rule allows this and there is no terminal to ask; the user can run with --yolo "
                         "or add the tool to [permissions] allow in the config")
        self.wait_end()
        for ln in preview.splitlines():
            colored = ln
            if ln.startswith("+") and not ln.startswith("+++"):
                colored = self.c(GREEN, ln)
            elif ln.startswith("-") and not ln.startswith("---"):
                colored = self.c(RED, ln)
            self._line("    " + colored)
        try:
            ans = input(self.c(YELLOW, "  Allow? ") + "[y]es / [a]lways this session / [n]o, or type what to do instead: ").strip()
        except EOFError:
            return "n", ""
        low = ans.lower()
        if low in ("", "y", "yes"):
            return "y", ""
        if low in ("a", "always"):
            return "a", ""
        if low in ("n", "no"):
            return "n", ""
        return "n", ans


class ChildUI:
    """The UI a sub-agent (or a parallel workflow branch) uses: every line carries a label, its answer text is held back and shown once,
    and a permission question is asked under the shared lock so two helpers never ask at the same time."""

    def __init__(self, ui, label, show_text=True):
        self.ui, self.label, self.show_text = ui, label, show_text
        self._buf = []

    def __getattr__(self, name):
        return getattr(self.ui, name)

    def _p(self):
        return self.ui.c(CYAN, "[%s]" % self.label) + " "

    def _emit(self, s, code=None):
        with self.ui.lock:
            for ln in (str(s).splitlines() or [""]):
                self.ui._line(self._p() + (self.ui.c(code, ln) if code else ln))

    # the model's streamed answer: held back until the end
    def text(self, s):
        self._buf.append(s)

    def end_text(self):
        text = "".join(self._buf).strip()
        self._buf = []
        if text and self.show_text:
            lines = text.splitlines()
            self._emit("\n".join(lines[:6] + (["… +%d lines" % (len(lines) - 6)] if len(lines) > 6 else [])), DIM)

    def thinking(self, s):
        pass

    def wait_start(self):
        pass

    def wait_end(self):
        pass

    def todos(self, todos):
        pass

    def say(self, s):
        self._emit(s)

    def info(self, s):
        self._emit(s, DIM)

    def warn(self, s):
        self._emit(s, YELLOW)

    def error(self, s):
        self._emit("error: " + str(s), RED)

    def tool_start(self, name, args):
        self._emit(self.ui.c(CYAN, "● " + name) + " " + self.ui.summarize_call(name, args))

    def tool_result(self, name, result, ok):
        lines = str(result).splitlines() or ["(empty)"]
        shown = lines[:3]
        body = ["  " + ("⎿ " if i == 0 else "  ") + ln[:160] for i, ln in enumerate(shown)]
        if len(lines) > len(shown):
            body.append("    … +%d lines" % (len(lines) - len(shown)))
        self._emit("\n".join(body), DIM if ok else RED)

    def ask_permission(self, name, preview):
        with self.ui.lock:
            if self.ui.interactive:
                self._emit("asks permission for %s:" % name, YELLOW)
            return self.ui.ask_permission(name, preview)


# ---------------------------------------------------------------------------------------------- interactive prompt
def make_session(app):
    """Build the prompt_toolkit session (history, '/' completion menu, bottom status line, key bindings)."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.application import get_app
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.styles import Style

    from . import commands
    from . import config as cfgmod

    class SlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            for insert, display, meta, start in commands.slash_matches(document.text_before_cursor, app):
                yield Completion(insert, start_position=start, display=display, display_meta=meta)

    kb = KeyBindings()

    @kb.add("escape", "enter")   # Alt+Enter / Esc then Enter: new line
    @kb.add("c-j")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    @kb.add("s-tab")             # Shift+Tab: cycle the permission mode
    def _cycle(event):
        modes = list(cfgmod.PERMISSION_MODES)
        app.agent.perms.set_mode(modes[(modes.index(app.agent.perms.mode) + 1) % len(modes)])

    from . import usage

    def width():
        return max(20, shutil.get_terminal_size((100, 24)).columns - 1)

    def message():
        """A rule above the input, like Claude Code; the status lines and a second rule come below it (see toolbar)."""
        return FormattedText([("class:rule", "─" * width() + "\n"), ("class:prompt", "› ")])

    MODE_STYLE = {"ask": "class:mode-ask", "auto-edit": "class:mode-edit", "yolo": "class:mode-yolo", "plan": "class:mode-plan"}

    def toolbar():
        a = app.agent
        used, limit = a.context_info()
        pct = min(100, int(100 * used / limit)) if limit else 0
        u = a.usage_total
        total, per, _, _ = usage.today()
        top = max(per, key=per.get) if per else a.model_name
        mode = a.perms.mode
        return FormattedText([
            ("class:rule", "─" * width() + "\n"),
            ("class:hi", "Now: "), ("class:strong", "%s" % a.model_name), ("", " (%s)" % a.mcfg["model"]),
            ("class:dim", " · session %s tokens (%s in, %s out) · context %d%% (%s/%s)\n" % (
                usage.fmt(u["prompt"] + u["completion"]), usage.fmt(u["prompt"]), usage.fmt(u["completion"]), pct, usage.fmt(used), usage.fmt(limit))),
            ("class:hi", "Today: "), ("class:good", "%s tokens" % usage.fmt(total)),
            ("class:dim", " · resets in %dh%s\n" % (usage.hours_left(), (" · mostly %s (%s)" % (top, usage.fmt(per[top]))) if len(per) > 1 else "")),
            ("class:hi", "Folder: "), ("class:strong", "%s\n" % usage.short_path(a.ctx.cwd)),
            (MODE_STYLE.get(mode, ""), "%s %s mode" % ("▸▸" if mode != "ask" else "▸", mode)),
            ("class:dim", " (shift+tab to cycle) · / for commands · ctrl+d to exit"),
        ])

    cfgmod.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    session = PromptSession(
        history=FileHistory(str(cfgmod.CONFIG_DIR / "history")),
        completer=SlashCompleter(), complete_while_typing=Condition(lambda: get_app().current_buffer.text.startswith("/")), key_bindings=kb,
        bottom_toolbar=toolbar, reserve_space_for_menu=12, mouse_support=False,
        style=Style.from_dict({"bottom-toolbar": "noreverse #888888", "prompt": "bold #00afaf", "rule": "#666666", "dim": "#888888", "hi": "bold #aaaaaa",
                               "strong": "bold #00afaf", "good": "bold #5fd75f", "mode-ask": "#aaaaaa", "mode-edit": "bold #5fd75f",
                               "mode-yolo": "bold #ffaf00", "mode-plan": "bold #5f87ff"}))
    session.qcode_message = message
    return session
