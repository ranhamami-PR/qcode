"""The agent loop: send the conversation to the model, run the tools it asks for, repeat until it answers."""
import fnmatch
import platform
import itertools
import re
import threading
import time
from pathlib import Path

from . import agents as agentmod
from . import config as cfgmod
from . import hooks as hookmod
from . import images as imgmod
from . import llm
from . import mcp as mcpmod
from . import sessions
from . import skills as skillmod
from . import usage as usagemod
from . import tools as toolmod
from . import workflows as wfmod
from .perms import PLAN_TOOLS, Permissions, grant_rules
from .ui import ChildUI

PROJECT_FILES = ("QCODE.md", "CLAUDE.md", "AGENTS.md")

LEAN_TOOLS = ("read_file", "write_file", "edit_file", "bash", "glob", "grep")
LEAN_SYSTEM = ("You are qcode, a coding agent in the user's terminal. Folder: {cwd}. Use the tools to look before you change "
               "(glob, grep, read_file), make small edits with edit_file, run commands with bash. Be brief and never invent output. Call a tool only when the user asks about files or commands; greetings and general questions get a plain answer.")
LEAN_RESERVE = 0.25      # share of a lean model's window kept free for the answer


SYSTEM = """You are qcode, a coding agent running in the user's terminal. You help with software work in the working folder by using tools: read_file, write_file, edit_file, bash, glob, grep, web_fetch and todo_write.

How to work:
- Look before you change: use glob, grep and read_file to understand the code. read_file a file before you edit or overwrite it.
- Make small, exact edits with edit_file. Use write_file only for new files or full rewrites.
- Use bash for builds, tests and other commands. Commands cannot ask for input. Never use sudo.
- For tasks with several steps, keep a short checklist with todo_write and update it as you go.
- Do what was asked, no more. If something is ambiguous or risky, ask one short question first.
- When you finish, say briefly what you did and anything the user must know. Do not paste whole files back unless asked.
- Be concise. Plain text, no emojis. If a tool returns an error, read it and fix the cause instead of repeating the same call.
- You can only see what the tools return; never invent file contents, command output or paths.

Environment:
- Working folder: {cwd}
- Platform: {platform}
- Date: {date}
- Model: {model}
"""


PLAN_NOTE = """
PLAN MODE is on. You can only look: read_file, glob, grep, web_fetch, skill and sub-agents (task); you cannot change anything or run commands. \
Explore what you need, then call exit_plan_mode with a complete plan (a short numbered list: what to change, in which files, and how to check it worked). \
The user then approves it or asks for changes. Do not describe the plan only in text: finish by calling exit_plan_mode."""


class TurnInterrupted(Exception):
    """The turn ended early. kind is 'interrupted' (the user pressed Ctrl+C) or 'error' (the model server failed)."""

    def __init__(self, kind="interrupted", message="interrupted by the user"):
        super().__init__(message)
        self.kind, self.message = kind, message


class Agent:
    def __init__(self, cfg, env, ui, cwd, model_name=None, parent=None):
        """parent: this agent is a sub-agent (or a parallel workflow branch) of that one. It shares the parent's skills, hooks, MCP
        servers and cancel flag, and has its own conversation, working state and permission state."""
        self.cfg, self.env, self.ui = cfg, env, ui
        self.parent = parent
        self.ctx = toolmod.Context(cwd)
        self.hook_context = ""             # text a SessionStart hook asked to add to the system prompt
        self.is_subagent = parent is not None
        self.depth = parent.depth + 1 if parent else 0
        self._agent_ids = itertools.count(1)
        self.usage_lock = threading.Lock()
        if parent is None:
            self.registry = self.ctx.registry = skillmod.Registry(cfg, self.ctx.cwd)
            self.workflows = wfmod.Registry(cfg, self.ctx.cwd)
            self.hooks = hookmod.HookManager(cfg, self.ctx.cwd)
            self.agents = agentmod.Registry(cfg, self.ctx.cwd)
            self.mcp = mcpmod.McpManager(cfg, env, self.ctx.cwd, ui)      # servers are started by start_mcp(), not here
            self.perms = Permissions(cfg["permissions"], toolmod.TOOLS)
            self.cancel = threading.Event()
        else:
            self.registry = self.ctx.registry = parent.registry
            self.workflows, self.hooks, self.agents, self.mcp, self.cancel = parent.workflows, parent.hooks, parent.agents, parent.mcp, parent.cancel
            self.perms = Permissions(cfg["permissions"], toolmod.TOOLS)
            self.perms.mode = parent.perms.mode
            self.perms.session_tools, self.perms.session_cmds = parent.perms.session_tools, parent.perms.session_cmds   # "always" answers carry over
            self.perms.grants = list(parent.perms.grants)
        self.ctx.cancel = self.cancel
        self.ctx.spawn = self.run_subagent
        self.ctx.present_plan = self.present_plan
        self.ctx.can_see = lambda: llm.vision_support(self.mcfg, cfgmod.api_key(self.mcfg, self.env))
        self.model_name = model_name or cfg["default_model"]
        self.usage_total = {"prompt": 0, "completion": 0}
        self.last_used = 0
        self.messages = []
        self.store = None                  # the saved-session file; created when the first message arrives
        self.no_session = False            # --no-session: nothing is written
        self._save_failed = False
        self.tool_filter = None            # a set of tool names (or patterns) the model may use; None = all (set by workflow steps)
        self.turn_error = ""
        self.system_extra = ""             # instructions of a sub-agent definition, added to its system prompt
        self.reset()

    # ------------------------------------------------------------------ state
    @property
    def mcfg(self):
        return self.cfg["models"][self.model_name]

    def project_instructions(self):
        for d in (self.ctx.cwd, cfgmod.CONFIG_DIR):
            for name in PROJECT_FILES:
                f = d / name
                if f.is_file():
                    try:
                        return "\nProject instructions (from %s):\n%s\n" % (f, f.read_text(encoding="utf-8", errors="replace")[:20000])
                    except OSError:
                        pass
        return ""

    @property
    def lean(self):
        return bool(self.mcfg.get("lean"))

    def system_prompt(self):
        if self.lean:
            return LEAN_SYSTEM.format(cwd=self.ctx.cwd)
        extra = ("\nContext from a session hook:\n%s\n" % self.hook_context) if self.hook_context else ""
        return (SYSTEM.format(cwd=self.ctx.cwd, platform=platform.platform(), date=time.strftime("%Y-%m-%d"),
                              model=self.mcfg["model"]) + self.registry.prompt_section() + self.agents.prompt_section(self._can_spawn())
                + self.project_instructions() + extra + (self.system_extra or ""))

    # ------------------------------------------------------------------ hooks
    def _hook_warn(self, res):
        for w in res.warnings:
            self.ui.warn(w)

    def session_start(self, source="startup"):
        """Run the SessionStart hooks (source: startup, resume or clear); what they print is added to the system prompt."""
        self.hook_context = ""
        if self.hooks.any("SessionStart"):
            self.hooks.session_id = self.session_id or ""
            res = self.hooks.run("SessionStart", source=source)
            self._hook_warn(res)
            self.hook_context = res.context
        self.messages[0] = {"role": "system", "content": self.system_prompt()}

    def start_mcp(self):
        """Connect to the configured MCP servers in the background (project servers wait for /mcp approve)."""
        self.mcp.start()
        waiting = self.mcp.pending()
        if waiting:
            self.ui.info("MCP: %d server%s from the project folder %s not started until you approve %s: %s" % (
                len(waiting), "" if len(waiting) == 1 else "s", "is" if len(waiting) == 1 else "are",
                "it" if len(waiting) == 1 else "each", ", ".join("/mcp approve " + s.name for s in waiting)))

    def reload_skills(self):
        """Read the skill and command folders again (after you added or edited one)."""
        self.registry.scan()
        self.workflows.scan()
        self.agents.scan()
        self.messages[0] = {"role": "system", "content": self.system_prompt()}

    def reset(self):
        """A new, empty conversation. The old one stays saved and can be resumed."""
        self.messages = [{"role": "system", "content": self.system_prompt()}]
        self.last_used = 0
        self.ctx.todos = []
        self.store = None

    # ------------------------------------------------------------------ saved sessions
    def _persist(self, msg):
        if self.no_session or self._save_failed or not self.cfg.get("sessions", {}).get("enabled", True):
            return
        try:
            if self.store is None:
                self.store = sessions.SessionStore.create(self.ctx.cwd, self.model_name)
            self.store.append(msg)
            if msg["role"] == "user" and not self.store.titled:
                self.store.meta(title=sessions.title_from(msg["content"]))
        except OSError as e:
            self._save_failed = True
            self.ui.warn("could not save the session (%s); this conversation will not be saved" % e)

    def _add(self, msg):
        """Add a message to the conversation and to the saved session."""
        self.messages.append(msg)
        self._persist(msg)

    @property
    def session_id(self):
        return self.store.id if self.store else None

    def rename_session(self, title):
        if self.store is None:
            return False
        self.store.meta(title=title.strip()[:120])
        return True

    def resume(self, ref):
        """Continue a saved conversation: its messages come back, the system prompt is rebuilt, saving goes on in the same file.
        Returns (meta, messages). Raises KeyError / ValueError for an unknown or ambiguous id."""
        path = sessions.resolve(ref, self.ctx.cwd if ref == "latest" else None)
        meta, msgs = sessions.read(path)
        fixed = sessions.repair(msgs)
        self.store = sessions.SessionStore.attach(path)
        if fixed != msgs:
            self.store.reset(fixed)
        if meta.get("model") in self.cfg["models"]:
            self.model_name = meta["model"]
        self.messages = [{"role": "system", "content": self.system_prompt()}] + fixed
        self.last_used = 0
        self.ctx.todos, self.ctx.read_files = [], {}
        meta = dict(meta, id=self.store.id)
        return meta, fixed

    def last_exchange(self):
        """(last user text, last assistant text) for the 'resumed' notice."""
        u = next((m["content"] for m in reversed(self.messages) if m["role"] == "user"), "")
        a = next((m["content"] for m in reversed(self.messages) if m["role"] == "assistant" and str(m.get("content") or "").strip()), "")
        return str(u), str(a)

    def set_model(self, name):
        if name not in self.cfg["models"]:
            raise KeyError(name)
        self.model_name = name
        self.messages[0] = {"role": "system", "content": self.system_prompt()}
        self.last_used = 0
        if self.store:
            try:
                self.store.meta(model=name)
            except OSError:
                pass

    def context_info(self):
        """(tokens used, window size). Uses the server's count when known, else a rough estimate."""
        est = int(sum(len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or "")) for m in self.messages) / 3.5)
        est += 1200 * sum(len(m["images"]) for m in self.messages[-8:] if m.get("images"))      # a picture costs about this many tokens
        return max(self.last_used, est), int(self.mcfg.get("context_tokens", 16384))

    def _usage(self, u):
        with self.usage_lock:
            self.usage_total["prompt"] += u.get("prompt", 0)
            self.usage_total["completion"] += u.get("completion", 0)
        usagemod.record(self.model_name, u.get("prompt", 0), u.get("completion", 0))
        self.last_used = u.get("prompt", 0) + u.get("completion", 0)

    # ------------------------------------------------------------------ skills and custom commands
    def inline_bash(self, cmd):
        """Run a !`command` found in a command or skill text, through the normal permission rules."""
        args = {"command": cmd}
        self.ui.tool_start("bash", args)
        blocked = self._gate("bash", args, lambda: toolmod.preview("bash", args, self.ctx))
        if blocked is not None:
            return "[command not run: %s]" % blocked
        try:
            out = toolmod.bash(args, self.ctx)
        except Exception as e:
            out = "[command failed: %s]" % e
        self.ui.tool_result("bash", out, True)
        return out

    def run_entry(self, entry, args):
        """The user typed /name args for a custom command or a skill."""
        rules = []
        if entry.allowed_tools:
            if entry.trusted:
                rules = grant_rules(entry.allowed_tools)
            else:
                self.ui.info("note: allowed-tools in %s is ignored (it comes from the project folder, so it cannot widen permissions)" % entry.path)
        old_model = None
        if entry.model:
            if entry.model in self.cfg["models"]:
                if entry.model != self.model_name:
                    old_model = self.model_name
                    self.set_model(entry.model)
            else:
                self.ui.info("note: %s asks for model %r, which is not in the config; using %s" % (entry.name, entry.model, self.model_name))
        try:
            with self.perms.granted(rules):
                text, attached = self.registry.render(entry, args, self.inline_bash, self.ctx)
                for a in attached:
                    self.ui.info("attached %s" % a)
                self.run_turn(text)
        finally:
            if old_model:
                self.set_model(old_model)

    # ------------------------------------------------------------------ one question
    def run_turn(self, text, user_hooks=True, images=None):
        """Send one message and let the model work until it answers. Returns how it ended: 'ok', 'empty' (no answer text),
        'max_steps', 'interrupted', 'error' or 'blocked' (a UserPromptSubmit hook refused the message); the reason for anything
        but 'ok' is in self.turn_error. user_hooks=False (workflow steps, sub-agents) skips the UserPromptSubmit and Stop hooks."""
        self.turn_error = ""
        if not self.is_subagent:
            self.cancel.clear()
        if user_hooks and self.hooks.any("UserPromptSubmit"):
            res = self.hooks.run("UserPromptSubmit", prompt=text)
            self._hook_warn(res)
            if res.block:
                self.turn_error = res.reason or "blocked by a hook"
                self.ui.warn("your message was not sent: a hook blocked it (%s)" % self.turn_error)
                return "blocked"
            if res.context:
                text += "\n\n[Context from a hook]\n" + res.context
        msg = {"role": "user", "content": text}
        if images:
            seeing = llm.vision_support(self.mcfg, cfgmod.api_key(self.mcfg, self.env))
            if seeing is False:
                self.ui.warn("%s cannot see images: they are not sent (switch with /model to one that can, or set vision = true in its config)" % self.model_name)
            msg["images"] = list(images)          # the files are read when the request is built; a model that cannot see gets a note instead
        self._add(msg)
        seen, stops = {}, 0
        stop_event = "SubagentStop" if self.is_subagent else "Stop"
        try:
            for _ in range(int(self.cfg["max_steps"])):
                self._maybe_compact()
                answer, calls = self._model_call()
                msg = {"role": "assistant", "content": answer}
                if calls:
                    msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                          "function": {"name": c["name"], "arguments": c["raw"] or "{}"}} for c in calls]
                self._add(msg)
                if not calls:
                    if not answer.strip():
                        self.ui.warn("the model returned an empty answer")
                        self.turn_error = "the model returned an empty answer"
                        return "empty"
                    if (user_hooks or self.is_subagent) and stops < 3 and self.hooks.any(stop_event):
                        res = self.hooks.run(stop_event, stop_hook_active=stops > 0)
                        self._hook_warn(res)
                        if res.block:                      # a hook wants more work before the model may stop (at most 3 times)
                            stops += 1
                            self.ui.info("a hook asked the model to continue: %s" % (res.reason or "")[:160])
                            self._add({"role": "user", "content": "[A hook says you are not done yet] " + (res.reason or "keep going")})
                            continue
                    return "ok"
                interrupted, idx = False, 0
                while idx < len(calls):
                    end = idx + 1
                    if calls[idx]["name"] == "task" and self._can_spawn():
                        while end < len(calls) and calls[end]["name"] == "task":
                            end += 1                       # task calls of one reply run at the same time
                    group = calls[idx:end]
                    outs = ["(skipped: the user interrupted)"] * len(group)
                    if not interrupted:
                        outs, runnable = [None] * len(group), []
                        for k, c in enumerate(group):
                            key = (c["name"], c["raw"])
                            seen[key] = seen.get(key, 0) + 1
                            if seen[key] > 3:
                                outs[k] = "You have already made this exact call 3 times. Do something different, or answer now."
                            else:
                                runnable.append(k)
                        try:
                            got = self._run_parallel([group[k] for k in runnable]) if len(runnable) > 1 else [self._run_tool(group[k]) for k in runnable]
                            for k, r in zip(runnable, got):
                                outs[k] = r
                        except KeyboardInterrupt:
                            interrupted = True
                            outs = [o or "(interrupted by the user)" for o in outs]
                    for c, result in zip(group, outs):
                        self._add({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": result})
                    idx = end
                if self.ctx.pending_images:               # view_image: the pictures arrive as the next user message
                    pics, self.ctx.pending_images = self.ctx.pending_images, []
                    self._add({"role": "user", "content": "[The image%s you asked to see: %s]" % ("s" if len(pics) > 1 else "", ", ".join(Path(p).name for p in pics)),
                               "images": pics})
                if interrupted:
                    raise TurnInterrupted()
            self.ui.warn("stopped after %d steps (max_steps in the config); say 'continue' to go on" % int(self.cfg["max_steps"]))
            self.turn_error = "stopped after %d tool-use steps (max_steps)" % int(self.cfg["max_steps"])
            return "max_steps"
        except TurnInterrupted as e:
            self.turn_error = e.message
            if e.kind == "interrupted":
                self.ui.warn("interrupted")
            return e.kind

    # ------------------------------------------------------------------ one step of a workflow
    def _can_spawn(self):
        return self.agents.enabled and self.depth < int(self.cfg.get("agents", {}).get("max_depth", 1))

    def _tool_allowed(self, name):
        if name == "task" and not self._can_spawn():
            return False
        if name == "exit_plan_mode" and (self.perms.mode != "plan" or self.is_subagent):
            return False
        if self.perms.mode == "plan" and name not in PLAN_TOOLS:
            return False
        f = self.tool_filter
        return f is None or any(name == p or ("*" in p and fnmatch.fnmatchcase(name, p)) for p in f)

    @staticmethod
    def parse_verdict(text, choices):
        """The last 'VERDICT: word' line of an answer, if the word is one of the choices."""
        for line in reversed(str(text).strip().splitlines()):
            m = re.match(r"^\W*verdict\s*[:=]\s*[`*\"']*([A-Za-z0-9_-]+)", line.strip(), re.I)
            if m:
                word = m.group(1).lower()
                return next((c for c in choices if c.lower() == word), None)
        return None

    def run_step(self, prompt, messages=None, tools=None, model=None, verdicts=None, system_extra=None):
        """Run one agent step of a workflow in its own conversation (messages=None starts a fresh one; pass a list to continue
        a shared one). tools = names the model may use (None = all); verdicts = the model must end with 'VERDICT: <one of them>'.
        Nothing here is saved as a chat session and the user's own conversation is untouched.
        Returns {"status", "text", "error", "verdict", "messages"}; status is run_turn's, or 'noverdict'."""
        keep = (self.messages, self.store, self.no_session, self.model_name, self.last_used, self.tool_filter, self.system_extra)
        try:
            self.store, self.no_session = None, True
            if system_extra is not None:
                self.system_extra = system_extra
            if model and model in self.cfg["models"]:
                self.model_name = model
            self.tool_filter = None if tools is None else set(tools)
            self.messages = messages if messages is not None else [{"role": "system", "content": self.system_prompt()}]
            start = len(self.messages)
            if verdicts:
                prompt += "\n\nWhen you are done, end your answer with exactly one final line: VERDICT: <%s>" % "|".join(verdicts)
            status = self.run_turn(prompt, user_hooks=False)
            error = self.turn_error
            answers = lambda: [m["content"] for m in self.messages[start:] if m["role"] == "assistant" and str(m.get("content") or "").strip()]  # noqa: E731
            text = (answers() or [""])[-1] if status == "ok" else ""
            verdict = None
            if verdicts and status == "ok":
                for _ in range(3):
                    verdict = self.parse_verdict(text, verdicts)
                    if verdict:
                        break
                    st2 = self.run_turn("Your answer did not end with a valid verdict line. Reply with exactly one line: VERDICT: <%s>" % "|".join(verdicts), user_hooks=False)
                    if st2 != "ok":
                        status, error = st2, self.turn_error
                        break
                    text2 = answers()[-1]
                    verdict = self.parse_verdict(text2, verdicts)
                    if verdict:
                        break
                if status == "ok" and not verdict:
                    status, error = "noverdict", "the model did not give a valid verdict (one of: %s)" % ", ".join(verdicts)
            if verdict:   # the answer without its verdict line
                text = "\n".join(ln for ln in text.splitlines() if not re.match(r"^\W*verdict\s*[:=]", ln.strip(), re.I)).strip() or text
            return {"status": status, "text": text, "error": error, "verdict": verdict, "messages": self.messages}
        finally:
            (self.messages, self.store, self.no_session, self.model_name, self.last_used, self.tool_filter, self.system_extra) = keep

    def _model_call(self):
        parts, calls = [], []
        if self.mcp.started:
            self.mcp.wait_ready()        # servers still connecting: wait (they were started in the background)
        specs = toolmod.specs(skip=() if self.registry.skills else ("skill",)) + self.mcp.specs()
        specs = [s for s in specs if self._tool_allowed(s["name"])]
        msgs = self.messages
        if self.lean:                              # small window: few tools, short system prompt, only the newest history
            allowed = self.mcfg.get("lean_tools", LEAN_TOOLS)          # per-model list in the config, else the default six
            specs = [s for s in specs if s["name"] in allowed]
            msgs = self._fit([dict(self.messages[0], content=self.system_prompt())] + self.messages[1:], specs)
        if self.perms.mode == "plan":              # the note is sent, not stored: leaving plan mode needs no clean-up
            msgs = [dict(msgs[0], content=msgs[0]["content"] + PLAN_NOTE)] + msgs[1:]
        missing = cfgmod.missing_key(self.mcfg, self.env)
        if missing and not self.ask_for_key():       # say where to save it before anything is sent (the provider would only say 401)
            text = "no API key for %s: %s" % (self.model_name, cfgmod.missing_key_help(missing, self.cfg))
            self.ui.error(text)
            raise TurnInterrupted("error", text)
        gen = llm.stream_chat(self.mcfg, msgs, specs, cfgmod.api_key(self.mcfg, self.env), cancel=self.cancel)
        self.ui.wait_start()
        try:
            for kind, val in gen:
                self.ui.wait_end()
                if kind == "text":
                    parts.append(val)
                    self.ui.text(val)
                elif kind == "thinking":
                    self.ui.thinking(val)
                elif kind == "usage":
                    self._usage(val)
                elif kind == "tool_calls":
                    calls = val
        except KeyboardInterrupt:
            self.ui.wait_end()
            gen.close()
            partial = "".join(parts)
            if partial:
                self._add({"role": "assistant", "content": partial + "\n[interrupted by the user]"})
            raise TurnInterrupted()
        except llm.Cancelled:
            self.ui.wait_end()
            raise TurnInterrupted()
        except llm.LLMError as e:
            self.ui.wait_end()
            self.ui.error(str(e))
            raise TurnInterrupted("error", str(e))
        self.ui.wait_end()
        self.ui.end_text()
        return "".join(parts), calls

    # ------------------------------------------------------------------ tools
    def _run_tool(self, c):
        name, args = c["name"], c["arguments"]
        if not self._tool_allowed(name):
            return "Error: the tool %s is not available in this step. Available: %s" % (
                name, ", ".join(sorted(t for t in list(toolmod.TOOLS) + list(self.mcp.tool_map) if self._tool_allowed(t))) or "none")
        t = toolmod.TOOLS.get(name)
        is_mcp = t is None and self.mcp.owns(name)
        if t is None and not is_mcp:
            return "Error: unknown tool %r. Available tools: %s" % (name, ", ".join(list(toolmod.TOOLS) + list(self.mcp.tool_map)))
        if args is None:
            return "Error: the arguments were not valid JSON: %s" % c["raw"][:300]
        self.ui.tool_start(name, args)
        blocked = self._gate(name, args, lambda: self.mcp.preview(name, args) if is_mcp else toolmod.preview(name, args, self.ctx))
        if blocked is not None:
            return blocked
        try:
            if is_mcp:
                result, ok = self.mcp.call(name, args), True
            elif t["kind"] == "write":
                with toolmod.WRITE_LOCK:
                    result, ok = t["fn"](args, self.ctx), True
            else:
                result, ok = t["fn"](args, self.ctx), True
        except toolmod.ToolError as e:
            result, ok = "Error: %s" % e, False
        except Exception as e:  # a bug in a tool must not kill the session
            result, ok = "Error: %s: %s" % (type(e).__name__, e), False
        if ok and name == "todo_write":
            self.ui.todos(self.ctx.todos)
        limit = int(self.cfg.get("tool_result_max_chars", 30000))
        if len(result) > limit:
            result = result[:limit] + "\n[... %d more characters cut ...]" % (len(result) - limit)
        if self.hooks.any("PostToolUse"):
            hr = self.hooks.run("PostToolUse", tool=name, tool_input=args, tool_response={"output": result[:20000], "is_error": not ok})
            self._hook_warn(hr)
            if hr.block:
                result += "\n\n[feedback from a hook] " + (hr.reason or "")
            if hr.context:
                result += "\n\n[note from a hook] " + hr.context
        self.ui.tool_result(name, result, ok)
        return result

    def _gate(self, name, args, preview):
        """The rules, the hooks and, when needed, the user's answer for one tool call.
        Returns None to go ahead, or the text the model gets back instead of a result. Hooks cannot override the safety blocks:
        those are decided first."""
        decision, reason = self.perms.check(name, args, self.ctx)
        if decision == "deny":
            self.ui.tool_result(name, reason, False)
            return "Permission denied: " + reason
        hr = self.hooks.run("PreToolUse", tool=name, tool_input=args)
        self._hook_warn(hr)
        if hr.block:
            msg = "Blocked by a hook: " + (hr.reason or "no reason given")
            self.ui.tool_result(name, msg, False)
            return msg
        if hr.decision in ("allow", "ask"):
            decision = hr.decision
        if decision == "ask":
            if self.hooks.any("Notification"):
                self._hook_warn(self.hooks.run("Notification", message="qcode needs your permission to use %s" % name))
            answer, feedback = self.ui.ask_permission(name, preview())
            if answer == "a":
                self.perms.remember(name, args)
            elif answer == "n":
                msg = "The user denied this action." + (" They said: " + feedback if feedback else "")
                self.ui.tool_result(name, msg, False)
                return msg
        return None

    # ------------------------------------------------------------------ plan mode
    def present_plan(self, plan):
        """The exit_plan_mode tool: show the plan, and on approval leave plan mode. Returns the text the model gets back."""
        if not self.ui.interactive:
            return ("The plan was recorded but nobody can approve it here (no terminal). Stop and give the plan as your final answer; "
                    "nothing has been changed.")
        answer, feedback = self.ui.ask_plan(plan)
        if answer == "n":
            return "The user did not approve the plan." + ((" They said: " + feedback + ". Revise the plan and call exit_plan_mode again.") if feedback
                                                           else " Ask what they want changed, or stop.")
        self.perms.set_mode("auto-edit" if answer == "a" else self.perms.before_plan if self.perms.before_plan != "plan" else "ask")
        self.ui.info("plan approved: mode is now %s" % self.perms.mode)
        return "The user approved the plan. Plan mode is off (mode: %s). Carry the plan out now." % self.perms.mode

    # ------------------------------------------------------------------ sub-agents
    def spawn(self, ui, cancel=None, model=None):
        """A new agent that shares this one's skills, hooks and MCP servers (a sub-agent or a parallel workflow branch).
        cancel: an Event that stops it (default: this agent's own, so Ctrl+C reaches it)."""
        child = Agent(self.cfg, self.env, ui, self.ctx.cwd, model or self.model_name, parent=self)
        if cancel is not None:
            child.cancel = child.ctx.cancel = cancel
        return child

    def run_subagent(self, name, prompt, description=""):
        """The task tool: run a sub-agent to completion and return its final answer (raises ToolError if it cannot)."""
        if not self._can_spawn():
            raise toolmod.ToolError("sub-agents are %s" % ("turned off ([agents] enabled = false)" if not self.agents.enabled
                                                            else "not allowed at this depth (max_depth in [agents])"))
        defn = self.agents.get(name)
        if defn is None:
            raise toolmod.ToolError("no sub-agent named %r. Available: %s" % (name, ", ".join(sorted(self.agents.agents)) or "none"))
        label = defn.name + ((": " + description.strip()[:32]) if description.strip() else "")
        child = self.spawn(ChildUI(self.ui, label), model=defn.model)
        child.cfg = dict(self.cfg, max_steps=int(self.cfg.get("agents", {}).get("max_steps", 25)))
        child.perms.grants += grant_rules(defn.allow)
        res = child.run_step(prompt, tools=defn.tools, system_extra="\n" + defn.prompt + "\n")
        with self.usage_lock:
            self.usage_total["prompt"] += child.usage_total["prompt"]
            self.usage_total["completion"] += child.usage_total["completion"]
        if res["status"] != "ok":
            partial = next((m["content"] for m in reversed(res["messages"]) if m["role"] == "assistant" and str(m.get("content") or "").strip()), "")
            raise toolmod.ToolError("sub-agent %s did not finish (%s)%s" % (defn.name, res["error"] or res["status"],
                                                                          ("; what it had said so far:\n" + partial) if partial else ""))
        return res["text"] or "(the sub-agent returned no text)"

    def _run_parallel(self, calls):
        """Run several tool calls at once, at most [agents] max_parallel at a time. Ctrl+C stops them all."""
        sem = threading.Semaphore(max(1, int(self.cfg.get("agents", {}).get("max_parallel", 3))))
        results = [None] * len(calls)

        def work(i, c):
            with sem:
                if self.cancel.is_set():
                    results[i] = "(cancelled: the user interrupted)"
                    return
                try:
                    results[i] = self._run_tool(c)
                except BaseException as e:   # one failing helper must not lose the others' results
                    results[i] = "Error: %s: %s" % (type(e).__name__, e)

        threads = [threading.Thread(target=work, args=(i, c), daemon=True) for i, c in enumerate(calls)]
        for t in threads:
            t.start()
        try:
            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(0.2)
        except KeyboardInterrupt:
            self.cancel.set()
            end = time.time() + 3
            for t in threads:
                t.join(max(0.0, end - time.time()))
            raise
        return results

    # ------------------------------------------------------------------ long conversations
    def ask_for_key(self):
        """The model needs an API key that was not found: ask for it (hidden input) and save it in keys.env.
        True when the key is available afterwards; False when it is still missing (skipped, no terminal, sub-agent, cannot save)."""
        name = cfgmod.missing_key(self.mcfg, self.env)
        if not name:
            return True
        if self.is_subagent or not getattr(self.ui, "interactive", False):
            return False
        path = cfgmod.tilde(cfgmod.keys_file())
        value = self.ui.ask_secret("%s is not set. Paste the key to save it in %s (input is hidden, Enter to skip): " % (name, path))
        if not value:
            return False
        try:
            cfgmod.save_key(name, value)
        except (OSError, ValueError) as e:
            self.ui.error("could not save the key: %s" % e)
            return False
        self.env[name] = value.strip()
        self.ui.info("saved %s in %s (readable by you only)" % (name, path))
        return True

    def _fit(self, msgs, specs=()):
        """Drop the oldest messages until the request fits the model's window (rough estimate, about 3.5 characters a token).
        The system message and the newest message are always kept; a tool result is never kept without the call before it."""
        limit = int(self.mcfg.get("context_tokens", 16384))
        budget = int(limit * (1 - LEAN_RESERVE)) - int(len(str(specs)) / 3.5)

        def cost(m):
            return int((len(str(m.get("content") or "")) + len(str(m.get("tool_calls") or ""))) / 3.5) + 8

        head, rest = msgs[:1], list(msgs[1:])
        total = cost(head[0]) + sum(cost(m) for m in rest)
        while len(rest) > 1 and total > budget:
            total -= cost(rest.pop(0))
        while len(rest) > 1 and rest[0].get("role") == "tool":     # orphaned tool result: drop it too
            rest.pop(0)
        if rest and total > budget:                                  # the newest message alone is too long: cut its text
            m = dict(rest[0])
            keep = max(200, int((budget - cost(head[0])) * 3.5))
            m["content"] = str(m.get("content") or "")[-keep:]
            rest[0] = m
        return head + rest

    def _maybe_compact(self):
        if self.lean:                  # a summary request would overflow the same small window: _fit trims every call instead
            return
        used, limit = self.context_info()
        if limit and used > 0.85 * limit and len(self.messages) > 4:
            self.ui.info("the context is %d%% full: compacting the conversation first..." % (100 * used // limit))
            self.compact()

    def _compact_locally(self, why):
        """No model summary possible: keep the system message and the newest few messages, drop the rest."""
        before = len(self.messages)
        keep = self.messages[-4:]
        while keep and keep[0].get("role") == "tool":
            keep = keep[1:]
        self.messages = [self.messages[0]] + keep
        self.last_used = 0
        if self.store:
            try:
                self.store.reset(self.messages[1:])
            except OSError:
                pass
        return "%s: dropped the oldest %d messages instead" % (why, before - len(self.messages))

    def compact(self, focus=""):
        """Replace the history with a summary written by the model."""
        if len(self.messages) <= 2:
            return "nothing to compact"
        if self.hooks.any("PreCompact"):
            self._hook_warn(self.hooks.run("PreCompact", messages=len(self.messages) - 1))
        ask = ("Summarize our conversation so far so that you can continue the work later without the full history. "
               "Include: the user's goals, decisions made, files created or changed (with paths), commands run and their "
               "important results, what is finished and what remains. Be specific and compact. " + focus).strip()
        msgs = self.messages + [{"role": "user", "content": ask}]
        if self.lean:
            return self._compact_locally("lean model")
        text = ""
        try:
            for kind, val in llm.stream_chat(self.mcfg, msgs, None, cfgmod.api_key(self.mcfg, self.env)):
                if kind == "text":
                    text += val
                elif kind == "usage":
                    self._usage(val)
        except llm.LLMError as e:
            return self._compact_locally("the model could not summarise (%s)" % str(e)[:80])
        if not text.strip():
            return self._compact_locally("the model returned no summary")
        before = len(self.messages)
        self.messages = [self.messages[0],
                         {"role": "user", "content": "[Summary of the earlier conversation]\n" + text.strip()},
                         {"role": "assistant", "content": "Understood. I have the summary and will continue from it."}]
        self.last_used = int(len(text) / 3.5)
        if self.store:
            try:
                self.store.reset(self.messages[1:])       # the saved session now holds the summary, not the old history
            except OSError:
                pass
        return "compacted %d messages into a summary of about %d tokens" % (before - 1, self.last_used)
