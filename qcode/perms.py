"""Who decides whether a tool call may run: configuration rules, the permission mode, and hard safety blocks."""
import contextlib
import fnmatch
import re
from pathlib import Path

HOME = Path.home()


def matches(patterns, name):
    """Exact tool names or wildcard patterns such as mcp__github__*."""
    return any(name == p or ("*" in p and fnmatch.fnmatchcase(name, p)) for p in patterns)
# Claude Code tool names -> qcode tool names, for the allowed-tools line of a command
CLAUDE_TOOLS = {"read": "read_file", "write": "write_file", "edit": "edit_file", "multiedit": "edit_file", "bash": "bash",
                "glob": "glob", "grep": "grep", "webfetch": "web_fetch", "todowrite": "todo_write", "skill": "skill"}


UNSAFE_SHELL = re.compile(r"[;&|`\n<>]|\$\(")


def _bash_matcher(pat):
    """Bash(git status:*) = the command is 'git status' or starts with 'git status ';  Bash(git*) = starts with 'git';
    Bash(make test) = exactly that command. A command that chains, pipes, redirects or uses $( ) never matches:
    it falls back to asking, so a grant for 'git status' cannot smuggle in 'git status; rm -r x' or 'git status > ~/.bashrc'."""
    def cmd(a):
        return str(a.get("command", "")).strip()
    if pat.endswith(":*"):
        prefix = pat[:-2].strip()
        return lambda a: not UNSAFE_SHELL.search(cmd(a)) and (cmd(a) == prefix or cmd(a).startswith(prefix + " "))
    if pat.endswith("*"):
        prefix = pat[:-1]
        return lambda a: not UNSAFE_SHELL.search(cmd(a)) and cmd(a).startswith(prefix)
    return lambda a: cmd(a) == pat.strip() and not UNSAFE_SHELL.search(cmd(a))


def grant_rules(allowed_tools):
    """Turn ['Read', 'Bash(git status:*)', 'Edit(src/**)', 'mcp__github'] into [(tool, matcher|None)].
    Only bash patterns are understood; a pattern on any other tool is NOT turned into a blanket grant.
    An MCP name may be a whole server ('mcp__github' = every tool of that server) or one tool, with * allowed."""
    rules = []
    for tok in allowed_tools:
        if tok.startswith("mcp__"):
            rules.append((tok if ("__" in tok[5:] or "*" in tok) else tok + "__*", None))
            continue
        m = re.match(r"^([A-Za-z]+)(?:\((.*)\))?$", tok)
        if not m or m.group(1).lower() not in CLAUDE_TOOLS:
            continue
        tool, pat = CLAUDE_TOOLS[m.group(1).lower()], m.group(2)
        if pat in (None, "", "*"):
            rules.append((tool, None))
        elif tool == "bash":
            rules.append((tool, _bash_matcher(pat)))
    return rules


# Blocked in EVERY mode (even yolo): the model cannot do these, the user can still run them by hand.
DANGEROUS_BASH = [
    (r"\bsudo\b", "sudo is not allowed"),
    (r"\b(mkfs|fdisk|diskutil\s+(erase|partition|reformat))\b", "disk formatting commands are not allowed"),
    (r"\bdd\b[^|;&]*\bof=/dev/", "writing to a device is not allowed"),
    (r":\s*\(\s*\)\s*\{", "fork bombs are not allowed"),
    (r"\b(shutdown|reboot|halt)\b", "shutdown/reboot is not allowed"),
    (r"(curl|wget)[^|;&]*\|\s*(sudo\s+)?(ba|z|da)?sh\b", "piping a download into a shell is not allowed (download it, read it, then run it)"),
    (r"\bchmod\s+-R\s+0?777\s+(/|~)", "recursive chmod 777 on / or ~ is not allowed"),
    (r"(\.ssh/(id_|[^\s]*\.pem)|\.aws/credentials|\.gnupg\b|keys\.env\b|\.netrc\b)", "commands that touch secret files (ssh keys, keys.env, ...) are not allowed"),
]
RM_FLAG = re.compile(r"\s-[a-zA-Z]*[rR]")
RM_TARGET = re.compile(r"\s(/|~|\$HOME|/\*|~/\*|/Users/?|/System|/Library|/etc|/usr|/bin|/sbin|/opt|/var)/?(\s|$|;|&|\|)")
PROTECTED_WRITE = [HOME / ".ssh", HOME / ".aws", HOME / ".gnupg", HOME / ".config" / "gh",
                   Path("/etc"), Path("/System"), Path("/Library"), Path("/usr"), Path("/bin"), Path("/sbin")]
SECRET_DIRS = [HOME / ".ssh", HOME / ".aws", HOME / ".gnupg", HOME / ".config" / "gh"]
# Paths are compared after resolving symlinks (on macOS /etc is really /private/etc), so resolve the lists too.
PROTECTED_WRITE = [p.resolve() for p in PROTECTED_WRITE] + [Path("/private/etc"), Path("/private/var/root")]
SECRET_DIRS = [p.resolve() for p in SECRET_DIRS]
SECRET_FILE = re.compile(r"^(keys\.env|\.env(\..*)?|\.netrc|credentials(\.txt)?|pass(word)?s?\.txt|token|id_(rsa|ed25519|ecdsa|dsa)|.*\.(pem|key|p12|keytab))$", re.I)


def safety_block(name, args, ctx):
    """Return a reason string if this call must never run, else None."""
    if name == "bash":
        cmd = str(args.get("command", ""))
        for rx, why in DANGEROUS_BASH:
            if re.search(rx, cmd):
                return why
        if re.search(r"\brm\b", cmd) and RM_FLAG.search(cmd) and RM_TARGET.search(cmd + " "):
            return "recursive rm on /, ~ or a system folder is not allowed"
    if name in ("write_file", "edit_file"):
        p = ctx.resolve(args.get("path", ""))
        for prot in PROTECTED_WRITE:
            if p == prot or prot in p.parents:
                return "writing under %s is not allowed" % prot
    if name in ("read_file", "grep", "glob", "view_image"):
        raw = args.get("path") or ("." if name not in ("read_file", "view_image") else "")
        p = ctx.resolve(raw)
        for prot in SECRET_DIRS:
            if p == prot or prot in p.parents:
                return "reading under %s is not allowed (it holds secrets)" % prot
        if name in ("read_file", "view_image") and SECRET_FILE.search(p.name):
            return "reading %s is not allowed (it looks like a secret)" % p.name
    return None


# What the model may use in plan mode: looking, never changing. MCP tools are left out because qcode cannot know what they change.
PLAN_TOOLS = ("read_file", "view_image", "glob", "grep", "web_fetch", "todo_write", "skill", "task", "exit_plan_mode")


class Permissions:
    def __init__(self, cfg_perm, tools):
        self.mode = cfg_perm.get("mode", "ask")
        self.allow = set(cfg_perm.get("allow", []))
        self.deny = set(cfg_perm.get("deny", []))
        self.tools = tools
        self.session_tools = set()   # tools the user answered "always" for
        self.session_cmds = set()    # exact bash commands the user answered "always" for
        self.grants = []             # temporary rules from a command's allowed-tools: (tool, matcher or None)
        self.before_plan = "ask"     # the mode to return to when a plan is approved

    def set_mode(self, mode):
        """Change the mode; entering plan mode remembers the one to come back to."""
        if mode == "plan" and self.mode != "plan":
            self.before_plan = self.mode
        self.mode = mode

    @contextlib.contextmanager
    def granted(self, rules):
        """Extra allow rules, active only inside the with-block (while one custom command runs)."""
        self.grants = list(rules)
        try:
            yield
        finally:
            self.grants = []

    def check(self, name, args, ctx):
        """Return ("allow" | "ask" | "deny", reason)."""
        why = safety_block(name, args, ctx)
        if why:
            return "deny", "blocked by a safety rule: " + why
        if matches(self.deny, name):
            return "deny", "the tool %s is denied in the configuration" % name
        if self.mode == "plan" and name not in PLAN_TOOLS and name != "mcp_list_resources":
            return "deny", "plan mode is read-only: %s cannot be used until you approve a plan" % name
        if name == "mcp_list_resources":      # only lists what the servers offer
            return "allow", ""
        if self.mode == "yolo":
            return "allow", ""
        for tool, matcher in self.grants:
            if (tool == name or fnmatch.fnmatchcase(name, tool)) and (matcher is None or matcher(args)):
                return "allow", ""
        if matches(self.allow, name) or name in self.session_tools:
            return "allow", ""
        if name == "bash" and str(args.get("command", "")) in self.session_cmds:
            return "allow", ""
        if self.mode == "auto-edit" and name in ("write_file", "edit_file"):
            p = ctx.resolve(args.get("path", ""))
            if p == ctx.cwd or ctx.cwd in p.parents:
                return "allow", ""
        if self.tools.get(name, {}).get("kind") == "read" and name != "web_fetch":
            return "allow", ""
        return "ask", ""

    def remember(self, name, args):
        if name == "bash":
            self.session_cmds.add(str(args.get("command", "")))
        else:
            self.session_tools.add(name)

    def describe(self, name):
        """One word for /tools: what happens when the model calls this tool."""
        if matches(self.deny, name):
            return "denied"
        if self.mode == "plan" and name not in PLAN_TOOLS:
            return "not available (plan mode)"
        if self.mode == "yolo":
            return "allowed (yolo mode)"
        if matches(self.allow, name) or name in self.session_tools:
            return "allowed"
        kind = self.tools.get(name, {}).get("kind")
        if kind == "read" and name != "web_fetch":
            return "allowed"
        if self.mode == "auto-edit" and name in ("write_file", "edit_file"):
            return "allowed inside the working folder, asks elsewhere"
        return "asks first"
