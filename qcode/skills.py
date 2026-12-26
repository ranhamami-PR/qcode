"""Skills and custom commands, read from the same folders and file formats Claude Code uses.

  command   NAME.md          in a commands/ folder (subfolders become folder:name)   typed by the user as  /name args
  skill     NAME/SKILL.md    in a skills/ folder (or a flat NAME.md in an extra dir) typed as  /name args,
                                                                                      or loaded by the model with the skill tool
Frontmatter keys understood: name, description, argument-hint, allowed-tools, model, disable-model-invocation, user-invocable.
In the text: $ARGUMENTS, $1..$9, !`shell command` (output inserted), @path/to/file (contents attached).
"""
import re
import shlex
from pathlib import Path

from . import config as cfgmod
from .perms import safety_block

NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
FM_KEY = re.compile(r"^([A-Za-z0-9_-]+):\s*(.*)$")
FILE_REF = re.compile(r"(?<![\w@/.\-])@((?:~/|/|\./|\.\./)?[\w.\-+/]+)")
INLINE_BASH = re.compile(r"!`([^`\n]+)`")
# Claude Code tool names -> qcode tool names (used by allowed-tools)
TOOL_NAMES = {"read": "read_file", "write": "write_file", "edit": "edit_file", "multiedit": "edit_file", "bash": "bash",
              "glob": "glob", "grep": "grep", "webfetch": "web_fetch", "todowrite": "todo_write", "skill": "skill"}


# ------------------------------------------------------------------------------------------------ parsing
def parse_frontmatter(text):
    """Split '---' frontmatter from the body. Returns (dict, body). Understands key: value, quoted values,
    '>' and '|' block text, and '- item' lists (joined with commas)."""
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta, i = {}, 1
    while i < len(lines) and lines[i].strip() != "---":
        m = FM_KEY.match(lines[i])
        if not m:
            i += 1
            continue
        key, val = m.group(1).lower(), m.group(2).strip()
        if val in (">", "|", ">-", "|-", ">+", "|+"):
            block, i = [], i + 1
            while i < len(lines) and lines[i].strip() != "---" and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            meta[key] = (" " if val.startswith(">") else "\n").join(block).strip()
            continue
        if val == "":
            items, j = [], i + 1
            while j < len(lines) and re.match(r"^\s*-\s+", lines[j]):
                items.append(re.sub(r"^\s*-\s+", "", lines[j]).strip().strip("'\""))
                j += 1
            if items:
                meta[key] = ", ".join(items)
                i = j
                continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        meta[key] = val
        i += 1
    if i >= len(lines):   # no closing fence: it is not frontmatter
        return {}, text
    return meta, "\n".join(lines[i + 1:]).lstrip("\n")


def split_tools(s):
    """'Read, Bash(git status:*) Grep' -> ['Read', 'Bash(git status:*)', 'Grep']."""
    return re.findall(r"[^\s,()]+(?:\([^)]*\))?", s or "")


def first_line(text, n=160):
    for ln in text.splitlines():
        ln = ln.strip().lstrip("#").strip()
        if ln:
            return ln[:n]
    return ""


def substitute_args(body, args):
    """$ARGUMENTS and $1..$9. When the text uses neither, the arguments are added at the end."""
    try:
        parts = shlex.split(args)
    except ValueError:
        parts = args.split()
    used = "$ARGUMENTS" in body or re.search(r"\$[1-9](?!\d)", body) is not None
    out = body.replace("$ARGUMENTS", args)
    out = re.sub(r"\$([1-9])(?!\d)", lambda m: parts[int(m.group(1)) - 1] if int(m.group(1)) <= len(parts) else "", out)
    if args and not used:
        out = out.rstrip() + "\n\nARGUMENTS: " + args
    return out


def expand_inline_bash(text, runner):
    """Replace !`cmd` by the command's output. runner(cmd) returns the output text."""
    return INLINE_BASH.sub(lambda m: (runner(m.group(1)) or "").rstrip("\n"), text)


def attach_file_refs(text, ctx):
    """Append the contents of files mentioned as @path. Returns (new text, [attached relative paths])."""
    blocks, attached, seen, total = [], [], set(), 0
    for m in FILE_REF.finditer(text):
        p = ctx.resolve(m.group(1).rstrip(".,;:)"))
        if str(p) in seen or not p.is_file():
            continue
        if safety_block("read_file", {"path": str(p)}, ctx):
            continue
        try:
            data = p.read_bytes()
        except OSError:
            continue
        if len(data) > 200_000 or b"\0" in data[:8000]:
            continue
        total += len(data)
        if total > 400_000:
            break
        ctx.read_files[str(p)] = p.stat().st_mtime
        blocks.append("[Contents of %s]\n%s" % (ctx.rel(p), data.decode("utf-8", "replace")))
        attached.append(ctx.rel(p))
        seen.add(str(p))
    if blocks:
        text = text.rstrip() + "\n\n" + "\n\n".join(blocks)
    return text, attached


# ------------------------------------------------------------------------------------------------ entries
class Entry:
    def __init__(self, kind, name, body, meta, path, base, source, trusted):
        self.kind, self.name, self.body, self.meta = kind, name, body, meta
        self.path, self.base, self.source, self.trusted = path, base, source, trusted
        self.desc = meta.get("description") or first_line(body)
        self.hint = meta.get("argument-hint", "")
        self.allowed_tools = split_tools(meta.get("allowed-tools", ""))
        self.model = meta.get("model") or None
        self.user_invocable = meta.get("user-invocable", "true").lower() != "false"
        self.model_invocable = meta.get("disable-model-invocation", "false").lower() != "true"

    @property
    def label(self):
        return "%s · %s" % (self.kind, self.source)


class Registry:
    def __init__(self, cfg, cwd, home=None):
        self.scfg = cfg.get("skills", {})
        self.cwd = Path(cwd).resolve()
        self.home = Path(home) if home else Path.home()
        self.skills, self.commands, self.problems = {}, {}, []
        self.scan()

    def _roots(self):
        """(folder that holds skills/ and commands/, source label, trusted) from lowest to highest priority."""
        roots = []
        if self.scfg.get("claude_compat", True):
            roots.append((self.home / ".claude", "user", True))
        roots.append((cfgmod.CONFIG_DIR, "user", True))
        if self.scfg.get("claude_compat", True):
            roots.append((self.cwd / ".claude", "project", False))
        roots.append((self.cwd / ".qcode", "project", False))
        return roots

    def scan(self):
        self.skills, self.commands, self.problems = {}, {}, []
        if not self.scfg.get("enabled", True):
            return
        for d in self.scfg.get("dirs", []) or []:
            self._scan_extra(Path(d).expanduser())
        for root, source, trusted in self._roots():
            for f in sorted((root / "skills").glob("*/SKILL.md")):
                self._add("skill", f.parent.name, f, f.parent, source, trusted)
            cdir = root / "commands"
            if cdir.is_dir():
                for f in sorted(cdir.rglob("*.md")):
                    rel = f.relative_to(cdir)
                    if any(part.startswith(".") for part in rel.parts):
                        continue
                    self._add("command", ":".join(rel.with_suffix("").parts), f, f.parent, source, trusted)

    def _scan_extra(self, d):
        if not d.is_dir():
            return
        for f in sorted(d.glob("*/SKILL.md")):
            self._add("skill", f.parent.name, f, f.parent, "extra", True)
        for f in sorted(d.glob("*.md")):
            if not f.name.startswith("."):
                self._add("skill", f.stem, f, f.parent, "extra", True)

    def _add(self, kind, name, path, base, source, trusted):
        try:
            meta, body = parse_frontmatter(path.read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            self.problems.append("%s: %s" % (path, e))
            return
        name = meta.get("name") or name if kind == "skill" else name
        if not NAME_OK.match(name):
            self.problems.append("%s: %r is not a usable name (letters, digits, . _ : -)" % (path, name))
            return
        if not body.strip():
            self.problems.append("%s: empty" % path)
            return
        (self.skills if kind == "skill" else self.commands)[name] = Entry(kind, name, body, meta, path, base, source, trusted)

    # ------------------------------------------------------------------ lookup
    def find(self, name):
        for table in (self.commands, self.skills):
            if name in table:
                return table[name]
        low = name.lower()
        for table in (self.commands, self.skills):
            for k, e in table.items():
                if k.lower() == low:
                    return e
        return None

    def invocable(self, reserved=()):
        out = [e for e in list(self.commands.values()) + list(self.skills.values()) if e.user_invocable and e.name not in reserved]
        return sorted(out, key=lambda e: e.name)

    def shadowed_builtins(self, reserved):
        return sorted({e.name for e in list(self.commands.values()) + list(self.skills.values()) if e.name in reserved})

    # ------------------------------------------------------------------ for the model
    def prompt_section(self, max_items=40):
        items = sorted((e for e in self.skills.values() if e.model_invocable), key=lambda e: e.name)
        if not items:
            return ""
        lines = ["", "Skills available. When the user's request matches a skill's description, call the skill tool with its name "
                     "to load the full instructions BEFORE doing the work. Do not guess what a skill says."]
        lines += ["- %s: %s" % (e.name, e.desc[:300]) for e in items[:max_items]]
        if len(items) > max_items:
            lines.append("(%d more skills are not listed; the user can see them with /skills)" % (len(items) - max_items))
        return "\n".join(lines) + "\n"

    def skill_text(self, e, args=""):
        return "Skill: %s\nBase folder of this skill (relative paths inside it refer here): %s\n\n%s" % (
            e.name, e.base, substitute_args(e.body, args))

    # ------------------------------------------------------------------ for the user
    def render(self, e, args, runner, ctx):
        """The text sent to the model when the user types /name args. Returns (text, attached files)."""
        if e.kind == "skill":
            text = "Use the skill \"%s\" for this request.\n\n%s" % (e.name, self.skill_text(e, args))
        else:
            text = substitute_args(e.body, args)
        text = expand_inline_bash(text, runner)
        return attach_file_refs(text, ctx)
