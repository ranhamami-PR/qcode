"""Workflows: pipelines of steps that CODE runs, so the order, the branches and the retries do not depend on the model remembering them.

A workflow is a TOML file (~/.qcode/workflows/NAME.toml, or ./.qcode/workflows/NAME.toml in a project):

    description = "Run the tests; while they fail let the model fix the code (3 rounds at most)"
    args = ["target"]                       # ${target}; ${args} is everything typed after the name

    [[steps]]
    id = "tests"
    shell = "python3 -m unittest ${target}"   # runs without the model; success = exit code 0
    on_fail = "fix"                            # default when a step fails: the workflow fails

    [[steps]]
    id = "fix"
    agent = "The tests failed:\\n${tests.output}\\nFix the code, not the tests."
    tools = ["Read", "Edit", "Grep", "Glob"]   # the model may use only these in this step
    max_visits = 3
    next = "tests"                             # go back and run the tests again

Step kinds: shell (a command), agent (one task for the model), ask (a question for you).
Routing: next / on_success / on_fail / on_exhausted, routes = [{match = "regex", goto = "id"}], choices = {pass = "id", fail = "id"}
(for an agent step the model must end with "VERDICT: pass|fail"). Targets are step ids, "end" or "fail".
Parallel steps: a step with several [[steps.parallel]] branches (each a shell or agent step) runs them at the same time
(join = "all" | "any", fail_fast, max_parallel); later steps read ${STEP.output} (all sections) or ${STEP.BRANCH.output}.
Safety: values put into a shell command are quoted; a workflow from a project folder must be approved first (like MCP servers).
"""
import hashlib
import json
import os
import re
import secrets
import shlex
import threading
import time
import tomllib
from pathlib import Path

from . import config as cfgmod
from . import tools as toolmod
from .perms import CLAUDE_TOOLS, grant_rules, safety_block
from .ui import ChildUI

ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
CHOICE_RE = re.compile(r"^[A-Za-z0-9_-]+$")
VAR_RE = re.compile(r"(?<!\$)\$\{([A-Za-z0-9_.\-]+)\}")     # ${name}; write $${HOME} to get a literal ${HOME} (for the shell)
FIELDS = ("output", "code", "status", "verdict", "visits", "error")
END, FAIL = "end", "fail"
TOP_KEYS = {"name", "description", "args", "vars", "max_steps", "model", "steps"}
STEP_KEYS = {"id", "description", "shell", "agent", "ask", "parallel", "join", "fail_fast", "max_parallel", "subagent", "next", "on_success", "on_fail", "on_exhausted", "routes", "choices", "retries",
             "retry_delay", "retry_prompt", "timeout", "max_visits", "tools", "allow", "model", "context", "ok_codes", "default"}
SHELL_ONLY = {"ok_codes"}
AGENT_ONLY = {"tools", "allow", "model", "context", "retry_prompt", "subagent"}
GROUP_ONLY = {"join", "fail_fast", "max_parallel"}
GROUP_KEYS = {"id", "description", "parallel", "join", "fail_fast", "max_parallel", "next", "on_success", "on_fail", "on_exhausted", "routes", "max_visits"}
BRANCH_KEYS = {"id", "description", "shell", "agent", "tools", "allow", "model", "timeout", "retries", "retry_delay", "retry_prompt", "ok_codes", "subagent"}
RESERVED = {"args", "cwd", "date", "run", "vars"}
OUT_CAP = 20000                    # characters of one step's output kept for the next steps
LOG_CAP = 6000                     # characters of one step's output written to the run log


class WorkflowError(Exception):
    def __init__(self, problems):
        self.problems = problems if isinstance(problems, list) else [problems]
        super().__init__("; ".join(self.problems))


def runs_dir():
    return cfgmod.CONFIG_DIR / "runs"


def approved_file():
    return cfgmod.CONFIG_DIR / "workflows_approved.json"


# ------------------------------------------------------------------------------------------------ loading and checking
class Step:
    def __init__(self, raw, n):
        self.raw = raw
        self.id = raw.get("id") or "step%d" % n
        self.kind = next(k for k in ("shell", "agent", "ask", "parallel") if k in raw)
        self.body = raw[self.kind] if self.kind != "parallel" else ""
        self.group = None                  # for a branch: the id of the parallel step it belongs to
        self.branches = []
        self.join = raw.get("join", "all")
        self.fail_fast = bool(raw.get("fail_fast", False))
        self.max_parallel = int(raw.get("max_parallel", 0))   # 0 = [agents] max_parallel
        self.subagent = raw.get("subagent")
        self.next = raw.get("next") or raw.get("on_success")
        self.on_fail, self.on_exhausted = raw.get("on_fail"), raw.get("on_exhausted")
        self.routes = [(r["match"], r["goto"]) for r in raw.get("routes", [])]
        self.choices = dict(raw.get("choices", {}))
        self.retries = int(raw.get("retries", 0))
        self.retry_delay = float(raw.get("retry_delay", 0))
        self.retry_prompt = raw.get("retry_prompt", "")
        self.timeout = int(raw.get("timeout", 300 if self.kind == "shell" else 0))
        self.max_visits = int(raw.get("max_visits", 10))
        self.tools = raw.get("tools")
        self.allow = raw.get("allow", [])
        self.model = raw.get("model")
        self.context = raw.get("context", "fresh")
        self.ok_codes = [int(c) for c in raw.get("ok_codes", [0])]
        self.default = raw.get("default")
        self.description = raw.get("description", "")


    @property
    def qid(self):
        return "%s.%s" % (self.group, self.id) if self.group else self.id

    def leaves(self):
        """The steps that actually run something: the step itself, or the branches of a parallel step."""
        return list(self.branches) if self.kind == "parallel" else [self]


class Workflow:
    def __init__(self, name, path, source, trusted, data, steps, digest):
        self.name, self.path, self.source, self.trusted, self.hash = name, path, source, trusted, digest
        self.description = data.get("description", "")
        self.args = list(data.get("args", []))
        self.vars = {k: str(v) for k, v in data.get("vars", {}).items()}
        self.max_steps = int(data.get("max_steps", 50))
        self.model = data.get("model")
        self.steps = steps
        self.index = {s.id: i for i, s in enumerate(steps)}


def tool_names(names):
    """Claude Code names (Read, Edit, Bash ...) or qcode names or patterns (mcp__x__*) -> qcode names."""
    return {CLAUDE_TOOLS.get(n.lower(), n) for n in names}


def unallowed_tools(step):
    """Tools an agent step lists that would ask for permission and are not covered by its allow rules.
    In a run without a terminal those calls are denied, so the author should know."""
    if step.kind == "parallel":
        return sorted({t for b in step.branches for t in unallowed_tools(b)})
    if step.kind != "agent" or not step.tools:
        return []
    import fnmatch
    rules = [t for t, _ in grant_rules(step.allow)]
    out = []
    for name in sorted(tool_names(step.tools)):
        kind = toolmod.TOOLS.get(name, {}).get("kind")
        if kind == "read" and name != "web_fetch":
            continue                                       # reading never asks
        if not any(name == r or fnmatch.fnmatchcase(name, r) for r in rules):
            out.append(name)
    return out


def load_file(path, source="user", trusted=True):
    """Read and CHECK one workflow file. Raises WorkflowError listing every problem found."""
    path = Path(path)
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise WorkflowError("%s: %s" % (path.name, e))
    problems = []

    def bad(msg):
        problems.append("%s: %s" % (path.name, msg))
    for k in data:
        if k not in TOP_KEYS:
            bad("unknown key %r (allowed: %s)" % (k, ", ".join(sorted(TOP_KEYS))))
    args = data.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) and ID_RE.match(a) and a not in RESERVED for a in args):
        bad("args must be a list of names (letters, digits, - _) that are not %s" % ", ".join(sorted(RESERVED)))
        args = []
    wvars = data.get("vars", {})
    if not isinstance(wvars, dict) or not all(isinstance(k, str) and ID_RE.match(k) for k in wvars):
        bad("vars must be a table of NAME = value")
        wvars = {}
    if not isinstance(data.get("max_steps", 50), int) or not 1 <= data.get("max_steps", 50) <= 500:
        bad("max_steps must be a whole number from 1 to 500")
    steps_raw = data.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw or not all(isinstance(s, dict) for s in steps_raw):
        bad("it needs at least one [[steps]] table")
        raise WorkflowError(problems)

    steps, seen = [], set()
    for n, raw in enumerate(steps_raw, 1):
        where = "step %d" % n
        kinds = [k for k in ("shell", "agent", "ask", "parallel") if k in raw]
        sid = raw.get("id") or "step%d" % n
        if not isinstance(sid, str) or not ID_RE.match(sid) or sid in (END, FAIL):
            bad("%s: the id %r is not usable (letters, digits, - _; not 'end' or 'fail')" % (where, sid))
            continue
        where = "step %r" % sid
        if sid in seen:
            bad("%s: the id is used twice" % where)
            continue
        seen.add(sid)
        if len(kinds) != 1:
            bad("%s needs exactly one of shell / agent / ask / parallel (it has %s)" % (where, ", ".join(kinds) or "none"))
            continue
        if kinds[0] == "parallel":
            branches = _check_group(raw, where, bad)
            if branches is None:
                continue
            try:
                st = Step(raw, n)
                for j, b in enumerate(branches, 1):
                    bs = Step(b, j)
                    bs.group = st.id
                    st.branches.append(bs)
            except (TypeError, ValueError, KeyError) as e:
                bad("%s: %s" % (where, e))
                continue
            steps.append(st)
            continue
        if not isinstance(raw[kinds[0]], str) or not raw[kinds[0]].strip():
            bad("%s: %s must be a non-empty text" % (where, kinds[0]))
            continue
        for k in raw:
            if k not in STEP_KEYS:
                bad("%s: unknown key %r" % (where, k))
        for k in sorted(GROUP_ONLY & set(raw)):
            bad("%s: %r only makes sense for a parallel step" % (where, k))
        if kinds[0] != "agent":
            for k in sorted(AGENT_ONLY & set(raw)):
                bad("%s: %r only makes sense for an agent step" % (where, k))
        if kinds[0] != "shell":
            for k in sorted(SHELL_ONLY & set(raw)):
                bad("%s: %r only makes sense for a shell step" % (where, k))
        if "choices" in raw and kinds[0] == "shell":
            bad("%s: choices need an agent or ask step (for shell steps use routes or on_fail)" % where)
        try:
            for key, lo, hi in (("retries", 0, 10), ("timeout", 1, 3600), ("max_visits", 1, 100)):
                if key in raw and not (isinstance(raw[key], int) and lo <= raw[key] <= hi):
                    bad("%s: %s must be a whole number from %d to %d" % (where, key, lo, hi))
            if "retry_delay" in raw and not (isinstance(raw["retry_delay"], (int, float)) and 0 <= raw["retry_delay"] <= 600):
                bad("%s: retry_delay must be 0 to 600 seconds" % where)
            if "ok_codes" in raw and not (isinstance(raw["ok_codes"], list) and all(isinstance(c, int) for c in raw["ok_codes"])):
                bad("%s: ok_codes must be a list of exit codes" % where)
            if "context" in raw and raw["context"] not in ("fresh", "shared"):
                bad("%s: context must be \"fresh\" or \"shared\"" % where)
            for key in ("tools", "allow"):
                if key in raw and not (isinstance(raw[key], list) and all(isinstance(t, str) for t in raw[key])):
                    bad("%s: %s must be a list of tool names" % (where, key))
            if "choices" in raw:
                ch = raw["choices"]
                if not (isinstance(ch, dict) and ch and all(isinstance(k, str) and CHOICE_RE.match(k) and isinstance(v, str) for k, v in ch.items())):
                    bad("%s: choices must be a table like {pass = \"done\", fail = \"fix\"}" % where)
            if "routes" in raw:
                rt = raw["routes"]
                if not (isinstance(rt, list) and all(isinstance(r, dict) and set(r) == {"match", "goto"} and isinstance(r["match"], str) and isinstance(r["goto"], str) for r in rt)):
                    bad("%s: routes must be a list of {match = \"regex\", goto = \"step\"}" % where)
                else:
                    for r in rt:
                        try:
                            re.compile(r["match"])
                        except re.error as e:
                            bad("%s: the route pattern %r is not a valid regex (%s)" % (where, r["match"], e))
            for key in ("next", "on_success", "on_fail", "on_exhausted", "model", "default"):
                if key in raw and not isinstance(raw[key], str):
                    bad("%s: %s must be text" % (where, key))
            steps.append(Step(raw, n))
        except (TypeError, ValueError, KeyError) as e:
            bad("%s: %s" % (where, e))
    ids = {s.id for s in steps} | {b.qid for s in steps for b in s.branches or []}
    top = {s.id for s in steps}
    for s in steps:
        for b in s.branches or []:
            for text in (b.body, b.retry_prompt):
                for ref in VAR_RE.findall(text or ""):
                    sid = ref.rpartition(".")[0] if not ref.startswith("vars.") else ""
                    if sid == s.id or sid.startswith(s.id + "."):
                        bad("step %r, branch %r: ${%s} refers to its own group or a sibling branch, which runs at the same time: use an earlier step" % (s.id, b.id, ref))
                    elif not _known_ref(ref, args, wvars, ids):
                        bad("step %r, branch %r: ${%s} is not defined" % (s.id, b.id, ref))
            if b.subagent is not None and not isinstance(b.subagent, str):
                bad("step %r, branch %r: subagent must be a name" % (s.id, b.id))
        for key, tgt in (("next", s.next), ("on_fail", s.on_fail), ("on_exhausted", s.on_exhausted)):
            if tgt and tgt not in ids and tgt not in (END, FAIL):
                bad("step %r: %s points to %r, which is not a step (use a step id, \"end\" or \"fail\")" % (s.id, key, tgt))
        for _, tgt in s.routes:
            if tgt not in ids and tgt not in (END, FAIL):
                bad("step %r: a route points to %r, which is not a step" % (s.id, tgt))
        for ch, tgt in s.choices.items():
            if tgt not in ids and tgt not in (END, FAIL):
                bad("step %r: the choice %r points to %r, which is not a step" % (s.id, ch, tgt))
        for text in (s.body, s.retry_prompt):
            for ref in VAR_RE.findall(text or ""):
                if not _known_ref(ref, args, wvars, ids):
                    bad("step %r: ${%s} is not defined (use args, %s, vars.NAME, cwd, date, or STEP.%s)" % (
                        s.id, ref, ", ".join(args) or "named args", "|".join(FIELDS)))
    if problems:
        raise WorkflowError(problems)
    return Workflow(path.stem, path, source, trusted, data, steps, digest)


def _check_group(raw, where, bad):
    """Check a parallel step; returns the list of branch tables, or None when it cannot be used."""
    for k in raw:
        if k not in STEP_KEYS:
            bad("%s: unknown key %r" % (where, k))
        elif k not in GROUP_KEYS:
            bad("%s: %r does not belong on a parallel step (put it on a branch; a parallel step has id, join, fail_fast, max_parallel, next, on_fail, routes ...)" % (where, k))
    br = raw["parallel"]
    if not isinstance(br, list) or not br or not all(isinstance(b, dict) for b in br):
        bad("%s: parallel must be a list of [[steps.parallel]] tables" % where)
        return None
    if raw.get("join", "all") not in ("all", "any"):
        bad("%s: join must be \"all\" or \"any\"" % where)
    if "fail_fast" in raw and not isinstance(raw["fail_fast"], bool):
        bad("%s: fail_fast must be true or false" % where)
    if "max_parallel" in raw and not (isinstance(raw["max_parallel"], int) and 1 <= raw["max_parallel"] <= 16):
        bad("%s: max_parallel must be a whole number from 1 to 16" % where)
    if "routes" in raw:
        rt = raw["routes"]
        if not (isinstance(rt, list) and all(isinstance(r, dict) and set(r) == {"match", "goto"} and isinstance(r["match"], str) and isinstance(r["goto"], str) for r in rt)):
            bad("%s: routes must be a list of {match = \"regex\", goto = \"step\"}" % where)
    seen, ok = set(), []
    for n, b in enumerate(br, 1):
        bid = b.get("id") or "branch%d" % n
        w = "%s, branch %r" % (where, bid)
        if not isinstance(bid, str) or not ID_RE.match(bid):
            bad("%s: the id is not usable (letters, digits, - _)" % w)
            continue
        if bid in seen:
            bad("%s: the id is used twice in this step" % w)
            continue
        seen.add(bid)
        kinds = [k for k in ("shell", "agent") if k in b]
        if len(kinds) != 1:
            bad("%s needs exactly one of shell / agent (a branch cannot ask, route or contain branches)" % w)
            continue
        if not isinstance(b[kinds[0]], str) or not b[kinds[0]].strip():
            bad("%s: %s must be a non-empty text" % (w, kinds[0]))
            continue
        for k in b:
            if k not in BRANCH_KEYS:
                bad("%s: %r is not allowed in a branch (allowed: %s)" % (w, k, ", ".join(sorted(BRANCH_KEYS))))
        if kinds[0] != "agent":
            for k in sorted(AGENT_ONLY & set(b)):
                bad("%s: %r only makes sense for an agent branch" % (w, k))
        if kinds[0] != "shell":
            for k in sorted(SHELL_ONLY & set(b)):
                bad("%s: %r only makes sense for a shell branch" % (w, k))
        for key, lo, hi in (("retries", 0, 10), ("timeout", 1, 3600)):
            if key in b and not (isinstance(b[key], int) and lo <= b[key] <= hi):
                bad("%s: %s must be a whole number from %d to %d" % (w, key, lo, hi))
        for key in ("tools", "allow"):
            if key in b and not (isinstance(b[key], list) and all(isinstance(t, str) for t in b[key])):
                bad("%s: %s must be a list of tool names" % (w, key))
        ok.append(dict(b, id=bid))
    return ok if len(ok) == len(br) else None


def _known_ref(ref, args, wvars, ids):
    if ref in RESERVED - {"vars"} or ref in args or re.fullmatch(r"arg[1-9]", ref):
        return True
    if ref.startswith("vars."):
        return ref[5:] in wvars
    if "." in ref:
        sid, _, field = ref.rpartition(".")
        return sid in ids and field in FIELDS
    return False


class Registry:
    """The workflow files found: your own folders are trusted, a project folder is not (it needs /workflow approve)."""

    def __init__(self, cfg, cwd):
        self.wcfg = cfg.get("workflows", {})
        self.cwd = Path(cwd).resolve()
        self.workflows, self.problems = {}, []
        self.scan()

    def scan(self):
        self.workflows, self.problems = {}, []
        if not self.wcfg.get("enabled", True):
            return
        places = [(Path(d).expanduser(), "extra", True) for d in self.wcfg.get("dirs", []) or []]
        places += [(cfgmod.CONFIG_DIR / "workflows", "user", True), (self.cwd / ".qcode" / "workflows", "project", False)]
        for folder, source, trusted in places:
            if not folder.is_dir():
                continue
            for f in sorted(folder.glob("*.toml")):
                if f.name.startswith("."):
                    continue
                if not ID_RE.match(f.stem):
                    self.problems.append("%s: the file name must be letters, digits, - _ (it becomes the workflow's name)" % f.name)
                    continue
                if not trusted and f.stem in self.workflows and self.workflows[f.stem].trusted:
                    self.problems.append("%s: ignored, you already have a workflow named %s" % (f, f.stem))
                    continue
                try:
                    self.workflows[f.stem] = load_file(f, source, trusted)
                except WorkflowError as e:
                    self.problems += e.problems
                except OSError as e:
                    self.problems.append("%s: %s" % (f, e))

    def find(self, name):
        return self.workflows.get(name)


def approved():
    try:
        return json.loads(approved_file().read_text())
    except (OSError, ValueError):
        return {}


def is_approved(wf):
    return wf.trusted or approved().get(str(wf.path)) == wf.hash


def approve(wf):
    data = approved()
    data[str(wf.path)] = wf.hash
    cfgmod.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    approved_file().write_text(json.dumps(data, indent=2))


# ------------------------------------------------------------------------------------------------ run log
class RunLog:
    def __init__(self, path):
        self.path = Path(path)
        self.id = self.path.stem

    @classmethod
    def create(cls):
        d = runs_dir()
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        return cls(d / (time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2) + ".jsonl"))

    def event(self, **obj):
        obj["time"] = round(time.time(), 2)
        data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)


def read_run(path):
    out = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
    except OSError:
        pass
    return out


def list_runs(limit=20):
    d = runs_dir()
    rows = []
    if d.is_dir():
        for p in sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            ev = read_run(p)
            start = next((e for e in ev if e.get("t") == "start"), {})
            end = next((e for e in reversed(ev) if e.get("t") == "end"), None)
            rows.append({"id": p.stem, "workflow": start.get("workflow", "?"), "status": end["status"] if end else "unfinished",
                         "updated": p.stat().st_mtime, "steps": sum(1 for e in ev if e.get("t") == "step"), "path": p})
    return rows


def resolve_run(ref):
    d = runs_dir()
    ref = str(ref).strip()
    if ref == "latest":
        rows = list_runs(1)
        if not rows:
            raise KeyError("no workflow runs yet")
        return rows[0]["path"]
    if not re.match(r"^[0-9a-f-]+$", ref):
        raise KeyError("%r is not a run id" % ref)
    hits = [p for p in d.glob("*.jsonl") if p.stem.startswith(ref)] if d.is_dir() else []
    if not hits:
        raise KeyError("no run starts with %s" % ref)
    if len(hits) > 1:
        raise ValueError("%d runs start with %s: type more of the id" % (len(hits), ref))
    return hits[0]


def prune_runs(keep_days):
    d = runs_dir()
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


# ------------------------------------------------------------------------------------------------ running
class Outcome:
    def __init__(self, status="ok", output="", code=None, error="", verdict=None, seconds=0.0):
        self.status, self.output, self.code, self.error, self.verdict, self.seconds = status, output, code, error, verdict, seconds


class Result:
    def __init__(self, status, error="", run_id=None, output="", steps=None, seconds=0.0):
        self.status, self.error, self.run_id, self.output, self.steps, self.seconds = status, error, run_id, output, steps or [], seconds

    @property
    def code(self):
        return {"ok": 0, "failed": 1, "aborted": 130, "blocked": 2, "declined": 2, "usage": 2}.get(self.status, 1)


def tail(text, n):
    return text if len(text) <= n else "[... %d earlier characters cut ...]\n%s" % (len(text) - n, text[-n:])


class Scope:
    """The values ${...} can refer to while a workflow runs."""

    def __init__(self, wf, args, cwd, run_id, overrides):
        self.wf, self.args, self.cwd, self.run_id = wf, args, str(cwd), run_id
        self.vars = dict(wf.vars, **overrides)
        self.results = {}

    def lookup(self, name):
        wf = self.wf
        if name == "args":
            return None
        if name == "cwd":
            return self.cwd
        if name == "date":
            return time.strftime("%Y-%m-%d")
        if name == "run":
            return self.run_id
        if name in wf.args:
            i = wf.args.index(name)
            return self.args[i] if i < len(self.args) else ""
        m = re.fullmatch(r"arg([1-9])", name)
        if m:
            i = int(m.group(1)) - 1
            return self.args[i] if i < len(self.args) else ""
        if name.startswith("vars."):
            return self.vars.get(name[5:], "")
        sid, _, field = name.rpartition(".")
        r = self.results.get(sid)
        if r is None:
            return ""
        v = r.get(field)
        return "" if v is None else str(v)

    def subst(self, text, quote=False):
        """quote=True (shell steps): arguments and step results are inserted as quoted words, so they can never become commands.
        vars.* are written by the workflow's author (or given with --var), so they are inserted as they are: a var may hold a command."""
        def rep(m):
            name = m.group(1)
            if name == "args":
                return " ".join(shlex.quote(a) for a in self.args) if quote else " ".join(self.args)
            val = self.lookup(name) or ""
            if not quote and name.endswith(".output"):
                val = tail(val, OUT_CAP)
            return shlex.quote(val) if quote and not name.startswith("vars.") else val
        return VAR_RE.sub(rep, text).replace("$${", "${")


class Runner:
    def __init__(self, agent, ui, interactive=False, assume_yes=False):
        self.agent, self.ui, self.interactive, self.assume_yes = agent, ui, interactive, assume_yes
        self.shared = None            # the conversation of steps with context = "shared"

    # ------------------------------------------------------------------ the plan shown before a run
    @staticmethod
    def plan(wf):
        lines = ["Workflow %s%s (%d steps, from %s)" % (wf.name, ": " + wf.description if wf.description else "", len(wf.steps), wf.path)]
        for s in wf.steps:
            first = (s.body.strip().splitlines() or [""])[0][:100]
            what = {"shell": "shell  $ " + first, "agent": "agent  " + first, "ask": "ask    " + first,
                    "parallel": "parallel  %d branches, join %s%s" % (len(s.branches), s.join, ", fail_fast" if s.fail_fast else "")}[s.kind]
            extra = []
            if s.on_fail:
                extra.append("on_fail -> " + s.on_fail)
            if s.next:
                extra.append("next -> " + s.next)
            if s.retries:
                extra.append("%d retries" % s.retries)
            if s.choices:
                extra.append("choices " + "/".join(s.choices))
            if s.kind == "agent" and s.tools is not None:
                extra.append("tools: " + (", ".join(s.tools) if s.tools else "none"))
            ask_tools = unallowed_tools(s)
            if ask_tools:
                extra.append("asks permission for: " + ", ".join(ask_tools))
            lines.append("  %-14s %s%s" % (s.id, what, ("   [" + "; ".join(extra) + "]") if extra else ""))
            for b in s.branches or []:
                bt = ("shell  $ " if b.kind == "shell" else "agent%s  " % (" (" + b.subagent + ")" if b.subagent else "")) + b.body.strip().splitlines()[0][:90]
                lines.append("      | %-10s %s" % (b.id, bt))
        return "\n".join(lines)

    def _confirm(self, wf):
        if self.assume_yes or self.agent.perms.mode == "yolo":
            return True
        if not self.interactive:
            return False
        self.ui.say(self.plan(wf))
        try:
            ans = input("Run this workflow? Its shell steps run commands on this machine. [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in ("y", "yes")

    # ------------------------------------------------------------------ run
    def run(self, wf, arg_text="", overrides=None, resume_path=None):
        ui, agent = self.ui, self.agent
        if not is_approved(wf):
            return Result("blocked", "the workflow %s comes from a project folder (%s) and is not approved yet: read it (/workflow show %s), then /workflow approve %s"
                          % (wf.name, wf.path, wf.name, wf.name))
        try:
            args = shlex.split(arg_text) if isinstance(arg_text, str) else list(arg_text)
        except ValueError as e:
            return Result("usage", "cannot read the arguments: %s" % e)
        for k in (overrides or {}):
            if k not in wf.vars:
                return Result("usage", "the workflow has no variable %r (it has: %s)" % (k, ", ".join(wf.vars) or "none"))
        # --- resuming: restore what the earlier run had done
        state = {"i": 0, "visits": {}, "results": {}, "executed": 0}
        if resume_path:
            err = self._restore(wf, resume_path, state)
            if err:
                return Result("usage", err)
            old = next((e for e in read_run(resume_path) if e.get("t") == "start"), {})
            args, overrides = old.get("args", []), old.get("vars_override", {})
        if len(args) < len(wf.args):
            return Result("usage", "usage: %s %s" % (wf.name, " ".join("<%s>" % a for a in wf.args)))
        if not resume_path and not self._confirm(wf):
            return Result("declined", "not started (confirm the plan, or add --yes)")
        log = self.log = RunLog.create()
        scope = Scope(wf, args, agent.ctx.cwd, log.id, overrides or {})
        scope.results = state["results"]
        if not self.interactive and agent.perms.mode != "yolo":
            for st0 in wf.steps:
                for st in st0.leaves():
                    tl = unallowed_tools(st) if wf.trusted else [t for t in tool_names(st.tools or []) if toolmod.TOOLS.get(t, {}).get("kind") not in ("read",)]
                    if tl:
                        ui.say(ui.c("33", "  ⚠ step %s may use %s, which asks permission, and there is no terminal to ask: those calls will be denied "
                                          "(add allow = [...] to the step%s, or run with --yolo)" % (st.qid, ", ".join(tl), "" if wf.trusted else " in a trusted workflow of yours")))
        log.event(t="start", workflow=wf.name, hash=wf.hash, args=args, vars_override=overrides or {}, cwd=str(agent.ctx.cwd),
                  resumed=str(resume_path.stem) if resume_path else None)
        ui.say(ui.c("1", "▶ workflow %s" % wf.name) + ui.c("2", "  (%d steps) · run %s" % (len(wf.steps), log.id)))
        t_start, i, visits, executed, ran = time.time(), state["i"], state["visits"], state["executed"], []
        final, status, error = "", "ok", ""
        try:
            while True:
                step = wf.steps[i]
                executed += 1
                if executed > wf.max_steps:
                    status, error = "failed", "stopped after %d step runs (max_steps): the workflow may be looping" % wf.max_steps
                    break
                visits[step.id] = visits.get(step.id, 0) + 1
                if visits[step.id] > step.max_visits:
                    target = step.on_exhausted or FAIL
                    error = "step %s ran %d times (max_visits)" % (step.id, step.max_visits)
                    ui.say(ui.c("33", "  ⚠ %s: %s -> %s" % (step.id, error, target)))
                    log.event(t="exhausted", id=step.id, goto=target)
                    if target == FAIL:
                        status = "failed"
                        break
                    if target == END:
                        error = ""
                        break
                    i = wf.index[target]
                    continue
                log.event(t="enter", id=step.id, visit=visits[step.id])
                ui.say(ui.c("36", "  ▶ %s" % step.id) + ui.c("2", " [%s]%s" % (step.kind, "  visit %d" % visits[step.id] if visits[step.id] > 1 else "")))
                out = self._execute(wf, step, scope, visits[step.id])
                scope.results[step.id] = {"output": out.output, "code": out.code, "status": out.status, "verdict": out.verdict,
                                          "visits": visits[step.id], "error": out.error}
                if out.output.strip():
                    final = out.output
                ran.append((step.id, out.status, out.seconds))
                if out.status == "aborted":
                    log.event(t="step", id=step.id, status="aborted", seconds=round(out.seconds, 2), next=None)
                    status, error = "aborted", out.error or "interrupted"
                    break
                target = self._route(wf, step, out, i)
                log.event(t="step", id=step.id, visit=visits[step.id], status=out.status, code=out.code, verdict=out.verdict,
                          output=tail(out.output, LOG_CAP), error=out.error, seconds=round(out.seconds, 2), next=target)
                mark = ui.c("32", "✓") if out.status == "ok" else ui.c("31", "✗")
                detail = out.error if out.status != "ok" else ("verdict: %s" % out.verdict if out.verdict else "")
                ui.say("    %s %s%s  %s" % (mark, out.status, (" (" + detail + ")") if detail else "", ui.c("2", "%.1fs → %s" % (out.seconds, target))))
                if target == END:
                    break
                if target == FAIL:
                    status, error = "failed", "step %s failed%s" % (step.id, (": " + out.error) if out.error else "")
                    break
                i = wf.index[target]
        except KeyboardInterrupt:
            status, error = "aborted", "interrupted"
        secs = time.time() - t_start
        log.event(t="end", status=status, error=error, seconds=round(secs, 2), executed=executed)
        mark = {"ok": ui.c("32", "✓ workflow ok"), "failed": ui.c("31", "✗ workflow failed"), "aborted": ui.c("33", "■ workflow stopped")}[status]
        ui.say("%s%s  %s" % (mark, (": " + error) if error else "", ui.c("2", "%.1fs · %d step runs · log %s" % (secs, executed, log.path))))
        return Result(status, error, log.id, final, ran, secs)

    # ------------------------------------------------------------------ one step
    def _execute(self, wf, step, scope, visit):
        t0 = time.time()
        try:
            if step.kind == "shell":
                out = self._shell(step, scope)
            elif step.kind == "agent":
                out = self._agent(wf, step, scope)
            elif step.kind == "parallel":
                out = self._parallel(wf, step, scope, visit)
            else:
                out = self._ask(step, scope)
        except KeyboardInterrupt:
            out = Outcome("aborted", error="interrupted")
        out.seconds = time.time() - t0
        return out

    def _shell(self, step, scope, ui=None, cancel=None):
        ui = ui or self.ui
        last = Outcome("fail", error="not run")
        for attempt in range(1, step.retries + 2):
            cmd = scope.subst(step.body, quote=True).strip()
            ui.say(ui.c("2", "    $ " + cmd.splitlines()[0][:140] + (" ..." if "\n" in cmd else "")) + (ui.c("2", "  (attempt %d of %d)" % (attempt, step.retries + 1)) if step.retries else ""))
            why = safety_block("bash", {"command": cmd}, self.agent.ctx)
            if why:
                return Outcome("fail", error="blocked by a safety rule: " + why)
            try:
                code, out, timed_out = toolmod.run_command(cmd, self.agent.ctx.cwd, step.timeout, cancel)
            except toolmod.Cancelled:
                return Outcome("aborted", error="cancelled")
            out = tail(out, OUT_CAP)
            for ln in out.strip().splitlines()[-ui.tool_lines:]:
                ui.say(ui.c("2", "      " + ln[:200]))
            if timed_out:
                last = Outcome("fail", out, None, "timed out after %d s" % step.timeout)
            elif code in step.ok_codes:
                return Outcome("ok", out, code)
            else:
                last = Outcome("fail", out, code, "exit code %s" % code)
            if attempt <= step.retries:
                ui.say(ui.c("33", "    ↻ %s: trying again" % last.error))
                if step.retry_delay:
                    time.sleep(step.retry_delay)
        return last

    def _agent(self, wf, step, scope, ui=None, agent=None):
        ui, agent = ui or self.ui, agent or self.agent
        rules, system_extra = [], None
        defn = None
        if step.subagent:
            defn = agent.agents.get(step.subagent)
            if defn is None:
                return Outcome("fail", error="no sub-agent named %r (see /agents)" % step.subagent)
            system_extra = "\n" + defn.prompt + "\n"
            rules = grant_rules(defn.allow)
        if step.allow:
            if wf.trusted:
                rules = rules + grant_rules(step.allow)
            else:
                ui.info("    note: allow in step %s is ignored because the workflow comes from the project folder" % step.id)
        tools = None
        if step.tools is not None:
            tools = tool_names(step.tools)
        elif defn is not None and defn.tools:
            tools = set(defn.tools)
        shared = step.context == "shared"
        last = Outcome("fail", error="not run")
        for attempt in range(1, step.retries + 2):
            prompt = scope.subst(step.body)
            if attempt > 1:
                note = scope.subst(step.retry_prompt) if step.retry_prompt else "Your previous attempt failed (%s). Try again." % last.error
                prompt += "\n\n[Attempt %d] %s" % (attempt, note)
            with agent.perms.granted(rules):
                res = agent.run_step(prompt, messages=self.shared if shared else None, tools=tools, model=step.model or wf.model,
                                     verdicts=list(step.choices) or None, system_extra=system_extra)
            if shared:
                self.shared = res["messages"]
            if res["status"] == "interrupted":
                return Outcome("aborted", res["text"], error="interrupted")
            if res["status"] == "ok":
                return Outcome("ok", res["text"], None, "", res["verdict"])
            last = Outcome("fail", res["text"], None, res["error"] or res["status"])
            if attempt <= step.retries:
                ui.say(ui.c("33", "    ↻ %s: trying again" % last.error))
        return last

    def _branch(self, wf, group, b, scope, cancel):
        t0 = time.time()
        cui = ChildUI(self.ui, b.qid)
        try:
            if b.kind == "shell":
                out = self._shell(b, scope, cui, cancel)
            else:
                out = self._agent(wf, b, scope, cui, self.agent.spawn(cui, cancel))
        except Exception as e:     # a bug or a crash in one branch must not take the others down
            out = Outcome("fail", error="%s: %s" % (type(e).__name__, e))
        if out.status == "aborted":
            out.status = "cancelled"
        out.seconds = time.time() - t0
        return out

    def _parallel(self, wf, step, scope, visit):
        """Run the branches at the same time (at most max_parallel at once) and combine them into one result."""
        ui = self.ui
        cancel = threading.Event()
        limit = step.max_parallel or int(self.agent.cfg.get("agents", {}).get("max_parallel", 3))
        sem, lock, outs = threading.Semaphore(max(1, limit)), threading.Lock(), {}

        def work(b):
            with sem:
                if cancel.is_set():
                    out = Outcome("cancelled", error="not started: the group was stopped")
                else:
                    out = self._branch(wf, step, b, scope, cancel)
                with lock:
                    outs[b.id] = out
                    if (step.join == "all" and step.fail_fast and out.status == "fail") or (step.join == "any" and out.status == "ok"):
                        cancel.set()
                self.log.event(t="branch", qid=b.qid, parent=step.id, id=b.id, visit=visit, status=out.status, code=out.code, verdict=out.verdict,
                               output=tail(out.output, LOG_CAP), error=out.error, seconds=round(out.seconds, 2))
        ui.say(ui.c("2", "    %d branches at the same time (max %d)%s" % (len(step.branches), limit,
                                                                       ", the first success stops the others" if step.join == "any" else
                                                                       ", the first failure stops the others" if step.fail_fast else "")))
        threads = [threading.Thread(target=work, args=(b,), daemon=True) for b in step.branches]
        for t in threads:
            t.start()
        try:
            while any(t.is_alive() for t in threads):
                for t in threads:
                    t.join(0.2)
        except KeyboardInterrupt:
            cancel.set()
            end = time.time() + 3
            for t in threads:
                t.join(max(0.0, end - time.time()))
            raise
        parts, failed = [], []
        for b in step.branches:
            o = outs.get(b.id) or Outcome("fail", error="did not finish")
            scope.results[b.qid] = {"output": o.output, "code": o.code, "status": o.status, "verdict": o.verdict, "visits": visit, "error": o.error}
            mark = ui.c("32", "✓") if o.status == "ok" else ui.c("33" if o.status == "cancelled" else "31", "✗")
            ui.say("      %s %s: %s%s  %s" % (mark, b.id, o.status, (" (" + o.error + ")") if o.error and o.status != "ok" else "", ui.c("2", "%.1fs" % o.seconds)))
            parts.append("## %s (%s)\n%s" % (b.id, o.status, o.output.strip()))
            if o.status != "ok":
                failed.append("%s: %s" % (b.id, o.error or o.status))
        okc = sum(1 for b in step.branches if (outs.get(b.id) or Outcome("fail")).status == "ok")
        good = okc == len(step.branches) if step.join == "all" else okc >= 1
        return Outcome("ok" if good else "fail", "\n\n".join(parts), None, "" if good else "; ".join(failed))

    def _ask(self, step, scope):
        ui = self.ui
        question = scope.subst(step.body).strip()
        choices = list(step.choices)
        if not self.interactive:
            if step.default is not None and (not choices or step.default in choices):
                ui.say("    %s -> %s (default, no terminal)" % (question.splitlines()[0][:80], step.default))
                return Outcome("ok", step.default, None, "", step.default if choices else None)
            return Outcome("fail", error="it needs an answer and there is no terminal (give the step a default)")
        while True:
            try:
                ans = input("    ? %s%s " % (question, (" [" + "/".join(choices) + "]") if choices else "")).strip()
            except EOFError:
                return Outcome("fail", error="no answer")
            if not ans and step.default is not None:
                ans = step.default
            if not choices:
                return Outcome("ok", ans, None, "", None)
            hit = next((c for c in choices if c.lower() == ans.lower()), None)
            if hit:
                return Outcome("ok", hit, None, "", hit)
            ui.say("    please answer with one of: " + ", ".join(choices))

    # ------------------------------------------------------------------ where to go next
    def _route(self, wf, step, out, i):
        if out.status != "ok":
            return step.on_fail or FAIL
        if step.choices and out.verdict in step.choices:
            return step.choices[out.verdict]
        for pattern, goto in step.routes:
            if re.search(pattern, out.output, re.M | re.I):
                return goto
        if step.next:
            return step.next
        return wf.steps[i + 1].id if i + 1 < len(wf.steps) else END

    # ------------------------------------------------------------------ resume
    def _restore(self, wf, path, state):
        ev = read_run(path)
        start = next((e for e in ev if e.get("t") == "start"), None)
        if not start:
            return "that run has no start record"
        if start.get("workflow") != wf.name:
            return "that run belongs to the workflow %r, not %r" % (start.get("workflow"), wf.name)
        if start.get("hash") != wf.hash:
            return "the workflow file changed since that run started: resuming could mix two versions (run it again from the start instead)"
        end = next((e for e in reversed(ev) if e.get("t") == "end"), None)
        if end and end.get("status") == "ok":
            return "that run already finished successfully"
        pointer = None
        for e in ev:
            t = e.get("t")
            if t == "enter":
                pointer = e["id"]
                state["visits"][e["id"]] = e.get("visit", state["visits"].get(e["id"], 0) + 1) - 1   # this entry did not finish
            elif t == "branch":
                state["results"][e["qid"]] = {"output": e.get("output", ""), "code": e.get("code"), "status": e.get("status"),
                                              "verdict": e.get("verdict"), "visits": e.get("visit", 1), "error": e.get("error", "")}
            elif t == "step":
                state["visits"][e["id"]] = e.get("visit", 1)
                state["results"][e["id"]] = {"output": e.get("output", ""), "code": e.get("code"), "status": e.get("status"),
                                             "verdict": e.get("verdict"), "visits": e.get("visit", 1), "error": e.get("error", "")}
                state["executed"] += 1
                nxt = e.get("next")
                pointer = nxt if nxt in wf.index else (e["id"] if e.get("status") != "ok" or nxt == FAIL else None)
        if pointer is None or pointer not in wf.index:
            return "nothing left to resume"
        state["i"] = wf.index[pointer]
        return None
