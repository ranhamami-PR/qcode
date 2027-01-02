"""qcode configuration: one TOML file that says which model(s) to use and how the agent behaves."""
import os
import tomllib
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("QCODE_HOME") or (Path.home() / ".qcode")).expanduser()
DEFAULT_PATH = CONFIG_DIR / "config.toml"
PROVIDERS = ("ollama", "openai")
PERMISSION_MODES = ("ask", "auto-edit", "yolo", "plan")


class ConfigError(Exception):
    pass


EXAMPLE_TOML = r'''# qcode configuration (TOML). Edit this file to choose the model.
# Restart qcode, or type /model NAME inside it, to apply a change.

default_model = "qwen4"          # which [models.NAME] table is used at start
max_steps = 40                   # most tool-use steps the agent may take for one question
# env_files = ["~/aihub/keys.env"]   # files with NAME=value lines that hold API keys (never put keys in this file)

[ui]
show_thinking = false            # print the model's reasoning text (dim) when it produces any
tool_output_lines = 12           # lines of each tool result shown on screen (the model still gets the whole result)

[skills]
# Skills are NAME/SKILL.md folders, custom commands are NAME.md files. qcode reads ~/.qcode/{skills,commands} and
# <project>/.qcode/{skills,commands}; with claude_compat it also reads the same folders under ~/.claude and <project>/.claude.
enabled = true
claude_compat = true
dirs = []                        # extra folders holding NAME/SKILL.md folders or flat NAME.md skills, e.g. ["~/skills"]

[mcp]
# MCP servers add tools (and prompts, resources) from other programs. Definitions are read from ~/.mcp.json and ~/.qcode/mcp.json
# (the .mcp.json format Claude Code uses) and from the [mcp.servers.NAME] tables below. A .mcp.json in a PROJECT folder is only
# started after you approve it with /mcp approve NAME. Use ${VAR} for secrets; the value comes from the environment or env_files.
enabled = true
user_files = true
default_enabled = false          # false: every server starts switched OFF (no memory, no tokens) until /mcp enable NAME; true: start all
startup_timeout = 30             # seconds a server may take to answer when it starts (the first npx run can be slow)
call_timeout = 120               # seconds one tool call may take

# Browser servers (need Node: brew install node). The first run downloads them with npx, so the first start can be slow.
[mcp.servers.playwright]
command = "npx"
args = ["@playwright/mcp@latest"]

[mcp.servers.puppeteer]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-puppeteer"]

# [mcp.servers.files]
# command = "npx"
# args = ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/project"]
# env = { SOME_TOKEN = "${SOME_TOKEN}" }
#
# [mcp.servers.remote]
# type = "http"                  # streamable HTTP; the legacy "sse" transport and OAuth sign-in are not supported
# url = "https://example.com/mcp"
# headers = { Authorization = "Bearer ${EXAMPLE_TOKEN}" }

[sessions]
# Every conversation is saved as you go in ~/.qcode/sessions/ (readable only by you) so you can continue it later:
#   qcode -c (the latest one in this folder), qcode -r (pick one), /resume inside qcode. They hold what the model saw: file contents and command output.
enabled = true                   # false = save nothing (same as qcode --no-session)
keep_days = 30                   # sessions not touched for this many days are deleted when qcode starts; 0 = keep them forever

[workflows]
# Pipelines of steps that CODE runs (shell commands, model tasks, questions) with branches and retries: ~/.qcode/workflows/NAME.toml,
# and ./.qcode/workflows/NAME.toml in a project (a project's workflows must be approved first: /workflow approve NAME).
# Run one with  qcode -w NAME args  or  /workflow NAME args.  Each run is logged in ~/.qcode/runs (deleted after keep_days like sessions).
enabled = true
dirs = []                        # extra folders with NAME.toml workflows

[agents]
# Sub-agents: helpers the model hands a job to with the task tool (each has its own empty conversation and returns only its answer).
# Definitions are NAME.md files in ~/.qcode/agents (and ~/.claude/agents with claude_compat), or in a project's .qcode/agents. /agents lists them.
enabled = true
claude_compat = true
dirs = []
max_parallel = 3                 # task calls of one reply that run at the same time (one local model mostly serves them one after another)
max_depth = 1                    # 1 = a sub-agent cannot start sub-agents
max_steps = 25                   # most tool-use steps one sub-agent may take

[hooks]
# Hooks are your own commands that run at fixed points: PreToolUse (block a tool call, approve it, or force a question), PostToolUse, UserPromptSubmit,
# Stop, SubagentStop, SessionStart, PreCompact, Notification. They get a JSON description on stdin and answer with an exit code (2 = block, stderr goes
# to the model) or JSON, the same as Claude Code hooks. They can never override the safety blocks. See the Hooks section of the README.
enabled = true
claude_compat = false            # true: also use the hooks in ~/.claude/settings.json (those of a project's .claude/settings.json need /hooks approve)
timeout = 30                     # seconds a hook may run before it is ignored

# [[hooks.PreToolUse]]
# matcher = "bash"               # a regex over the tool name (qcode or Claude names, e.g. "Bash|Edit"); empty = every tool
# command = "~/.qcode/hooks/guard.sh"
# timeout = 10
#
# [[hooks.Notification]]         # a permission question is shown: tell yourself
# command = "osascript -e 'display notification \"qcode needs you\" with title \"qcode\"'"

[permissions]
# ask       = confirm file edits, shell commands and web fetches
# auto-edit = also allow file edits inside the working folder without asking
# yolo      = allow everything except the built-in safety blocks (rm -rf /, sudo, curl | sh, writes to ~/.ssh ...)
# plan      = read-only: the model may only look (read, search, sub-agents) and must present a plan for you to approve first
mode = "ask"
allow = ["read_file", "glob", "grep", "todo_write"]   # tools that never ask; patterns work: "mcp__github__*"
deny = []                                              # tools that are always refused, e.g. ["bash"] or ["mcp__slack__*"]

# ---- models -------------------------------------------------------------------------------------------------
# provider = "ollama"  : Ollama's native API (supports context size and thinking)
# provider = "openai"  : any OpenAI-compatible API (OpenRouter, Groq, Gemini, llama.cpp, LM Studio, Ollama /v1)

[models.qwen4]
provider = "ollama"
base_url = "http://127.0.0.1:11434"
model = "qwen4:35b-a3b"
context_tokens = 32768           # sent as num_ctx; a bigger window uses more memory
think = false                    # false | true | "low" | "high"
keep_alive = "30m"

[models.gemma4]
provider = "ollama"
base_url = "http://127.0.0.1:11434"
model = "gemma4:26b"
context_tokens = 32768

# More models. The cloud ones need an API key: until it is found, /model marks them [missing key: NAME] and says where to
# save it. Keys never go in this file: put NAME=value lines in a file listed in env_files (top of this file) or export them.
# Delete a table you do not want in the /model list.

# Apple's on-device model through a local OpenAI-compatible server (about 4K tokens; it must be running on port 11435).
# A window this small cannot take the full request (system prompt + all tool schemas + skills + MCP): lean = true sends
# a short prompt and only a few tools, and drops the oldest messages to fit context_tokens instead of summarising.
[models.apfel]
provider = "openai"
base_url = "http://127.0.0.1:11435/v1"
model = "apple-foundationmodel"
context_tokens = 4096
lean = true
lean_tools = ["read_file", "glob", "grep"]   # optional; default: read_file, write_file, edit_file, bash, glob, grep

# Groq: key from https://console.groq.com/keys. The free tier allows 8000 tokens per minute, so it needs lean = true.
[models.groq]
provider = "openai"
base_url = "https://api.groq.com/openai/v1"
model = "openai/gpt-oss-120b"
api_key_env = "GROQ_API_KEY"
context_tokens = 6000
lean = true

# OpenRouter: key from https://openrouter.ai/keys. The deepseek model below uses the same key.
[models.openrouter]
provider = "openai"
base_url = "https://openrouter.ai/api/v1"
model = "openrouter/free"
api_key_env = "OPENROUTER_API_KEY"
context_tokens = 24000

[models.deepseek]
provider = "openai"
base_url = "https://openrouter.ai/api/v1"
model = "deepseek/deepseek-chat"
api_key_env = "OPENROUTER_API_KEY"
context_tokens = 24000
'''

DEFAULTS = {
    "default_model": "",
    "max_steps": 40,
    "env_files": [],
    "tool_result_max_chars": 30000,
    "ui": {"show_thinking": False, "tool_output_lines": 12},
    "skills": {"enabled": True, "claude_compat": True, "dirs": []},
    "mcp": {"enabled": True, "default_enabled": False, "user_files": True, "startup_timeout": 30, "call_timeout": 120, "servers": {}},
    "sessions": {"enabled": True, "keep_days": 30},
    "workflows": {"enabled": True, "dirs": []},
    "agents": {"enabled": True, "claude_compat": True, "dirs": [], "max_parallel": 3, "max_depth": 1, "max_steps": 25},
    "hooks": {"enabled": True, "claude_compat": False, "timeout": 30},
    "permissions": {"mode": "ask", "allow": ["read_file", "glob", "grep", "todo_write"], "deny": []},
    "models": {},
}


def _merge(base, over):
    out = {}
    for k, v in base.items():
        if isinstance(v, dict) and k != "models":
            out[k] = _merge(v, over.get(k, {}) if isinstance(over.get(k), dict) else {})
        else:
            out[k] = over.get(k, v)
    for k, v in over.items():
        if k not in out:
            out[k] = v
    return out


def validate(cfg):
    models = cfg.get("models")
    if not isinstance(models, dict) or not models:
        raise ConfigError("no [models.NAME] table in the config: add at least one model")
    for name, m in models.items():
        if not isinstance(m, dict):
            raise ConfigError("[models.%s] must be a table" % name)
        if m.get("provider") not in PROVIDERS:
            raise ConfigError("[models.%s] provider must be one of %s" % (name, ", ".join(PROVIDERS)))
        if not m.get("model"):
            raise ConfigError("[models.%s] needs model = \"...\"" % name)
        if not m.get("base_url"):
            if m["provider"] == "ollama":
                m["base_url"] = "http://127.0.0.1:11434"
            else:
                raise ConfigError("[models.%s] needs base_url = \"...\"" % name)
    if not cfg.get("default_model"):
        cfg["default_model"] = next(iter(models))
    if cfg["default_model"] not in models:
        raise ConfigError("default_model %r is not defined under [models]" % cfg["default_model"])
    if cfg["permissions"].get("mode") not in PERMISSION_MODES:
        raise ConfigError("[permissions] mode must be one of %s" % ", ".join(PERMISSION_MODES))
    return cfg


def load(path=None):
    """Load the config (creating the default file on first run). Returns the config dict."""
    p = Path(path).expanduser() if path else DEFAULT_PATH
    created = False
    if not p.exists():
        if path:
            raise ConfigError("config file not found: %s" % p)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(EXAMPLE_TOML, encoding="utf-8")
        created = True
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ConfigError("%s: %s" % (p, e))
    cfg = validate(_merge(DEFAULTS, raw))
    cfg["_path"] = str(p)
    cfg["_created"] = created
    return cfg


def keys_file():
    """<config folder>/keys.env: always read, and where qcode saves a key it asked for (~/.qcode_tests/keys.env for a copy with its own config home)."""
    return CONFIG_DIR / "keys.env"


def tilde(path):
    p = str(path)
    home = str(Path.home())
    return "~" + p[len(home):] if p.startswith(home + os.sep) else p


def save_key(name, value):
    """Write NAME=value into keys.env (replacing an old NAME line), readable by the owner only. Returns the path."""
    value = (value or "").strip()
    if not name.replace("_", "").isalnum() or not value or any(ch in value for ch in "\r\n\0"):
        raise ValueError("not a usable key name or value")
    path = keys_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.split("=", 1)[0].strip() != name]
    except OSError:
        lines = []
    lines.append("%s=%s" % (name, value))
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(str(path), 0o600)
    return path


def load_env(cfg):
    """Environment variables plus NAME=value lines from keys.env and the env_files (real environment wins)."""
    env = {}
    for f in [keys_file()] + list(cfg.get("env_files") or []):
        try:
            for line in Path(f).expanduser().read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip().strip("'\"")
        except OSError:
            pass
    env.update(os.environ)
    return env


def api_key(mcfg, env):
    name = mcfg.get("api_key_env")
    return env.get(name) if name else None


def missing_key(mcfg, env):
    """The name of the API key variable this model needs but cannot find (None when it has the key or needs none)."""
    name = mcfg.get("api_key_env")
    return name if name and not (env.get(name) or "").strip() else None


def missing_key_help(name, cfg=None):
    """Where to save the missing key. Only called when the key was looked for and not found, so a key that exists never gets this."""
    return ("the API key %s is not set. Save it as the line  %s=your-key  in %s (qcode reads that file by itself; "
            "chmod 600 it), or export %s in the shell, then restart qcode. In a terminal qcode asks for the key and saves it there."
            % (name, name, tilde(keys_file()), name))
