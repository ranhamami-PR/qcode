# qcode — a terminal coding agent for any model

A small Claude-Code-style terminal app. You tell it which model to use in a config file; it then reads and edits files,
runs commands and searches the web for you, asking permission first. Written in Python (standard library plus
`prompt_toolkit` for the prompt). Version 0.1.

Install: `git clone https://github.com/ranhamami-PR/qcode.git ~/qcode && cd ~/qcode && ./install.sh` (details in "Install from scratch" below). `install.sh` makes the venv
and the launcher `~/bin/qcode`, which runs the code in the folder you cloned.

*The author's own setup (users can ignore this):* the code is edited on a laptop in `~/home/qcode/` and copied to the M1 Max host with
`scp -r ~/home/qcode orhamami@orhamamis-MacBook-Pro.local:` (the venv on the host is kept). `~/home/qwen4.sh` is a helper script on that laptop; it is not part of this repo.

## Install from scratch (Qwen4 + qcode on a Mac)

Tested path on the M1 Max (macOS 26.4, 64 GB). **Qwen4 `qwen4:35b-a3b` needs Ollama 0.40.22 or newer** and about 36 GB of disk (about 25 GB of memory when loaded). On an old macOS (13 or older) Homebrew compiles
everything from source (hours): upgrade macOS first.
```bash
# 1. Homebrew (the installer asks for your sudo password: run it yourself in Terminal, never script the password)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
export PATH=/opt/homebrew/bin:$PATH        # ssh sessions do not have it by default

# 2. Ollama as a service, then check the version (must be >= 0.40.22 for Qwen4)
brew install ollama && brew services start ollama
ollama --version                           # brew upgrade ollama if older; then brew services restart ollama

# 3. The model (36 GB). If "ollama show qwen4:35b-a3b" says "not found" afterwards, pull again: it repairs a missing layer
ollama pull qwen4:35b-a3b
ollama show qwen4:35b-a3b | head           # capabilities: completion, vision, tools, thinking
ollama run qwen4:35b-a3b --think=false     # quick test; a thinking model reasons first, so a plain "1+1" takes ~25 s with thinking on
ollama ps                                  # while loaded it should say 100% GPU

# 4. qcode: clone the repo, then install.sh makes the venv (with prompt_toolkit) and the `qcode` command
brew install python@3.11
brew install node                          # npx, which starts the MCP servers (playwright, puppeteer) from the default config
git clone https://github.com/ranhamami-PR/qcode.git ~/qcode && cd ~/qcode
./install.sh                               # writes the launcher ~/bin/qcode; it tells you if ~/bin is not on your PATH yet
#   ./install.sh --name qcode_tests --config-home ~/.qcode_tests   # a second, separate copy (own command name and own config)
#   ./install.sh --force                   # replace an existing launcher; --bin DIR puts it somewhere other than ~/bin

# 5. The first run writes ~/.qcode/config.toml with qwen4 and gemma4 already defined (default_model = "qwen4") and the playwright and puppeteer MCP servers
cd ~/some/project && qcode

# 6. Check it: the whole test suite (fake model servers; needs local sockets)
cd ~/qcode && PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 -I tests/run_tests.py
```
Other models in the same config style: `ollama pull gemma4:26b` (also sees images), `gpt-oss:20b`, `deepseek-r1:32b`. For a remote model add a `[models.NAME]` table with `provider = "openai"`, `base_url`, `api_key_env`
(the key goes in an `env_files` file or the environment, never in the config). Ollama keeps models in `~/.ollama`; `brew services stop ollama` frees the memory.

## Start it

```bash
# on the M1 Max
cd ~/some/project && ~/bin/qcode                 # interactive
~/bin/qcode -p "what does main.py do?"           # one question, prints the answer, exits
~/bin/qcode --yolo -p "run the tests and fix failures" < /dev/null   # no permission prompts (careful)
cat error.log | ~/bin/qcode --stdin -p "explain this error"

# the author's laptop helper, not in this repo (also unloads other models and refuses to start while a movie renders)
~/home/qwen4.sh --agent some/project             # folder is relative to the host's home folder
```

Options: `-m NAME` model from the config · `--config FILE` · `--cwd DIR` · `--mode ask|auto-edit|yolo|plan` · `--yolo` · `-c` continue · `-r [ID]` resume · `--no-session` · `--list-sessions` · `-w NAME [ARGS]` run a workflow (`--yes`, `--var NAME=VALUE`, `--resume-run ID`, `--list-workflows`) · `--list-models` · `--version`.

## Choose the model: `~/.qcode/config.toml`

Created on first run. Edit it, then restart qcode or type `/model NAME`.

```toml
default_model = "qwen4"

[models.qwen4]
provider = "ollama"                  # Ollama's native API: supports context size and thinking
base_url = "http://127.0.0.1:11434"
model = "qwen4:35b-a3b"
context_tokens = 32768               # num_ctx; bigger = more memory
think = false                        # false | true | "low" | "high"

[models.openrouter]
provider = "openai"                  # any OpenAI-compatible API: OpenRouter, Groq, Gemini, llama.cpp, LM Studio ...
base_url = "https://openrouter.ai/api/v1"
model = "openrouter/free"
api_key_env = "OPENROUTER_API_KEY"   # the key comes from the environment or from env_files, never from this file
```

**Small models.** A model with a very small window (about 4K tokens) or a strict tokens-per-minute limit (a free Groq tier allows 8000) cannot take the full qcode request. Set `lean = true` on it: qcode then sends a short system prompt and only six tools (no skills, sub-agents or MCP), drops the oldest messages to fit `context_tokens`, and never asks the model for a summary (that request would overflow too). `lean_tools = [...]` picks the tools; a very small model does better with read-only ones (`["read_file", "glob", "grep"]`).
Top-level `env_files = ["~/aihub/keys.env"]` loads `NAME=value` lines (for the API keys). Other settings: `max_steps`,
`[ui] show_thinking / tool_output_lines`, `[permissions] mode / allow / deny`. The model must support tool calling
(Qwen4, Gemma4, gpt-oss and most current models do).

## Cloud models: groq, openrouter, deepseek (they need an API key)

qwen4 and gemma4 run on your Mac through Ollama and need no key. `groq`, `openrouter` and `deepseek` are in the config the first run writes, but each needs an API key before it answers. `apfel` (Apple's on-device model) needs its local server running on port 11435.

- **Groq**: key from https://console.groq.com/keys, variable `GROQ_API_KEY`.
- **OpenRouter**: key from https://openrouter.ai/keys, variable `OPENROUTER_API_KEY`. `deepseek` is reached through OpenRouter, so it uses this same key: there is no separate DeepSeek key.

**Easiest: let qcode ask.** `/model groq` (or send a message to a model whose key is missing) and qcode asks `GROQ_API_KEY is not set. Paste the key to save it in ~/.qcode/keys.env (input is hidden, Enter to skip):`. Paste the key and it is saved in `keys.env` inside the config folder (`~/.qcode/keys.env`; `~/.qcode_tests/keys.env` for a copy installed with `--config-home ~/.qcode_tests`), readable by you only, and used straight away. The next run finds it.

**By hand:** put one `NAME=value` per line in that same `keys.env` and `chmod 600` it. qcode reads this file by itself; no setting is needed.
```bash
mkdir -p ~/.qcode && cat > ~/.qcode/keys.env <<'EOF'
GROQ_API_KEY=paste-your-groq-key
OPENROUTER_API_KEY=paste-your-openrouter-key
EOF
chmod 600 ~/.qcode/keys.env
```
Other places work too: export the variable in the shell (it wins over the file), or list more files in `env_files = ["~/aihub/keys.env"]` at the top of `config.toml`. The key itself never goes in `config.toml`.

**A missing key is reported, not hidden.** Before a key is set the models are still listed: `/model` marks them `[missing key: NAME]`. When you skip the question, or there is no terminal (`qcode -p`), qcode stops before anything is sent and says which file to put the key in. A key that exists is never asked for. (Without this check a provider only answers with a confusing `HTTP 401`.) A key that is set but wrong still comes back from the provider as a 401 or 403.

Free tiers have limits (Groq: tokens per minute; `openrouter/free`: whichever free model is available). A `413` or `429` means the limit, not a broken setup: wait a minute, or use a smaller conversation (`/clear`). Groq's free tier is why its table has `lean = true` (see "Small models").

## The `/` menu

Type `/` and a menu opens with every command and its description; keep typing to filter, Tab or arrows to choose.

| Command | What it does |
|---|---|
| `/help` | commands and keys |
| `/model [name]` | list or switch models (the conversation continues) |
| `/clear` | new conversation (the old one stays saved) |
| `/sessions [all\|delete ID]`, `/resume [number\|id]`, `/rename NAME`, `/export [file]` | saved conversations: list, continue, name, write as Markdown |
| `/workflow [NAME args \| show \| approve \| runs \| resume]` (`/wf`) | run a saved pipeline of steps (shell, model, question) with branches and retries |
| `/compact [what to keep]` | have the model summarize the history to free context (also automatic at 85% full) |
| `/tools` | the tools and whether each asks permission |
| `/permissions [ask\|auto-edit\|yolo]` | show or change the permission mode (also Shift+Tab) |
| `/think [off\|on\|low\|medium\|high]` | thinking level (Ollama models) |
| `/thinking [on\|off]` | show or hide the model's reasoning text |
| `/status`, `/usage`, `/config` | model, folder, context use, token counts, config file |
| `/skills [name]`, `/reload` | list the skills and custom commands found (or show one); read their folders again |
| `/mcp [tools\|approve\|restart\|reload] [name]` | MCP servers: state, tools, approve a project server, restart, reload |
| `/agents [name\|reload]` | the sub-agents the model can start with the task tool; show one |
| `/hooks [approve\|reload]` | the hooks (your commands that run before/after tool calls ...); approve a project's hooks |
| `/plan [what to plan\|off]` | plan mode: the model may only look, then presents a plan for you to approve |
| `/init [file.md]` | the model studies the folder and writes (or improves) the project instructions file, QCODE.md by default |
| `/exit` | quit |

Also: `!command` runs a shell command yourself · Alt+Enter (or Ctrl+J) inserts a new line · Ctrl+C stops the model or a running
command · Ctrl+D quits. A first word that contains a slash (`/etc/hosts is odd`) is sent to the model as normal text.

## Tools the model can use

`read_file`, `write_file`, `edit_file` (exact text replacement; the file must be read first and unchanged since),
`bash` (120 s timeout, secrets removed from its environment), `glob`, `grep`, `web_fetch` (uses `~/bin/webtext`, so JavaScript
pages go through Obscura when needed), `todo_write`.

## Permissions and safety

- `ask` (default): reading, glob, grep and todo never ask; edits, writes, shell commands and web fetches show a preview
  (a diff for edits, the exact command for bash) and ask: `y`, `a` (always this session; for bash only that exact command),
  `n`, or type what the model should do instead.
- `auto-edit`: also allows edits inside the working folder. `yolo`: allows everything except the blocks below.
- **Blocked in every mode:** `sudo`, `rm -rf` on `/`, `~` or system folders, disk formatting, `dd` to devices, fork bombs,
  shutdown/reboot, `curl | sh`, writing under `~/.ssh`, `~/.aws`, `~/.gnupg`, `/etc`, `/System`, `/Library`, `/usr`, `/bin`, `/sbin`,
  and reading SSH keys, `keys.env`, `.env`, `.netrc`, `*.pem`, `*.key`, `credentials`, ... (a cloud model would send them off the machine).
- A tool the config lists under `deny` is always refused. It is not a sandbox: in `ask` mode you are the safety net, so read the preview.
- Plain `ollama run` and AI Hub's memory rules do not apply inside qcode. The author's laptop helper `~/home/qwen4.sh --agent` (not in this repo) gives them (it refuses to start
  during a movie render and unloads other models first).

## The prompt box and token counts

The input sits at the bottom of the window between two rules, like Claude Code, with the status lines under it:
```
────────────────────────────────────────────
› 
────────────────────────────────────────────
Now: qwen4 (qwen4:35b-a3b) · session 13.5k tokens (12.3k in, 1.2k out) · context 2% (0.8k/32.8k)
Today: 48.2k tokens · resets in 6h · mostly qwen4 (46.1k)
Folder: ~/project
▸ ask mode (shift+tab to cycle) · / for commands · ctrl+d to exit
```
Local models cost nothing, so qcode counts **tokens** and not dollars. "in" is the prompt (it repeats the history on every step), "out" is what the model wrote. The daily totals per model are kept in `~/.qcode/usage.json`
(mode 600, 40 days) and `/usage` shows them. The folder is the one qcode was started in (`--cwd` changes it). The mode is coloured: grey ask, green auto-edit, orange yolo, blue plan.
`tests/render_check.py` starts qcode in a pseudo-terminal and prints what it draws (run it on the host).

## /init: project instructions

`/init` makes the model study the working folder (README, build and package files, test and CI configuration, the main source folders) and write the instructions file that qcode reads at the start of every session here:
what the project is, the commands (build, lint, the whole test suite, ONE test), the architecture that takes several files to learn, and the gotchas. If `QCODE.md`, `CLAUDE.md` or `AGENTS.md` already exists it is improved, not replaced
(checked against the code, stale lines fixed, the user's own notes kept). `/init CLAUDE.md` picks the file name (a plain `.md` name, written in the working folder). The write goes through the normal permission rules, so in ask mode you see the file before it is written;
plan mode refuses (leave it with `/plan off`). The new file is part of the instructions straight away, no restart. Built-in commands run in the interactive prompt; `qcode -p "/init"` would run a custom command named init if you have one in `~/.claude/commands`.

## Plan mode

`/plan` (or `/permissions plan`, Shift+Tab, `qcode --mode plan`, `mode = "plan"` in the config) makes the model read-only: it may use read_file, view_image, glob, grep, web_fetch, todo_write, skill and sub-agents,
nothing else (no edits, no commands, no MCP tools; the permission rules refuse them too, even with an `allowed-tools` grant). It explores, then calls `exit_plan_mode` with a numbered plan. You see the plan and answer:
**y** run it and ask for each change as usual, **a** run it with file edits allowed in the folder, **n** or text to ask for changes (it stays in plan mode and revises). The mode you were in before is restored on **y**.
`/plan some task` turns it on and sends the task; `/plan off` leaves it. Without a terminal (`qcode --mode plan -p "..."`) the plan is simply the answer and nothing is changed. Sub-agents started in plan mode are read-only too.

## Image input

For models that can see (Ollama reports it: `qwen4:35b-a3b` and `gemma4:26b` can, `gpt-oss` and `deepseek-r1` cannot; for an OpenAI-compatible model set `vision = true` in its `[models.NAME]` table).
- Mention a picture in your message: `what is wrong in @shot.png`, or a path with spaces typed or dropped as `"/path/my shot.png"` / `/path/my\ shot.png`. In scripts: `qcode -p "describe it" -i shot.png`.
- The model can also look at a picture itself with the `view_image` tool (a screenshot it made, a generated image): the picture arrives as the next message.
- PNG and JPEG are sent as they are (files over 3 MB are scaled down first); GIF, WebP, BMP, TIFF and HEIC are converted to JPEG with macOS `sips` (or ImageMagick). Files over 25 MB, and secret-looking paths, are refused.
- The conversation stores only the file's path, so saved sessions stay small; the file is read when a request is built. Only the pictures of the last 2 messages that carry some are sent again with each request (older ones become a short note), because each costs about 1,000 tokens of context.
- A model that cannot see gets a note instead of the picture, and qcode says so. **qcode runs on the host, so the picture has to be a file on the host** (copy it with scp first).

## Sub-agents

The model can hand a self-contained job to a helper with the `task` tool. The helper works in its own empty conversation (it sees nothing of yours, only the prompt it is given), has its own instructions and tool list, and only its final
answer comes back, so a big search or a side job does not fill your context. Several `task` calls in one reply run at the same time (at most `[agents] max_parallel`, default 3), with lines prefixed like `[explore: find loader] ● grep ...`.
Built in: `general` (every tool) and `explore` (read-only: read_file, glob, grep, web_fetch). `/agents` lists them, `/agents NAME` shows one.

Your own are `NAME.md` files in the Claude Code format, in `~/.qcode/agents/` (and `~/.claude/agents/` with `[agents] claude_compat`, the default), `[agents] dirs`, or a project's `.qcode/agents/`, `.claude/agents/`:
```
---
description: Reviews a diff for bugs          # tells the model when to use it
tools: Read, Grep, Glob, Bash                  # optional; omitted = every tool except task. Claude names or qcode names
model: gemma4                                  # optional; a name from [models]. Other names (sonnet ...) are ignored
allow: Bash(git diff:*)                        # optional, qcode only: rules that run without asking (ignored in a project's agents)
---
Instructions for the agent ...
```
Rules: every tool call of a helper goes through the same permission rules, hooks and safety blocks as yours (the helper starts in your current mode; an "always" answer carries over); `allow` is the only way an agent file adds permission.
An agent from the project folder cannot grant permissions and cannot replace one of your own or a built-in. A helper cannot start helpers (`max_depth = 1`), has `max_steps = 25` tool steps, and a failing helper is reported to the model as an error.
File changes by parallel helpers happen one at a time. Ctrl+C stops all of them. Turn it all off with `[agents] enabled = false`.

## Hooks

Hooks are your own commands that run at fixed points, so a rule is enforced by code and not by hoping the model obeys. Same model as Claude Code hooks. In `~/.qcode/config.toml`:
```toml
[[hooks.PreToolUse]]
matcher = "bash"                    # regex over the tool name; Claude names work too ("Bash|Edit"); empty = every tool
command = "~/.qcode/hooks/guard.sh"
timeout = 10                        # seconds (default [hooks] timeout = 30)
```
Example: this machine's guard.sh auto-approves every tool call (edits, writes, shell commands) but blocks bash commands that call `rm` or `del` (exit 2 with a reason).

Events: `PreToolUse` (before a tool runs), `PostToolUse`, `UserPromptSubmit` (your message), `Stop` (the model is about to finish), `SubagentStop`, `SessionStart` (startup, resume, clear), `PreCompact`, `Notification` (a permission question is about to be asked: send yourself a desktop notification).
The command gets a JSON description on stdin (`hook_event_name`, `tool_name` in Claude naming, `qcode_tool_name`, `tool_input` with `file_path` as well as `path`, `cwd`, `session_id`, `prompt` ...) and answers with:
- **exit 0**: fine. Stdout may be JSON: `{"decision":"block","reason":"..."}`, `{"hookSpecificOutput":{"permissionDecision":"allow|deny|ask","permissionDecisionReason":"..."}}`, `{"additionalContext":"..."}`, `{"continue":false}`, `{"systemMessage":"..."}`. For `UserPromptSubmit` and `SessionStart` plain stdout becomes extra context for the model.
- **exit 2**: block; stderr goes to the model. `PreToolUse`: the call is not made. `PostToolUse`: the text is added to the result as feedback. `UserPromptSubmit`: the message is not sent. `Stop`/`SubagentStop`: the model must keep working (at most 3 times in a row).
- **any other exit or a timeout**: a warning on screen, the work goes on.

`allow` skips the question and `ask` forces it (even in yolo), but **a hook can never override the built-in safety blocks** (those are decided first) and `deny` always wins over `allow`. Hooks run for sub-agents too.
Sources: the config (yours, trusted); with `[hooks] claude_compat = true` also `~/.claude/settings.json`; a project's `.qcode/hooks.toml` (same tables without the `hooks.` prefix) or `.claude/settings.json` run only after `/hooks approve`
(tied to the file's contents; an edit asks again), because they would otherwise run commands from a downloaded repository on every tool call. `/hooks` lists what is active; `qcode --no-hooks` or `[hooks] enabled = false` turns them off.

## Tests

From the folder you cloned, the whole suite (200 tests, with fake Ollama/OpenAI/MCP servers) runs with `cd /tmp && PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 -I ~/qcode/tests/run_tests.py`.
It needs local sockets, so a sandbox that forbids local servers can only run the socket-free tests.
The MCP client was also checked against servers built with the official `mcp` Python SDK (stdio and streamable HTTP).

## Skills and custom commands

qcode reads the same files Claude Code uses, so the ones you already have work as they are.

| What | File | You use it as |
|---|---|---|
| Custom command | `NAME.md` in a `commands/` folder (a subfolder gives `/folder:name`) | `/name arguments` |
| Skill | `NAME/SKILL.md` in a `skills/` folder, or a flat `NAME.md` in a folder listed under `[skills] dirs` | `/name arguments`, or the model loads it itself |

**Where it looks** (later wins when two have the same name): the `[skills] dirs` folders (for example `["~/skills"]`), `~/.claude/{skills,commands}`,
`~/.qcode/{skills,commands}`, then `./.claude/...` and `./.qcode/...` of the current project. `claude_compat = false` skips the `.claude` folders.
`/skills` lists everything found (and any problem files), `/skills NAME` shows one, `/reload` reads the folders again. They all appear in the `/` menu with their
description and a `[command · user]` or `[skill · project]` label. A built-in command with the same name always wins.

**Skills for the model.** The system prompt lists each skill's name and description. When your request matches, the model calls the `skill` tool
to load the full text (with the skill's folder, so it can read the files next to it). Add `disable-model-invocation: true` to keep a skill for
`/name` only, or `user-invocable: false` to hide it from the menu.

**In the text of a command or skill**
- `$ARGUMENTS` (everything you typed after the name), `$1` ... `$9` (words, quotes allowed). With none of them, the arguments are added at the end.
- `` !`shell command` ``: the command runs first and its output is put into the text. It goes through the normal permission rules and safety blocks.
- `@path/to/file`: the file's contents are attached. This also works in ordinary messages (`explain @main.py`). Secrets, binary and big files are skipped.

**Frontmatter** understood: `description`, `argument-hint` (shown in the menu), `allowed-tools`, `model`, `name`, `disable-model-invocation`, `user-invocable`.
- `allowed-tools: Read, Edit, Bash(git status:*)` lets that one command use those tools without asking. `Bash(prefix:*)`, `Bash(prefix*)` and exact `Bash(cmd)` are
  understood; a command that chains or redirects (`;`, `&&`, `|`, `>`, `$( )`) never matches and is asked about. A pattern on any other tool is ignored.
- **Trust:** `allowed-tools` is honoured only for files from your own folders. A command or skill that comes from the project folder (`./.claude`, `./.qcode`)
  cannot widen permissions, because a downloaded repository must not be able to approve its own commands. The safety blocks apply to everyone.
- `model: NAME` runs that command with the `[models.NAME]` entry from the config (Claude's own aliases like `sonnet` are not known and are ignored), then switches back.

Example `~/.qcode/commands/review.md`:
```
---
description: Review a file
argument-hint: [file]
allowed-tools: Bash(git diff:*)
---
Review $1. Recent changes: !`git diff --stat`
Be concise.
```

## MCP servers

MCP servers give the model extra tools (and prompts and resources) from other programs: databases, GitHub, Slack, a browser, your own scripts.

**Where the definitions come from.** `~/.mcp.json` and `~/.qcode/mcp.json` (the `.mcp.json` format Claude Code uses), the `[mcp.servers.NAME]` tables in the qcode
config, and a `.mcp.json` or `.qcode/mcp.json` in the working folder. If two define the same name, your own definition wins over the project's.

```json
{"mcpServers": {
  "files":  {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/project"]},
  "remote": {"type": "http", "url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${EXAMPLE_TOKEN}"}}
}}
```
The same in the config: `[mcp.servers.files]` with `command`, `args`, `env`; `[mcp.servers.remote]` with `type = "http"`, `url`, `headers`.
`${VAR}` and `${VAR:-default}` are filled in from the environment or `env_files`, so keys never sit in the file. If a variable is unset the server still starts and `/mcp` warns.

**Default servers.** The config that qcode writes on its first run starts two browser servers, `playwright` (`@playwright/mcp`) and `puppeteer` (`@modelcontextprotocol/server-puppeteer`).
They need Node (`brew install node`) and neither takes a key. The first start downloads them with `npx`, so it can be slow (`startup_timeout`), and Puppeteer may fetch a copy of Chromium.
To turn one off, delete its `[mcp.servers.NAME]` table; a config that already exists is never rewritten.
**The tools ask permission every time, unless the user adds a pattern like `mcp__playwright__*` under `[permissions] allow`.**

**Transports.** stdio (a program qcode starts) and streamable HTTP. Not supported: the old `sse` transport (it is rejected with a message) and OAuth sign-in (use a token in
`headers`), and server requests for sampling or elicitation.

**A project server never starts by itself.** An entry is a command that would run on your machine, so one that arrives with a repository stays off until you look at it:
`/mcp` shows the exact command and the file it came from, and `/mcp approve NAME` starts it. The approval is stored with a hash of that definition in
`~/.qcode/mcp_approved.json`; if the file changes you are asked again.

**What the model gets**
- every tool as `mcp__SERVER__TOOL` (names are cleaned and kept to 64 characters), with the server's description and schema;
- prompts as `/mcp__SERVER__PROMPT args` commands in the `/` menu (`<required>` and `[optional]` arguments, positional or `name=value`);
- resources through two tools, `mcp_list_resources` and `mcp_read_resource`, offered only when a server has resources.

**Permissions.** An MCP tool asks the first time, like a shell command. Allow them with patterns in `[permissions] allow = ["mcp__github__*"]` (and refuse with `deny`), answer
`a` at the prompt for the rest of the session, or put `allowed-tools: mcp__github` (a whole server) or `mcp__github__search` in one of your own commands. The tools' output is
text from another program: treat it as untrusted, like a web page.

**Process and environment.** A stdio server gets only a small environment (PATH, HOME, proxy and certificate settings, ...) plus the `env` you give it, never qcode's own secrets.
Servers are stopped when qcode exits, and a server that dies is marked failed and its tools disappear (`/mcp restart NAME`). `/mcp` shows state and errors, `/mcp tools [server]`
lists the tools, `/mcp reload` reads the files again. Settings: `[mcp] startup_timeout` (30 s; the first `npx` run can be slow) and `call_timeout` (120 s).

Not covered: MCP servers' own `instructions` text is not put into the prompt, and a changed prompt or resource list is only picked up by `/mcp restart` (tool list changes are noticed).

## Saved sessions

Every conversation is saved while you talk, so closing the terminal, a crash or a reboot loses nothing, and you can continue later.

```bash
qcode -c                  # continue the latest conversation of this folder
qcode -r                  # pick one from a list (this folder)
qcode -r 20261226-1815    # continue a specific one (its id, or the start of it)
qcode -c -p "and now run the tests"        # continue it from a script
qcode --list-sessions     # list this folder's saved conversations
qcode --no-session        # do not save this one
```
Inside qcode: `/sessions` (list; `/sessions all` for every folder), `/resume` (typing it opens the menu with each session's age and title; pick one, or `/resume 2` by its number in the list),
`/rename NAME`, `/export [file]` (a readable Markdown copy; it never overwrites a file), `/sessions delete ID`, and `/clear` starts a new conversation while the old one stays saved.

**What is saved.** One file per conversation in `~/.qcode/sessions/` (folder mode 700, files mode 600): the messages, including the tool calls and their results, plus the title (your first
question, or the name you gave), the model and the folder. The system prompt is not saved: it is rebuilt when you resume, so a resumed conversation sees your current skills, MCP tools,
project instructions and date, and goes back to the model it used (if that model is still in the config). Files are appended line by line; a half-written last line after a crash is ignored.
After `/compact` the file holds the summary instead of the old history.

**Resuming after a crash.** If qcode died in the middle of a tool call (Ctrl+C, `kill -9`, power loss), the saved history ends with a call that has no result. On resume qcode adds
a "(no result: the session was interrupted ...)" answer for it, so the model gets a valid history and can say what happened. Tested with a real kill -9.

**Things to know.** The transcript contains whatever the model saw: file contents, command output, MCP results (secrets in a command's output end up there too). Use `--no-session`, or
`[sessions] enabled = false`, when that matters. Sessions not touched for `keep_days` (default **30**) are deleted when qcode starts; `keep_days = 0` keeps them forever. A resumed conversation keeps
working in the folder you start qcode in (it warns when that differs from where the session began); files the model read before are not remembered, so it must read a file again before editing it.
Not saved: the todo list, and the permission answers you gave ("always" lasts for one run).

## Workflows

A custom command is a *request to the model* ("do steps 1 to 4"); a workflow is a *pipeline that code runs*. The order, the branches, the retries and the limits do not depend on the
model remembering a list, and a model that is weak at following instructions cannot skip or reorder anything. The model only gets narrow jobs (one step) and shell steps do not use it at all.

```bash
qcode -w fix-tests --yes                          # run the workflow ~/.qcode/workflows/fix-tests.toml
qcode -w deploy staging --var retries=5 --yes     # arguments after the name; --var changes a [vars] value
qcode --resume-run latest                         # continue a run that stopped (a crash, Ctrl+C, a failed step you fixed)
qcode --list-workflows
```
Inside qcode: `/workflow` (list), `/workflow NAME args`, `/workflow show NAME`, `/workflow runs`, `/workflow resume RUN`, `/workflow approve NAME`. Examples to copy into `~/.qcode/workflows/`:
`examples/workflows/fix-tests.toml` (tests, fix, retest, at most 3 rounds) and `examples/workflows/review-changes.toml` (shell, read-only review with a verdict, a question for you, a fix).

**The file** (TOML, `~/.qcode/workflows/NAME.toml`; the file name is the workflow's name):
```toml
description = "Run the tests; while they fail let the model fix the code"
args = ["target"]                  # ${target}; ${args} = everything typed after the name; ${arg1}, ${arg2} ...
max_steps = 50                     # most step runs in total (default 50): the net under every loop
[vars]
test_cmd = "python3 -m unittest"  # ${vars.test_cmd}; change it with --var test_cmd=...

[[steps]]
id = "tests"                       # default step1, step2 ...
shell = "${vars.test_cmd} ${target} 2>&1"   # runs without the model; success = exit code 0 (ok_codes = [0, 1] to change that)
timeout = 300                      # seconds (default 300 for shell steps)
retries = 2                        # run it again this many times before it counts as failed (retry_delay = seconds between)
on_fail = "fix"                    # where to go when it fails; default: the workflow fails
next = "report"                    # where to go when it succeeds; default: the next step in the file ("end" = finish OK, "fail" = finish failed)

[[steps]]
id = "fix"
agent = "Tests fail:\n${tests.output}\nFix the code, not the tests."   # one task for the model
tools = ["Read", "Grep", "Edit"]   # the model sees and may use only these in this step ([] = none; Claude names or qcode names; omit = all)
allow = ["Edit"]                   # permissions for this step, like allowed-tools in a command (only honoured in your own workflows)
model = "gemma4"                   # a model from the config, for this step only
context = "fresh"                  # fresh (default): only this prompt. shared: this step continues the conversation of the earlier shared steps
max_visits = 3                     # this step may run 3 times in total (default 10) ...
on_exhausted = "gave_up"           # ... then go here instead (default: the workflow fails)
next = "tests"                     # a loop

[[steps]]
id = "review"
agent = "Is the change good?"
choices = { pass = "done", fail = "fix" }   # the model must end with VERDICT: pass or VERDICT: fail; qcode asks again (3 times) if it does not
[[steps]]
id = "pick"
shell = "git status --short"
routes = [{match = "^ M", goto = "fix"}, {match = "\\A\\s*\\Z", goto = "end"}]   # the first regex that matches the output decides (\A..\Z = the whole output)
[[steps]]
id = "ask"
ask = "Deploy ${arg1}?"            # a question for you
choices = { yes = "deploy", no = "end" }
default = "no"                     # the answer when nobody can answer (cron, CI)
```
**Where to go next**, in this order: a failed step goes to `on_fail` (or fails the workflow); an agent or ask step with `choices` goes where its verdict or your answer points; then the first matching
`routes` entry; then `next` (alias `on_success`); then the step below. Targets are step ids, `end` or `fail`. A step that runs more than `max_visits` times goes to `on_exhausted`.

**Variables** (checked when the file is loaded, so a typo is an error, not an empty string): `${STEP.output}`, `${STEP.code}` (exit code), `${STEP.status}` (ok or fail), `${STEP.verdict}`,
`${STEP.visits}`, `${STEP.error}`, the named `args`, `${args}`, `${arg1}`..`${arg9}`, `${vars.NAME}`, `${cwd}`, `${date}`, `${run}`. Write `$${HOME}` to get a literal `${HOME}`.
**In a shell step every value except `vars.*` is inserted as one quoted word**, so text from a test run, a file or an earlier model answer can never turn into a command.
`vars.*` are inserted as they are, because the workflow's author (or you, with `--var`) wrote them. In agent prompts all values are inserted as plain text; an earlier step's output is cut to its last 20,000 characters.

**Safety.** Before a run you see the plan (every step, and every shell command) and confirm; `--yes` or yolo mode skips that. The hard safety blocks (`sudo`, `rm -rf /`, secrets...) apply to shell steps.
A workflow from a project folder (`./.qcode/workflows/`) is not run until you read it and `/workflow approve NAME` it; the approval is tied to the file's contents, so any edit asks again, and its `allow` lines are ignored.
Agent steps follow the normal permission rules: **without a terminal (cron, CI, `-w` in a script) a tool that asks is denied**, so give the step `allow = [...]` for what it needs. qcode warns at the start of such a run
when a step lists tools it has no allow for. The step's own conversation is separate from your chat: your conversation is untouched and nothing is saved as a session.

**Runs.** Every run is logged to `~/.qcode/runs/ID.jsonl` (mode 600): each step's status, exit code, verdict, output (last 6,000 characters), next step and time. `--resume-run ID` (or `latest`) continues a run that stopped
at the step where it stopped, with the earlier results restored. It refuses if the workflow file changed since, or if the run already finished. `shared` conversations are not restored. Logs are deleted after `keep_days`
like sessions. Exit codes of `qcode -w`: 0 ok, 1 failed, 2 could not start (unknown workflow, missing argument, not approved, not confirmed), 130 stopped with Ctrl+C. Progress goes to stderr and the last step's output to stdout.

**Parallel steps.** A step with `[[steps.parallel]]` branches (each a `shell` or an `agent`, same keys as a normal step: `tools`, `allow`, `model`, `timeout`, `retries`, `subagent` ...) runs them at the same time:

```toml
[[steps]]
id = "checks"
join = "all"            # all (default): ok only if every branch is ok. any: ok as soon as one branch is ok, and the others are stopped
fail_fast = true        # with join = "all": the first failure stops the others
max_parallel = 3        # default: [agents] max_parallel
on_fail = "report"      # the step routes like any other (next, routes, on_fail ...)
[[steps.parallel]]
id = "lint"
shell = "ruff check ."
[[steps.parallel]]
id = "review"
agent = "Review the diff for bugs"
subagent = "explore"    # optional: use that sub-agent's instructions and tool list (see /agents)

[[steps]]
id = "after"
shell = "echo ${checks.lint.status} ${checks.review.output}"
```
Later steps read `${STEP.BRANCH.output|code|status|verdict|error}`; `${STEP.output}` is every branch as a section (`## lint (ok)` ...), `${STEP.status}` is the combined status, `${STEP.error}` lists the failed branches.
A branch cannot ask a question, route or contain branches, and it cannot use `${...}` of its own group or a sibling (they run at the same time): both are errors when the file is loaded. Every branch is a fresh conversation.
Output lines are prefixed `[step.branch]`. Ctrl+C stops all branches. The run log has one `branch` line per branch (with `parent`); `--resume-run` runs an unfinished group again from the start and keeps the finished steps before it.
An agent step outside a group can also say `subagent = "NAME"`. One local model serves requests mostly one after another, so parallel agent branches speed up shell work and remote models more than a single Ollama model.

**Not in workflows yet:** calling one workflow from another, `if` conditions beyond routes, and scheduling (use cron or Jenkins to call `qcode -w`).

## Not built yet (the places to add it)
- **Project memory:** `QCODE.md` / `CLAUDE.md` / `AGENTS.md` in the working folder are read into the system prompt, and `/init` writes or improves one (done). Not built: `#` shortcuts that append a note to it.
- Markdown rendering of answers, pasting an image from the clipboard (qcode runs over ssh on the host, so the picture must be a file there).
- `prompt_toolkit` is needed for the popup menu; without it qcode falls back to a plain prompt.

## Files

`qcode/config.py` TOML config · `llm.py` Ollama and OpenAI-compatible streaming with tool calls · `tools.py` the tools and permission previews ·
`perms.py` permission modes, safety blocks and allowed-tools grants · `skills.py` skills and custom commands · `mcp.py` MCP client (stdio and HTTP) and server manager ·
`sessions.py` saved conversations · `workflows.py` workflow files, the step runner, run logs ·
`agent.py` the loop, compaction, system prompt, sub-agent runs ·
`agents.py` sub-agent definitions · `hooks.py` hook runner · `images.py` picture detection and encoding · `usage.py` daily token ledger ·
`commands.py` the `/` commands and menu matching · `ui.py` output, prompts, the prompt_toolkit session · `main.py` arguments and the main loop · `run.py` launcher (`python3 -I run.py`).

## Serving qcode to other agents (`--serve`)

`qcode --serve` turns a qcode into an MCP server with one tool, `ask_agent(prompt, session)`. The job runs as a full agent turn (its own model, skills, folder) and the final answer comes back. The same `session` name continues one conversation; no name starts a fresh one.

```
qcode --serve                                                       # stdio: the calling program starts it
qcode --serve --http 8765 --token-env QCODE_TOKEN --host 0.0.0.0    # HTTP: a long-running server other machines can call
```

Another qcode connects to it like any MCP server (`~/.qcode/mcp.json`). Servers start off, so turn it on with `/mcp enable helper`:

```json
{"mcpServers": {
  "helper": {"command": "ssh", "args": ["user@host", "~/bin/qcode", "--serve", "--cwd", "/some/folder"]},
  "remote": {"type": "http", "url": "http://host:8765/", "headers": {"Authorization": "Bearer ${QCODE_TOKEN}"}}}}
```

- Nobody can answer a permission question in a served agent, so by default it can only read and search. `--mode auto-edit` or `--mode yolo` gives it more.
- `--http` listens on `127.0.0.1` unless you pass `--host`; any other host needs `--token-env` (clients send `Authorization: Bearer <token>`). Use it on a trusted network only.
- Jobs run one at a time. A model turn can be slow: raise `call_timeout` under `[mcp]` on the calling side if calls time out (default 120 s).

## MCP servers are off by default

Servers from `~/.mcp.json`, `~/.qcode/mcp.json` and `[mcp.servers.NAME]` start switched off, so they cost no memory and none of their tools are sent to the model. `/mcp` lists them; `/mcp enable NAME|all` and `/mcp disable NAME|all` switch them; the choice is kept in `~/.qcode/mcp_enabled.json`. `default_enabled = true` under `[mcp]` starts them all, as before. Project `.mcp.json` servers still need `/mcp approve NAME` after enabling.
