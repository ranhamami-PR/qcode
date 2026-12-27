---
name: qcode
description: Use when the user asks about qcode, the Claude-Code-style terminal coding agent on the MacBook Pro M1 Max host (orhamami@orhamamis-MacBook-Pro.local): starting it, its config, hooks, sub-agents, plan mode, image input, workflows, MCP, saved sessions, running its tests, changing its source or deploying a change.
---

# qcode (terminal coding agent for local models)

A Claude-Code-style agent in the terminal that works with any model set in `~/.qcode/config.toml` (default `qwen4:35b-a3b` through Ollama; any OpenAI-compatible API also works). Built 2026-12-26. Python 3.11 stdlib + prompt_toolkit.

## Where things are
*This section is the author's own setup (a laptop plus the M1 Max host). Anyone else just clones the repo and runs `./install.sh`; the laptop paths below (`~/home/qcode`, `~/home/qwen4.sh`, `~/home/WHAT_WE_DID.md`) are not in the repo.*
- **Source of truth (author's laptop):** `~/home/qcode/` (`qcode/` package, `tests/run_tests.py`, `examples/`, `README.md` = the full user manual, `run.py` launcher).
- **Installed (host):** `~/qcode` on `orhamami@orhamamis-MacBook-Pro.local`, launcher `~/bin/qcode`, Python `/opt/homebrew/bin/python3.11`. User data in `~/.qcode/` (`config.toml`, `skills/`, `commands/`, `agents/`, `workflows/`, `hooks/`, `sessions/`, `runs/`, `hooks_approved.json`, `workflows_approved.json`, `history`).
- From the laptop: `./qwen4.sh --agent [folder on the host]`.
- Deploy a change: edit on the laptop, then `scp -q -r qcode tests README.md examples orhamami@orhamamis-MacBook-Pro.local:~/qcode/` (use the shared ssh ControlMaster socket), run the tests on the host, keep this skill and `~/home/WHAT_WE_DID.md` in sync.

## Install Qwen4 and qcode from scratch (short)
Full commands with comments: "Install from scratch" in `qcode/README.md`. Order: Homebrew (the user types the sudo password) -> `brew install ollama` and `brew services start ollama` (the version must be **0.40.22 or newer** for Qwen4; `brew upgrade ollama` otherwise) ->
`ollama pull qwen4:35b-a3b` (36 GB; if `ollama show` says "not found", pull again) -> `brew install python@3.11 node` -> `git clone https://github.com/ranhamami-PR/qcode.git ~/qcode && cd ~/qcode && ./install.sh` (makes the venv with prompt_toolkit and the launcher `~/bin/qcode`; `--name`, `--config-home`, `--force`, `--bin` are in `./install.sh --help`) -> the first run writes `~/.qcode/config.toml` -> run the tests. Qwen4 is a thinking model: use `ollama run MODEL --think=false` for quick tests.
A Mac on macOS 13 or older must be upgraded first (Homebrew would compile for hours).

## Start
```bash
ssh orhamami@orhamamis-MacBook-Pro.local
cd ~/project && qcode                  # interactive; type / for the command menu
qcode --mode plan                      # start read-only (plan mode)
qcode --yolo                           # no permission questions (safety blocks still apply)
qcode -p "question"                    # one answer, then exit (-i FILE adds a picture)
qcode -c | -r [ID]                     # continue the latest / pick a saved conversation
qcode -w NAME args [--yes] [--var K=V] # run a workflow;  --resume-run ID|latest  continues one
qcode --no-hooks | --no-session | --model NAME | --list-workflows
```
Keys: Shift+Tab cycles ask / auto-edit / yolo / plan, Alt+Enter new line, Ctrl+C stops, Ctrl+D quits, `!cmd` runs a shell command yourself, `@path` attaches a file.

## Features (details in `qcode/README.md`)
- **Tools:** read_file, write_file, edit_file, bash, glob, grep, web_fetch, todo_write, skill, task, view_image, exit_plan_mode, plus MCP tools.
- **Permissions:** modes ask / auto-edit / yolo / plan; hard safety blocks (sudo, rm -rf /, secret files, writes to ~/.ssh ...) apply in every mode and hooks cannot override them.
- **Skills and commands:** NAME/SKILL.md and NAME.md in `~/.qcode`, `~/.claude`, the project; project ones cannot widen permissions.
- **MCP servers:** `.mcp.json` format, stdio and HTTP; project servers need `/mcp approve NAME`.
- **Sessions:** every chat saved in `~/.qcode/sessions` (30 days).
- **Workflows:** TOML pipelines run by code (shell / agent / ask steps, routes, retries, verdicts, run logs); `[[steps.parallel]]` branches with `join`, `fail_fast`, `max_parallel`, `subagent`. Project workflows need `/workflow approve`.
- **Sub-agents:** `task` tool; built-in `general` and read-only `explore`; own ones as `~/.qcode/agents/NAME.md`; several `task` calls in one reply run in parallel (`[agents] max_parallel`, default 3; depth 1; 25 steps). `/agents` (aliases `/list-agent`, `/list-agents`).
- **Hooks:** Claude-compatible; `[[hooks.PreToolUse]]` etc. in the config; exit 2 blocks; `/hooks`, `/hooks approve`, `--no-hooks`. A guard hook is installed: `~/.qcode/hooks/guard.sh` blocks `rm` in bash (config backup `config.toml.bak_20261226_hooks`).
- **Plan mode:** `/plan [task|off]`; read-only, ends with `exit_plan_mode` (y / a / n+feedback).
- **Image input:** `@shot.png`, quoted or escaped paths, `-i`, and the `view_image` tool; qwen4 and gemma4 can see, gpt-oss and deepseek-r1 cannot (config `vision = true|false` overrides). The picture must be a file on the host. Only the last 2 picture messages are re-sent; sessions store the path only.

## Source map
`config.py` TOML config and defaults · `llm.py` Ollama + OpenAI streaming, tool calls, images, cancel · `tools.py` tools, `run_command`, `WRITE_LOCK` · `perms.py` modes, safety blocks, grants, `PLAN_TOOLS` ·
`agent.py` loop (`run_turn`, `run_step`, `_gate`, `_run_parallel`, `run_subagent`, `spawn`, `present_plan`, compaction) · `agents.py` sub-agent definitions · `hooks.py` hook runner ·
`skills.py` `mcp.py` `sessions.py` `workflows.py` `images.py` · `commands.py` the `/` commands · `ui.py` output, prompts, `ChildUI` (labelled output of parallel helpers), prompt_toolkit session · `main.py` arguments and main loop.

## Tests
`cd ~/qcode && PYTHONDONTWRITEBYTECODE=1 /opt/homebrew/bin/python3.11 -I tests/run_tests.py` on the host: 200 tests (fake Ollama / OpenAI / MCP servers). They need local sockets, so they cannot run in the laptop sandbox (about 54 error there with "Operation not permitted"; that is not a bug). Run one class: `... run_tests.py HookTests`. `BrokenPipeError` noise from the fake server after a cancelled stream is expected.

## Gotchas learned
- Stale `.pyc` can hide an edit in a fast test loop: use `PYTHONDONTWRITEBYTECODE=1`.
- The `Fake` server's `responder` replaces the scripted queue (needed when sub-agents or branches call the model in parallel).
- Route patterns: use `\A\s*\Z` for "whole output blank", not `^\s*$`.
- In shell steps every `${...}` except `vars.*` is shell-quoted; `$${HOME}` writes a literal `${HOME}`.
- Agent steps without a terminal deny tools that ask: give the step `allow = [...]` or run with `--yolo`.
- Parallel agent helpers on one local Ollama model mostly queue; shell branches and remote models gain more.
- Qwen4 on the host follows tool use well, but check outputs, not just exit codes.
- `/init [file.md]` writes or improves QCODE.md (or the existing CLAUDE.md / AGENTS.md) from a study of the folder; `qcode -p "/init"` runs a custom command called init if `~/.claude/commands` has one (built-ins are interactive only).
- Not built: pasting an image from the clipboard, Markdown rendering of answers, `#` shortcuts to append notes to QCODE.md.
