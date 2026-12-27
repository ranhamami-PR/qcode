---
description: Create (or remove) a separate qcode_tests install from the GitHub repo on the M1 Max host, to test what a new user gets
---

Test the qcode repo as a new user would get it. Install a separate copy called `qcode_tests` on the M1 Max host
(`orhamami@10.100.102.138`). It must NOT touch the real `qcode` install (`~/qcode`, `~/.qcode`, `~/bin/qcode`).

Arguments: `$ARGUMENTS` — empty or `create` = install; `remove` = delete it.

## Connection
- Host `10.100.102.138`, user `orhamami`. Ask the user for the password if it is not in this conversation; do not save it to a file or memory.
- Use `sshpass -p '<pass>' ssh -o ConnectTimeout=10 orhamami@10.100.102.138 '<cmd>'`.
- The Claude Code sandbox blocks the host until the IP is in the ACC allowlist (Dashboard -> Domains). If you get "Operation not permitted", tell the user; never widen the allowlist yourself.
- The repo is `https://github.com/ranhamami-PR/qcode.git` (branch `main`). The working copy on the host is `/tmp/qcode`; push from there first if the user wants unpushed changes tested (the clone only has what is on GitHub).

## create
Run on the host (Homebrew Python 3.11 and Node/npx are already installed there):

```bash
export PATH=/opt/homebrew/bin:$PATH

# 1. Start clean, then clone and build the venv
rm -rf ~/qcode_tests ~/.qcode_tests ~/bin/qcode_tests
cd ~ && git clone https://github.com/ranhamami-PR/qcode.git qcode_tests
python3.11 -m venv ~/qcode_tests/venv
~/qcode_tests/venv/bin/pip install prompt_toolkit

# 2. Launcher. QCODE_HOME keeps its config in ~/.qcode_tests, separate from ~/.qcode
mkdir -p ~/bin
cat > ~/bin/qcode_tests <<'EOF'
#!/bin/bash
export PATH="/opt/homebrew/bin:$PATH"
export QCODE_HOME="$HOME/.qcode_tests"
exec "$HOME/qcode_tests/venv/bin/python" -I "$HOME/qcode_tests/run.py" "$@"
EOF
chmod +x ~/bin/qcode_tests
```

Then verify (all from an interactive-like PATH, `~/bin` is on PATH in zsh -i):
1. `git -C ~/qcode_tests log --oneline -1` — matches the latest pushed commit.
2. `~/bin/qcode_tests --version` and `--list-models` (qwen4 default, gemma4).
3. `grep "^\[mcp.servers" ~/.qcode_tests/config.toml` — shows playwright and puppeteer.
4. Test suite: `cd /tmp && PYTHONDONTWRITEBYTECODE=1 QCODE_HOME=/tmp/qt_suite /opt/homebrew/bin/python3.11 -I ~/qcode_tests/tests/run_tests.py 2>&1 | tail -3; rm -rf /tmp/qt_suite` — expect `Ran 200 tests ... OK (skipped=1)` (about 85 s; the ResourceWarning lines are harmless).
5. Confirm `~/qcode`, `~/.qcode`, `~/bin/qcode` still exist.

Tell the user to open a terminal on the host and run `cd ~/some/project && qcode_tests`, then check `/mcp`
(playwright and puppeteer; the first `npx` run downloads them, `/mcp reload` retries), ask a simple question, and ask
for a tool use (it must ask permission). Do not run a real model prompt yourself without asking: `qwen4` needs about 25 GB of memory.

## remove
```bash
rm -rf ~/qcode_tests ~/.qcode_tests ~/bin/qcode_tests
```
Then confirm `~/qcode`, `~/.qcode`, `~/bin/qcode` are still there.

## Cleanup at the end (always do this when the test is finished)
Delete everything the test created, on the host:
```bash
rm -rf ~/qcode_tests          # the clone and its venv
rm -rf ~/.qcode_tests         # its config, history and sessions
rm -f  ~/bin/qcode_tests      # the launcher
rm -rf /tmp/.qcode_tests /tmp/qt_suite /tmp/qt_check /tmp/qcode_suite /tmp/qcode_cfgcheck   # temp configs left by test runs or a moved ~/.qcode_tests
rm -f  /tmp/qcode_mcp_defaults.patch
```
Then check that nothing is left (`ls -d ~/qcode_tests ~/.qcode_tests ~/bin/qcode_tests` should say "No such file").

**Never delete** the real install or the source: `~/qcode`, `~/.qcode`, `~/bin/qcode`, and `/tmp/qcode` (the git working copy).
Do not delete `/tmp/qcode/aihub_mcp/` (untracked, not pushed, exists only there).

## Known gaps a new user hits (as of 2026-12-27)
- Fixed: `install.sh` now writes the launcher (the steps above still write it by hand; prefer `./install.sh --name qcode_tests --config-home ~/.qcode_tests`).
- `~/bin` must be on PATH (`install.sh` prints the line to add if it is not).
- No `.gitignore`: `venv/` and `__pycache__/` show as untracked in the clone.
- `aihub_mcp/` (an MCP server for the AI Hub at 10.100.102.138:8800) is untracked in `/tmp/qcode` and intentionally not pushed.
