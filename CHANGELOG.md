# Changelog

## 0.2.0

### Added
- **MCP servers are off by default.** None of them start (no memory used, no tool definitions sent to the model) until you turn them on with `/mcp enable NAME` or `/mcp enable all`. `/mcp disable NAME|all` stops them again. The choice is saved in `~/.qcode/mcp_enabled.json`. `/mcp` shows a disabled server as `off`. Set `default_enabled = true` under `[mcp]` to get the old behaviour back.
- **`qcode --serve`: qcode as an MCP server.** One tool, `ask_agent(prompt, session)`, runs a full agent turn and returns the final answer, so one qcode can call another. stdio by default; `--http PORT [--host H] [--token-env NAME]` for streamable HTTP (a non-loopback host needs a token). The served agent is read-only unless `--mode auto-edit|yolo` is given.
- **Version in the banner.** The top line and `qcode --version` show the version and the git commit, for example `qcode 0.2.0 (8285314)`. The version is `__version__` in `qcode/__init__.py`.

### Tests
- 212 tests (new: MCP enable/disable, the --serve protocol and a stdio client talking to `qcode --serve`).

## 0.1
- First versions: agent loop, tools, skills, MCP client, sessions, workflows, sub-agents, hooks, plan mode, image input, lean mode and cloud models.
