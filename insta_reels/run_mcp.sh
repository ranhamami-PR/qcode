#!/bin/bash
# Run the Instagram-reels MCP server (stdio). Used by MCP clients.
cd "$(dirname "$0")" && exec .venv/bin/python igdl_mcp.py