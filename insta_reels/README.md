# insta-reels: Instagram reel downloader + transcriber (MCP + CLI)

Copied from `~/insta_notes` on 2026-12-27.

## What it does
Given Instagram reel links, it downloads the media, transcribes it with
Whisper (MLX large-v3-turbo on the Apple GPU when available), writes
`<shortcode>.txt` (line 1 = URL, then the transcript) to
`~/insta_notes/output`, and deletes the media file.

## Files
- `igdl.py`       — the pipeline: CLI tool (`igdl <url> ...`) and library.
- `igdl_mcp.py`   — MCP server exposing it to qcode/Claude as the
  `insta-reels` server. Tools: `download_reel`, `download_reels`,
  `list_downloaded`, `get_transcript`.
- `run_mcp.sh`    — original launcher from `~/insta_notes`.

## Running
The working setup lives in `~/insta_notes` (venv at `.venv-mcp`, bundled
ffmpeg in `bin/`, log in `app.log`). qcode config (`~/.qcode/config.toml`):

    [mcp.servers.insta-reels]
    command = "/Users/orhamami/insta_notes/.venv/bin/python"
    args    = ["/Users/orhamami/insta_notes/igdl_mcp.py"]

## CLI usage
    igdl <url> [url ...]        one or more links
    igdl -o <folder> <url>      output folder
    igdl -c chrome <url>        browser login cookies (chrome/safari/firefox)
    igdl -f <file>              links from a file
    igdl --force <url>          re-download even if txt exists
    igdl --keep-media <url>     keep media file (default: delete)