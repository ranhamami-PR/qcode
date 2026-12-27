#!/usr/bin/env python3
"""MCP server for Instagram reel download + transcription.

Exposes the igdl pipeline as MCP tools so any MCP client (Claude Desktop,
opencode, qcode, ...) can download Instagram reels and get back the
transcript. Media files are deleted after transcription; only the .txt is
kept (same behaviour as ~/bin/igdl).

Run:  ~/insta_notes/.venv-mcp/bin/python ~/insta_notes/igdl_mcp.py
"""
import asyncio
from pathlib import Path

from mcp.server.mcpserver import MCPServer

import igdl

server = MCPServer(
    name="insta-reels",
    title="Instagram Reels Downloader",
    description=(
        "Download Instagram reels from links and return their transcripts. "
        "Each link is downloaded, transcribed with Whisper, saved as "
        "<shortcode>.txt (line 1 = URL, then transcript), and the media file "
        "is deleted. Output folder defaults to ~/insta_notes/output."
    ),
)


@server.tool()
async def download_reel(url: str, cookies: str = "none", force: bool = False) -> str:
    """Download one Instagram reel and return its transcript.

    Args:
        url: Instagram link, e.g. https://www.instagram.com/reel/XXXXXXXXXXX/
        cookies: "none", "chrome", "safari" or "firefox" — browser to take
            Instagram login cookies from (needed for some reels)
        force: re-download/re-transcribe even if the .txt already exists
    """
    def work():
        return igdl.process(url, igdl.DEFAULT_OUT, cookies, force,
                            keep_media=False, model=igdl.MLX_MODEL if igdl.HAS_MLX else "small",
                            language="auto")

    return await asyncio.to_thread(work)


@server.tool()
async def download_reels(urls: list[str], cookies: str = "none", force: bool = False) -> str:
    """Download several Instagram reels and return their transcripts.

    Args:
        urls: list of Instagram links
        cookies: "none", "chrome", "safari" or "firefox"
        force: re-download/re-transcribe even if the .txt already exists
    """
    def work():
        results = []
        for url in urls:
            r = igdl.process(url, igdl.DEFAULT_OUT, cookies, force,
                             keep_media=False,
                             model=igdl.MLX_MODEL if igdl.HAS_MLX else "small",
                             language="auto")
            results.append(f"{igdl.shortcode(url) or url}: {r}")
        return "\n".join(results)

    return await asyncio.to_thread(work)


@server.tool()
async def list_downloaded() -> str:
    """List reels already downloaded (shortcodes that have a .txt transcript)."""
    def work():
        out = igdl.DEFAULT_OUT
        if not out.is_dir():
            return "No output folder yet."
        txts = sorted(p.stem for p in out.glob("*.txt"))
        if not txts:
            return "Nothing downloaded yet."
        return f"{len(txts)} reel(s) in {out}:\n" + "\n".join(txts)

    return await asyncio.to_thread(work)


@server.tool()
async def get_transcript(shortcode_or_url: str) -> str:
    """Read the transcript of an already-downloaded reel.

    Args:
        shortcode_or_url: the reel shortcode (e.g. Dg-OhfpNHEE) or its URL
    """
    def work():
        code = igdl.shortcode(shortcode_or_url) or shortcode_or_url.strip()
        f = igdl.DEFAULT_OUT / f"{code}.txt"
        if not f.exists():
            return f"No transcript for {code}. Download it first with download_reel."
        return f.read_text()

    return await asyncio.to_thread(work)


if __name__ == "__main__":
    server.run(transport="stdio")