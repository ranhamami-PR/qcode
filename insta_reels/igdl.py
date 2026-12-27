#!/usr/bin/env python3
"""Download Instagram reels and keep only the transcript.

Pipeline per link: download media -> transcribe with Whisper (MLX on the
Apple GPU when available) -> write <shortcode>.txt (line 1 = URL, then the
transcript) -> delete the media file. Nothing but the .txt is kept.

Usage:
    igdl <url> [url ...]          one or more links
    igdl                          read links from stdin (one per line)
    igdl -o <folder> <url>        use a specific output folder
    igdl -c chrome <url>          browser login cookies (chrome/safari/firefox)
    igdl -f <file>                read links from a file
    igdl --keep-media <url>       keep the media file too (default: delete)

Default output folder: ~/insta_notes/output
Links whose <shortcode>.txt already exists are skipped unless --force.
"""
import argparse
import importlib.util
import os
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
BIN = HERE / "bin"
DEFAULT_OUT = Path.home() / "insta_notes" / "output"
LOG_FILE = HERE / "app.log"
MLX_MODEL = "mlx-turbo"
HAS_MLX = importlib.util.find_spec("mlx_whisper") is not None

# bundled ffmpeg must be on PATH for yt-dlp and mlx_whisper, no matter how
# this module was started (CLI, MCP server, ...):
if BIN.is_dir():
    os.environ["PATH"] = str(BIN) + os.pathsep + os.environ.get("PATH", "")

IG_RE = re.compile(
    r"https?://(?:www\.)?instagram\.com/(?:reels?|p|tv|stories?)/[A-Za-z0-9_-]+[^\s)\]<>\"']*",
    re.I,
)
CODE_RE = re.compile(r"/(?:reels?|p|tv|stories?)/([A-Za-z0-9_-]+)", re.I)
MEDIA_EXTS = {".mp4", ".m4a", ".mp3", ".webm", ".jpg", ".jpeg", ".png"}

_whisper_model = {}


def log(msg: str):
    stamp = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    try:
        with open(LOG_FILE, "a") as fh:
            fh.write(f"{stamp}  {msg}\n")
    except OSError:
        pass
    print(f"  {msg}", flush=True)


def shortcode(url: str):
    m = CODE_RE.search(url)
    return m.group(1) if m else None


def find_links(text: str):
    """Unique Instagram links inside any text (tracking params removed)."""
    seen, found = set(), []
    for m in IG_RE.finditer(text):
        url = m.group(0).rstrip(".,;")
        code = shortcode(url)
        if code and code not in seen:
            seen.add(code)
            found.append(url)
    return found


def existing_media(out_dir: Path, code: str):
    if not out_dir.is_dir():
        return []
    return [p for p in out_dir.iterdir()
            if p.stem == code and p.suffix.lower() in MEDIA_EXTS]


def download(url: str, out: Path, cookies_from: str | None, force: bool):
    """Download the media for one link. Returns the media Path."""
    import yt_dlp

    code = shortcode(url)
    if not force and (found := existing_media(out, code)):
        return found[0]  # media already here, reuse it

    out.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bv*+ba/b",  # best video+audio, fall back to single file
        "outtmpl": str(out / f"{code}.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    if cookies_from and cookies_from != "none":
        opts["cookiesfrombrowser"] = (cookies_from,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    if not path.exists():
        raise RuntimeError("no media file produced")
    return path


def transcribe(media: Path, model_name: str, language: str):
    """Transcribe a media file. Returns (text, detected_language)."""
    if model_name == MLX_MODEL and HAS_MLX:  # Apple-GPU Whisper large-v3-turbo
        import mlx_whisper

        # mlx_whisper shells out to ffmpeg; use the bundled one in ./bin
        os.environ["PATH"] = str(BIN) + os.pathsep + os.environ["PATH"]
        r = mlx_whisper.transcribe(
            str(media),
            path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
            language=None if language == "auto" else language,
        )
        return "\n".join(s["text"].strip() for s in r["segments"]), r["language"]

    from faster_whisper import WhisperModel

    if model_name not in _whisper_model:
        log(f"Loading Whisper model '{model_name}' (first run downloads it)...")
        _whisper_model[model_name] = WhisperModel(model_name, compute_type="int8")
    segs, info = _whisper_model[model_name].transcribe(
        str(media), language=None if language == "auto" else language
    )
    return "\n".join(s.text.strip() for s in segs), info.language


def process(url: str, out: Path, cookies_from: str | None, force: bool,
            keep_media: bool, model: str, language: str) -> str:
    """One link: download -> transcribe -> write txt -> delete media.
    Returns a one-line result string."""
    code = shortcode(url)
    if not code:
        return "FAILED: not an Instagram link"
    txt = out / f"{code}.txt"
    if txt.exists() and not force:
        return f"skipped ({code}.txt already exists)"

    try:
        media = download(url, out, cookies_from, force)
        log(f"[{code}] transcribing {media.name} with {model}...")
        text, detected = transcribe(media, model, language)
        txt.write_text(f"{url}\n\n{text}\n")
        if not keep_media:
            media.unlink(missing_ok=True)
            log(f"[{code}] done -> {code}.txt (language: {detected}), "
                f"media {'kept' if keep_media else 'deleted'}")
        else:
            log(f"[{code}] done -> {code}.txt (language: {detected})")
        return f"saved {code}.txt (language: {detected})"
    except Exception as e:
        return f"FAILED: {e}"


def main():
    ap = argparse.ArgumentParser(
        description="Download Instagram reels and keep only the transcript (.txt).")
    ap.add_argument("urls", nargs="*", help="Instagram link(s); if omitted, read from stdin")
    ap.add_argument("-o", "--output", default=str(DEFAULT_OUT), help="output folder")
    ap.add_argument("-c", "--cookies", default="none",
                    choices=["none", "chrome", "safari", "firefox"],
                    help="browser to take Instagram login cookies from")
    ap.add_argument("-f", "--file", help="read links from this file")
    ap.add_argument("--force", action="store_true",
                    help="re-download/re-transcribe even if the .txt exists")
    ap.add_argument("--keep-media", action="store_true",
                    help="keep the downloaded media file (default: delete it)")
    ap.add_argument("-m", "--model", default=MLX_MODEL if HAS_MLX else "small",
                    help="whisper model (default: mlx-turbo on GPU, else small)")
    ap.add_argument("-l", "--language", default="auto",
                    help="language code (auto, en, he, ...)")
    args = ap.parse_args()

    # bundled ffmpeg must be on PATH for yt-dlp and mlx_whisper
    if BIN.is_dir():
        os.environ["PATH"] = str(BIN) + os.pathsep + os.environ["PATH"]

    text = " ".join(args.urls)
    if args.file:
        text += "\n" + Path(args.file).read_text(errors="ignore")
    if not args.urls and not args.file:
        if not sys.stdin.isatty():
            text += "\n" + sys.stdin.read()
        else:
            ap.print_usage(sys.stderr)
            sys.exit("error: give at least one Instagram link")

    links = find_links(text)
    if not links:
        sys.exit("error: no Instagram links found. Example: "
                 "https://www.instagram.com/reel/XXXXXXXXXXX/")

    out = Path(args.output).expanduser()
    failed = 0
    for n, url in enumerate(links, 1):
        code = shortcode(url)
        print(f"[{n}/{len(links)}] {code}", flush=True)
        result = process(url, out, args.cookies, args.force,
                         args.keep_media, args.model, args.language)
        print(result)
        if result.startswith("FAILED"):
            failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()