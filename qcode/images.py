"""Image input: pictures you mention (@photo.png, or a dropped path) or the model asks to see (view_image) are sent to models that can see.

A message keeps only the PATH of an image ("images": [path]); the file is read and encoded when the request is built, so saved sessions stay small.
Only the images of the last MAX_SENT messages are sent again with every request; older ones are replaced by a short note (they cost context).
"""
import base64
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .perms import safety_block

EXTS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic")
NATIVE = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}   # sent as they are; the others are converted to JPEG
MAX_BYTES = 25 * 1024 * 1024        # larger files are refused
RAW_LIMIT = 3 * 1024 * 1024         # larger PNG/JPEG files are scaled down first
MAX_SIDE = 1600                     # longest side after scaling
MAX_SENT = 2                        # image-carrying messages whose pictures are sent with every request

_EXT = "|".join(e[1:] for e in EXTS)
# @path, or an absolute / ~/ path (quotes or backslash-escaped spaces, as a terminal drag-and-drop pastes them) that ends in an image extension
REF = re.compile(r"""(?<![\w/.\-])(?:@(?P<at>(?:~/|/|\./|\.\./)?[\w.\-+/]+\.(?:%s))|"(?P<dq>(?:~/|/)[^"\n]+\.(?:%s))"|'(?P<sq>(?:~/|/)[^'\n]+\.(?:%s))'|(?P<esc>(?:~/|/)(?:[\w.\-+/]|\\ )+\.(?:%s)))(?![\w])""" % ((_EXT,) * 4), re.I)
_cache = {}


class ImageError(Exception):
    pass


def is_image(path):
    return str(path).lower().endswith(EXTS)


def extract(text, ctx):
    """Find the images a message mentions. Returns (text with each mention replaced by [image: name], [absolute paths], [problems])."""
    paths, problems = [], []

    def rep(m):
        raw = next(v for k, v in m.groupdict().items() if v)
        if m.group("esc"):
            raw = raw.replace("\\ ", " ")
        p = ctx.resolve(raw.rstrip(".,;:)"))
        if not p.is_file():
            return m.group(0)
        why = safety_block("read_file", {"path": str(p)}, ctx)
        if why:
            problems.append("%s: %s" % (p.name, why))
            return m.group(0)
        if p.stat().st_size > MAX_BYTES:
            problems.append("%s: larger than %d MB" % (p.name, MAX_BYTES // 1024 // 1024))
            return m.group(0)
        if str(p) not in paths:
            paths.append(str(p))
        return "[image: %s]" % p.name
    return REF.sub(rep, text), paths, problems


def encode(path):
    """(base64 text, mime type) of an image file, scaled down when it is big or in a format models do not read. Cached by file and mtime."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError as e:
        raise ImageError("cannot read %s: %s" % (p.name, e))
    key = (str(p), st.st_mtime, st.st_size)
    if key in _cache:
        return _cache[key]
    ext = p.suffix.lower()
    if st.st_size > MAX_BYTES:
        raise ImageError("%s is larger than %d MB" % (p.name, MAX_BYTES // 1024 // 1024))
    if ext in NATIVE and st.st_size <= RAW_LIMIT:
        data, mime = p.read_bytes(), NATIVE[ext]
    else:
        data, mime = _convert(p), "image/jpeg"
    out = (base64.b64encode(data).decode("ascii"), mime)
    _cache.clear() if len(_cache) > 8 else None
    _cache[key] = out
    return out


def _convert(p):
    """Scale to MAX_SIDE and save as JPEG with macOS sips (or ImageMagick when present)."""
    tmp = Path(tempfile.mkdtemp(prefix="qcode_img_"))
    try:
        dst = tmp / "out.jpg"
        for cmd in (["sips", "-s", "format", "jpeg", "-Z", str(MAX_SIDE), str(p), "--out", str(dst)],
                    ["magick", str(p), "-resize", "%dx%d>" % (MAX_SIDE, MAX_SIDE), str(dst)]):
            if shutil.which(cmd[0]):
                r = subprocess.run(cmd, capture_output=True, timeout=60)
                if r.returncode == 0 and dst.is_file():
                    return dst.read_bytes()
        if p.suffix.lower() in NATIVE and p.stat().st_size <= MAX_BYTES:
            return p.read_bytes()              # no converter here: send it as it is
        raise ImageError("%s: cannot convert it (needs macOS sips or ImageMagick); use a PNG or JPEG" % p.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def split_for_request(messages):
    """For each message index with images: the paths to send now, or None when they are too old (replaced by a note)."""
    holders = [i for i, m in enumerate(messages) if m.get("images")]
    keep = set(holders[-MAX_SENT:])
    return {i: (messages[i]["images"] if i in keep else None) for i in holders}


def old_note(m):
    return "\n[earlier image%s not shown again: %s]" % ("s" if len(m["images"]) > 1 else "", ", ".join(Path(p).name for p in m["images"]))
