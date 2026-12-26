"""Token use per day and model, kept in ~/.qcode/usage.json (mode 600) so the status line under the prompt can show "Today". Local models cost nothing,
so qcode counts tokens, not money."""
import json
import os
import threading
import time

from . import config as cfgmod

KEEP_DAYS = 40
_lock = threading.Lock()


def _path():
    return cfgmod.CONFIG_DIR / "usage.json"


def _read():
    try:
        d = json.loads(_path().read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def record(model, prompt, completion):
    """Add one request's tokens to today's total for the model. Never raises: a full disk must not stop the work."""
    if not (prompt or completion):
        return
    with _lock:
        try:
            data = _read()
            day = data.setdefault(time.strftime("%Y-%m-%d"), {})
            m = day.setdefault(model, {"in": 0, "out": 0})
            m["in"] += int(prompt)
            m["out"] += int(completion)
            for old in sorted(data)[:-KEEP_DAYS]:
                del data[old]
            cfgmod.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            tmp = _path().with_name("usage.json.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(data, f)
            os.replace(tmp, _path())
        except (OSError, TypeError, ValueError):
            pass


def today():
    """(total tokens today, {model: total tokens}, tokens in, tokens out)"""
    day = _read().get(time.strftime("%Y-%m-%d"), {})
    per = {m: v.get("in", 0) + v.get("out", 0) for m, v in day.items() if isinstance(v, dict)}
    return sum(per.values()), per, sum(v.get("in", 0) for v in day.values()), sum(v.get("out", 0) for v in day.values())


def fmt(n):
    """842 -> '842', 12345 -> '12.3k', 1234567 -> '1.2M'"""
    n = int(n)
    if n < 1000:
        return str(n)
    if n < 999_950:
        return ("%.1fk" % (n / 1000)).replace(".0k", "k")
    return ("%.1fM" % (n / 1_000_000)).replace(".0M", "M")


def short_path(path):
    """/Users/me/project -> ~/project"""
    p, home = str(path), os.path.expanduser("~")
    return "~" + p[len(home):] if p == home or p.startswith(home + os.sep) else p


def hours_left():
    t = time.localtime()
    return max(0, 24 - t.tm_hour - (1 if t.tm_min or t.tm_sec else 0))
