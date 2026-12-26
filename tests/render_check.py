"""Start qcode in a pseudo-terminal and print the screen it draws (needs pyte: python3 -m venv /tmp/pyte_env && /tmp/pyte_env/bin/pip install pyte,
then run this file with /tmp/pyte_env/bin/python). Usage: render_check.py [keys to type, e.g. "hi\\r"] [seconds to wait]"""
import fcntl
import os
import pty
import select
import struct
import sys
import termios
import time

import pyte

ROWS, COLS = 30, 100
keys = sys.argv[1].encode().decode("unicode_escape").encode() if len(sys.argv) > 1 else b""
wait = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
pid, fd = pty.fork()
if pid == 0:
    os.chdir(os.path.expanduser("~/qcode"))
    os.environ["TERM"] = "xterm-256color"
    os.execv(os.path.expanduser("~/bin/qcode"), ["qcode"])
fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
screen = pyte.Screen(COLS, ROWS)
stream = pyte.ByteStream(screen)


def pump(seconds):
    end = time.time() + seconds
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.2)
        if r:
            try:
                d = os.read(fd, 65536)
            except OSError:
                return
            stream.feed(d)
            if b"\x1b[6n" in d:
                os.write(fd, b"\x1b[%d;%dR" % (screen.cursor.y + 1, screen.cursor.x + 1))


pump(3)
if keys:
    os.write(fd, keys)
    pump(wait)
for i, line in enumerate(screen.display):
    print("%2d|%s" % (i, line.rstrip()))
os.write(fd, b"\x04")
