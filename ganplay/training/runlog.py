"""Run bookkeeping shared by the trainers: console log tee + finding / reusing run dirs for resume."""
from __future__ import annotations

import datetime
import glob
import os
import sys


class _Tee:
    """Write to the terminal and to a file at once; the file is flushed on every write (safe on Ctrl+C / crash)."""

    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, data):
        self.stream.write(data)
        try:
            self.fh.write(data)
            self.fh.flush()
        except ValueError:  # file closed
            pass
        return len(data)

    def flush(self):
        self.stream.flush()
        try:
            self.fh.flush()
        except ValueError:
            pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


class EarlyCapture:
    """Record what is printed before the run dir exists (model loading, freezing, ...) for console.log."""

    def __init__(self):
        import io
        self.buf = io.StringIO()
        self.out, self.err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(self.out, self.buf), _Tee(self.err, self.buf)

    def stop(self) -> str:
        if isinstance(sys.stdout, _Tee) and sys.stdout.fh is self.buf:
            sys.stdout, sys.stderr = self.out, self.err
        return self.buf.getvalue()


class ConsoleLog:
    """with ConsoleLog(run_dir): ...  -> everything printed (stdout + stderr) is appended to run_dir/console.log."""

    def __init__(self, run_dir, name="console.log", preamble=""):
        self.path = os.path.join(run_dir, name)
        self.preamble = preamble

    def __enter__(self):
        self.fh = open(self.path, "a", encoding="utf-8", buffering=1)
        self.fh.write(f"\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(sys.argv)}\n")
        self.fh.write(self.preamble)
        self.out, self.err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(self.out, self.fh), _Tee(self.err, self.fh)
        return self

    def __exit__(self, *exc):
        sys.stdout, sys.stderr = self.out, self.err
        self.fh.close()
        return False


def run_dir_of(ckpt_path: str | None):
    """runs/00003-x/checkpoints/latest.pt -> runs/00003-x (else None)."""
    if not ckpt_path:
        return None
    d = os.path.dirname(os.path.abspath(ckpt_path))
    if os.path.basename(d) == "checkpoints" and os.path.exists(os.path.join(os.path.dirname(d), "config.yaml")):
        return os.path.dirname(d)
    return None


def find_latest(run_root: str, name: str | None = None) -> str:
    """`resume: auto` -> newest runs/*[-name]/checkpoints/latest.pt."""
    pat = os.path.join(run_root, f"*-{name}" if name else "*", "checkpoints", "latest.pt")
    cands = sorted(glob.glob(pat), key=os.path.getmtime)
    if not cands:
        raise FileNotFoundError(f"resume=auto: no {pat}")
    print(f"resume=auto -> {cands[-1]}")
    return cands[-1]
