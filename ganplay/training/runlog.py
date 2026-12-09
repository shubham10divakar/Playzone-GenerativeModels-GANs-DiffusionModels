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


def find_latest(run_root: str, name: str | None = None) -> str | None:
    """Newest runs/<NNNNN>-<name>/checkpoints/latest.pt, or None."""
    pat = os.path.join(run_root, f"*-{name}" if name else "*", "checkpoints", "latest.pt")
    cands = sorted(glob.glob(pat), key=os.path.getmtime)
    return cands[-1] if cands else None


def default_run_name(cfg: dict) -> str | None:
    """The run name the trainers would pick (needed to find previous runs when the config has no `name`)."""
    if cfg.get("name"):
        return cfg["name"]
    data = cfg.get("data")
    if not data:
        return None
    if cfg.get("family") == "gat":
        size = str(cfg.get("size", "S/2")).split("/")[0].upper()
        return f"gat-{size}-{os.path.splitext(os.path.basename(data))[0]}"
    return None  # pixel GANs name runs after the checkpoint family; give `name:` to auto-resume them


def auto_resume(cfg: dict, file_resume) -> dict:
    """Default behaviour of `train`: continue the newest run of this config if there is one, else start fresh.

    file_resume: the `resume:` value from the YAML (pretrained source), used when there is no previous run.
    Explicit `resume=<path>` on the command line disables this; so does `auto_resume=false`.
    """
    import torch
    explicit = cfg.get("resume") not in (None, "auto", file_resume)
    wanted = cfg.pop("auto_resume", True) or cfg.get("resume") == "auto"
    if explicit or not wanted:
        if cfg.get("resume") == "auto":
            cfg["resume"] = file_resume
        return cfg
    name = default_run_name(cfg)
    found = find_latest(cfg.get("run_dir", "runs"), name) if name else None
    if found:
        ck = torch.load(found, map_location="meta", weights_only=True, mmap=True)
        done = ck.get("cur_nimg", 0) / 1000
        target = float(cfg.get("kimg", 0) or 0)
        if target and done >= target:
            raise SystemExit(f"Run {os.path.dirname(os.path.dirname(found))} already finished ({done:.0f} kimg >= "
                             f"kimg={target:g}). Raise kimg to extend it, or pass auto_resume=false for a new run.")
        print(f"auto-resume: continuing {found} ({done:.1f} kimg done)")
        cfg["resume"] = found
    else:
        cfg["resume"] = file_resume
        print(f"auto-resume: no previous '{name or '?'}' run -> starting fresh"
              + (f" from {file_resume}" if file_resume else " (from scratch)"))
    return cfg
