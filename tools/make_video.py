#!/usr/bin/env python3
"""Build an mp4 from a session's recorded camera frames.

    python tools/make_video.py SESSION_DIR [--fps 10] [--out SESSION_DIR/drive.mp4]

Frames come from ``SESSION_DIR/camera_log/step_*.jpg``, written while recording is on (see
``record`` in docs/OPERATOR_GUIDE.md and ``record`` in reins/config.yaml). Encodes H.264 with
ffmpeg (must be on PATH); otherwise stdlib only.
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple


def _step_key(p: Path) -> Tuple[int, str]:
    stem = p.stem
    if stem.startswith("step_") and stem[5:].isdigit():
        return (int(stem[5:]), p.name)
    return (10 ** 18, p.name)


def _concat_entry(p: Path) -> str:
    escaped = str(p.resolve()).replace("'", "'\\''")
    return f"file '{escaped}'"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if not math.isfinite(args.fps) or args.fps <= 0:
        print(f"ERROR: --fps must be a positive finite number (got {args.fps!r})", file=sys.stderr)
        return 1

    cam_dir = args.session / "camera_log"
    frames = sorted(cam_dir.glob("step_*.jpg"), key=_step_key)
    if not frames:
        print(f"no frames under {cam_dir} (was recording on?)", file=sys.stderr)
        return 1
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found on PATH", file=sys.stderr)
        return 1
    out = (args.out or (args.session / "drive.mp4")).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = 1.0 / args.fps
    fd, list_path = tempfile.mkstemp(prefix="make_video_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for frame in frames:
                f.write(f"{_concat_entry(frame)}\n")
                f.write(f"duration {dur:.9f}\n")
            f.write(f"{_concat_entry(frames[-1])}\n")
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", list_path,
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-r", f"{args.fps:g}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-crf", "20", "-movflags", "+faststart", str(out),
        ], check=True)
    finally:
        try:
            os.unlink(list_path)
        except OSError:
            pass
    print(f"wrote {len(frames)} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
