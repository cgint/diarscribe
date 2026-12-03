"""Audio conversion and duration probing via ffmpeg/ffprobe."""

from __future__ import annotations

import os
import shutil
import subprocess


def _find_bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for fallback in ("/opt/homebrew/bin", "/usr/local/bin"):
        candidate = os.path.join(fallback, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError(f"{name} not found in PATH (install via: brew install ffmpeg)")


def probe_duration(path: str) -> float:
    """Return media duration in seconds using ffprobe."""
    ffprobe = _find_bin("ffprobe")
    out = subprocess.check_output(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            path,
        ],
        stderr=subprocess.PIPE,
    )
    raw = out.decode().strip()
    try:
        dur = float(raw)
    except ValueError as exc:
        raise ValueError(
            "audio conversion produced no samples (check --start / --end against input duration)"
        ) from exc
    if dur <= 0:
        raise ValueError(
            "audio conversion produced 0s of audio (check --start / --end against input duration)"
        )
    return dur


def convert_to_wav16k(
    src: str,
    dst: str,
    start: float | None = None,
    end: float | None = None,
) -> None:
    """Convert any ffmpeg-readable audio/video file (or slice) to 16 kHz mono WAV."""
    ffmpeg = _find_bin("ffmpeg")
    cmd = [ffmpeg, "-loglevel", "error", "-y"]
    if start is not None and start > 0:
        cmd.extend(["-ss", str(start)])
    if end is not None:
        cmd.extend(["-to", str(end)])
    cmd.extend(["-i", src, "-vn", "-ac", "1", "-ar", "16000", dst])
    subprocess.check_call(cmd)
