"""CLI entrypoint for diarscribe."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Sequence

from diarscribe import __version__
from diarscribe.core import format_json, format_markdown, format_text, parse_names_file, parse_time
from diarscribe.pipeline import PipelineConfig, run_pipeline

_EXT_TO_FORMAT = {
    ".json": "json",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}


def infer_format(explicit: str | None, output_path: str | None) -> str:
    if explicit:
        return explicit
    if output_path:
        ext = Path(output_path).suffix.lower()
        if ext in _EXT_TO_FORMAT:
            return _EXT_TO_FORMAT[ext]
    return "md"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="diarscribe",
        description="Local speaker-attributed transcription (Parakeet Ultra + Nemotron-3-Diarization on MLX).",
    )
    p.add_argument("input", help="Input audio/video file (any format ffmpeg supports)")
    p.add_argument(
        "-o",
        "--output",
        help="Output file path (default: stdout). Format is inferred from extension if --format is omitted.",
    )
    p.add_argument(
        "-f",
        "--format",
        choices=("md", "txt", "json"),
        default=None,
        help="Output format: md (default), txt, or json",
    )
    p.add_argument(
        "--names",
        help='Optional JSON file mapping speakers: ["Alice", "Bob"] or {"1": "Alice"}',
    )
    p.add_argument(
        "--start",
        default=None,
        help="Optional slice start time (seconds or [h:]m:s)",
    )
    p.add_argument(
        "--end",
        default=None,
        help="Optional slice end time (seconds or [h:]m:s)",
    )
    p.add_argument(
        "--context",
        type=float,
        default=None,
        help="Extra seconds around slice for diarization context (default: 300 when slicing, 0 otherwise)",
    )
    p.add_argument(
        "--min-speaker-seconds",
        type=float,
        default=1.0,
        help="Drop spurious speakers with less total speech than this (default: 1.0)",
    )
    p.add_argument(
        "--asr",
        default="ultra",
        help="ASR model: ultra (default, Parakeet Ultra MLX), v3, or any mlx-audio Parakeet repo id",
    )
    p.add_argument(
        "--mic",
        default=None,
        help="Optional local microphone track of a dual-track recording (ASR-only; same time base as input)",
    )
    p.add_argument(
        "--mic-label",
        default=None,
        help='Speaker label for the --mic track (default: "Mic"); requires --mic',
    )
    p.add_argument(
        "--echo-filter",
        choices=("drop", "report", "off"),
        default=None,
        help="Remote-to-mic echo handling for --mic: drop (default), report, or off; requires --mic",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing --output file",
    )
    p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress messages on stderr",
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return p


def _umask_file_mode() -> int:
    u = os.umask(0)
    os.umask(u)
    return 0o666 & ~u


def _check_output_target(path: Path) -> str | None:
    """Pre-flight check on output path before running inference; returns error message or None."""
    if path.is_dir():
        return f"output path is a directory: {path}"
    cur = path.parent
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    if not cur.is_dir():
        return f"output parent is not a directory: {cur}"
    if not os.access(cur, os.W_OK | os.X_OK):
        return f"output directory is not writable: {cur}"
    return None


def _write_output(path: Path, content: str, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = _umask_file_mode()
    fd, tmp_name = tempfile.mkstemp(prefix=".diarscribe_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp_name, mode)
        if overwrite:
            os.replace(tmp_name, path)
        else:
            try:
                os.link(tmp_name, path)
                os.unlink(tmp_name)
            except FileExistsError:
                raise
            except OSError:
                # Fallback for filesystems that do not support hardlinks (e.g. exFAT/FAT).
                with open(path, "x", encoding="utf-8") as fh:
                    fh.write(content)
                os.unlink(tmp_name)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _paths_alias(src: str, dst: str) -> bool:
    """Return True if dst resolves to the same file as src (including symlinks)."""
    try:
        if os.path.exists(dst) and os.path.samefile(src, dst):
            return True
    except OSError:
        pass
    try:
        return Path(src).resolve() == Path(dst).resolve()
    except OSError:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not os.path.isfile(args.input):
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 1

    if args.mic is None:
        if args.mic_label is not None or args.echo_filter is not None:
            print("error: --mic-label / --echo-filter requires --mic", file=sys.stderr)
            return 2
    else:
        if not os.path.isfile(args.mic):
            print(f"error: mic file not found: {args.mic}", file=sys.stderr)
            return 1
        if _paths_alias(args.input, args.mic):
            print(f"error: --mic must differ from input: {args.mic}", file=sys.stderr)
            return 2
        if args.mic_label is not None and not args.mic_label.strip():
            print("error: --mic-label must not be empty", file=sys.stderr)
            return 2

    if args.output:
        if _paths_alias(args.input, args.output):
            print(
                f"error: refusing to overwrite input file: {args.output}",
                file=sys.stderr,
            )
            return 2
        if args.mic is not None and _paths_alias(args.mic, args.output):
            print(
                f"error: refusing to overwrite --mic file: {args.output}",
                file=sys.stderr,
            )
            return 2
        out_err = _check_output_target(Path(args.output))
        if out_err:
            print(f"error: {out_err}", file=sys.stderr)
            return 4
        if os.path.exists(args.output) and not args.overwrite:
            print(
                f"error: output file already exists (use --overwrite): {args.output}",
                file=sys.stderr,
            )
            return 5

    if args.names:
        if not os.path.isfile(args.names):
            print(f"error: names file not found: {args.names}", file=sys.stderr)
            return 1
        try:
            parse_names_file(args.names)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        start = parse_time(args.start) if args.start is not None else None
        end = parse_time(args.end) if args.end is not None else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if end is not None and end <= 0:
        print("error: --end must be > 0", file=sys.stderr)
        return 2
    if start is not None and end is not None and end <= start:
        print("error: --end must be greater than --start", file=sys.stderr)
        return 2
    if args.context is not None and (not math.isfinite(args.context) or args.context < 0):
        print("error: --context must be a finite number >= 0", file=sys.stderr)
        return 2
    if not math.isfinite(args.min_speaker_seconds) or args.min_speaker_seconds < 0:
        print("error: --min-speaker-seconds must be a finite number >= 0", file=sys.stderr)
        return 2

    fmt = infer_format(args.format, args.output)
    cfg = PipelineConfig(
        asr_model=args.asr,
        min_speaker_seconds=args.min_speaker_seconds,
        start=start,
        end=end,
        context=args.context,
        names_path=args.names,
        quiet=args.quiet,
        mic_path=args.mic,
        mic_label=args.mic_label.strip() if args.mic_label is not None else "Mic",
        echo_filter=args.echo_filter or "drop",
    )

    try:
        result = run_pipeline(args.input, cfg)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 4

    if fmt == "json":
        rendered = format_json(result)
    elif fmt == "txt":
        rendered = format_text(result)
    else:
        rendered = format_markdown(result)

    if args.output:
        try:
            _write_output(Path(args.output), rendered, overwrite=args.overwrite)
        except FileExistsError:
            print(
                f"error: output file already exists (use --overwrite): {args.output}",
                file=sys.stderr,
            )
            return 5
        except OSError as exc:
            print(f"error: could not write output {args.output}: {exc}", file=sys.stderr)
            return 4
    else:
        sys.stdout.write(rendered)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
