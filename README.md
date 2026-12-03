# diarscribe

Local, offline speaker-attributed speech-to-text for Apple Silicon (MLX).
Combines **Parakeet Ultra** (`selcukkubur/parakeet-ultra-mlx`) for word-timestamped ASR with **Nemotron-3-Diarization** (`mlx-community/Nemotron-3-Diarization`) for globally consistent speaker detection.

## Requirements

- macOS on Apple Silicon (MLX)
- `ffmpeg` / `ffprobe` (`brew install ffmpeg`)
- `uv` (Python 3.11 managed automatically)

## Usage

```bash
# Default: Markdown speaker turns to stdout (progress goes to stderr)
uv run --project ~/dev/diarscribe diarscribe meeting.m4a

# Write to a file (format auto-inferred from extension: .md, .txt, .json)
uv run --project ~/dev/diarscribe diarscribe meeting.m4a -o transcript.md
uv run --project ~/dev/diarscribe diarscribe meeting.m4a -o transcript.json

# Explicit format + speaker names
uv run --project ~/dev/diarscribe diarscribe meeting.m4a --format txt --names names.json

# Slice a recording (automatically uses 300s diarization context around the slice)
uv run --project ~/dev/diarscribe diarscribe meeting.m4a --start 10:30 --end 12:00 -o clip.md
```

### Speaker names file (`--names`)

JSON list (order of first appearance) or object:

```json
["Alice", "Bob", "Carol"]
```

or `{"1": "Alice", "2": "Bob"}`. Missing entries fall back to `Speaker N`.

## Output formats

- **`md`** (default): `**[MM:SS] Speaker 1:** ...` paragraphs
- **`txt`**: `[MM:SS] Speaker 1: ...` lines
- **`json`**: `meta`, `speakers`, `turns`, `segments`, and word-level timestamps (`words`)

## Notes & Limits

- Models run sequentially in one MLX process (`mx.clear_cache()` between ASR and diarization).
- Nemotron-3-Diarization supports up to **8 speakers**; speakers with `< 1.0s` total speech are dropped by default (`--min-speaker-seconds`).
- Existing output files are not overwritten unless `--overwrite` is passed (exit code `5`).

## Tests

```bash
uv run --project ~/dev/diarscribe pytest
```
