# diarscribe

Local speaker-attributed speech-to-text CLI for Apple Silicon (MLX).

Combines **Parakeet Ultra** (`selcukkubur/parakeet-ultra-mlx`) for fast, word-timestamped ASR with **Nemotron-3-Diarization** (`mlx-community/Nemotron-3-Diarization`) for globally consistent speaker detection — simple input, clean output, local on-device inference.

## Requirements

- **macOS on Apple Silicon** (MLX)
- **`ffmpeg` & `ffprobe`** (`brew install ffmpeg`)
- **`uv`** (manages Python 3.11 and dependencies automatically)

## Install

```bash
# Install directly from GitHub as a uv tool (requires git)
uv tool install git+https://github.com/cgint/diarscribe.git

# Or clone and run with the pinned lockfile (most reproducible)
git clone https://github.com/cgint/diarscribe.git
cd diarscribe
uv run diarscribe --help
```

> First run downloads ~1.5 GB of MLX model weights from Hugging Face into your local cache. For strictly offline runs using cached weights (skipping Hugging Face hub checks), set `HF_HUB_OFFLINE=1`:
> ```bash
> HF_HUB_OFFLINE=1 diarscribe meeting.m4a
> ```

## Usage

```bash
# Default: Markdown speaker turns to stdout (progress logs go to stderr)
diarscribe meeting.m4a

# Write to a file (format auto-inferred from .md / .txt / .json)
diarscribe meeting.m4a -o transcript.md
diarscribe meeting.m4a -o transcript.json

# Plain text with custom speaker names
diarscribe meeting.m4a --format txt --names names.json

# Transcribe a slice (automatically uses 300 s of surrounding audio for diarization context)
diarscribe meeting.m4a --start 10:30 --end 12:00 -o clip.md
```

### Options

| Flag | Default | Description |
|---|---|---|
| `-o, --output PATH` | stdout | Output file path (format inferred from extension if `--format` omitted) |
| `-f, --format {md,txt,json}` | `md` | Output format |
| `--names PATH` | — | JSON list (`["Alice", "Bob"]`) or map (`{"1": "Alice"}` / `{"S1": "Alice"}`) |
| `--start TIME` | — | Slice start (`seconds` or `[h:]m:s`) |
| `--end TIME` | — | Slice end (`seconds` or `[h:]m:s`) |
| `--context SECONDS` | `300` (slice) / `0` (full) | Extra audio before/after a slice for diarization |
| `--min-speaker-seconds FLOAT` | `1.0` | Drop spurious speakers shorter than this |
| `--asr MODEL` | `ultra` | `ultra`, `v3`, or any `mlx-audio` Parakeet repo ID |
| `--overwrite` | off | Allow overwriting an existing `-o` file (otherwise exits `5`) |
| `-q, --quiet` | off | Suppress progress output on stderr |

### Output formats

- **`md`** (default):
  ```markdown
  **[00:00] Speaker 1:** Hello everyone, let's get started.

  **[00:04] Speaker 2:** Sounds good.
  ```
- **`txt`**: `[00:00] Speaker 1: Hello everyone, let's get started.`
- **`json`**: `meta`, `speakers`, `turns`, `segments`, and word-level timestamps (`words`). Words with no speaker match are labelled `Unknown` (or `speaker_id: null` in JSON).

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | Input file or `--names` file not found |
| `2` | Invalid arguments, invalid `--names` JSON, or `-o` aliases input |
| `4` | Audio conversion, inference, or output write error |
| `5` | Output file already exists (without `--overwrite`) |

## How it works

1. Converts any `ffmpeg`-supported audio/video file to a temporary 16 kHz mono WAV (cleaned up automatically).
2. Runs **Parakeet Ultra** (120 s chunks, 15 s overlap) to get word-level timestamps, then clears MLX cache.
3. Runs **Nemotron-3-Diarization** (threshold `0.5`) in the same process for globally consistent speaker timelines.
4. Attributes each word to a speaker (first-half word overlap with previous-speaker tie-break → diarizer probability fallback → nearest segment within 1 s) and groups consecutive words into turns.

## Limits

- **Apple Silicon only** (MLX; run one process at a time).
- **Up to 8 speakers** (Nemotron-3-Diarization limit); labels are `Speaker 1..N` by first appearance unless `--names` is given.
- **Sliced runs (`--start` / `--end`):** timestamps and speaker numbers (`Speaker 1..N`) are excerpt-relative, and `--min-speaker-seconds` measures total speech inside the excerpt (so speaker order or visibility can differ across slices).
- **Overlapping speech:** each word is assigned to one speaker (previous speaker wins ties).

## Development

```bash
uv sync
uv run pytest -v
```

## License & Models

Code is licensed under the [MIT License](LICENSE).

Upstream models and libraries are governed by their own licenses:
- ASR: `selcukkubur/parakeet-ultra-mlx`, an MLX conversion of `moondream/parakeet-ultra` (licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/))
- Diarization: `mlx-community/Nemotron-3-Diarization`, an MLX conversion of `nvidia/Nemotron-3-Diarization` (OpenMDW-1.1)
- Runtime: [`mlx-audio`](https://github.com/Blaizzy/mlx-audio) & Apple MLX (requires Python 3.11 for the pinned `mlx==0.32.4` + `mlx-audio` commit)
