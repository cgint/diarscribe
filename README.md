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

> First run downloads ~1.5 GB of MLX model weights from Hugging Face into your local cache (typically ~75 s on a fast connection, before any transcription starts). For strictly offline runs using cached weights (skipping Hugging Face hub checks), set `HF_HUB_OFFLINE=1`:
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

# Dual-track recording (remote system audio + local microphone), remote-to-mic echo dropped
diarscribe system.wav --mic microphone.wav --mic-label "Christian" -o call.md
```

### Dual-track recordings (`--mic`)

Call recorders such as Hex, OBS, Loopback/BlackHole, or Zoom local dual-track save the **remote** audio (`system.wav`) and your **local microphone** (`microphone.wav`) as two time-aligned files. Pass the remote track as `input` and the mic track via `--mic`:

- The ASR model is loaded **once** and transcribes both tracks; **only the remote track is diarized** (remote speakers `1..N`).
- All mic words go to one extra speaker `N+1` labelled `--mic-label` (default `Mic`). `--names` only renames remote speakers `1..N`.
- `--start` / `--end` slice **both** tracks identically; `--context` applies to remote diarization only. If the slice lies past the end of the mic file only, a warning is printed and the mic is treated as empty.
- Remote speech that leaks into the mic ("echo") is detected by a deterministic time-windowed monotone word alignment (`monotone-v1`, ±0.3 s tolerance, runs of ≥ 2 consecutive matching words; isolated backchannels like `Ja` / `Mhm` are never dropped). Bridging short misheard substitutions inside a run is implemented but **off by default** (`meta.echo.params.max_bridge: 0`), because a real-call spot-check measured only 91.7% bridge precision. Genuine mic speech that repeats the remote's exact words at the same time is indistinguishable from echo. `--echo-filter`:
  - `drop` (default): removes echo words from `words`/`turns`; every dropped word is listed in JSON `meta.echo.dropped`.
  - `report`: keeps every mic word; flagged words are listed in `meta.echo.flagged` (`index` into the final `words` array).
  - `off`: no echo analysis; `meta.echo` is absent.
- **Known v1 tradeoff (precision-first):** because bridging is off (`max_bridge=0`), genuine overlapping speech and isolated backchannels are preserved, while heavily garbled/misheard echo bursts (transcribed as different words from the remote track) can remain on the mic track.
- A stderr summary reports the echo rate against a circular-shift baseline (chance level; `null` for clips under 10 s). If the shift that maximizes candidate word matches (a diagnostic over a ±2 s scan, not a measured audio delay) is more than 0.3 s from zero, a warning is printed (v1 does not auto-compensate).
- Turns from both tracks are merged chronologically. Pauses > 1.5 s within a track create *candidate* turn boundaries so a long remote span cannot swallow a mic interjection; adjacent same-speaker turns are coalesced again when no other turn separates them. Out-of-order word timestamps at ASR chunk boundaries are sorted before echo matching and turn building.

Dual-track JSON adds `speakers[].track` (`"remote"` / `"mic"`), `meta.tracks`, `meta.window`, and `meta.echo`. Without `--mic`, output is unchanged (no `track` key, no extra `meta` keys).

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
| `--mic PATH` | — | Local microphone track of a dual-track recording (ASR-only, speaker `N+1`) |
| `--mic-label NAME` | `Mic` | Speaker label for the `--mic` track (requires `--mic`) |
| `--echo-filter {drop,report,off}` | `drop` | Remote-to-mic echo handling (requires `--mic`) |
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
| `1` | Input, `--mic`, or `--names` file not found |
| `2` | Invalid arguments, invalid `--names` JSON, `-o` aliases input or `--mic`, `--mic` aliases input, empty `--mic-label`, or `--mic-label` / `--echo-filter` without `--mic` |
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
- **`--mic` is single-speaker in v1:** all voices on the mic track map to one speaker (`N+1`); the mic track is not diarized. Echo filtering is remote → mic only, and assumes both files share the same time base (`meta.tracks[].offset_s` is the track-to-track sync offset, always `0.0` in v1; it is distinct from `meta.window`, which records the `--start`/`--end` slice window).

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
