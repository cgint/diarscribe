# diarscribe — ISA

## Ideal State
`diarscribe` is a local, on-device Apple Silicon (MLX) CLI that turns any `ffmpeg`-readable audio/video file into a clean, speaker-attributed transcript (`md`, `txt`, or `json`).

It combines Parakeet ASR with Nemotron-3-Diarization in one process, supports excerpt slicing with surrounding diarization context, and enforces strict file-safety and exit-code contracts. Existing behavior not restated here is documented in `README.md` (baseline commit `ad9debc`).

## Out of Scope
- Recorder-specific discovery (e.g. Hex meeting folder lookup) — belongs in caller adapters.
- Downstream pipeline formats (e.g. `meeting-postprocessing` `### **HH:MM:SS**` headers) — `diarscribe` emits `md`, `txt`, and `json`.
- Automatic speaker-name guessing from dialogue text — explicit `--names` already exists.
- `--num-speakers` post-hoc speaker merging — Nemotron-3-Diarization has a fixed 8-speaker output head; heuristic merging risks fusing real speakers.

## Constraints
- **Local on-device inference:** macOS Apple Silicon (MLX); model weights download on first run and run offline with `HF_HUB_OFFLINE=1` once cached.
- **No external calls in automated tests:** unit and pipeline tests run fast without network or MLX model inference.
- **Pure logic / MLX seam:** `core.py` has zero MLX imports and is directly unit-testable.
- **Stable CLI contract:** existing flags, output formats, and exit codes (`0`, `1`, `2`, `4`, `5`) are a public contract.

## Forbidden outcomes (anti-criteria)

- [x] Anti-1: `diarscribe` never overwrites its `input` file (directly or via symlink), even with `--overwrite`, and exits `2`.
  - Falsifier: Running `diarscribe` with `-o` pointing at `input` or a symlink to `input` with `--overwrite` mutates `input` or exits other than `2`.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — covers direct path and symlink; hardlink aliasing and `--names` file aliasing are uncovered
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_cli.py` · `test_cli_refuses_overwriting_input_even_with_overwrite`

- [x] Anti-2: `diarscribe` never clobbers an existing `-o` destination without `--overwrite` (including a file created concurrently during inference), and exits `5`.
  - Falsifier: Running without `--overwrite` overwrites an existing or concurrently created destination, or exits other than `5`.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — existing-file test checks exit `5` (not unchanged bytes); TOCTOU test checks both exit `5` and unchanged bytes
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_cli.py` · `test_cli_output_file_and_no_clobber`, `test_cli_toctou_destination_created_during_inference`

- [x] Anti-3: Sliced runs (`--start` / `--end`) never attribute excerpt words to speakers active only outside `[start, end]`.
  - Falsifier: A speaker active only in leading or trailing context appears in `speakers` or receives word attribution inside the excerpt.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — pipeline test exercises trailing-only speaker (not leading-only); prob test exercises strictly trailing frame (not boundary-straddling frame)
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_assign_word_probs_fractional_offset_and_trailing_context_exclusion`, `tests/test_pipeline.py` · `test_run_pipeline_slice_context_clipped_at_zero_and_trailing_excluded`

## Not yet specified (fog)
- **Tail-chunk casing/punctuation drop (`RUN.md` #4):** On a 59 min single-track WAV (`system.wav`), output after ~58:01 lost casing and punctuation. Cause unverified (chunk position in `_run_asr` / `mlx-audio` vs. audio content).
- **`--names` file protection:** `_paths_alias` currently checks `-o` against `input` only, not `--names`.

## Criteria

- [x] ISC-1: `convert_to_wav16k` converts input audio to 16 kHz mono WAV with accurate probed duration.
  - Falsifier: Converted WAV is not 16 kHz mono or probed duration disagrees with the input.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — verified on WAV fixtures; non-WAV/video containers not exercised in unit suite
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_cli.py` · `test_audio_convert_and_probe`

- [x] ISC-2: Bounded `convert_to_wav16k` slicing extracts the requested `[start, end]` audio window accurately and formats tiny timestamps without scientific notation.
  - Falsifier: Sliced WAV has wrong duration/content or passes scientific notation (e.g. `1e-05`) to `ffmpeg`.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_cli.py` · `test_audio_bounded_slice_and_past_eof`, `test_audio_tiny_start_avoids_scientific_notation`

- [x] ISC-3: `probe_duration` raises `ValueError` when audio conversion produces 0 s / no samples (e.g. past-EOF slice).
  - Falsifier: Probing an empty or past-EOF slice returns a duration instead of raising `ValueError`.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_cli.py` · `test_audio_bounded_slice_and_past_eof`

- [x] ISC-4: `parse_time` parses numeric seconds and `[[h:]m:]s` strings into finite non-negative floats and rejects invalid values (`nan`, `inf`, negatives, empty, >3 colon parts).
  - Falsifier: A valid time fails to parse to the exact float seconds, or an invalid value returns instead of raising `ValueError`.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_parse_time`, `test_parse_time_rejects_invalid`

- [x] ISC-5: `words_from_tokens` joins subword tokens into words on leading-space boundaries while preserving word start and end timestamps.
  - Falsifier: Subword pieces split incorrectly or drop/corrupt start/end times.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_words_from_tokens`

- [x] ISC-6: For sliced runs, ASR runs on the excerpt, diarization runs on the context-expanded window (clipped at 0), and diarization segments are shifted and cropped to excerpt-relative `[0, dur]` before speaker filtering and numbering.
  - Falsifier: Diarization context is not clipped at 0, segments are not excerpt-relative, or speakers are filtered/numbered before cropping.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — explicit `context` values tested; default 300 s slice context untested
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_crop_shift`; `tests/test_pipeline.py` · `test_run_pipeline_slice_context_clipped_at_zero_and_trailing_excluded`, `test_run_pipeline_context_zero_and_end_only`

- [x] ISC-7: `order_speakers` drops speakers with total speech `< min_seconds` and renumbers kept speakers `1..N` by first appearance.
  - Falsifier: A short speaker survives, or kept speakers are not numbered `1..N` in order of first appearance.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_order_and_drop_short_speakers`

- [x] ISC-8: Word attribution assigns each word via: (1) head-span overlap (`near=0.0`, previous-speaker tie-break) → (2) diarizer probability fallback on head-span (kept speakers only, floor `0.05`) → (3) full-word overlap then nearest segment within `1.0 s` → `None`.
  - Falsifier: Any stage assigns a dropped speaker, breaks ties away from the previous speaker, or violates the stage priority order.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — individual helpers and guards are unit-tested; conflicting-cue precedence across the full `attribute_words` chain is not directly tested
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_assign_word_overlap_nearest_none`, `test_tie_keeps_previous_speaker`, `test_head_span_uses_word_start`, `test_probs_fallback_prefers_kept_speaker`, `test_attribute_words_and_group_turns`, `test_attribute_words_empty_and_1d_probs_guard`

- [x] ISC-9: `group_turns` groups consecutive words with equal `speaker_id` (no pause cutoff) and labels `None` as `Unknown`; `load_names` overrides labels for `1..N` without altering IDs and fills missing entries with `Speaker k`.
  - Falsifier: Consecutive same-speaker words split unexpectedly, `None` is not labelled `Unknown`, or `load_names` alters IDs / omits fallback labels.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — long-silence non-splitting and `parse_names_file` rejection of keys `< 1` are untested
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_attribute_words_and_group_turns`, `test_group_turns_handles_unlabelled_words`, `test_load_names`

- [x] ISC-10: Output format resolves as explicit `--format` → `-o` extension → `md` (default to stdout); `md`, `txt`, and `json` formatters render normal and empty transcripts cleanly.
  - Falsifier: Explicit `--format` loses to file extension, default stdout is not Markdown, or formatters crash/misformat normal or empty transcripts.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — `segments` / full `meta` keys, `ensure_ascii=False`, and stderr cleanliness / `-q` are untested
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_core.py` · `test_format_timestamp`, `test_formatters`; `tests/test_cli.py` · `test_infer_format`, `test_cli_stdout_default_markdown`, `test_empty_transcript_formatters`

- [x] ISC-11: CLI validates inputs, numeric bounds, time ranges, `--names` JSON, and output target pre-flight before running inference, returning documented exit codes (`0`, `1`, `2`, `4`, `5`).
  - Falsifier: Invalid arguments, malformed `--names`, or directory output targets invoke `run_pipeline` or return an undocumented exit code.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — missing `--names` (exit `1`), `--end 0`, `run_pipeline` runtime exception (exit `4`), and write-time `OSError` (exit `4`) are untested
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_cli.py` · `test_cli_missing_input_exits_1`, `test_cli_invalid_time_range_exits_2`, `test_cli_invalid_numeric_args_exit_2`, `test_cli_invalid_names_fails_before_inference`, `test_cli_output_oserror_exits_4`, `test_cli_version`

- [x] ISC-12: Output file writes respect process umask and fall back cleanly when `os.link` is unsupported by the filesystem.
  - Falsifier: Output file has hardcoded `0o600` permissions or fails when `os.link` raises `OSError`.
  - Approval: agreed — Christian (repo owner), baseline at `ad9debc`
  - Coverage: partial — temp-file (`.diarscribe_*`) cleanup on write failure is untested
  - Result: pass — `uv run pytest -v` (`ad9debc`): `tests/test_cli.py` · `test_cli_hardlink_fallback_and_umask_mode`

## Open decisions
- *(none for baseline `ad9debc`; upcoming changes are tracked in ISA change proposals.)*

## Decisions
- **Baseline ISA bootstrapped** — Christian (repo owner), commit `ad9debc`, 2026-12-14. Reviewed with Opus 5.5 and GPT-6.2 Sol against `README.md`, `src/diarscribe/`, and `tests/` (48/48 passing).
