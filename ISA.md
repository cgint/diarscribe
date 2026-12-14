# diarscribe — ISA

## Ideal State
`diarscribe` is a local, on-device Apple Silicon (MLX) CLI that turns any `ffmpeg`-readable audio/video file into a clean, speaker-attributed transcript (`md`, `txt`, or `json`).

It combines Parakeet ASR with Nemotron-3-Diarization in one process, supports excerpt slicing with surrounding diarization context, and enforces strict file-safety and exit-code contracts. Existing behavior not restated here is documented in `README.md` (baseline commit `ad9debc`).

Dual-track recordings (remote `system.wav` + local `microphone.wav`) are first-class via `--mic`: the mic track is transcribed (ASR-only, same loaded model), remote-to-mic echo is filtered deterministically (`monotone-v1`, default `--echo-filter drop` with a full JSON audit trail), and both tracks merge into one chronological transcript with future-proof speaker IDs (remote `1..N`, mic `N+1`). Single-track output stays byte-identical to baseline. Design record: `docs/isa-proposals/2026-12-14-two-track-mic-echo.md`.

## Out of Scope
- Recorder-specific discovery (e.g. Hex meeting folder lookup) — belongs in caller adapters.
- Downstream pipeline formats (e.g. downstream adapters expecting `### **HH:MM:SS**` headers) — `diarscribe` emits `md`, `txt`, and `json`.
- Automatic speaker-name guessing from dialogue text — explicit `--names` already exists.
- `--num-speakers` post-hoc speaker merging — Nemotron-3-Diarization has a fixed 8-speaker output head; heuristic merging risks fusing real speakers.
- Multi-person mic diarization (`--diarize-mic`, `--mic-names`) — v1 maps all local voices to one mic speaker `N+1`; schema reserves `N+1..N+M` (additive v2).
- Far-end echo (mic → remote) — `meta.echo.direction: "remote_to_mic"` leaves room for bidirectional filtering in v2.
- Automatic lag-offset compensation (`--mic-offset`) — `meta.tracks[].offset_s: 0.0` reserved; v1 only warns.
- Public echo-heuristic threshold flags — internal parameters live in `meta.echo.params`.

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

- [x] Anti-4: Under `--echo-filter drop`, genuine local mic speech overlapping a remote speaker is not dropped — including inside echo-dense regions.
  - Falsifier: A mixed synthetic fixture containing both echo runs and distinct overlapping mic speech inside an echo-dense window drops the genuine mic words.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: partial — genuine overlapping speech of ≥ 3 words, insertions with no remote gap, and (default `max_bridge = 0`) a genuine 1-word insertion between two echo hits are covered. Known limit: genuine mic speech that repeats the remote's *identical* words within ±0.3 s (≥ 2 consecutive) is indistinguishable from echo and is dropped.
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_echo.py` · `test_genuine_overlapping_speech_inside_echo_dense_window_preserved`, `test_insertion_not_bridged_when_remote_has_no_gap`, `test_default_max_bridge_zero_preserves_genuine_insertion_between_echo_hits`, `test_synthetic_calibration_precision_recall_floors[echo16pct]`, `test_synthetic_calibration_precision_recall_floors[echo45pct]`

- [x] Anti-5: Simultaneous remote and local speech is never interleaved word-by-word; long remote spans do not swallow interleaved mic turns out of chronological order; and silent-mic remote monologues are not fragmented into consecutive same-speaker turns.
  - Falsifier: (a) Remote `[0, 5] s` + mic `[1, 4] s` with alternating word starts yields >2 turns or loses/duplicates words; (b) remote `[0, 10] s` & `[20, 30] s` (same speaker) + mic `[12, 18] s` fails to yield `remote, mic, remote`; (c) remote `[0, 10] s` & `[13, 20] s` (same speaker) with no mic speech in between yields >1 turn.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full — falsifiers (a), (b), (c) each tested; equal-start ordering, chunk-boundary backward word starts / overrunning word ends (turn `end` = max word `end` ≥ `start`), and the exact 1.500 s (no split) vs. 1.501 s (split) pause boundary also tested
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_echo.py` · `test_simultaneous_speech_not_shredded`, `test_long_remote_span_does_not_swallow_mic_turn`, `test_silent_mic_remote_monologue_not_fragmented`, `test_merge_turns_remote_first_on_equal_start_and_unknown_label`, `test_pause_gap_exactly_1500ms_does_not_split_but_1501ms_does`, `test_merge_turns_chunk_boundary_backward_starts_and_overlapping_ends`, `test_merge_dual_track_words_chronological_stable`; `tests/test_pipeline.py` · `test_dual_track_chunk_boundary_backward_starts[drop]`, `test_dual_track_chunk_boundary_backward_starts[report]`

- [x] Anti-6: When `--mic` is omitted, `md`, `txt`, and `json` output is byte-identical to baseline `ad9debc` (no `track` key on `speakers[]`, no `meta.tracks`/`meta.echo`/`meta.window`, and `ISC-9` untouched).
  - Falsifier: A mocked single-track pipeline run differs from baseline golden output or emits `"track": null`.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full — `md`/`txt`/`json` goldens in `tests/fixtures/single_track_golden.*` were generated by running the same mocked scenario against unchanged baseline `src/` (`ad9debc` == `49052fb` for `src/`) before any Phase 2 source edit
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_pipeline.py` · `test_single_track_output_byte_identical_to_baseline_golden`; `tests/test_echo.py` · `test_format_json_track_key_only_when_set`; baseline `tests/test_core.py` · `test_attribute_words_and_group_turns`, `test_group_turns_handles_unlabelled_words` unchanged

- [x] Anti-7: Providing `--mic` never alters remote word records (`word`, `start`, `end`, `speaker_id`), remote speaker IDs `1..N`, or `segments`, and `--echo-filter` never drops remote words. The merged dual-track `words` view is chronological, so remote words whose ASR order has inverted chunk-boundary timestamps appear start-sorted (records unchanged).
  - Falsifier: Remote word records or segments differ between single-track and dual-track runs on identical mocked remote inputs, or any remote word is dropped.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full — remote words and segments compared between single- and dual-track runs on identical mocked remote inputs (`drop` mode); remote records preserved under backward-start inputs (`drop`/`report`)
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_pipeline.py` · `test_dual_track_speaker_ids_tracks_window_and_remote_immutability`, `test_dual_track_chunk_boundary_backward_starts[drop]`, `test_dual_track_chunk_boundary_backward_starts[report]`

- [x] Anti-8: Isolated mic interjections (`Ja`, `Mhm`, `Okay`) without matching neighbor words are never dropped by coincidental single-word overlap.
  - Falsifier: A fixture with a single coincident backchannel surrounded by non-matching speech drops the backchannel.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_echo.py` · `test_isolated_backchannels_preserved`, `test_single_hits_far_apart_never_form_run`, `test_default_max_bridge_zero_preserves_genuine_insertion_between_echo_hits`; `tests/test_pipeline.py` · `test_dual_track_speaker_ids_tracks_window_and_remote_immutability` (genuine `Ja,` kept), `test_dual_track_loads_asr_model_once_before_clear_cache_and_diarization` (single coincident hit kept)

## Not yet specified (fog)
- **Slice-start ASR edge effect (baseline, unrelated to `--mic`):** when slicing with `--start`, remote diarization (padded via `--context`) can detect speech in the first ~7 s of the window while the sliced remote ASR emits 0 words there (the unsliced run has words). Observed by a consumer; root cause unverified.
- **Tail-chunk casing/punctuation drop (P-5, `RUN.md` #4):** On a 59 min single-track WAV (`system.wav`), output after ~58:01 lost casing and punctuation. Sonnet 5.5 diagnostic: slicing from `--start 55:00` restored casing/punctuation for 58:01–58:39 and moved the drop to the final ~45 s — an observed chunk-position effect, not audio content. Root cause inside `mlx-audio` / `_run_asr` chunking remains unverified.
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

- [x] ISC-13: `--mic <path>` transcribes the mic track (ASR-only), diarizes only remote `input`, applies `--start`/`--end` slicing identically to both tracks (`--context` remote-only), assigns mic `speaker_id = N + 1` with `--mic-label` (default `"Mic"`; `--names` applies only to remote `1..N`), emits `track` on `speakers[]`, `meta.speakers == len(speakers)`, `meta.tracks[]`, and `meta.window`.
  - Falsifier: Diarization runs on `--mic`, `--start`/`--end` is ignored on `--mic`, `--names` renames the mic speaker, or `meta.speakers != len(speakers)`.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: partial — the echo-before-attribution ordering invariant is enforced structurally in `pipeline._assemble_dual_track` (documented) but is not observable by a test until `--diarize-mic` exists
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_pipeline.py` · `test_dual_track_speaker_ids_tracks_window_and_remote_immutability`, `test_dual_track_names_only_rename_remote_and_custom_mic_label`, `test_dual_track_slices_both_tracks_context_remote_only`; `tests/test_cli.py` · `test_cli_mic_defaults_and_explicit_values_reach_pipeline`

- [x] ISC-14: Dual-track runs load the ASR model once and reuse it for both `input` and `--mic` before clearing MLX cache and running diarization.
  - Falsifier: Patching `mlx_audio.stt.load` in a dual-track test observes `call_count != 1`.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full — patches `mlx_audio.stt.load` and `mlx.core.clear_cache`; asserts `call_count == 1` and the order generate(remote) → generate(mic) → clear_cache → diarization
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_pipeline.py` · `test_dual_track_loads_asr_model_once_before_clear_cache_and_diarization`

- [x] ISC-15: Under default `--echo-filter drop`, `filter_echo` removes monotonic multi-word echo runs (including repeated common words, and including mic words whose ASR start times are inverted at chunk boundaries — mic words are stable-sorted by `start` before matching, attribution, and `report` index mapping) from `words` and `turns` using `NFKC → casefold() → strip P*` while leaving surviving `Word` text/casing/punctuation untouched. Substitution bridges are flagged only when enabled (`max_bridge > 0`; default `0`). Chain selection (Fenwick sparse DP, deterministic): (1) maximum chain length; (2) minimum summed `|dt|` in integer microseconds; (3) earliest final `(mic i, remote j)` pair — the same `(length, −Σ|dt|µs, −i, −j)` tuple order picks each candidate's best predecessor (strictly smaller `i` and `j`); distinct candidates never tie on this tuple, so the result is fully deterministic.
  - Falsifier: Pure echo run (with or without repeated tokens, or with backward chunk-boundary starts) survives; NFC/NFD (`café`), `ß`/`ss` (`Größe`/`GRÖSSE`), or punctuation (`Ja,`/`ja`) fails normalization; an opt-in bridge (`max_bridge = 2`) is not flagged; or surviving text is mutated.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_echo.py` · `test_echo_key_unicode_nfc_nfd_sharp_s_and_punctuation`, `test_filter_echo_matches_unicode_variants_and_keeps_text_untouched`, `test_empty_keys_never_match`, `test_pure_echo_run_flagged`, `test_repeated_common_words_echo_is_monotone_and_fully_flagged`, `test_substitution_bridge_flagged_as_bridge`, `test_tie_break_prefers_min_summed_dt`; `tests/test_pipeline.py` · `test_dual_track_speaker_ids_tracks_window_and_remote_immutability`, `test_dual_track_chunk_boundary_backward_starts[drop]`, `test_dual_track_chunk_boundary_backward_starts[report]`

- [x] ISC-16: `--echo-filter report` measures echo and leaves all mic words in `words` and `turns`; `--echo-filter off` never calls `filter_echo`, drops 0 words, and omits `meta.echo` entirely.
  - Falsifier: `report` drops words or omits metrics; `off` invokes `filter_echo`, drops words, or emits `meta.echo`.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full — `off` test patches `filter_echo` to fail if invoked
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_pipeline.py` · `test_dual_track_report_mode_keeps_all_words_and_flags_merged_indices`, `test_dual_track_off_mode_skips_echo`

- [x] ISC-17: In `drop` and `report` modes, `diarscribe` computes raw echo rate, circularly shifted baseline rate (`null` if `duration < 10 s`), flagged/dropped count, total mic words, `direction: "remote_to_mic"`, and `params`; writes them to JSON `meta.echo` (always, even with `-q`) with `meta.echo.dropped` (`[{word, start, end, rule}]`) in `drop` mode and `meta.echo.flagged` (`[{index, rule}]`, indexing the final merged `words` array) in `report` mode; and logs a summary (with `--echo-filter report` hint in `drop` mode, or `--echo-filter drop` hint in `report` mode when baseline is non-null and the *unrounded* echo rate > baseline; rates are rounded only for display/JSON) to stderr (unless `-q`). If the `±2 s` lag scan's peak candidate-match shift (a matching diagnostic, not a measured audio delay) is `> 0.3 s` from zero, `diarscribe` warns on stderr.
  - Falsifier: Missing JSON `meta.echo` keys under `-q`, duplicated word dicts in `report` mode, wrong `flagged[].index` against merged `words`, bogus `0.0` baseline on a 15 s clip, baseline hardcoded to `0` (a fixture with known nonzero shifted matches), no `drop` hint when raw > baseline but both round equal, or no warning on a synthetically shifted (`+1.0 s`) echo fixture.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full — 15 s clip yields a real 0.0 baseline with raw 1.0 (shift = 7.5 s, not a wrap-to-zero), < 10 s yields `null`, a 60 s fixture yields a known nonzero baseline (2/6); lag warning prints even under `-q`
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_echo.py` · `test_baseline_null_for_short_clip_and_numeric_for_15s`, `test_baseline_rate_known_nonzero_from_circular_shift`, `test_lag_scan_detects_shifted_echo`, `test_params_dict_records_all_internal_parameters`; `tests/test_pipeline.py` · `test_dual_track_speaker_ids_tracks_window_and_remote_immutability`, `test_dual_track_report_mode_keeps_all_words_and_flags_merged_indices`, `test_dual_track_quiet_still_records_meta_echo_and_suppresses_summary`, `test_dual_track_drop_summary_hint_on_stderr`, `test_dual_track_report_hint_when_echo_above_baseline`, `test_dual_track_report_hint_uses_unrounded_rates`, `test_dual_track_lag_warning`

- [x] ISC-18: Edge cases — empty tracks & mismatched lengths/EOF: empty mic (0 words) or empty remote (0 words) exits `0` with no division by zero (`null` rates where denominator is 0; 0 words dropped when remote is empty; mic speaker `N+1` still present); `--start` past EOF on remote `input` fails with exit `4` (baseline `ISC-3`); `--start` past EOF on `--mic` only (remote valid) warns on stderr and treats mic as empty (0 words, exit `0`); tracks of differing valid lengths slice independently to `[start, end]`.
  - Falsifier: Zero-word track raises `ZeroDivisionError`, remote empty drops mic words, mic-only past-EOF crashes with exit `4`, or remote past-EOF exits `0`.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_echo.py` · `test_empty_tracks_no_division_by_zero`; `tests/test_pipeline.py` · `test_dual_track_empty_mic_and_empty_remote`, `test_dual_track_mic_only_past_eof_warns_and_treats_mic_empty`, `test_dual_track_remote_past_eof_raises`, `test_dual_track_slices_both_tracks_context_remote_only`, `test_dual_track_unequal_lengths_window_straddles_shorter_mic_eof` (remote 3 s, mic 1.5 s, `[0.5, 2.5]`: mic slices to its own EOF, not treated as empty); `tests/test_cli.py` · `test_cli_mic_only_past_eof_exits_0_remote_past_eof_exits_4`

- [x] ISC-19: Missing `--mic` file exits `1` (before `-o` checks); `-o` aliasing `--mic` (direct/symlink/hardlink, even with `--overwrite`), `--mic` aliasing `input`, empty/whitespace `--mic-label`, or `--mic-label` / `--echo-filter` without `--mic` exits `2` before inference.
  - Falsifier: Any invalid `--mic` invocation calls `run_pipeline` or returns an undocumented exit code.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: full — symlink and hardlink aliasing of `-o` → `--mic` covered; `--names` aliasing remains fog (unchanged)
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_cli.py` · `test_cli_missing_mic_exits_1_before_output_checks`, `test_cli_output_aliasing_mic_exits_2_even_with_overwrite`, `test_cli_mic_aliasing_input_exits_2`, `test_cli_empty_mic_label_exits_2`, `test_cli_mic_options_without_mic_exit_2`, `test_cli_invalid_echo_filter_choice_exits_2`

- [x] ISC-20: Committed synthetic fixtures (16% & 45% echo, repeated-word echo, misheard substitutions, overlapping speech, isolated backchannels, Unicode, short clip <30 s, shifted lag) verify precision/recall floors deterministically without MLX; real-meeting calibration data remains strictly local-only and gitignored.
  - Falsifier: Synthetic calibration fails precision/recall floors, or any private meeting transcript/hashed-token fixture is tracked by git.
  - Approval: agreed — Christian (repo owner), proposal `2026-12-14-two-track-mic-echo`
  - Coverage: partial — synthetic floors: precision ≥ 0.95, recall ≥ 0.85 (measured at default `max_bridge = 0`: 15.6% fixture P 1.000 / R 0.901; 46.0% fixture P 1.000 / R 0.876); real-call P-1 spot-check (bridge precision 91.7%, run precision 50/50 sampled) was run locally on private data and is not reproducible in CI
  - Result: pass — `uv run pytest -v` (2026-12-14, 106/106): `tests/test_echo.py` · `test_synthetic_calibration_precision_recall_floors[echo16pct]`, `test_synthetic_calibration_precision_recall_floors[echo45pct]`, `test_private_calibration_data_is_gitignored_and_untracked` (`.gitignore`: `calibration-local/`)

## Open decisions
- *(none open; upcoming changes are tracked in ISA change proposals.)*

## Decisions
- **Baseline ISA bootstrapped** — Christian (repo owner), commit `ad9debc`, 2026-12-14. Reviewed with Opus 5.5 and GPT-6.2 Sol against `README.md`, `src/diarscribe/`, and `tests/` (48/48 passing).
- **Two-track `--mic` + echo filtering (Anti-4..8, ISC-13..20) approved** — Christian (repo owner), 2026-12-14. Maintainer decisions P-1..P-5 (default `drop`; remote `1..N` / mic `N+1` with `speakers[].track` in dual-track only; time-windowed `monotone-v1` alignment + substitution bridge; synthetic-only committed fixtures; tail-chunk casing parked) are recorded in `docs/isa-proposals/2026-12-14-two-track-mic-echo.md`.
- **P-1 closed: substitution bridging off by default (`max_bridge = 0`)** — 2026-12-14. Local real-call spot-check (private Hex calls, `calibration-local/`): bridge precision 91.7% (177/193 clear echo, 16 unresolved) < 0.95 gate; run precision 50/50 sampled with circular baselines 0.159% / 0.021%; annotated overlapping-speech segments in the 16%-echo dual-track call survived intact. `--echo-filter drop` stays the default; the `bridge` rule stays parameterized and unit-tested (`EchoParams(max_bridge=2)`).
- **Chunk-boundary ordering** — 2026-12-14 (GPT-6.2 Sol review). The pinned `mlx-audio` stitcher can emit backward word starts across chunks; dual-track stable-sorts mic words by `start` before echo matching and builds turns from chronological per-track views (turn `end` = max word `end`). Single-track `group_turns` is untouched (Anti-6).
- **P-1 follow-up: tighter remote-overlap bridge heuristic evaluated, `max_bridge=0` confirmed** — 2026-12-14. Empirical evaluation on both real dual-track calls (45%-echo and 16%-echo): V2/V2b-split reached only 92.18% conservative precision; V2b-kept reached 95.24% but recovered only 1/5 named garbled-echo probes and still failed Anti-4 on a 1-word local interjection → `max_bridge=0` stays the shipped v1 default.
