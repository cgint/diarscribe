# AGENTS.md — diarscribe pairing memory

Durable rules and context for agents working in this repo. Evolving task state belongs in
`ISA.md` / `docs/isa-proposals/`, not here.

## Source of truth
- `ISA.md` is the canonical acceptance target. Keep every criterion falsifiable and mapped to
  real, named tests; update test names and pass counts there when tests change.
- Design records for larger changes live in `docs/isa-proposals/` (merged ones are historical).

## Architecture seams
- `src/diarscribe/core.py` is pure logic with **zero MLX imports**; unit-test it directly.
- Single-track `group_turns` stays untouched: output without `--mic` must remain byte-identical
  to the goldens in `tests/fixtures/single_track_golden.*` (Anti-6).
- Dual-track (`--mic`) loads the ASR model **once** for both tracks, diarizes remote only, and
  runs `filter_echo` on chronologically sorted mic words **before** mic speaker attribution.
- Remote word records, IDs `1..N`, and `segments` are never altered by `--mic` (Anti-7).

## Echo-filter defaults (dual-track)
- `--echo-filter drop`, algorithm `monotone-v1`, `tol_s = 0.30`, `max_bridge = 0`.
- Substitution bridging stays implemented, parameterized, and unit-tested
  (`EchoParams(max_bridge=2)`), but is off by default: real-call bridge precision was 91.7%,
  below the 95% gate (P-1).
- Real-meeting calibration data is local-only (`calibration-local/`, gitignored); commit only
  synthetic fixtures.

## Verification
- `uv run pytest -v` — must pass fully (no MLX model inference or network needed).

## Known open fog
- P-5 tail-chunk casing/punctuation drop: an observed chunk-position effect in the final ~45 s
  of long files (root cause in `mlx-audio` / `_run_asr` chunking unverified).
