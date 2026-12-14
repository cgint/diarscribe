# ISA Change Proposal: Two-Track Mic & Echo Filtering

**Status:** Merged into `ISA.md` (2026-12-14). P-1 gate resolved: bridging **off by default** (`max_bridge = 0`); `ISA.md` is canonical from here on.
**Date:** 2026-12-14
**Base ISA:** `ISA.md` (baseline at `49052fb` / `ad9debc`)
**Consulted:**
- Peer & architecture review: Opus 5.5 (×3), GPT-6.2 Sol (×2), Sonnet 5.5 (sanity review)
- Out-of-the-box stakeholders: 45%-echo consumer (Hex call), 16%-echo consumer (Hex call)

## Motivation
Dual-track call recorders (Hex, OBS, Loopback/BlackHole, Zoom local dual-track) record remote audio (`system.wav`) and local mic (`microphone.wav`) as two time-aligned files. Today, users must import private `diarscribe.pipeline._run_asr` and maintain ad-hoc merge/echo-filter scripts to handle 16–45% speaker-to-mic bleed.

## Resolved Maintainer Decisions (P-1..P-5)

| ID | Decision | Rationale |
|---|---|---|
| **P-1** | Default `--echo-filter` is **`drop`** (with stderr count + `--echo-filter report` hint and full JSON audit trail in `meta.echo.dropped`). Pre-release spot-check on the 193 bridge drops of the 45%-echo call + annotated overlapping-speech segments of the 16%-echo dual-track call; if bridge precision < 0.95, disable bridging by default rather than reverting to `report`. **Outcome:** bridge precision 91.7% (177/193 clear echo, 16 unresolved) < 0.95 → default `max_bridge = 0` (bridge rule kept, parameterized and unit-tested); run precision 50/50 sampled; annotated overlapping-speech segments intact. | Empirical circular baseline on the 59-min call is `0.17%`; `report` default would force nearly every user to re-run the ~60 s MLX pass. JSON `meta.echo.dropped` loses nothing. |
| **P-2** | **Future-proof speaker IDs (Path A):** remote `1..N`, mic `N+1..N+M` (`M=1` in v1, default `--mic-label "Mic"`), `speakers[].track` (`"remote" | "mic"`) emitted in dual-track mode only; `meta.speakers == len(speakers)`; `--names` stays strictly remote `1..N`. | Eliminates the `speaker_id: 0` "1 mic = 1 person" bottleneck so conference-room `--diarize-mic` (`M>1`) adds later with **zero schema break**, while preserving single-track `Anti-6` / `Anti-7` parity. |
| **P-3** | **Time-windowed monotone alignment + substitution-bridge** (`algorithm: "monotone-v1"`, no density window, no greedy Step-1). | Unanimous rejection of ±3 s / 30% density window. Time-windowed monotone DP prevents repeated words (`"und"`, `"ja"`, `"the"`) from crossing indices, protects overlapping speech & isolated backchannels, and runs in 19 ms on a 59-min call. |
| **P-4** | **Synthetic fixtures committed only**; real-meeting calibration data stays **local-only & gitignored** (no hashed-token fixtures in git). | Unanimous privacy consensus: token hashes leak via dictionary + sequence/timing attacks. |
| **P-5** | **Park tail-chunk casing/punctuation drop separately** (do not block `--mic`); run 1-command `--start 55:00` diagnostic independently. | `norm()` casefolds and strips punctuation, so echo matching is unaffected. |

## CLI & Additive Dual-Track Schema Surface
```bash
diarscribe <input> --mic <path> [--mic-label "Mic"] [--echo-filter drop|report|off]
```
- No public heuristic threshold flags and no `--max-gap` flag in v1; internal parameters live in `meta.echo.params`.
- Existing `Word` dict keys (`word`, `start`, `end`, `speaker_id`) remain unchanged.
- Single-track JSON is byte-identical to baseline `ad9debc` (`speakers[]` has **no** `track` key when `--mic` is omitted).
- Dual-track JSON adds:
  - `speakers[]`: `{"id": k, "name": "...", "track": "remote" | "mic"}` (remote `1..N`, mic `N+1`, always present even with 0 mic words).
  - `meta.tracks`: `[{"name": "remote", "source": ..., "diarized": true, "offset_s": 0.0}, {"name": "mic", "source": ..., "diarized": false, "label": ..., "speaker_ids": [N+1], "offset_s": 0.0}]` (scales cleanly to `M>1`, >2 tracks, or future `--mic-offset`).
  - `meta.window`: `{"start": <float|null>, "end": <float|null>}` (lets downstream adapters recover absolute timestamps from excerpt-relative slices without altering single-track).
  - `meta.echo`: `{"mode": "drop"|"report", "direction": "remote_to_mic", "algorithm": "monotone-v1", ...}` with `dropped: [{word, start, end, rule}]` in `drop` mode and `flagged: [{index, rule}]` (0-based index into final merged `words`) in `report` mode. `rule` is an open enum (`"run"`, `"bridge"`, extensible).
- **Pipeline ordering invariant (for future `--diarize-mic`):** echo filtering runs on mic words *before* mic speaker attribution so leaked remote voices never create phantom mic speakers.

## Echo-Filter Algorithm (`core.py::filter_echo`)
Deterministic, pure-Python, time-windowed monotone alignment:
- **Normalization:** `key(w) = strip_unicode_punctuation(casefold(NFKC(w))).strip()` (empty key never matches).
- **Parameters (recorded in `meta.echo.params`):** `algorithm = "monotone-v1"`, `tol_s = 0.30` *(empirically verified on 59-min 45%-echo Hex call: p95 jitter 0.08 s, p99 0.16 s; 3,837/8,161 flagged vs 3,839 at 0.50 s while halving circular +30 s baseline from 0.34% to 0.17%, 19 ms runtime)*, `min_run = 2`, `max_bridge = 0` *(default after P-1 gate; `2` enables substitution bridging)*, `max_hit_gap_s = 1.5`, `baseline_shift_s = 30.0`, `lag_scan_s = 2.0`, `lag_warn_s = 0.3`.
- **Step 1 (Monotone alignment):** Find candidate pairs `(i, j)` with equal non-empty key and `|remote[j].start - mic[i].start| <= tol_s`. Compute the maximum-length strictly monotone sequence of pairs `(i_k, j_k)` (tie-breaking on minimum summed `|dt|`, then earliest indices) via Fenwick-tree sparse DP.
- **Step 2 (Runs):** Partition the monotone chain into runs wherever `(i_next - i_prev - 1) > max_bridge` or `mic[i_next].start - mic[i_prev].end > max_hit_gap_s`. Keep only runs with `len >= min_run` (single isolated hits never drop).
- **Step 3 (Flag / Drop):** Flag all hits in kept runs (`rule = "run"`), plus non-hit bridge words `mic[p+1..q-1]` between consecutive hits `p, q` **only** when `0 < (q - p - 1) <= (hit[q] - hit[p] - 1)` (`rule = "bridge"`).
- **Baseline & Lag Scan:** Compute `baseline_rate` via the same filter with circularly shifted remote timestamps `(t + min(30.0, duration / 2)) % duration` (or `null` if `duration < 10.0 s`). Scan candidate-pair hit count over shifts `-2.0..+2.0 s` (0.1 s steps); warn on stderr if peak shift `> 0.3 s` from zero (warning only).

## Dual-Track Turn Merging (`core.py`)
- Single-track `group_turns` (`ISC-9`) stays completely untouched (`Anti-6`).
- Each track's words are first stable-sorted by `start` (chunk-boundary inversions from the ASR stitcher); turn `end` = max word `end`.
- Dual-track splits both remote and mic turns on internal pause gaps (> 1.5 s, ms-tolerant), stable-merges by `start` (remote first on equal `start`), then **coalesces consecutive turns with the same `speaker_id`**. Fixes the 10-minute remote-span chronology bug *without* fragmenting silent-mic remote monologues.

## Proposed Additions to `ISA.md`

### New Forbidden Outcomes (Anti-criteria)

- [ ] **Anti-4 (Overlapping genuine speech preserved):** Under `--echo-filter drop`, genuine local mic speech overlapping a remote speaker is not dropped — including inside echo-dense regions.
  - *Falsifier:* A mixed synthetic fixture containing both echo runs and distinct overlapping mic speech inside an echo-dense window drops the genuine mic words.

- [ ] **Anti-5 (Chronological, non-shredded, non-fragmented dual-track turns):** Simultaneous remote and local speech is never interleaved word-by-word; long remote spans do not swallow interleaved mic turns out of chronological order; and silent-mic remote monologues are not fragmented into consecutive same-speaker turns.
  - *Falsifier:* (a) Remote `[0, 5] s` + mic `[1, 4] s` with alternating word starts yields >2 turns or loses/duplicates words; (b) remote `[0, 10] s` & `[20, 30] s` (same speaker) + mic `[12, 18] s` fails to yield `remote, mic, remote`; (c) remote `[0, 10] s` & `[13, 20] s` (same speaker) with no mic speech in between yields >1 turn.

- [ ] **Anti-6 (Single-track parity):** When `--mic` is omitted, `md`, `txt`, and `json` output is byte-identical to baseline `ad9debc` (no `track` key on `speakers[]`, no `meta.tracks`/`meta.echo`/`meta.window`, and `ISC-9` untouched).
  - *Falsifier:* A mocked single-track pipeline run differs from baseline golden output or emits `"track": null`.

- [ ] **Anti-7 (Remote track immutability):** Providing `--mic` never alters remote `words`, remote speaker IDs `1..N`, or `segments`, and `--echo-filter` never drops remote words.
  - *Falsifier:* Remote output differs between single-track and dual-track runs on identical mocked remote inputs, or any remote word is dropped.

- [ ] **Anti-8 (Isolated backchannels preserved):** Isolated mic interjections (`Ja`, `Mhm`, `Okay`) without matching neighbor words are never dropped by coincidental single-word overlap.
  - *Falsifier:* A fixture with a single coincident backchannel surrounded by non-matching speech drops the backchannel.

### New Criteria

- [ ] **ISC-13 (Dual-track pipeline, slicing & future-proof speaker IDs):** `--mic <path>` transcribes the mic track (ASR-only), diarizes only remote `input`, applies `--start`/`--end` slicing identically to both tracks (`--context` remote-only), assigns mic `speaker_id = N + 1` with `--mic-label` (default `"Mic"`; `--names` applies only to remote `1..N`), emits `track` on `speakers[]`, `meta.speakers == len(speakers)`, `meta.tracks[]`, and `meta.window`.
  - *Falsifier:* Diarization runs on `--mic`, `--start`/`--end` is ignored on `--mic`, `--names` renames the mic speaker, or `meta.speakers != len(speakers)`.

- [ ] **ISC-14 (Single ASR model load):** Dual-track runs load the ASR model once and reuse it for both `input` and `--mic` before clearing MLX cache and running diarization.
  - *Falsifier:* Patching `mlx_audio.stt.load` in a dual-track test observes `call_count != 1`.

- [ ] **ISC-15 (Echo filtering & Unicode normalization):** Under default `--echo-filter drop`, `filter_echo` removes monotonic multi-word echo runs (including repeated common words) and valid substitution bridges from `words` and `turns` using `NFKC → casefold() → strip P*` while leaving surviving `Word` text/casing/punctuation untouched.
  - *Falsifier:* Pure echo run (with or without repeated tokens) survives; NFC/NFD (`café`), `ß`/`ss` (`Größe`/`GRÖSSE`), or punctuation (`Ja,`/`ja`) fails normalization; or surviving text is mutated.

- [ ] **ISC-16 (Modes `report` and `off`):** `--echo-filter report` measures echo and leaves all mic words in `words` and `turns`; `--echo-filter off` skips matching, drops 0 words, and omits measured echo metrics.
  - *Falsifier:* `report` drops words or omits metrics; `off` drops words or emits measured echo stats.

- [ ] **ISC-17 (Echo metrics, compact audit trail & lag warning):** In `drop` and `report` modes, `diarscribe` computes raw echo rate, circularly shifted baseline rate (`null` if `duration < 10 s`), flagged/dropped count, total mic words, `direction: "remote_to_mic"`, and `params`; writes them to JSON `meta.echo` (always, even with `-q`) with `meta.echo.dropped` (`[{word, start, end, rule}]`) in `drop` mode and `meta.echo.flagged` (`[{index, rule}]`, indexing the final merged `words` array) in `report` mode; and logs a summary (with `--echo-filter report` hint in `drop` mode, or `--echo-filter drop` hint in `report` mode when baseline is non-null and echo > baseline) to stderr (unless `-q`). If the `±2 s` lag scan finds peak echo alignment `> 0.3 s` from zero, `diarscribe` warns on stderr.
  - *Falsifier:* Missing JSON `meta.echo` keys under `-q`, duplicated word dicts in `report` mode, wrong `flagged[].index` against merged `words`, bogus `0.0` baseline on a 15 s clip, or no warning on a synthetically shifted (`+1.0 s`) echo fixture.

- [ ] **ISC-18 (Edge cases — empty tracks & mismatched lengths/EOF):**
  - Empty mic track (0 words) or empty remote track (0 words) exits `0` with no division by zero (`null` rates where denominator is 0; 0 words dropped when remote is empty; mic speaker `N+1` still present in `speakers`).
  - `--start` past EOF on remote `input` fails with exit `4` (preserving baseline `ISC-3`).
  - `--start` past EOF on `--mic` only (remote valid) warns on stderr and treats mic as empty (0 words, exit `0`).
  - Tracks of differing valid lengths slice independently to `[start, end]`.
  - *Falsifier:* Zero-word track raises `ZeroDivisionError`, remote empty drops mic words, mic-only past-EOF crashes with exit `4`, or remote past-EOF exits `0`.

- [ ] **ISC-19 (Pre-flight `--mic` CLI validation):** Missing `--mic` file exits `1` (before `-o` checks); `-o` aliasing `--mic` (direct/symlink/hardlink, even with `--overwrite`), `--mic` aliasing `input`, empty/whitespace `--mic-label`, or `--mic-label` / `--echo-filter` without `--mic` exits `2` before inference.
  - *Falsifier:* Any invalid `--mic` invocation calls `run_pipeline` or returns an undocumented exit code.

- [ ] **ISC-20 (Synthetic calibration suite & privacy):** Committed synthetic fixtures (16% & 45% echo, repeated-word echo, misheard substitutions, overlapping speech, isolated backchannels, Unicode, short clip <30 s, shifted lag) verify precision/recall floors deterministically without MLX; real-meeting calibration data remains strictly local-only and gitignored.
  - *Falsifier:* Synthetic calibration fails precision/recall floors, or any private meeting transcript/hashed-token fixture is tracked by git.

## Out of Scope (v1 — designed for additive v2)
- Multi-person mic diarization: v1 maps all local voices to one mic speaker (`N+1`); `--diarize-mic` + `--mic-names` (`N+1..N+M`) is planned with **zero schema break**.
- Far-end echo (mic → remote): `meta.echo.direction: "remote_to_mic"` leaves room for bidirectional filtering in v2 without breaking consumers.
- Automatic lag-offset compensation: `meta.tracks[].offset_s: 0.0` leaves room for `--mic-offset` or auto-alignment in v2.
- README notes to add alongside implementation: first-run HF model download (~75 s) + `HF_HUB_OFFLINE=1` usage; v1 single-speaker mic note.
