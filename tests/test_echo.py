"""Pure-logic tests for two-track echo filtering and dual-track turn merging (no MLX).

All fixtures here are synthetic (ISC-20 / P-4): no real meeting text or hashed tokens.
"""

from __future__ import annotations

import json
import random
import subprocess
import unicodedata
from pathlib import Path

import pytest

from diarscribe.core import (
    EchoParams,
    Speaker,
    TranscriptResult,
    Turn,
    Word,
    echo_key,
    filter_echo,
    format_json,
    merge_dual_track_turns,
    merge_dual_track_words,
)


def _seq(text: str, t0: float, step: float = 0.35, dur: float = 0.25, jitter=None):
    """Synthetic (word, start, end) tuples spaced `step` seconds apart."""
    out = []
    for k, w in enumerate(text.split()):
        s = t0 + k * step + (jitter[k] if jitter else 0.0)
        out.append((w, round(s, 3), round(s + dur, 3)))
    return out


# --- ISC-15: normalization -------------------------------------------------------------------


def test_echo_key_unicode_nfc_nfd_sharp_s_and_punctuation():
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", "café")
    assert nfc != nfd
    assert echo_key(nfc) == echo_key(nfd) == "café"
    assert echo_key("Größe") == echo_key("GRÖSSE") == echo_key("grösse")
    assert echo_key("Ja,") == echo_key("ja") == echo_key("„Ja“") == echo_key("¿JA?") == "ja"
    assert echo_key("…") == "" and echo_key(" — ") == ""
    assert echo_key("ﬁne") == "fine"  # NFKC ligature folding


def test_filter_echo_matches_unicode_variants_and_keeps_text_untouched():
    remote = [("Größe,", 1.0, 1.3), ("café", 1.4, 1.7), ("Ja!", 1.8, 2.0)]
    mic = [
        ("GRÖSSE", 1.05, 1.3),
        (unicodedata.normalize("NFD", "Café."), 1.42, 1.7),
        ("ja", 1.83, 2.0),
    ]
    res = filter_echo(mic, remote, duration=5.0)
    assert res.flags == {0: "run", 1: "run", 2: "run"}
    # Input tuples are never mutated (surviving text keeps casing/punctuation).
    assert mic[0][0] == "GRÖSSE" and remote[0][0] == "Größe,"


def test_empty_keys_never_match():
    remote = [("…", 1.0, 1.1), ("-", 1.3, 1.4)]
    mic = [("…", 1.0, 1.1), ("-", 1.3, 1.4)]
    assert filter_echo(mic, remote, duration=5.0).flags == {}


# --- ISC-15: runs, repeated words, bridges ----------------------------------------------------


def test_pure_echo_run_flagged():
    remote = _seq("we should ship the release today", 10.0)
    mic = _seq("we should ship the release today", 10.04, jitter=[0, 0.03, -0.02, 0.05, 0.0, 0.01])
    res = filter_echo(mic, remote, duration=60.0)
    assert res.flags == {i: "run" for i in range(6)}
    assert res.raw_rate == 1.0


def test_repeated_common_words_echo_is_monotone_and_fully_flagged():
    text = "und ja und ja und ja und also ja"
    remote = _seq(text, 5.0, step=0.2, dur=0.15)
    mic = _seq(text, 5.05, step=0.2, dur=0.15)
    res = filter_echo(mic, remote, duration=60.0)
    assert res.flags == {i: "run" for i in range(len(mic))}
    pairs = res.pairs
    assert pairs == [(i, i) for i in range(len(mic))]  # no index crossing despite repeats
    assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(pairs, pairs[1:]))


def test_substitution_bridge_flagged_as_bridge():
    remote = _seq("the quick brown fox jumps over", 3.0)
    mic = _seq("the quick crown fox jumps over", 3.02)
    res = filter_echo(mic, remote, duration=60.0, params=EchoParams(max_bridge=2))
    assert res.flags[2] == "bridge"
    assert {i: r for i, r in res.flags.items() if r == "run"} == {0: "run", 1: "run", 3: "run", 4: "run", 5: "run"}


def test_insertion_not_bridged_when_remote_has_no_gap():
    # mic gap 1 between hits but remote gap 0 -> genuine insertion, not a substitution.
    remote = _seq("alpha beta gamma delta", 3.0)
    mic = [
        ("alpha", 3.0, 3.25),
        ("beta", 3.35, 3.6),
        ("hmm", 3.5, 3.6),
        ("gamma", 3.7, 3.95),
        ("delta", 4.05, 4.3),
    ]
    res = filter_echo(mic, remote, duration=60.0, params=EchoParams(max_bridge=2))
    assert 2 not in res.flags
    assert {0, 1, 3, 4} <= set(res.flags)


def test_default_max_bridge_zero_preserves_genuine_insertion_between_echo_hits():
    # P-1 gate: bridging is off by default (real-call bridge precision 91.7% < 95%).
    remote = [("Ja", 1.0, 1.2), ("remote", 1.35, 1.6), ("end", 1.7, 1.9)]
    mic = [("before", 0.6, 0.8), ("Ja", 1.0, 1.2), ("mine", 1.35, 1.6), ("end", 1.7, 1.9)]
    assert EchoParams().max_bridge == 0
    res = filter_echo(mic, remote, duration=60.0)
    assert 1 not in res.flags and 2 not in res.flags  # "Ja" and "mine" survive (Anti-4/Anti-8)
    # Opt-in bridging (still parameterized and functional) would bridge "mine".
    bridged = filter_echo(mic, remote, duration=60.0, params=EchoParams(max_bridge=2))
    assert bridged.flags == {1: "run", 2: "bridge", 3: "run"}


def test_tie_break_prefers_min_summed_dt():
    remote = [("ja", 0.9, 1.0), ("ja", 1.15, 1.25), ("gut", 1.45, 1.6)]
    mic = [("ja", 1.1, 1.2), ("gut", 1.4, 1.6)]
    res = filter_echo(mic, remote, duration=60.0)
    assert res.pairs == [(0, 1), (1, 2)]


# --- Anti-8 / Anti-4 / min_run ------------------------------------------------------------------


def test_isolated_backchannels_preserved():
    remote = _seq("okay so let me share my screen now", 20.0)
    mic = [
        ("Mhm", 18.0, 18.2),
        ("Okay.", 20.02, 20.2),  # coincides with remote "okay" but neighbours don't match
        ("cool", 20.6, 20.8),
        ("Ja", 22.0, 22.1),
    ]
    res = filter_echo(mic, remote, duration=60.0)
    assert res.flags == {}


def test_single_hits_far_apart_never_form_run():
    remote = [("ja", 1.0, 1.1), ("filler", 1.5, 1.6), ("ja", 4.0, 4.1)]
    mic = [("ja", 1.0, 1.1), ("ja", 4.0, 4.1)]  # consecutive in mic but > max_hit_gap_s apart
    assert filter_echo(mic, remote, duration=60.0).flags == {}


def test_genuine_overlapping_speech_inside_echo_dense_window_preserved():
    remote = _seq("so the roadmap for next quarter has three big themes and a few extras", 30.0)
    echo1 = _seq("so the roadmap for", 30.03)
    genuine = _seq("sorry kurze frage dazu bitte", 31.45, step=0.3)  # overlaps remote mid-sentence
    echo2 = [(w, s + 0.02, e + 0.02) for (w, s, e) in remote[9:]]
    mic = echo1 + genuine + echo2
    res = filter_echo(mic, remote, duration=120.0)
    genuine_idx = set(range(len(echo1), len(echo1) + len(genuine)))
    assert not genuine_idx & set(res.flags)
    assert set(range(len(echo1))) <= set(res.flags)
    assert set(range(len(echo1) + len(genuine), len(mic))) <= set(res.flags)


# --- ISC-17 / ISC-18: metrics, baseline, lag, empty tracks ------------------------------------


def test_empty_tracks_no_division_by_zero():
    res = filter_echo([], _seq("a b c", 1.0), duration=30.0)
    assert res.flags == {} and res.raw_rate is None and res.baseline_rate is None
    res2 = filter_echo(_seq("a b c", 1.0), [], duration=30.0)
    assert res2.flags == {} and res2.raw_rate == 0.0 and res2.lag_s is None
    assert res2.lag_warning is False


def test_baseline_null_for_short_clip_and_numeric_for_15s():
    remote = _seq("eins zwei drei vier", 1.0)
    mic = _seq("eins zwei drei vier", 1.0)
    assert filter_echo(mic, remote, duration=9.9).baseline_rate is None
    res = filter_echo(mic, remote, duration=15.0)
    assert res.baseline_rate is not None
    assert res.baseline_rate == 0.0  # shifted by 7.5 s nothing aligns
    assert res.raw_rate == 1.0


def test_baseline_rate_known_nonzero_from_circular_shift():
    # duration 60 s -> shift 30 s: remote "alpha beta gamma" @5 s lands on mic "alpha beta" @35 s.
    remote = _seq("alpha beta gamma", 5.0)
    mic = _seq("alpha beta gamma", 5.02) + _seq("alpha beta", 35.0) + [("solo", 50.0, 50.2)]
    res = filter_echo(mic, remote, duration=60.0)
    assert res.flags == {0: "run", 1: "run", 2: "run"}
    assert res.raw_rate == pytest.approx(3 / 6)
    assert res.baseline_rate == pytest.approx(2 / 6)


def test_lag_scan_detects_shifted_echo():
    remote = _seq("this is a fairly long sentence with many different words in it ok", 10.0)
    mic = [(w, s + 1.0, e + 1.0) for (w, s, e) in remote]
    res = filter_echo(mic, remote, duration=60.0)
    assert res.lag_s == pytest.approx(1.0)
    assert res.lag_warning is True
    aligned = filter_echo(remote, remote, duration=60.0)
    assert aligned.lag_s == pytest.approx(0.0) and aligned.lag_warning is False


def test_params_dict_records_all_internal_parameters():
    d = EchoParams().as_dict()
    assert d == {
        "algorithm": "monotone-v1",
        "tol_s": 0.3,
        "min_run": 2,
        "max_bridge": 0,
        "max_hit_gap_s": 1.5,
        "baseline_shift_s": 30.0,
        "lag_scan_s": 2.0,
        "lag_warn_s": 0.3,
    }


# --- ISC-20: synthetic calibration (16% / 45% echo) ---------------------------------------------

_REMOTE_VOCAB = (
    "und ja the so we need to das ist ok also release plan budget team meeting customer "
    "feature backlog sprint review wir haben noch eine frage zum thema api latency deploy"
).split()
_MIC_VOCAB = (
    "ja und the genau richtig ich denke mhm okay gut verstehe moment bitte danke "
    "sorry kurz noch eins zwei drei local mic own idea quick note maybe"
).split()


def _synth_call(seed: int, echo_p: float, short_genuine_p: float, minutes: float = 20.0):
    """Synthetic dual-track call: remote monologue blocks, mic = genuine speech + echo copies.

    echo_p: probability a remote block leaks into the mic; short_genuine_p: probability a
    genuine mic block is short (1-6 words). Together they steer the true echo share.
    """
    rng = random.Random(seed)
    remote: list[tuple[str, float, float]] = []
    mic: list[tuple[tuple[str, float, float], bool]] = []
    t = 0.0
    end = minutes * 60.0
    while t < end:
        # Remote block
        n = rng.randint(8, 40)
        block = []
        for _ in range(n):
            w = rng.choice(_REMOTE_VOCAB)
            d = rng.uniform(0.15, 0.4)
            block.append((w, round(t, 3), round(t + d, 3)))
            t += d + rng.uniform(0.03, 0.25)
        remote.extend(block)
        # Echo portions of the block
        if rng.random() < echo_p:
            a = rng.randint(0, max(0, n - 4))
            b = min(n, a + rng.randint(4, 20))
            for w, s, e in block[a:b]:
                if rng.random() < 0.08:
                    continue  # ASR deletion on mic
                j = rng.gauss(0.0, 0.05)
                if rng.random() < 0.1:
                    w = rng.choice(_MIC_VOCAB) + "x"  # misheard substitution
                mic.append(((w, round(s + j, 3), round(e + j, 3)), True))
        # Genuine overlapping backchannel during remote block
        if rng.random() < 0.3:
            s = rng.uniform(block[0][1], block[-1][2])
            mic.append(((rng.choice(["ja", "mhm", "okay", "genau"]), round(s, 3), round(s + 0.2, 3)), False))
        t += rng.uniform(0.5, 2.0)
        # Genuine mic block (remote silent)
        m = rng.randint(3, 25) if rng.random() > short_genuine_p else rng.randint(1, 6)
        for _ in range(m):
            d = rng.uniform(0.15, 0.4)
            mic.append(((rng.choice(_MIC_VOCAB), round(t, 3), round(t + d, 3)), False))
            t += d + rng.uniform(0.03, 0.3)
        t += rng.uniform(0.5, 2.0)
    mic.sort(key=lambda x: x[0][1])
    return remote, [w for w, _ in mic], [is_echo for _, is_echo in mic], t


@pytest.mark.parametrize(
    "seed,echo_p,short_p,target",
    [(16, 0.25, 0.16, 0.16), (45, 0.85, 0.65, 0.45)],
    ids=["echo16pct", "echo45pct"],
)
def test_synthetic_calibration_precision_recall_floors(seed, echo_p, short_p, target):
    remote, mic, truth, duration = _synth_call(seed, echo_p, short_p)
    true_rate = sum(truth) / len(mic)
    assert abs(true_rate - target) <= 0.03, true_rate
    res = filter_echo(mic, remote, duration=duration)
    flagged = set(res.flags)
    echo_idx = {i for i, e in enumerate(truth) if e}
    tp = len(flagged & echo_idx)
    precision = tp / len(flagged)
    recall = tp / len(echo_idx)
    assert precision >= 0.95, (precision, recall)
    assert recall >= 0.85, (precision, recall)
    assert res.baseline_rate is not None and res.baseline_rate < 0.02
    assert res.raw_rate > 5 * max(res.baseline_rate, 0.001)
    assert res.lag_warning is False
    # Determinism
    assert filter_echo(mic, remote, duration=duration).flags == res.flags


def test_private_calibration_data_is_gitignored_and_untracked():
    root = Path(__file__).resolve().parents[1]
    ignore = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "calibration-local/" in ignore
    try:
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git unavailable")
    assert not [p for p in tracked if p.startswith("calibration-local/")]
    assert not [p for p in tracked if p.endswith((".wav", ".m4a", ".mp3"))]


# --- Anti-5: dual-track turn merging -----------------------------------------------------------

NAMES = {1: "Alice", 2: "Bob", 3: "Mic"}


def _words(spk: int, text: str, t0: float, step: float = 0.5) -> list[Word]:
    return [
        Word(word=w, start=round(t0 + k * step, 3), end=round(t0 + k * step + 0.3, 3), speaker_id=spk)
        for k, w in enumerate(text.split())
    ]


def test_simultaneous_speech_not_shredded():
    remote = _words(1, "r1 r2 r3 r4 r5 r6 r7 r8 r9 r10", 0.0)  # [0, 4.8]
    mic = _words(3, "m1 m2 m3 m4 m5 m6", 1.25)  # alternating starts inside remote span
    turns = merge_dual_track_turns(remote, mic, NAMES)
    assert [t.speaker_id for t in turns] == [1, 3]
    assert turns[0].text.split() == [w.word for w in remote]
    assert turns[1].text.split() == [w.word for w in mic]


def test_long_remote_span_does_not_swallow_mic_turn():
    remote = _words(1, " ".join(f"a{i}" for i in range(21)), 0.0) + _words(
        1, " ".join(f"b{i}" for i in range(21)), 20.0
    )
    mic = _words(3, " ".join(f"m{i}" for i in range(13)), 12.0)
    turns = merge_dual_track_turns(remote, mic, NAMES)
    assert [t.speaker for t in turns] == ["Alice", "Mic", "Alice"]
    assert [t.start for t in turns] == [0.0, 12.0, 20.0]


def test_silent_mic_remote_monologue_not_fragmented():
    remote = _words(1, " ".join(f"a{i}" for i in range(21)), 0.0) + _words(
        1, " ".join(f"b{i}" for i in range(15)), 13.0
    )
    turns = merge_dual_track_turns(remote, [], NAMES)
    assert len(turns) == 1
    assert turns[0] == Turn(
        speaker_id=1,
        speaker="Alice",
        start=0.0,
        end=remote[-1].end,
        text=" ".join(w.word for w in remote),
    )


def test_merge_turns_remote_first_on_equal_start_and_unknown_label():
    remote = [Word("hi", 1.0, 1.2, None)]
    mic = [Word("yo", 1.0, 1.2, 3)]
    turns = merge_dual_track_turns(remote, mic, NAMES)
    assert [(t.speaker_id, t.speaker) for t in turns] == [(None, "Unknown"), (3, "Mic")]


def test_pause_gap_exactly_1500ms_does_not_split_but_1501ms_does():
    # 2.063 - 0.563 == 1.5000000000000002 in floats; ms-rounded 1.500 s must not split.
    mic = [Word("m", 1.0, 1.2, 3)]
    same = [Word("a", 0.263, 0.563, 1), Word("b", 2.063, 2.3, 1)]
    turns = merge_dual_track_turns(same, mic, NAMES)
    assert [(t.speaker_id, t.text) for t in turns] == [(1, "a b"), (3, "m")]
    split = [Word("a", 0.263, 0.563, 1), Word("b", 2.064, 2.3, 1)]
    turns = merge_dual_track_turns(split, mic, NAMES)
    assert [(t.speaker_id, t.text) for t in turns] == [(1, "a"), (3, "m"), (1, "b")]


def test_merge_turns_chunk_boundary_backward_starts_and_overlapping_ends():
    # mlx-audio chunk stitching can emit backward starts (beta@111.0, gamma@110.5) and
    # word ends that overrun the next word; turns must be chronological with end >= start.
    remote = [Word("beta", 111.0, 111.3, 1), Word("gamma", 110.5, 110.8, 1)]
    mic = [Word("long", 120.0, 122.0, 3), Word("short", 120.5, 120.9, 3)]
    turns = merge_dual_track_turns(remote, mic, NAMES)
    assert [(t.speaker_id, t.text, t.start, t.end) for t in turns] == [
        (1, "gamma beta", 110.5, 111.3),
        (3, "long short", 120.0, 122.0),
    ]
    assert all(t.end >= t.start for t in turns)
    assert [w.word for w in merge_dual_track_words(remote, mic)] == ["gamma", "beta", "long", "short"]


def test_merge_dual_track_words_chronological_stable():
    remote = [Word("a", 0.0, 0.2, 1), Word("c", 1.0, 1.2, 2)]
    mic = [Word("b", 0.5, 0.7, 3), Word("c2", 1.0, 1.1, 3)]
    assert [w.word for w in merge_dual_track_words(remote, mic)] == ["a", "b", "c", "c2"]


# --- Anti-6: Speaker.track omitted in single-track JSON ----------------------------------------


def test_format_json_track_key_only_when_set():
    base = dict(meta={}, turns=[], segments=[], words=[])
    single = json.loads(format_json(TranscriptResult(speakers=[Speaker(1, "A")], **base)))
    assert single["speakers"] == [{"id": 1, "name": "A"}]
    dual = json.loads(
        format_json(
            TranscriptResult(
                speakers=[Speaker(1, "A", track="remote"), Speaker(2, "Mic", track="mic")], **base
            )
        )
    )
    assert dual["speakers"] == [
        {"id": 1, "name": "A", "track": "remote"},
        {"id": 2, "name": "Mic", "track": "mic"},
    ]
