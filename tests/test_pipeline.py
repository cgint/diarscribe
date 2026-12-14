"""Integration tests for run_pipeline wiring (real ffmpeg, mocked MLX model calls)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
from unittest.mock import patch
import wave

import numpy as np
import pytest

from diarscribe.core import format_json
from diarscribe.pipeline import PipelineConfig, run_pipeline


def _write_wav(path: Path, seconds: float = 4.0, rate: int = 16000) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = b"".join(
            struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440.0 * i / rate)))
            for i in range(n)
        )
        wf.writeframes(frames)


def test_run_pipeline_slice_context_clipped_at_zero_and_trailing_excluded(tmp_path):
    src = tmp_path / "call.wav"
    _write_wav(src, seconds=4.0)

    seen_dia_durs: list[float] = []

    def fake_asr(_wav, _model, _chunk, _overlap):
        # Excerpt is [1.0, 2.5] -> dur 1.5s; word 1 at [0.1, 0.4], word 2 at [1.4, 1.5]
        return [("Hello", 0.1, 0.4), ("world", 1.4, 1.5)], 0.1

    def fake_dia(dia_wav, _model, _thresh):
        with wave.open(dia_wav, "rb") as wf:
            seen_dia_durs.append(wf.getnframes() / wf.getframerate())
        # Context covers [0.0, 4.0] (c0=0.0 clipped at 0, offset=1.0).
        # Speaker 0 speaks [0.0, 2.0] (1.0s inside excerpt [1.0, 2.0] -> kept as Speaker 1).
        # Speaker 1 speaks ONLY in trailing context [2.8, 3.8] (outside excerpt -> dropped).
        segs = [{"s": 0.0, "e": 2.0, "spk": 0}, {"s": 2.8, "e": 3.8, "spk": 1}]
        probs = np.zeros((400, 2))
        probs[0:200, 0] = 0.9
        probs[280:380, 1] = 0.9
        return segs, probs, 0.01, 0.1

    cfg = PipelineConfig(start=1.0, end=2.5, context=5.0, quiet=True)
    with (
        patch("diarscribe.pipeline._run_asr", side_effect=fake_asr),
        patch("diarscribe.pipeline._run_diarization", side_effect=fake_dia),
    ):
        res = run_pipeline(str(src), cfg)

    assert len(seen_dia_durs) == 1
    assert 3.9 <= seen_dia_durs[0] <= 4.1
    assert 1.45 <= res.meta["duration"] <= 1.55
    assert [s.name for s in res.speakers] == ["Speaker 1"]
    assert res.words[0].speaker_id == 1
    assert res.words[1].speaker_id == 1  # nearest segment within 1s, not trailing speaker 1


def test_run_pipeline_context_zero_and_end_only(tmp_path):
    src = tmp_path / "call.wav"
    _write_wav(src, seconds=3.0)

    seen_dia_durs: list[float] = []

    def fake_asr(_wav, _model, _chunk, _overlap):
        return [("Hi", 0.2, 0.5)], 0.05

    def fake_dia(dia_wav, _model, _thresh):
        with wave.open(dia_wav, "rb") as wf:
            seen_dia_durs.append(wf.getnframes() / wf.getframerate())
        return [{"s": 0.0, "e": 1.5, "spk": 0}], np.zeros((200, 1)), 0.01, 0.05

    cfg = PipelineConfig(end=1.5, context=0.0, quiet=True)
    with (
        patch("diarscribe.pipeline._run_asr", side_effect=fake_asr),
        patch("diarscribe.pipeline._run_diarization", side_effect=fake_dia),
    ):
        res = run_pipeline(str(src), cfg)

    assert 1.45 <= seen_dia_durs[0] <= 1.55
    assert len(res.turns) == 1
    assert res.turns[0].text == "Hi"


# --- Anti-6 / Anti-7: single-track golden parity (goldens generated from baseline `ad9debc` code) ---

FIXTURES = Path(__file__).parent / "fixtures"

_GOLDEN_REMOTE_WORDS = [
    ("Hello", 0.1, 0.4),
    ("everyone.", 0.5, 0.9),
    ("Größe,", 1.0, 1.3),
    ("café!", 1.35, 1.6),
    ("Hi", 2.0, 2.3),
    ("there.", 2.4, 2.8),
    ("hmm", 3.85, 3.95),
]


def _golden_fake_dia(_wav, _model, _thresh):
    segs = [{"s": 0.0, "e": 1.8, "spk": 0}, {"s": 1.9, "e": 3.0, "spk": 1}]
    probs = np.zeros((400, 2))
    return segs, probs, 0.01, 0.2


class _FakeRusage:
    ru_maxrss = 2**30


def _run_single_track_golden(tmp_path: Path):
    from diarscribe.core import format_markdown, format_text

    src = tmp_path / "call.wav"
    _write_wav(src, seconds=4.0)
    with (
        patch(
            "diarscribe.pipeline._run_asr",
            side_effect=lambda *_a: (list(_GOLDEN_REMOTE_WORDS), 0.3),
        ),
        patch("diarscribe.pipeline._run_diarization", side_effect=_golden_fake_dia),
        patch("diarscribe.pipeline.resource.getrusage", return_value=_FakeRusage()),
    ):
        res = run_pipeline(str(src), PipelineConfig(quiet=True))
    return res, {
        "md": format_markdown(res),
        "txt": format_text(res),
        "json": format_json(res),
    }


def test_single_track_output_byte_identical_to_baseline_golden(tmp_path):
    res, out = _run_single_track_golden(tmp_path)
    for fmt in ("md", "txt", "json"):
        golden = (FIXTURES / f"single_track_golden.{fmt}").read_text(encoding="utf-8")
        assert out[fmt] == golden, fmt
    assert '"track"' not in out["json"]
    for key in ("tracks", "echo", "window"):
        assert key not in res.meta
    assert all(s.track is None for s in res.speakers)


# --- Dual-track (--mic) pipeline tests: ISC-13..18, Anti-7 -------------------------------------

# Mic: genuine words + an echo copy of the remote "Hi there." region + a backchannel.
_MIC_WORDS = [
    ("Ja,", 1.7, 1.85),  # genuine backchannel between remote speakers
    ("Hi", 2.03, 2.3),  # echo of remote speaker 2
    ("there", 2.42, 2.8),  # echo (punctuation differs)
    ("Moment", 3.2, 3.5),  # genuine
    ("bitte.", 3.55, 3.8),  # genuine
]


def _wav_dur(path: str) -> float:
    with wave.open(path, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def _run_dual(tmp_path: Path, cfg_kwargs: dict, remote_secs=4.0, mic_secs=4.0,
              remote_words=None, mic_words=None, seen=None):
    src = tmp_path / "call.wav"
    mic = tmp_path / "microphone.wav"
    _write_wav(src, seconds=remote_secs)
    _write_wav(mic, seconds=mic_secs)
    rw = list(_GOLDEN_REMOTE_WORDS) if remote_words is None else remote_words
    mw = list(_MIC_WORDS) if mic_words is None else mic_words
    seen = seen if seen is not None else {}

    def fake_multi(wav_paths, _model, _chunk, _overlap):
        seen["asr_wavs"] = [(os.path.basename(p), _wav_dur(p)) for p in wav_paths]
        outs = [mw if os.path.basename(p).startswith("mic") else rw for p in wav_paths]
        return [list(o) for o in outs], 0.5

    def fake_dia(wav, model, thresh):
        seen.setdefault("dia_wavs", []).append((os.path.basename(wav), _wav_dur(wav)))
        return _golden_fake_dia(wav, model, thresh)

    cfg = PipelineConfig(mic_path=str(mic), **{"quiet": True, **cfg_kwargs})
    with (
        patch("diarscribe.pipeline._run_asr_multi", side_effect=fake_multi),
        patch("diarscribe.pipeline._run_asr", side_effect=AssertionError("single-track ASR used")),
        patch("diarscribe.pipeline._run_diarization", side_effect=fake_dia),
        patch("diarscribe.pipeline.resource.getrusage", return_value=_FakeRusage()),
    ):
        return run_pipeline(str(src), cfg), seen


def test_dual_track_speaker_ids_tracks_window_and_remote_immutability(tmp_path):
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    single, _ = _run_single_track_golden(single_dir)
    res, seen = _run_dual(tmp_path, {})

    # ISC-13: diarization only on remote; ASR on both
    assert [n for n, _ in seen["dia_wavs"]] == ["input_16k.wav"]
    assert [n for n, _ in seen["asr_wavs"]] == ["input_16k.wav", "mic_16k.wav"]

    assert [(s.id, s.name, s.track) for s in res.speakers] == [
        (1, "Speaker 1", "remote"),
        (2, "Speaker 2", "remote"),
        (3, "Mic", "mic"),
    ]
    assert res.meta["speakers"] == len(res.speakers) == 3
    assert res.meta["tracks"] == [
        {"name": "remote", "source": "call.wav", "diarized": True, "speaker_ids": [1, 2], "offset_s": 0.0},
        {
            "name": "mic",
            "source": "microphone.wav",
            "diarized": False,
            "label": "Mic",
            "speaker_ids": [3],
            "offset_s": 0.0,
        },
    ]
    assert res.meta["window"] == {"start": None, "end": None}

    # Anti-7: remote words/segments identical to the single-track run; no remote word dropped
    remote_words = [w for w in res.words if w.speaker_id != 3]
    assert remote_words == single.words
    assert res.segments == single.segments

    # ISC-15: echo "Hi there" dropped from words and turns; genuine kept with original text
    mic_words = [w.word for w in res.words if w.speaker_id == 3]
    assert mic_words == ["Ja,", "Moment", "bitte."]
    assert all("there bitte" not in t.text for t in res.turns)
    mic_turn_text = " ".join(t.text for t in res.turns if t.speaker_id == 3)
    assert "Hi" not in mic_turn_text.split()

    echo = res.meta["echo"]
    assert echo["mode"] == "drop"
    assert echo["direction"] == "remote_to_mic"
    assert echo["algorithm"] == "monotone-v1"
    assert echo["dropped_count"] == 2
    assert echo["mic_words"] == 5
    assert echo["raw_rate"] == pytest.approx(0.4)
    assert echo["baseline_rate"] is None  # 4 s clip < 10 s
    assert echo["dropped"] == [
        {"word": "Hi", "start": 2.03, "end": 2.3, "rule": "run"},
        {"word": "there", "start": 2.42, "end": 2.8, "rule": "run"},
    ]
    assert "flagged" not in echo
    for key in ("lag_s", "lag_warning", "params"):
        assert key in echo
    assert echo["params"]["max_bridge"] == 0  # P-1: bridging off by default
    assert res.meta["words"] == len(res.words)
    # words are chronological
    assert [w.start for w in res.words] == sorted(w.start for w in res.words)

    js = json.loads(format_json(res))
    assert js["speakers"][2] == {"id": 3, "name": "Mic", "track": "mic"}


def test_dual_track_names_only_rename_remote_and_custom_mic_label(tmp_path):
    names = tmp_path / "names.json"
    names.write_text(json.dumps(["Alice", "Bob", "Carol"]), encoding="utf-8")
    res, _ = _run_dual(tmp_path, {"names_path": str(names), "mic_label": "Christian"})
    assert [(s.id, s.name) for s in res.speakers] == [(1, "Alice"), (2, "Bob"), (3, "Christian")]
    assert res.meta["tracks"][1]["label"] == "Christian"
    assert {t.speaker for t in res.turns if t.speaker_id == 3} == {"Christian"}


def test_dual_track_slices_both_tracks_context_remote_only(tmp_path):
    seen: dict = {}
    res, _ = _run_dual(
        tmp_path,
        {"start": 1.0, "end": 3.0, "context": 5.0},
        remote_secs=4.0,
        mic_secs=6.0,
        seen=seen,
    )
    asr = dict(seen["asr_wavs"])
    assert 1.95 <= asr["input_16k.wav"] <= 2.05
    assert 1.95 <= asr["mic_16k.wav"] <= 2.05  # differing lengths slice independently
    assert [n for n, _ in seen["dia_wavs"]] == ["context_16k.wav"]
    assert res.meta["window"] == {"start": 1.0, "end": 3.0}


def test_dual_track_report_mode_keeps_all_words_and_flags_merged_indices(tmp_path, capsys):
    res, _ = _run_dual(tmp_path, {"echo_filter": "report", "quiet": False})
    assert len(res.words) == len(_GOLDEN_REMOTE_WORDS) + len(_MIC_WORDS)
    assert len({(w.word, w.start, w.speaker_id) for w in res.words}) == len(res.words)
    echo = res.meta["echo"]
    assert echo["mode"] == "report"
    assert echo["flagged_count"] == 2
    assert "dropped" not in echo and "dropped_count" not in echo
    flagged_words = [(res.words[f["index"]].word, res.words[f["index"]].speaker_id) for f in echo["flagged"]]
    assert flagged_words == [("Hi", 3), ("there", 3)]
    assert all(f["rule"] == "run" for f in echo["flagged"])
    mic_text = " ".join(t.text for t in res.turns if t.speaker_id == 3)
    assert "Hi" in mic_text.split()
    err = capsys.readouterr().err
    assert "flagged 2" in err


def test_dual_track_off_mode_skips_echo(tmp_path):
    with patch("diarscribe.pipeline.filter_echo", side_effect=AssertionError("filter_echo called")):
        res, _ = _run_dual(tmp_path, {"echo_filter": "off"})
    assert "echo" not in res.meta
    assert len([w for w in res.words if w.speaker_id == 3]) == len(_MIC_WORDS)
    assert res.meta["tracks"][1]["speaker_ids"] == [3]


def test_dual_track_quiet_still_records_meta_echo_and_suppresses_summary(tmp_path, capsys):
    res, _ = _run_dual(tmp_path, {"quiet": True})
    assert "echo" in res.meta and res.meta["echo"]["dropped_count"] == 2
    assert capsys.readouterr().err == ""


def test_dual_track_drop_summary_hint_on_stderr(tmp_path, capsys):
    _run_dual(tmp_path, {"quiet": False})
    err = capsys.readouterr().err
    assert "dropped 2" in err
    assert "--echo-filter report" in err


def test_dual_track_report_hint_when_echo_above_baseline(tmp_path, capsys):
    # 12 s clip: baseline non-null (shift 6 s), echo run present -> suggest drop.
    remote = [(w, s + 5.0, e + 5.0) for (w, s, e) in _GOLDEN_REMOTE_WORDS]
    mic = [(w, s + 5.0, e + 5.0) for (w, s, e) in _MIC_WORDS]
    res, _ = _run_dual(
        tmp_path,
        {"echo_filter": "report", "quiet": False},
        remote_secs=12.0,
        mic_secs=12.0,
        remote_words=remote,
        mic_words=mic,
    )
    assert res.meta["echo"]["baseline_rate"] is not None
    assert "--echo-filter drop" in capsys.readouterr().err


def test_dual_track_report_hint_uses_unrounded_rates(tmp_path, capsys):
    from diarscribe.core import EchoResult

    fake = EchoResult(flags={}, raw_rate=0.12344, baseline_rate=0.12341)
    with patch("diarscribe.pipeline.filter_echo", return_value=fake):
        res, _ = _run_dual(tmp_path, {"echo_filter": "report", "quiet": False})
    echo = res.meta["echo"]
    assert echo["raw_rate"] == echo["baseline_rate"] == 0.1234  # rounded for JSON/display only
    assert "--echo-filter drop" in capsys.readouterr().err


# Chunk-boundary stitching can emit backward word starts (gamma before beta in time).
_BACKWARD_REMOTE = [
    ("Hello", 0.1, 0.4),
    ("beta", 2.5, 2.8),
    ("gamma", 2.0, 2.3),
    ("delta", 3.0, 3.3),
]
_BACKWARD_MIC = [
    ("beta", 2.52, 2.8),  # echo, emitted out of order by the stitcher
    ("gamma", 2.02, 2.3),  # echo
    ("Moment", 3.4, 3.6),  # genuine
]


@pytest.mark.parametrize("mode", ["drop", "report"])
def test_dual_track_chunk_boundary_backward_starts(tmp_path, mode):
    res, _ = _run_dual(
        tmp_path, {"echo_filter": mode}, remote_words=_BACKWARD_REMOTE, mic_words=_BACKWARD_MIC
    )
    echo = res.meta["echo"]
    if mode == "drop":
        assert [d["word"] for d in echo["dropped"]] == ["gamma", "beta"]
        assert [w.word for w in res.words if w.speaker_id == 3] == ["Moment"]
    else:
        flagged = [(res.words[f["index"]].word, res.words[f["index"]].speaker_id) for f in echo["flagged"]]
        assert flagged == [("gamma", 3), ("beta", 3)]
    # Remote word records preserved (Anti-7); merged view is chronological.
    assert sorted((w.word, w.start, w.end) for w in res.words if w.speaker_id != 3) == sorted(
        (w, s, e) for (w, s, e) in _BACKWARD_REMOTE
    )
    assert [w.start for w in res.words] == sorted(w.start for w in res.words)
    assert all(t.end >= t.start for t in res.turns)
    assert [t.start for t in res.turns] == sorted(t.start for t in res.turns)


def test_dual_track_unequal_lengths_window_straddles_shorter_mic_eof(tmp_path, capsys):
    seen: dict = {}
    mic_words = [("Moment", 0.2, 0.5), ("bitte.", 0.6, 0.9)]
    res, _ = _run_dual(
        tmp_path,
        {"start": 0.5, "end": 2.5, "quiet": True},
        remote_secs=3.0,
        mic_secs=1.5,
        mic_words=mic_words,
        seen=seen,
    )
    asr = dict(seen["asr_wavs"])
    assert 1.95 <= asr["input_16k.wav"] <= 2.05
    assert 0.95 <= asr["mic_16k.wav"] <= 1.05  # mic ends at its own EOF, not treated as empty
    mic_id = res.speakers[-1].id
    assert res.speakers[-1].track == "mic"
    assert [w.word for w in res.words if w.speaker_id == mic_id] == ["Moment", "bitte."]
    assert res.meta["echo"]["mic_words"] == 2
    assert res.meta["window"] == {"start": 0.5, "end": 2.5}
    assert "warning" not in capsys.readouterr().err.lower()


def test_dual_track_lag_warning(tmp_path, capsys):
    remote = [(f"w{k}", 0.5 + 0.3 * k, 0.7 + 0.3 * k) for k in range(20)]
    mic = [(w, s + 1.0, e + 1.0) for (w, s, e) in remote[:8]]
    res, _ = _run_dual(
        tmp_path, {"quiet": True}, remote_secs=8.0, mic_secs=8.0, remote_words=remote, mic_words=mic
    )
    assert res.meta["echo"]["lag_warning"] is True
    assert res.meta["echo"]["lag_s"] == pytest.approx(1.0)
    assert "lag" in capsys.readouterr().err.lower()  # warning even with -q


def test_dual_track_empty_mic_and_empty_remote(tmp_path):
    res, _ = _run_dual(tmp_path, {}, mic_words=[])
    assert res.speakers[-1].id == 3 and res.speakers[-1].track == "mic"
    assert res.meta["echo"]["raw_rate"] is None
    assert res.meta["echo"]["mic_words"] == 0

    other = tmp_path / "remote_empty"
    other.mkdir()
    res2, _ = _run_dual(other, {}, remote_words=[])
    assert res2.meta["echo"]["dropped_count"] == 0
    assert [w.word for w in res2.words] == [w for w, _, _ in _MIC_WORDS]
    assert res2.meta["echo"]["raw_rate"] == 0.0


def test_dual_track_mic_only_past_eof_warns_and_treats_mic_empty(tmp_path, capsys):
    seen: dict = {}
    res, _ = _run_dual(
        tmp_path, {"start": 2.0, "end": 3.5, "quiet": True}, remote_secs=4.0, mic_secs=1.0, seen=seen
    )
    assert [n for n, _ in seen["asr_wavs"]] == ["input_16k.wav"]
    assert [w for w in res.words if w.speaker_id == len(res.speakers)] == []
    assert res.speakers[-1].track == "mic"
    assert res.meta["echo"]["mic_words"] == 0
    err = capsys.readouterr().err.lower()
    assert "warning" in err and "mic" in err


def test_dual_track_remote_past_eof_raises(tmp_path):
    with pytest.raises(ValueError):
        _run_dual(tmp_path, {"start": 10.0, "end": 12.0}, remote_secs=4.0, mic_secs=20.0)


def test_dual_track_loads_asr_model_once_before_clear_cache_and_diarization(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    src = tmp_path / "call.wav"
    mic = tmp_path / "microphone.wav"
    _write_wav(src, seconds=3.0)
    _write_wav(mic, seconds=3.0)
    order: list[str] = []

    def generate(wav, **_kw):
        order.append(f"generate:{os.path.basename(wav)}")
        tok = SimpleNamespace(text=" hallo", start=0.5, end=0.8)
        return SimpleNamespace(sentences=[SimpleNamespace(tokens=[tok])])

    model = MagicMock()
    model.generate.side_effect = generate
    load = MagicMock(return_value=model)

    def fake_dia(wav, model_id, thresh):
        order.append("diarization")
        return [{"s": 0.0, "e": 2.0, "spk": 0}], np.zeros((300, 1)), 0.01, 0.1

    with (
        patch("mlx_audio.stt.load", load),
        patch("mlx.core.clear_cache", side_effect=lambda: order.append("clear_cache")),
        patch("diarscribe.pipeline._run_diarization", side_effect=fake_dia),
    ):
        res = run_pipeline(str(src), PipelineConfig(mic_path=str(mic), quiet=True))

    assert load.call_count == 1
    assert order == [
        "generate:input_16k.wav",
        "generate:mic_16k.wav",
        "clear_cache",
        "diarization",
    ]
    # Mic "hallo" at same time as remote "hallo" is a single hit -> never dropped (min_run=2)
    assert [w.word for w in res.words] == ["hallo", "hallo"]
