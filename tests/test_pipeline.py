"""Integration tests for run_pipeline wiring (real ffmpeg, mocked MLX model calls)."""

from __future__ import annotations

import math
from pathlib import Path
import struct
from unittest.mock import patch
import wave

import numpy as np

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
