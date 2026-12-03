"""MLX pipeline: Parakeet Ultra ASR + Nemotron-3-Diarization -> TranscriptResult."""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
import resource
import sys
import tempfile
import time
from typing import Any

import numpy as np

from diarscribe.audio import convert_to_wav16k, probe_duration
from diarscribe.core import (
    Speaker,
    TranscriptResult,
    attribute_words,
    crop_shift,
    group_turns,
    load_names,
    order_speakers,
    words_from_tokens,
)

ASR_MODELS: dict[str, str] = {
    "ultra": "selcukkubur/parakeet-ultra-mlx",
    "v3": "mlx-community/parakeet-tdt-0.6b-v3",
}
DIARIZATION_MODEL = "mlx-community/Nemotron-3-Diarization"


@dataclass(frozen=True)
class PipelineConfig:
    asr_model: str = "ultra"
    diarization_model: str = DIARIZATION_MODEL
    min_speaker_seconds: float = 1.0
    threshold: float = 0.5
    chunk_duration: float = 120.0
    overlap_duration: float = 15.0
    start: float | None = None
    end: float | None = None
    context: float | None = None
    names_path: str | None = None
    quiet: bool = False


def _log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def _run_asr(
    wav_path: str,
    model_id: str,
    chunk_duration: float,
    overlap_duration: float,
) -> tuple[list[tuple[str, float, float]], float]:
    from mlx_audio.stt import load

    t0 = time.time()
    model = load(model_id)
    result = model.generate(
        wav_path,
        chunk_duration=chunk_duration,
        overlap_duration=overlap_duration,
    )
    toks = [
        {"t": tk.text, "s": float(tk.start), "e": float(tk.end)}
        for sent in result.sentences
        for tk in sent.tokens
    ]
    return words_from_tokens(toks), round(time.time() - t0, 2)


def _run_diarization(
    wav_path: str,
    model_id: str,
    threshold: float,
) -> tuple[list[dict[str, Any]], np.ndarray, float, float]:
    from mlx_audio.vad import load

    t0 = time.time()
    model = load(model_id)
    result = model.generate(wav_path, threshold=threshold)
    # _processor_config is an internal attribute of mlx-audio's pinned Sortformer model.
    proc_cfg = getattr(model, "_processor_config", None)
    if proc_cfg is None:
        raise RuntimeError(
            "unexpected mlx-audio diarization model interface (missing _processor_config)"
        )
    frame_s = (
        proc_cfg.hop_length
        / model.sample_rate
        * model.config.output_subsampling_factor
    )
    segs = [
        {"s": float(s.start), "e": float(s.end), "spk": int(s.speaker)}
        for s in result.segments
    ]
    probs = np.asarray(result.speaker_probs)
    if probs.ndim == 3:
        probs = probs[0]
    return segs, probs, float(frame_s), round(time.time() - t0, 2)


def run_pipeline(input_path: str, config: PipelineConfig | None = None) -> TranscriptResult:
    """Transcribe and diarize any audio/video file locally on Apple Silicon (MLX)."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("diarscribe requires macOS on Apple Silicon (MLX)")
    cfg = config or PipelineConfig()
    asr_id = ASR_MODELS.get(cfg.asr_model, cfg.asr_model)
    slicing = (cfg.start is not None and cfg.start > 0) or cfg.end is not None
    ctx = (300.0 if slicing else 0.0) if cfg.context is None else cfg.context

    with tempfile.TemporaryDirectory(prefix="diarscribe_") as tmpdir:
        wav_path = os.path.join(tmpdir, "input_16k.wav")
        _log("Converting audio to 16 kHz mono WAV...", cfg.quiet)
        convert_to_wav16k(input_path, wav_path, start=cfg.start, end=cfg.end)
        dur = probe_duration(wav_path)

        _log(f"Running ASR ({asr_id}) on {dur:.1f}s audio...", cfg.quiet)
        raw_words, secs_asr = _run_asr(
            wav_path,
            asr_id,
            cfg.chunk_duration,
            cfg.overlap_duration,
        )

        import mlx.core as mx

        mx.clear_cache()

        offset = 0.0
        dia_wav = wav_path
        if slicing and ctx > 0:
            start_s = cfg.start or 0.0
            c0 = max(0.0, start_s - ctx)
            c1 = (cfg.end + ctx) if cfg.end is not None else None
            dia_wav = os.path.join(tmpdir, "context_16k.wav")
            convert_to_wav16k(input_path, dia_wav, start=c0, end=c1)
            offset = start_s - c0

        _log(f"Running diarization ({cfg.diarization_model})...", cfg.quiet)
        raw_segs, probs, frame_s, secs_dia = _run_diarization(
            dia_wav,
            cfg.diarization_model,
            cfg.threshold,
        )

    if offset > 0 or slicing:
        raw_segs = crop_shift(raw_segs, offset, dur)

    raw_to_idx, kept_segs = order_speakers(raw_segs, min_seconds=cfg.min_speaker_seconds)
    names = load_names(cfg.names_path, len(raw_to_idx))
    speakers = [Speaker(id=i, name=names[i]) for i in range(1, len(raw_to_idx) + 1)]
    words = attribute_words(
        raw_words,
        kept_segs,
        probs,
        frame_s,
        raw_to_idx,
        offset=offset,
        max_time=dur,
    )
    turns = group_turns(words, names)

    segments = [
        {"start": round(g["s"], 3), "end": round(g["e"], 3), "speaker_id": g["spk"]}
        for g in kept_segs
    ]
    unlabelled = sum(1 for w in words if w.speaker_id is None)
    peak_rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)

    meta = {
        "source": os.path.basename(input_path),
        "duration": round(dur, 2),
        "asr": asr_id,
        "diarization": cfg.diarization_model,
        "secs_asr": secs_asr,
        "secs_diarization": secs_dia,
        "speakers": len(speakers),
        "words": len(words),
        "unlabelled_words": unlabelled,
        "peak_rss_gib": peak_rss,
    }
    _log(
        f"Done: {len(words)} words ({unlabelled} unlabelled), {len(speakers)} speakers, "
        f"{len(turns)} turns (ASR {secs_asr}s, diarization {secs_dia}s).",
        cfg.quiet,
    )
    return TranscriptResult(
        meta=meta,
        speakers=speakers,
        turns=turns,
        segments=segments,
        words=words,
    )
