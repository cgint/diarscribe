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
    ECHO_ALGORITHM,
    EchoParams,
    EchoResult,
    Speaker,
    TranscriptResult,
    Word,
    attribute_words,
    chronological,
    crop_shift,
    filter_echo,
    group_turns,
    load_names,
    merge_dual_track_turns,
    merge_dual_track_words,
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
    mic_path: str | None = None
    mic_label: str = "Mic"
    echo_filter: str = "drop"  # drop | report | off (dual-track only)


ECHO_FILTER_MODES = ("drop", "report", "off")


def _log(msg: str, quiet: bool) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def _warn(msg: str) -> None:
    """Warnings always reach stderr (not suppressed by -q, which silences progress only)."""
    print(f"warning: {msg}", file=sys.stderr, flush=True)


def _run_asr_multi(
    wav_paths: list[str],
    model_id: str,
    chunk_duration: float,
    overlap_duration: float,
) -> tuple[list[list[tuple[str, float, float]]], float]:
    """Load the ASR model ONCE and transcribe each WAV in order (ISC-14)."""
    from mlx_audio.stt import load

    t0 = time.time()
    model = load(model_id)
    outs: list[list[tuple[str, float, float]]] = []
    for wav_path in wav_paths:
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
        outs.append(words_from_tokens(toks))
    return outs, round(time.time() - t0, 2)


def _run_asr(
    wav_path: str,
    model_id: str,
    chunk_duration: float,
    overlap_duration: float,
) -> tuple[list[tuple[str, float, float]], float]:
    """Single-track ASR (kept as the single-track seam; delegates to `_run_asr_multi`)."""
    outs, secs = _run_asr_multi([wav_path], model_id, chunk_duration, overlap_duration)
    return outs[0], secs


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
    if cfg.echo_filter not in ECHO_FILTER_MODES:
        raise ValueError(f"invalid echo_filter {cfg.echo_filter!r} (expected drop|report|off)")
    dual = cfg.mic_path is not None
    asr_id = ASR_MODELS.get(cfg.asr_model, cfg.asr_model)
    slicing = (cfg.start is not None and cfg.start > 0) or cfg.end is not None
    ctx = (300.0 if slicing else 0.0) if cfg.context is None else cfg.context

    with tempfile.TemporaryDirectory(prefix="diarscribe_") as tmpdir:
        wav_path = os.path.join(tmpdir, "input_16k.wav")
        _log("Converting audio to 16 kHz mono WAV...", cfg.quiet)
        convert_to_wav16k(input_path, wav_path, start=cfg.start, end=cfg.end)
        dur = probe_duration(wav_path)  # remote past-EOF raises ValueError (exit 4)

        mic_wav: str | None = None
        if dual:
            assert cfg.mic_path is not None
            mic_wav = os.path.join(tmpdir, "mic_16k.wav")
            convert_to_wav16k(cfg.mic_path, mic_wav, start=cfg.start, end=cfg.end)
            try:
                probe_duration(mic_wav)
            except ValueError as exc:
                _warn(f"--mic track has no audio in the requested window ({exc}); treating mic as empty")
                mic_wav = None

        raw_mic_words: list[tuple[str, float, float]] = []
        if dual:
            wavs = [wav_path] + ([mic_wav] if mic_wav else [])
            _log(f"Running ASR ({asr_id}) on {dur:.1f}s audio ({len(wavs)} tracks)...", cfg.quiet)
            outs, secs_asr = _run_asr_multi(
                wavs,
                asr_id,
                cfg.chunk_duration,
                cfg.overlap_duration,
            )
            raw_words = outs[0]
            raw_mic_words = outs[1] if mic_wav else []
        else:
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
    segments = [
        {"start": round(g["s"], 3), "end": round(g["e"], 3), "speaker_id": g["spk"]}
        for g in kept_segs
    ]
    echo_meta: dict[str, Any] | None = None
    tracks: list[dict[str, Any]] = []
    if dual:
        words, turns, speakers, echo_meta, tracks = _assemble_dual_track(
            cfg, input_path, dur, words, raw_mic_words, names, len(raw_to_idx)
        )
    else:
        turns = group_turns(words, names)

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
    if dual:
        meta["tracks"] = tracks
        meta["window"] = {"start": cfg.start, "end": cfg.end}
        if echo_meta is not None:
            meta["echo"] = echo_meta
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


def _round_rate(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _assemble_dual_track(
    cfg: PipelineConfig,
    input_path: str,
    dur: float,
    remote_words: list[Word],
    raw_mic_words: list[tuple[str, float, float]],
    names: dict[int, str],
    n_remote: int,
) -> tuple[list[Word], list[Any], list[Speaker], dict[str, Any] | None, list[dict[str, Any]]]:
    """Echo-filter mic words, attribute them to mic speaker N+1, and merge both tracks.

    Ordering invariant: echo filtering runs on raw mic words BEFORE mic speaker attribution,
    so leaked remote voices can never create (future --diarize-mic) phantom mic speakers.
    Remote words, IDs 1..N, and segments are never altered (Anti-7).

    Mic words are stable-sorted by start first (chunk stitching can emit backward starts), and
    that single chronological order drives echo matching, attribution, and report indices.
    """
    raw_mic_words = chronological(raw_mic_words)
    params = EchoParams()
    mode = cfg.echo_filter
    echo = None
    flags: dict[int, str] = {}
    if mode != "off":
        echo = filter_echo(raw_mic_words, remote_words, dur, params)
        flags = echo.flags

    mic_id = n_remote + 1
    kept_raw = (
        [w for i, w in enumerate(raw_mic_words) if i not in flags]
        if mode == "drop"
        else list(raw_mic_words)
    )
    mic_words = [
        Word(word=w, start=round(s, 3), end=round(e, 3), speaker_id=mic_id) for (w, s, e) in kept_raw
    ]

    all_names = {**names, mic_id: cfg.mic_label}
    speakers = [Speaker(id=i, name=names[i], track="remote") for i in range(1, n_remote + 1)]
    speakers.append(Speaker(id=mic_id, name=cfg.mic_label, track="mic"))

    merged = merge_dual_track_words(remote_words, mic_words)
    turns = merge_dual_track_turns(remote_words, mic_words, all_names)

    tracks = [
        {
            "name": "remote",
            "source": os.path.basename(input_path),
            "diarized": True,
            "speaker_ids": list(range(1, n_remote + 1)),
            "offset_s": 0.0,
        },
        {
            "name": "mic",
            "source": os.path.basename(cfg.mic_path or ""),
            "diarized": False,
            "label": cfg.mic_label,
            "speaker_ids": [mic_id],
            "offset_s": 0.0,
        },
    ]

    echo_meta: dict[str, Any] | None = None
    if echo is not None:
        echo_meta = {
            "mode": mode,
            "direction": "remote_to_mic",
            "algorithm": ECHO_ALGORITHM,
            "raw_rate": _round_rate(echo.raw_rate),
            "baseline_rate": _round_rate(echo.baseline_rate),
        }
        if mode == "drop":
            echo_meta["dropped_count"] = len(flags)
        else:
            echo_meta["flagged_count"] = len(flags)
        echo_meta.update(
            {
                "mic_words": len(raw_mic_words),
                "lag_s": echo.lag_s,
                "lag_warning": echo.lag_warning,
                "params": params.as_dict(),
            }
        )
        if mode == "drop":
            echo_meta["dropped"] = [
                {
                    "word": raw_mic_words[i][0],
                    "start": round(raw_mic_words[i][1], 3),
                    "end": round(raw_mic_words[i][2], 3),
                    "rule": flags[i],
                }
                for i in sorted(flags)
            ]
        else:
            # Index into the final merged `words` array (identity of the mic Word objects).
            pos = {id(w): k for k, w in enumerate(merged)}
            echo_meta["flagged"] = [
                {"index": pos[id(mic_words[i])], "rule": flags[i]} for i in sorted(flags)
            ]
        _log_echo_summary(cfg, echo_meta, echo)

    return merged, turns, speakers, echo_meta, tracks


def _fmt_rate(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _log_echo_summary(cfg: PipelineConfig, echo_meta: dict[str, Any], echo: EchoResult) -> None:
    raw = echo_meta["raw_rate"]
    base = echo_meta["baseline_rate"]
    n_mic = echo_meta["mic_words"]
    rates = f"echo {_fmt_rate(raw)} vs. baseline {_fmt_rate(base)}"
    if echo_meta["mode"] == "drop":
        _log(
            f"Echo filter: dropped {echo_meta['dropped_count']}/{n_mic} mic words as remote echo "
            f"({rates}); use --echo-filter report to keep them (audit trail in JSON meta.echo.dropped).",
            cfg.quiet,
        )
    else:
        msg = f"Echo filter (report): flagged {echo_meta['flagged_count']}/{n_mic} mic words as remote echo ({rates})."
        # Decide on unrounded rates; rounding is for display/JSON only.
        raw_u, base_u = echo.raw_rate, echo.baseline_rate
        if base_u is not None and raw_u is not None and raw_u > base_u:
            msg += " Use --echo-filter drop to remove them."
        _log(msg, cfg.quiet)
    if echo_meta["lag_warning"]:
        _warn(
            f"mic track appears offset from remote by {echo_meta['lag_s']:+.1f}s "
            f"(peak echo lag > {EchoParams().lag_warn_s}s); echo filtering may be incomplete."
        )
