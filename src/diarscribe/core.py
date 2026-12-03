"""Pure logic for diarscribe (no MLX import, unit-tested)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any


@dataclass(frozen=True)
class Speaker:
    id: int
    name: str


@dataclass(frozen=True)
class Word:
    word: str
    start: float
    end: float
    speaker_id: int | None


@dataclass(frozen=True)
class Turn:
    speaker_id: int | None
    speaker: str
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptResult:
    meta: dict[str, Any]
    speakers: list[Speaker]
    turns: list[Turn]
    segments: list[dict[str, Any]]
    words: list[Word]


def parse_time(value: int | float | str) -> float:
    """Parse seconds as a number or [[h:]m:]s string into finite non-negative float seconds."""
    if isinstance(value, bool):
        raise ValueError(f"invalid time value: {value!r}")
    if isinstance(value, (int, float)):
        sec = float(value)
    else:
        raw = str(value).strip()
        if not raw:
            raise ValueError("empty time value")
        pieces = raw.split(":")
        if len(pieces) > 3:
            raise ValueError(f"invalid time format: {value!r}")
        parts = [float(p) for p in pieces]
        if any(not math.isfinite(p) or p < 0 for p in parts):
            raise ValueError(f"invalid time value: {value!r}")
        sec = 0.0
        for p in parts:
            sec = sec * 60.0 + p
    if not math.isfinite(sec) or sec < 0:
        raise ValueError(f"invalid time value: {value!r}")
    return sec


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or H:MM:SS."""
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def words_from_tokens(toks: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    """Join subword tokens (leading space = new word) into (word, start, end)."""
    words: list[tuple[str, float, float]] = []
    cur = ""
    s: float | None = None
    e: float | None = None
    for tk in toks:
        if tk["t"].startswith(" ") and cur:
            assert s is not None and e is not None
            words.append((cur, s, e))
            cur = ""
        if not cur:
            s = float(tk["s"])
        cur += tk["t"].strip()
        e = float(tk["e"])
    if cur:
        assert s is not None and e is not None
        words.append((cur, s, e))
    return words


def order_speakers(
    segments: list[dict[str, Any]], min_seconds: float = 1.0
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Renumber raw diarization speaker IDs to 1..N by first appearance; drop speakers < min_seconds."""
    tot: dict[int, float] = {}
    first: dict[int, float] = {}
    for g in segments:
        spk = int(g["spk"])
        tot[spk] = tot.get(spk, 0.0) + float(g["e"]) - float(g["s"])
        first[spk] = min(first.get(spk, 1e18), float(g["s"]))
    keep = sorted((k for k in tot if tot[k] >= min_seconds), key=lambda k: first[k])
    mp = {raw: i + 1 for i, raw in enumerate(keep)}
    kept = [
        {"s": float(g["s"]), "e": float(g["e"]), "spk": mp[int(g["spk"])]}
        for g in segments
        if int(g["spk"]) in mp
    ]
    kept.sort(key=lambda g: (g["s"], g["spk"]))
    return mp, kept


def head_span(s: float, e: float, min_len: float = 0.1) -> tuple[float, float]:
    """First half of a word (at least min_len): Parakeet word ends often run into pauses."""
    return s, min(e, s + max(min_len, (e - s) / 2.0))


def assign_word(
    s: float,
    e: float,
    segments: list[dict[str, Any]],
    near: float = 1.0,
    prefer: int | None = None,
) -> int | None:
    """Speaker with max time overlap (tie -> prefer); else nearest segment within near seconds; else None."""
    best: int | None = None
    best_ov = 0.0
    ov: dict[int, float] = {}
    for g in segments:
        o = min(e, g["e"]) - max(s, g["s"])
        if o > 0:
            ov[g["spk"]] = ov.get(g["spk"], 0.0) + o
    for k in sorted(ov):
        if ov[k] > best_ov + 1e-9:
            best, best_ov = k, ov[k]
    if best is not None:
        if prefer in ov and ov[prefer] >= best_ov - 1e-6:
            return prefer
        return best
    bd = near
    for g in segments:
        d = max(g["s"] - e, s - g["e"], 0.0)
        if d <= bd and (best is None or d < bd):
            best, bd = g["spk"], d
    return best


def assign_word_probs(
    s: float,
    e: float,
    probs: Any,
    frame_s: float,
    raw_to_idx: dict[int, int],
    floor: float = 0.05,
    offset: float = 0.0,
    max_time: float | None = None,
) -> int | None:
    """Fallback: kept speaker with highest diarizer probability inside [s, e] if >= floor.

    Applies continuous `offset` before converting to diarizer frame indices and excludes
    frames beyond `offset + max_time` when `max_time` is given (preventing trailing-context bleed).
    """
    eff_s = max(0.0, s)
    eff_e = min(e, max_time) if max_time is not None else e
    if max_time is not None and eff_s >= max_time:
        return None
    a = int((offset + eff_s) / frame_s)
    b = max(a + 1, int((offset + max(eff_s, eff_e)) / frame_s) + 1)
    if max_time is not None:
        limit = int(math.ceil((offset + max_time) / frame_s))
        b = min(b, limit)
    if a >= b:
        return None
    win = probs[a:b]
    if not len(win):
        return None
    best: int | None = None
    bp = floor
    for raw, idx in sorted(raw_to_idx.items()):
        if raw < win.shape[1]:
            v = float(win[:, raw].max())
            if v >= bp:
                best, bp = idx, v
    return best


def crop_shift(
    segments: list[dict[str, Any]], offset: float, dur: float
) -> list[dict[str, Any]]:
    """Shift context-run segments to excerpt-relative time and crop to [0, dur]."""
    out: list[dict[str, Any]] = []
    for g in segments:
        s = max(float(g["s"]) - offset, 0.0)
        e = min(float(g["e"]) - offset, dur)
        if e > s:
            out.append({"s": round(s, 3), "e": round(e, 3), "spk": int(g["spk"])})
    return out


def parse_names_file(path: str) -> dict[int, str]:
    """Load and validate a speaker names JSON file (list or {'1': 'Name'} / {'S1': 'Name'})."""
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in names file {path}: {exc.msg}") from exc

    names: dict[int, str] = {}
    if isinstance(raw, list):
        names = {i + 1: str(v) for i, v in enumerate(raw)}
    elif isinstance(raw, dict):
        for k, v in raw.items():
            key_str = str(k).strip()
            if key_str.startswith(("S", "s")) and key_str[1:].isdigit():
                idx = int(key_str[1:])
            elif key_str.isdigit():
                idx = int(key_str)
            else:
                raise ValueError(
                    f"invalid speaker key {k!r} in {path} (expected integer like '1' or 'S1')"
                )
            if idx < 1:
                raise ValueError(f"speaker key must be >= 1 in {path}, got {k!r}")
            names[idx] = str(v)
    else:
        raise ValueError("names JSON must be a list or object")
    return names


def load_names(path: str | None, count: int) -> dict[int, str]:
    """Load optional speaker names JSON and fill missing entries with 'Speaker k'."""
    names = parse_names_file(path) if path else {}
    return {i: names.get(i, f"Speaker {i}") for i in range(1, count + 1)}


def attribute_words(
    raw_words: list[tuple[str, float, float]],
    segments: list[dict[str, Any]],
    probs: Any,
    frame_s: float,
    raw_to_idx: dict[int, int],
    offset: float = 0.0,
    max_time: float | None = None,
) -> list[Word]:
    """Assign each word to a speaker using head-span overlap -> prob fallback -> nearest segment."""
    out: list[Word] = []
    prev: int | None = None
    for w, s, e in raw_words:
        hs, he = head_span(s, e)
        spk = assign_word(hs, he, segments, near=0.0, prefer=prev)
        if spk is None and probs is not None and getattr(probs, "ndim", 0) == 2 and len(probs):
            spk = assign_word_probs(
                hs, he, probs, frame_s, raw_to_idx, offset=offset, max_time=max_time
            )
        if spk is None:
            spk = assign_word(s, e, segments)
        out.append(Word(word=w, start=round(s, 3), end=round(e, 3), speaker_id=spk))
        prev = spk
    return out


def group_turns(words: list[Word], names: dict[int, str]) -> list[Turn]:
    """Group consecutive words by speaker into readable turns."""
    turns: list[Turn] = []
    cur_spk: int | None = None
    cur_words: list[str] = []
    cur_start = 0.0
    cur_end = 0.0

    def flush() -> None:
        if not cur_words:
            return
        label = names.get(cur_spk, f"Speaker {cur_spk}") if cur_spk is not None else "Unknown"
        turns.append(
            Turn(
                speaker_id=cur_spk,
                speaker=label,
                start=cur_start,
                end=cur_end,
                text=" ".join(cur_words),
            )
        )

    for w in words:
        if cur_words and w.speaker_id != cur_spk:
            flush()
            cur_words = []
        if not cur_words:
            cur_spk = w.speaker_id
            cur_start = w.start
        cur_words.append(w.word)
        cur_end = w.end

    flush()
    return turns


def format_markdown(result: TranscriptResult) -> str:
    """Format transcript turns as clean Markdown."""
    lines = [
        f"**[{format_timestamp(t.start)}] {t.speaker}:** {t.text}"
        for t in result.turns
    ]
    return "\n\n".join(lines) + ("\n" if lines else "")


def format_text(result: TranscriptResult) -> str:
    """Format transcript turns as plain text."""
    lines = [
        f"[{format_timestamp(t.start)}] {t.speaker}: {t.text}"
        for t in result.turns
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def format_json(result: TranscriptResult) -> str:
    """Format full transcript (meta, speakers, turns, segments, words) as JSON."""
    payload = {
        "meta": result.meta,
        "speakers": [asdict(s) for s in result.speakers],
        "turns": [asdict(t) for t in result.turns],
        "segments": result.segments,
        "words": [asdict(w) for w in result.words],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
