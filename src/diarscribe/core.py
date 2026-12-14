"""Pure logic for diarscribe (no MLX import, unit-tested)."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Sequence
import unicodedata


@dataclass(frozen=True)
class Speaker:
    id: int
    name: str
    # Dual-track only ("remote" | "mic"); omitted from JSON when None (single-track parity).
    track: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "name": self.name}
        if self.track is not None:
            d["track"] = self.track
        return d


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
        "speakers": [s.to_dict() for s in result.speakers],
        "turns": [asdict(t) for t in result.turns],
        "segments": result.segments,
        "words": [asdict(w) for w in result.words],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


# --------------------------------------------------------------------------------------------
# Two-track (--mic) support: echo filtering (monotone-v1) and dual-track turn merging.
# --------------------------------------------------------------------------------------------

ECHO_ALGORITHM = "monotone-v1"
_LAG_STEP_S = 0.1
_MIN_BASELINE_DURATION_S = 10.0
_EPS = 1e-9


@dataclass(frozen=True)
class EchoParams:
    """Internal echo-filter parameters (recorded verbatim in JSON `meta.echo.params`)."""

    tol_s: float = 0.30
    min_run: int = 2
    # Substitution bridging is parameterized but off by default (P-1 gate: real-call bridge
    # precision 91.7% < 95%); pass EchoParams(max_bridge=2) to opt in.
    max_bridge: int = 0
    max_hit_gap_s: float = 1.5
    baseline_shift_s: float = 30.0
    lag_scan_s: float = 2.0
    lag_warn_s: float = 0.3

    def as_dict(self) -> dict[str, Any]:
        return {"algorithm": ECHO_ALGORITHM, **asdict(self)}


@dataclass(frozen=True)
class EchoResult:
    """Outcome of `filter_echo`.

    flags: mic word index -> rule ("run" | "bridge").
    pairs: monotone alignment chain as (mic index, remote index in start-sorted order).
    raw_rate: flagged / mic words (None when there are no mic words).
    baseline_rate: same filter against circularly shifted remote timestamps
        (None when there are no mic words or duration < 10 s).
    lag_s: shift (remote -> mic, seconds) maximizing candidate matches within ±lag_scan_s
        (None when no candidate matches exist at any shift).
    """

    flags: dict[int, str]
    pairs: list[tuple[int, int]] = field(default_factory=list)
    raw_rate: float | None = None
    baseline_rate: float | None = None
    lag_s: float | None = None
    lag_warning: bool = False


def echo_key(word: str) -> str:
    """Matching key: NFKC -> casefold -> strip Unicode punctuation (P*) -> trim."""
    folded = unicodedata.normalize("NFKC", word).casefold()
    stripped = "".join(ch for ch in folded if not unicodedata.category(ch).startswith("P"))
    return stripped.strip()


def _wse(w: Any) -> tuple[str, float, float]:
    if isinstance(w, Word):
        return w.word, float(w.start), float(w.end)
    return str(w[0]), float(w[1]), float(w[2])


class _MaxFenwick:
    """Prefix-maximum Fenwick tree over 1-based positions (values are comparable tuples)."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.tree: list[Any] = [None] * (n + 1)

    def update(self, pos: int, value: Any) -> None:
        while pos <= self.n:
            cur = self.tree[pos]
            if cur is None or value > cur:
                self.tree[pos] = value
            pos += pos & -pos

    def query(self, pos: int) -> Any:
        best = None
        while pos > 0:
            cur = self.tree[pos]
            if cur is not None and (best is None or cur > best):
                best = cur
            pos -= pos & -pos
        return best


def _candidates(
    mic: list[tuple[str, float, float]],
    mic_keys: list[str],
    r_starts: list[float],
    r_keys: list[str],
    tol: float,
    shift: float = 0.0,
) -> list[tuple[int, int, float]]:
    """All (i, j, |dt|) with equal non-empty key and |remote_start + shift - mic_start| <= tol."""
    out: list[tuple[int, int, float]] = []
    for i, (_, ms, _) in enumerate(mic):
        key = mic_keys[i]
        if not key:
            continue
        lo = bisect_left(r_starts, ms - shift - tol - _EPS)
        hi = bisect_right(r_starts, ms - shift + tol + _EPS)
        for j in range(lo, hi):
            if r_keys[j] == key:
                out.append((i, j, abs(r_starts[j] + shift - ms)))
    return out


def _monotone_chain(cands: list[tuple[int, int, float]], n_remote: int) -> list[tuple[int, int]]:
    """Maximum-length strictly monotone chain (Fenwick sparse DP).

    Selection order (applied to each candidate's best predecessor and to the chain end):
    (1) maximum length, (2) minimum summed |dt| in integer microseconds, (3) earliest final
    (mic i, remote j) pair. Distinct candidates never tie on this tuple -> deterministic.
    """
    if not cands:
        return []
    fw = _MaxFenwick(n_remote)
    # dp entry per candidate: (length, -sum_us, -i, -j, idx); larger is better.
    pred: list[int | None] = [None] * len(cands)
    score: list[tuple[int, int, int, int, int]] = [None] * len(cands)  # type: ignore[list-item]
    order = sorted(range(len(cands)), key=lambda k: (cands[k][0], cands[k][1]))
    pos = 0
    while pos < len(order):
        i = cands[order[pos]][0]
        group = []
        while pos < len(order) and cands[order[pos]][0] == i:
            group.append(order[pos])
            pos += 1
        for k in group:
            _, j, dt = cands[k]
            dt_us = int(round(dt * 1e6))
            best = fw.query(j)  # strictly smaller remote index (positions are j + 1)
            if best is None:
                score[k] = (1, -dt_us, -i, -j, k)
            else:
                score[k] = (best[0] + 1, best[1] - dt_us, -i, -j, k)
                pred[k] = best[4]
        for k in group:  # insert after the whole group -> strictly increasing mic index
            fw.update(cands[k][1] + 1, score[k])
    end = max(range(len(cands)), key=lambda k: score[k][:4])
    chain: list[tuple[int, int]] = []
    cur: int | None = end
    while cur is not None:
        chain.append((cands[cur][0], cands[cur][1]))
        cur = pred[cur]
    chain.reverse()
    return chain


def _flags_from_chain(
    chain: list[tuple[int, int]],
    mic: list[tuple[str, float, float]],
    params: EchoParams,
) -> dict[int, str]:
    runs: list[list[tuple[int, int]]] = []
    for pair in chain:
        if runs:
            pi, _ = runs[-1][-1]
            ni = pair[0]
            if (ni - pi - 1) > params.max_bridge or (
                mic[ni][1] - mic[pi][2] > params.max_hit_gap_s + _EPS
            ):
                runs.append([pair])
                continue
            runs[-1].append(pair)
        else:
            runs.append([pair])
    flags: dict[int, str] = {}
    for run in runs:
        if len(run) < params.min_run:
            continue
        for i, _ in run:
            flags[i] = "run"
        for (p, hp), (q, hq) in zip(run, run[1:]):
            gap = q - p - 1
            if 0 < gap <= (hq - hp - 1):
                for b in range(p + 1, q):
                    flags[b] = "bridge"
    return flags


def _align(
    mic: list[tuple[str, float, float]],
    mic_keys: list[str],
    remote: list[tuple[str, float, float]],
    params: EchoParams,
) -> tuple[list[tuple[int, int]], dict[int, str]]:
    rs = sorted(remote, key=lambda w: w[1])
    r_starts = [w[1] for w in rs]
    r_keys = [echo_key(w[0]) for w in rs]
    cands = _candidates(mic, mic_keys, r_starts, r_keys, params.tol_s)
    chain = _monotone_chain(cands, len(rs))
    return chain, _flags_from_chain(chain, mic, params)


def filter_echo(
    mic_words: Sequence[Any],
    remote_words: Sequence[Any],
    duration: float,
    params: EchoParams | None = None,
) -> EchoResult:
    """Detect remote->mic echo in mic words via time-windowed monotone alignment (monotone-v1).

    Words are (word, start, end) tuples or `Word` objects. Mic words must be in chronological
    (stable start-sorted) order: callers sort ASR output first because chunk stitching can emit
    backward starts, and `flags`/`pairs` index into that order. Remote words are start-sorted
    internally. Inputs are never mutated.
    """
    prm = params or EchoParams()
    mic = [_wse(w) for w in mic_words]
    remote = [_wse(w) for w in remote_words]
    mic_keys = [echo_key(w[0]) for w in mic]

    chain, flags = _align(mic, mic_keys, remote, prm)
    raw_rate = len(flags) / len(mic) if mic else None

    baseline: float | None = None
    if mic and duration >= _MIN_BASELINE_DURATION_S:
        shift = min(prm.baseline_shift_s, duration / 2.0)
        shifted = [
            (w, (s + shift) % duration, (e + shift) % duration) for (w, s, e) in remote
        ]
        _, bflags = _align(mic, mic_keys, shifted, prm)
        baseline = len(bflags) / len(mic)

    lag_s: float | None = None
    if mic and remote:
        rs = sorted(remote, key=lambda w: w[1])
        r_starts = [w[1] for w in rs]
        r_keys = [echo_key(w[0]) for w in rs]
        steps = int(round(prm.lag_scan_s / _LAG_STEP_S))
        best: tuple[int, int, int] | None = None
        for k in range(-steps, steps + 1):
            shift = round(k * _LAG_STEP_S, 10)
            cands = _candidates(mic, mic_keys, r_starts, r_keys, prm.tol_s, shift=shift)
            sum_us = sum(int(round(c[2] * 1e6)) for c in cands)
            cand_score = (len(cands), -sum_us, -abs(k))
            if cands and (best is None or cand_score > best[:3]):
                best = (*cand_score, k)  # type: ignore[assignment]
        if best is not None:
            lag_s = round(best[3] * _LAG_STEP_S, 3)
    lag_warning = lag_s is not None and abs(lag_s) > prm.lag_warn_s + _EPS

    return EchoResult(
        flags=flags,
        pairs=chain,
        raw_rate=raw_rate,
        baseline_rate=baseline,
        lag_s=lag_s,
        lag_warning=lag_warning,
    )


def _speaker_label(spk: int | None, names: dict[int, str]) -> str:
    return names.get(spk, f"Speaker {spk}") if spk is not None else "Unknown"


def chronological(words: Sequence[Any]) -> list[Any]:
    """Stable sort by start time (Word or (word, start, end)); repairs chunk-boundary inversions."""
    return sorted(words, key=lambda w: _wse(w)[1])


def _track_turns(words: list[Word], names: dict[int, str], gap_s: float) -> list[Turn]:
    """Group consecutive same-speaker words of one track (chronological view), also creating a
    candidate boundary on pauses > gap_s (tolerance-aware for ms-rounded timestamps).

    Turn end is the max end over its words (word ends can overrun later words' ends).
    """
    turns: list[Turn] = []
    cur: list[Word] = []
    cur_end = 0.0

    def flush() -> None:
        if cur:
            spk = cur[0].speaker_id
            turns.append(
                Turn(
                    speaker_id=spk,
                    speaker=_speaker_label(spk, names),
                    start=cur[0].start,
                    end=cur_end,
                    text=" ".join(w.word for w in cur),
                )
            )

    for w in chronological(words):
        if cur and (w.speaker_id != cur[-1].speaker_id or w.start - cur_end > gap_s + _EPS):
            flush()
            cur = []
        if not cur:
            cur_end = w.end
        cur.append(w)
        cur_end = max(cur_end, w.end)
    flush()
    return turns


def merge_dual_track_turns(
    remote_words: list[Word],
    mic_words: list[Word],
    names: dict[int, str],
    gap_s: float = 1.5,
) -> list[Turn]:
    """Chronological dual-track turns.

    Builds each track's turns from a chronological (stable start-sorted) view, with candidate
    boundaries on pauses > gap_s; stable-merges by start (remote first on equal start), then
    coalesces consecutive turns with identical speaker_id (end = max of constituent ends).
    Single-track `group_turns` is intentionally left untouched.
    """
    tagged = [(t.start, 0, k, t) for k, t in enumerate(_track_turns(remote_words, names, gap_s))]
    tagged += [(t.start, 1, k, t) for k, t in enumerate(_track_turns(mic_words, names, gap_s))]
    tagged.sort(key=lambda x: x[:3])
    merged: list[Turn] = []
    for *_, t in tagged:
        if merged and merged[-1].speaker_id == t.speaker_id:
            prev = merged[-1]
            merged[-1] = Turn(
                speaker_id=prev.speaker_id,
                speaker=prev.speaker,
                start=prev.start,
                end=max(prev.end, t.end),
                text=f"{prev.text} {t.text}",
            )
        else:
            merged.append(t)
    return merged


def merge_dual_track_words(remote_words: list[Word], mic_words: list[Word]) -> list[Word]:
    """Chronological merge of both tracks' words (stable sort by start; remote first on equal
    start). Chunk-boundary start inversions within a track are thereby sorted too."""
    tagged = [(w.start, 0, k, w) for k, w in enumerate(remote_words)]
    tagged += [(w.start, 1, k, w) for k, w in enumerate(mic_words)]
    tagged.sort(key=lambda x: x[:3])
    return [w for *_, w in tagged]
