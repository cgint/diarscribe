import json
import numpy as np
import pytest

from diarscribe.core import (
    Speaker,
    TranscriptResult,
    Turn,
    Word,
    assign_word,
    assign_word_probs,
    attribute_words,
    crop_shift,
    format_json,
    format_markdown,
    format_text,
    format_timestamp,
    group_turns,
    head_span,
    load_names,
    order_speakers,
    parse_time,
    words_from_tokens,
)


def test_parse_time():
    assert parse_time(630) == 630.0
    assert parse_time("10:30") == 630.0
    assert parse_time("1:00:05") == 3605.0
    assert parse_time("12.5") == 12.5


@pytest.mark.parametrize("bad", ["abc", "", "-5", "nan", "inf", "1:2:3:4", "1:-2", float("nan"), float("inf")])
def test_parse_time_rejects_invalid(bad):
    with pytest.raises(ValueError):
        parse_time(bad)


def test_format_timestamp():
    assert format_timestamp(0.0) == "00:00"
    assert format_timestamp(65.4) == "01:05"
    assert format_timestamp(3661.0) == "1:01:01"


def test_words_from_tokens():
    toks = [
        {"t": " Hel", "s": 0.0, "e": 1.0},
        {"t": "lo", "s": 1.0, "e": 2.0},
        {"t": " you", "s": 2.0, "e": 3.0},
    ]
    assert words_from_tokens(toks) == [("Hello", 0.0, 2.0), ("you", 2.0, 3.0)]


def test_order_and_drop_short_speakers():
    segs = [
        {"s": 5.0, "e": 9.0, "spk": 7},
        {"s": 1.0, "e": 4.0, "spk": 3},
        {"s": 2.0, "e": 2.2, "spk": 9},
    ]
    mp, kept = order_speakers(segs, min_seconds=1.0)
    assert mp == {3: 1, 7: 2}
    assert [g["spk"] for g in kept] == [1, 2]


def test_assign_word_overlap_nearest_none():
    segs = [{"s": 0.0, "e": 2.0, "spk": 1}, {"s": 1.5, "e": 5.0, "spk": 2}]
    assert assign_word(1.4, 2.4, segs) == 2
    assert assign_word(0.1, 0.5, segs) == 1
    assert assign_word(5.5, 5.9, segs) == 2
    assert assign_word(9.0, 9.5, segs) is None


def test_tie_keeps_previous_speaker():
    segs = [{"s": 47.43, "e": 53.84, "spk": 2}, {"s": 51.8, "e": 52.05, "spk": 1}]
    assert assign_word(51.92, 52.0, segs, near=0.0, prefer=2) == 2
    assert assign_word(51.92, 52.0, segs, near=0.0, prefer=3) == 1


def test_head_span_uses_word_start():
    segs = [{"s": 10.01, "e": 12.73, "spk": 2}, {"s": 12.8, "e": 13.05, "spk": 3}]
    s, e = head_span(12.64, 12.96)
    assert assign_word(s, e, segs, near=0.0) == 2
    s, e = head_span(12.96, 13.44)
    assert assign_word(s, e, segs, near=0.0) == 3
    assert head_span(1.0, 1.1) == (1.0, 1.1)


def test_probs_fallback_prefers_kept_speaker():
    fs = 0.01
    p = np.zeros((300, 4))
    p[0:70, 1] = 0.93
    p[80:105, 2] = 0.65  # dropped slot
    p[80:105, 3] = 0.17  # kept slot
    raw_to_idx = {0: 1, 1: 2, 3: 3}
    assert assign_word_probs(0.96, 1.44, p, fs, raw_to_idx) == 3
    assert assign_word_probs(2.0, 2.5, p, fs, raw_to_idx) is None


def test_crop_shift():
    segs = [
        {"s": 1.0, "e": 4.0, "spk": 0},
        {"s": 9.0, "e": 12.0, "spk": 1},
        {"s": 20.0, "e": 22.0, "spk": 2},
    ]
    assert crop_shift(segs, 3.0, 10.0) == [
        {"s": 0.0, "e": 1.0, "spk": 0},
        {"s": 6.0, "e": 9.0, "spk": 1},
    ]


def test_load_names(tmp_path):
    p = tmp_path / "names.json"
    p.write_text(json.dumps(["Alice", "Bob"]), encoding="utf-8")
    assert load_names(str(p), 3) == {1: "Alice", 2: "Bob", 3: "Speaker 3"}
    p.write_text(json.dumps({"S2": "Carol"}), encoding="utf-8")
    assert load_names(str(p), 2) == {1: "Speaker 1", 2: "Carol"}
    assert load_names(None, 2) == {1: "Speaker 1", 2: "Speaker 2"}


def test_attribute_words_and_group_turns():
    raw_words = [("Hello", 0.1, 0.4), ("world.", 0.5, 0.9), ("Hi", 2.0, 2.3), ("there!", 2.4, 2.8)]
    segs = [{"s": 0.0, "e": 1.2, "spk": 1}, {"s": 1.9, "e": 3.0, "spk": 2}]
    probs = np.zeros((400, 3))
    attributed = attribute_words(raw_words, segs, probs, 0.01, {0: 1, 1: 2})
    assert [w.speaker_id for w in attributed] == [1, 1, 2, 2]

    turns = group_turns(attributed, {1: "Alice", 2: "Bob"})
    assert turns == [
        Turn(speaker_id=1, speaker="Alice", start=0.1, end=0.9, text="Hello world."),
        Turn(speaker_id=2, speaker="Bob", start=2.0, end=2.8, text="Hi there!"),
    ]


def test_group_turns_handles_unlabelled_words():
    words = [Word(word="hmm", start=0.0, end=0.3, speaker_id=None)]
    turns = group_turns(words, {1: "Alice"})
    assert turns == [Turn(speaker_id=None, speaker="Unknown", start=0.0, end=0.3, text="hmm")]


def test_attribute_words_empty_and_1d_probs_guard():
    assert attribute_words([], [], None, 0.01, {}) == []
    words = attribute_words([("hi", 0.0, 0.2)], [], np.zeros((4,)), 0.01, {})
    assert words == [Word(word="hi", start=0.0, end=0.2, speaker_id=None)]


def test_assign_word_probs_fractional_offset_and_trailing_context_exclusion():
    fs = 0.08
    # 20 frames (0.00..1.60 s), 2 raw speakers
    probs = np.zeros((20, 2))
    probs[0, 0] = 0.90  # frame 0: [0.00, 0.08)
    probs[1, 1] = 0.90  # frame 1: [0.08, 0.16)
    probs[14, 1] = 0.95  # frame 14: [1.12, 1.20) -> strictly after excerpt end (0.06 + 1.00 = 1.06)
    raw_to_idx = {0: 1, 1: 2}

    # Fractional offset 0.06 s (0.75 frames): excerpt word [0.00, 0.01] sits at [0.06, 0.07] -> frame 0 (spk 1),
    # NOT frame 1 (which rounding offset/fs=0.75 -> 1 would wrongly select).
    assert assign_word_probs(0.0, 0.01, probs, fs, raw_to_idx, offset=0.06, max_time=1.0) == 1

    # Word touching excerpt end [0.98, 1.15] with max_time=1.0 must NOT bleed into trailing context frame 14.
    assert assign_word_probs(0.98, 1.15, probs, fs, raw_to_idx, offset=0.06, max_time=1.0) is None


def test_formatters():
    result = TranscriptResult(
        meta={"source": "clip.m4a", "duration": 3.0},
        speakers=[Speaker(id=1, name="Alice"), Speaker(id=2, name="Bob")],
        turns=[
            Turn(speaker_id=1, speaker="Alice", start=0.1, end=0.9, text="Hello world."),
            Turn(speaker_id=2, speaker="Bob", start=65.0, end=66.2, text="Hi there!"),
        ],
        segments=[{"start": 0.0, "end": 1.2, "speaker_id": 1}],
        words=[Word(word="Hello", start=0.1, end=0.4, speaker_id=1)],
    )
    md = format_markdown(result)
    assert "**[00:00] Alice:** Hello world." in md
    assert "**[01:05] Bob:** Hi there!" in md

    txt = format_text(result)
    assert "[00:00] Alice: Hello world." in txt
    assert "[01:05] Bob: Hi there!" in txt

    parsed = json.loads(format_json(result))
    assert parsed["meta"]["source"] == "clip.m4a"
    assert parsed["speakers"] == [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}]
    assert len(parsed["turns"]) == 2
    assert parsed["words"][0] == {"word": "Hello", "start": 0.1, "end": 0.4, "speaker_id": 1}
