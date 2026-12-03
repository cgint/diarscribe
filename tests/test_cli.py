import json
import math
import struct
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from diarscribe.audio import convert_to_wav16k, probe_duration
from diarscribe.cli import infer_format, main
from diarscribe.core import Speaker, TranscriptResult, Turn, Word


def _write_sine_wav(path: Path, seconds: float = 0.5, rate: int = 44100) -> None:
    n = int(seconds * rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(n):
            sample = int(16000 * math.sin(2 * math.pi * 440.0 * i / rate))
            frames.extend(struct.pack("<hh", sample, sample))
        wf.writeframes(bytes(frames))


def _fake_result() -> TranscriptResult:
    return TranscriptResult(
        meta={"source": "sample.wav", "duration": 2.0},
        speakers=[Speaker(id=1, name="Speaker 1")],
        turns=[Turn(speaker_id=1, speaker="Speaker 1", start=0.0, end=1.5, text="Hello world.")],
        segments=[{"start": 0.0, "end": 1.5, "speaker_id": 1}],
        words=[
            Word(word="Hello", start=0.0, end=0.5, speaker_id=1),
            Word(word="world.", start=0.6, end=1.5, speaker_id=1),
        ],
    )


def test_infer_format():
    assert infer_format(None, None) == "md"
    assert infer_format("json", None) == "json"
    assert infer_format(None, "out.json") == "json"
    assert infer_format(None, "out.txt") == "txt"
    assert infer_format(None, "out.md") == "md"
    assert infer_format(None, "out.unknown") == "md"
    assert infer_format("txt", "out.json") == "txt"


def test_audio_convert_and_probe(tmp_path):
    src = tmp_path / "stereo44k.wav"
    dst = tmp_path / "mono16k.wav"
    _write_sine_wav(src, seconds=0.5, rate=44100)
    convert_to_wav16k(str(src), str(dst))
    assert dst.exists()
    with wave.open(str(dst), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
    dur = probe_duration(str(dst))
    assert 0.45 <= dur <= 0.55


def test_audio_bounded_slice_and_past_eof(tmp_path):
    src = tmp_path / "segmented.wav"
    rate = 16000
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        silence = b"\x00\x00" * (rate // 2)  # 0.5 s silence
        tone = b"".join(
            struct.pack("<h", int(16000 * math.sin(2 * math.pi * 440.0 * i / rate)))
            for i in range(rate // 2)
        )  # 0.5 s tone
        wf.writeframes(silence + tone + silence)  # 1.5 s total

    mid = tmp_path / "mid.wav"
    convert_to_wav16k(str(src), str(mid), start=0.5, end=1.0)
    assert 0.45 <= probe_duration(str(mid)) <= 0.55
    with wave.open(str(mid), "rb") as wf:
        samples = struct.unpack(f"<{wf.getnframes()}h", wf.readframes(wf.getnframes()))
    assert max(abs(x) for x in samples) > 5000

    tail = tmp_path / "tail.wav"
    convert_to_wav16k(str(src), str(tail), start=1.0, end=1.5)
    with wave.open(str(tail), "rb") as wf:
        samples = struct.unpack(f"<{wf.getnframes()}h", wf.readframes(wf.getnframes()))
    assert max(abs(x) for x in samples) == 0

    past = tmp_path / "past.wav"
    convert_to_wav16k(str(src), str(past), start=10.0, end=12.0)
    with pytest.raises(ValueError, match="no samples|0s"):
        probe_duration(str(past))


def test_cli_missing_input_exits_1(capsys):
    rc = main(["/nonexistent/file.wav"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_cli_stdout_default_markdown(tmp_path, capsys):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    with patch("diarscribe.cli.run_pipeline", return_value=_fake_result()):
        rc = main([str(src), "--quiet"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "**[00:00] Speaker 1:** Hello world." in out


def test_cli_output_file_and_no_clobber(tmp_path, capsys):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    out_file = tmp_path / "out.json"
    with patch("diarscribe.cli.run_pipeline", return_value=_fake_result()):
        rc = main([str(src), "-o", str(out_file), "--quiet"])
        assert rc == 0
        data = json.loads(out_file.read_text(encoding="utf-8"))
        assert data["turns"][0]["text"] == "Hello world."

        # Second run without --overwrite refuses to clobber
        rc2 = main([str(src), "-o", str(out_file), "--quiet"])
        assert rc2 == 5
        assert "exists" in capsys.readouterr().err.lower()

        # With --overwrite succeeds
        rc3 = main([str(src), "-o", str(out_file), "--overwrite", "--quiet"])
        assert rc3 == 0


def test_cli_invalid_time_range_exits_2(tmp_path, capsys):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    assert main([str(src), "--start", "10", "--end", "5"]) == 2
    assert "--end" in capsys.readouterr().err


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "diarscribe 0.1.0" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--start", "abc"],
        ["--start", "nan"],
        ["--end", "inf"],
        ["--context", "-1"],
        ["--context", "nan"],
        ["--min-speaker-seconds", "-0.5"],
        ["--min-speaker-seconds", "nan"],
    ],
)
def test_cli_invalid_numeric_args_exit_2(tmp_path, extra_args, capsys):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    assert main([str(src), *extra_args]) == 2
    assert "error:" in capsys.readouterr().err.lower()


def test_cli_refuses_overwriting_input_even_with_overwrite(tmp_path, capsys):
    src = tmp_path / "recording.wav"
    src.write_bytes(b"ORIGINAL_AUDIO")
    alias = tmp_path / "link.wav"
    alias.symlink_to(src)

    assert main([str(src), "-o", str(src), "--overwrite"]) == 2
    assert src.read_bytes() == b"ORIGINAL_AUDIO"
    assert "refusing to overwrite input" in capsys.readouterr().err.lower()

    assert main([str(src), "-o", str(alias), "--overwrite"]) == 2
    assert src.read_bytes() == b"ORIGINAL_AUDIO"


def test_cli_toctou_destination_created_during_inference(tmp_path, capsys):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    out_file = tmp_path / "out.md"

    def _side_effect(*_args, **_kwargs):
        out_file.write_text("CONCURRENT", encoding="utf-8")
        return _fake_result()

    with patch("diarscribe.cli.run_pipeline", side_effect=_side_effect):
        rc = main([str(src), "-o", str(out_file), "--quiet"])
    assert rc == 5
    assert out_file.read_text(encoding="utf-8") == "CONCURRENT"
    assert "exists" in capsys.readouterr().err.lower()


def test_cli_output_oserror_exits_4(tmp_path, capsys):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    with patch("diarscribe.cli.run_pipeline", return_value=_fake_result()):
        rc = main([str(src), "-o", str(out_dir), "--overwrite", "--quiet"])
    assert rc == 4
    assert "could not write output" in capsys.readouterr().err.lower()
