import json
import math
import os
import stat
import struct
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from diarscribe import __version__
from diarscribe.audio import convert_to_wav16k, probe_duration
from diarscribe.cli import infer_format, main
from diarscribe.core import Speaker, TranscriptResult, Turn, Word, format_json, format_markdown, format_text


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
    assert f"diarscribe {__version__}" in capsys.readouterr().out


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
    with patch("diarscribe.cli.run_pipeline") as mock_pipe:
        rc = main([str(src), "-o", str(out_dir), "--overwrite", "--quiet"])
    assert rc == 4
    mock_pipe.assert_not_called()
    assert "directory" in capsys.readouterr().err.lower()


def test_cli_invalid_names_fails_before_inference(tmp_path, capsys):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with patch("diarscribe.cli.run_pipeline") as mock_pipe:
        assert main([str(src), "--names", str(bad_json)]) == 2
        mock_pipe.assert_not_called()
    assert "invalid json" in capsys.readouterr().err.lower()

    bad_key = tmp_path / "bad_key.json"
    bad_key.write_text(json.dumps({"Speaker 1": "Alice"}), encoding="utf-8")
    with patch("diarscribe.cli.run_pipeline") as mock_pipe:
        assert main([str(src), "--names", str(bad_key)]) == 2
        mock_pipe.assert_not_called()
    assert "invalid speaker key" in capsys.readouterr().err.lower()


def test_cli_hardlink_fallback_and_umask_mode(tmp_path):
    src = tmp_path / "in.wav"
    src.write_bytes(b"RIFF")
    out_file = tmp_path / "out.md"

    with (
        patch("diarscribe.cli.run_pipeline", return_value=_fake_result()),
        patch("diarscribe.cli.os.link", side_effect=OSError("Operation not supported")),
    ):
        rc = main([str(src), "-o", str(out_file), "--quiet"])
    assert rc == 0
    assert "Hello world." in out_file.read_text(encoding="utf-8")

    # Verify umask-respecting mode on normal write (not 0o600 when umask allows group/other read)
    out2 = tmp_path / "out2.md"
    with patch("diarscribe.cli.run_pipeline", return_value=_fake_result()):
        rc2 = main([str(src), "-o", str(out2), "--quiet"])
    assert rc2 == 0
    u = os.umask(0)
    os.umask(u)
    assert stat.S_IMODE(out2.stat().st_mode) == (0o666 & ~u)


def test_audio_tiny_start_avoids_scientific_notation(tmp_path):
    src = tmp_path / "tone.wav"
    dst = tmp_path / "tiny_start.wav"
    _write_sine_wav(src, seconds=0.5, rate=16000)
    convert_to_wav16k(str(src), str(dst), start=0.00001)
    assert 0.45 <= probe_duration(str(dst)) <= 0.55


def test_empty_transcript_formatters():
    empty = TranscriptResult(meta={"duration": 1.0}, speakers=[], turns=[], segments=[], words=[])
    assert format_markdown(empty) == ""
    assert format_text(empty) == ""
    assert json.loads(format_json(empty))["turns"] == []


# --- ISC-19: --mic pre-flight validation --------------------------------------------------------


def _mk_inputs(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "system.wav"
    src.write_bytes(b"REMOTE_AUDIO")
    mic = tmp_path / "microphone.wav"
    mic.write_bytes(b"MIC_AUDIO")
    return src, mic


def test_cli_missing_mic_exits_1_before_output_checks(tmp_path, capsys):
    src, _ = _mk_inputs(tmp_path)
    existing = tmp_path / "out.md"
    existing.write_text("KEEP", encoding="utf-8")
    with patch("diarscribe.cli.run_pipeline") as mock_pipe:
        rc = main([str(src), "--mic", str(tmp_path / "nope.wav"), "-o", str(existing)])
    assert rc == 1  # not 5 (existing -o) -> mic check happens first
    mock_pipe.assert_not_called()
    assert "mic file not found" in capsys.readouterr().err.lower()


def test_cli_output_aliasing_mic_exits_2_even_with_overwrite(tmp_path, capsys):
    src, mic = _mk_inputs(tmp_path)
    sym = tmp_path / "mic_symlink.wav"
    sym.symlink_to(mic)
    hard = tmp_path / "mic_hardlink.wav"
    os.link(mic, hard)
    for target in (mic, sym, hard):
        with patch("diarscribe.cli.run_pipeline") as mock_pipe:
            rc = main([str(src), "--mic", str(mic), "-o", str(target), "--overwrite"])
        assert rc == 2, target
        mock_pipe.assert_not_called()
        assert mic.read_bytes() == b"MIC_AUDIO"
        assert "refusing to overwrite --mic" in capsys.readouterr().err.lower()


def test_cli_mic_aliasing_input_exits_2(tmp_path, capsys):
    src, _ = _mk_inputs(tmp_path)
    sym = tmp_path / "input_symlink.wav"
    sym.symlink_to(src)
    for alias in (src, sym):
        with patch("diarscribe.cli.run_pipeline") as mock_pipe:
            assert main([str(src), "--mic", str(alias)]) == 2
        mock_pipe.assert_not_called()
        assert "--mic must differ from input" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("label", ["", "   ", "\t"])
def test_cli_empty_mic_label_exits_2(tmp_path, label, capsys):
    src, mic = _mk_inputs(tmp_path)
    with patch("diarscribe.cli.run_pipeline") as mock_pipe:
        assert main([str(src), "--mic", str(mic), "--mic-label", label]) == 2
    mock_pipe.assert_not_called()
    assert "--mic-label" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra", [["--mic-label", "Me"], ["--echo-filter", "report"], ["--echo-filter", "off"]]
)
def test_cli_mic_options_without_mic_exit_2(tmp_path, extra, capsys):
    src, _ = _mk_inputs(tmp_path)
    with patch("diarscribe.cli.run_pipeline") as mock_pipe:
        assert main([str(src), *extra]) == 2
    mock_pipe.assert_not_called()
    assert "requires --mic" in capsys.readouterr().err


def test_cli_invalid_echo_filter_choice_exits_2(tmp_path):
    src, mic = _mk_inputs(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main([str(src), "--mic", str(mic), "--echo-filter", "maybe"])
    assert exc.value.code == 2


def test_cli_mic_defaults_and_explicit_values_reach_pipeline(tmp_path):
    src, mic = _mk_inputs(tmp_path)
    with patch("diarscribe.cli.run_pipeline", return_value=_fake_result()) as mock_pipe:
        assert main([str(src), "--mic", str(mic), "-q"]) == 0
    cfg = mock_pipe.call_args.args[1]
    assert (cfg.mic_path, cfg.mic_label, cfg.echo_filter) == (str(mic), "Mic", "drop")

    with patch("diarscribe.cli.run_pipeline", return_value=_fake_result()) as mock_pipe:
        rc = main([str(src), "--mic", str(mic), "--mic-label", "Christian", "--echo-filter", "report", "-q"])
    assert rc == 0
    cfg = mock_pipe.call_args.args[1]
    assert (cfg.mic_label, cfg.echo_filter) == ("Christian", "report")

    with patch("diarscribe.cli.run_pipeline", return_value=_fake_result()) as mock_pipe:
        assert main([str(src), "-q"]) == 0
    cfg = mock_pipe.call_args.args[1]
    assert cfg.mic_path is None


def test_cli_mic_only_past_eof_exits_0_remote_past_eof_exits_4(tmp_path, capsys):
    remote = tmp_path / "remote.wav"
    mic = tmp_path / "mic.wav"
    _write_sine_wav(remote, seconds=3.0, rate=16000)
    _write_sine_wav(mic, seconds=0.5, rate=16000)

    def fake_multi(wav_paths, *_a):
        return [[("hallo", 0.1, 0.3)] for _ in wav_paths], 0.1

    def fake_dia(*_a):
        import numpy as np

        return [{"s": 0.0, "e": 3.0, "spk": 0}], np.zeros((300, 1)), 0.01, 0.1

    with (
        patch("diarscribe.pipeline._run_asr_multi", side_effect=fake_multi),
        patch("diarscribe.pipeline._run_diarization", side_effect=fake_dia),
    ):
        out = tmp_path / "out.json"
        rc = main([str(remote), "--mic", str(mic), "--start", "1", "--end", "2", "-o", str(out), "-q"])
        assert rc == 0
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["speakers"][-1] == {"id": 2, "name": "Mic", "track": "mic"}
        assert data["meta"]["echo"]["mic_words"] == 0
        assert "warning" in capsys.readouterr().err.lower()

        rc = main([str(remote), "--mic", str(mic), "--start", "10", "--end", "12", "-q"])
        assert rc == 4
