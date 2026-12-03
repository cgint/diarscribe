"""Local speaker-attributed speech-to-text (Parakeet Ultra + Nemotron-3-Diarization on MLX)."""

from importlib.metadata import PackageNotFoundError, version

from diarscribe.core import Speaker, TranscriptResult, Turn, Word

try:
    __version__ = version("diarscribe")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["Speaker", "TranscriptResult", "Turn", "Word", "__version__"]
