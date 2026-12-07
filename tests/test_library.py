"""Tests for the public Python library interface."""

from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from speech_analyzer import AudioAnalysisResult, analyze_audio, analyze_file


def create_wav_bytes() -> bytes:
    """Create a short WAV file for testing."""
    samples = np.full(16_000, 0.5, dtype=np.float32)
    buffer = BytesIO()
    sf.write(buffer, samples, 16_000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_analyze_audio():
    """Test analysis using WAV bytes."""
    result = analyze_audio(create_wav_bytes())

    assert isinstance(result, AudioAnalysisResult)
    assert result.audio.duration_seconds == 1.0


def test_analyze_file(tmp_path: Path):
    """Test analysis using a filesystem path."""
    file_path = tmp_path / "sample.wav"
    file_path.write_bytes(create_wav_bytes())

    result = analyze_file(file_path)

    assert isinstance(result, AudioAnalysisResult)
    assert result.audio.duration_seconds == 1.0


def test_analyze_file_with_string_path(tmp_path: Path):
    """Test analysis using a string filesystem path."""
    file_path = tmp_path / "sample.wav"
    file_path.write_bytes(create_wav_bytes())

    result = analyze_file(str(file_path))

    assert isinstance(result, AudioAnalysisResult)
    assert result.audio.duration_seconds == 1.0
