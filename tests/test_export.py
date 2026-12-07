"""Tests for exporting audio analysis results."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from speech_analyzer import analyze_audio, analyze_file
from speech_analyzer.processing.export import save_result


def create_wav_bytes() -> bytes:
    """Create a one-second WAV file for testing."""
    sample_rate = 16_000
    time = np.arange(sample_rate) / sample_rate
    samples = np.sin(2 * np.pi * 440 * time).astype(np.float32)

    buffer = BytesIO()
    sf.write(
        buffer,
        samples,
        sample_rate,
        format="WAV",
        subtype="PCM_16",
    )

    return buffer.getvalue()


def read_json(path: Path) -> dict:
    """Read a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def test_save_result(tmp_path: Path) -> None:
    """Test saving an analysis result as JSON."""
    result = analyze_audio(create_wav_bytes())
    output_path = tmp_path / "nested" / "analysis.json"

    save_result(result, output_path)

    assert output_path.exists()
    assert read_json(output_path) == result.model_dump(mode="json")


def test_analyze_audio_saves_json(tmp_path: Path) -> None:
    """Test JSON export through analyze_audio."""
    output_path = tmp_path / "analysis_audio.json"

    result = analyze_audio(
        create_wav_bytes(),
        output_path=output_path,
    )

    assert output_path.exists()
    assert read_json(output_path) == result.model_dump(mode="json")


def test_analyze_file_saves_json(tmp_path: Path) -> None:
    """Test JSON export through analyze_file."""
    audio_path = tmp_path / "sample.wav"
    output_path = tmp_path / "analysis_file.json"

    audio_path.write_bytes(create_wav_bytes())

    result = analyze_file(
        audio_path,
        output_path=output_path,
    )

    assert output_path.exists()
    assert read_json(output_path) == result.model_dump(mode="json")
