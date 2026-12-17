"""Tests for the FastAPI application endpoints."""

from io import BytesIO

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from speech_analyzer.main import app

client = TestClient(app)


@pytest.mark.parametrize(
    ("tone_frames", "silence_frames", "rms", "pause_count", "pause_seconds"),
    [
        (8000, 8000, 0.5 / np.sqrt(2), 1, 0.5),
        (4800, 3200, 0.5 * np.sqrt(0.6), 1, 0.2),
        (5120, 2880, 0.4, 0, 0.0),
    ],
)
def test_analyze_wav(tone_frames, silence_frames, rms, pause_count, pause_seconds):
    """Test audio analysis for WAV files with different signal characteristics."""
    samples = np.concatenate((np.full(tone_frames, 0.5), np.zeros(silence_frames)))
    buffer = BytesIO()
    sf.write(buffer, samples, 16_000, format="WAV", subtype="PCM_16")

    response = client.post(
        "/analyze",
        files={"file": ("sample.wav", buffer.getvalue())},
    )

    assert response.status_code == 200

    result = response.json()

    # Basic audio features
    assert result["audio"]["duration_seconds"] == pytest.approx(
        (tone_frames + silence_frames) / 16_000
    )
    assert result["signal"]["rms"] == pytest.approx(rms)
    assert result["signal"]["pause_count"] == pause_count
    assert result["signal"]["pause_seconds"] == pytest.approx(pause_seconds)

    # MFCC features
    mfcc = result["spectral"]["mfcc"]

    for key in ("mfcc_1_mean", "mfcc_2_mean", "mfcc_3_mean"):
        assert key in mfcc
        assert isinstance(mfcc[key], (int, float))

    # Prosodic features
    pitch = result["prosody"]["pitch"]

    for key in ("f0_mean", "f0_median", "f0_std"):
        assert key in pitch

    # Formant features
    formants = result["prosody"]["formants"]

    for key in ("f1_mean", "f2_mean"):
        assert key in formants

    # Speech rate without transcript
    assert result["speech"]["word_count"] is None
    assert result["speech"]["speech_rate_wpm"] is None
    assert result["speech"]["articulation_rate_wpm"] is None


def test_analyze_invalid_wav():
    """Test that invalid WAV data is rejected."""
    response = client.post(
        "/analyze",
        files={"file": ("bad.wav", b"invalid audio")},
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Unable to read the audio file."


def test_analyze_oversized_wav(monkeypatch):
    """Test that audio files exceeding the size limit are rejected."""
    monkeypatch.setattr("speech_analyzer.main.MAX_FILE_SIZE", 4)

    response = client.post(
        "/analyze",
        files={"file": ("big.wav", b"12345")},
    )

    assert response.status_code == 413


def test_health():
    """Test the API health check endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_wav_with_transcript():
    """Test speech rate calculation when a transcript is provided."""
    samples = np.full(16_000, 0.5)
    buffer = BytesIO()
    sf.write(buffer, samples, 16_000, format="WAV", subtype="PCM_16")

    transcript = "Hello world"

    response = client.post(
        "/analyze",
        files={"file": ("sample.wav", buffer.getvalue())},
        data={"transcript": transcript},
    )

    assert response.status_code == 200

    speech = response.json()["speech"]

    assert speech["word_count"] == 2
    assert speech["speech_rate_wpm"] == pytest.approx(120.0)
    assert speech["articulation_rate_wpm"] is not None
