"""Utilities for loading and validating WAV audio files."""

from io import BytesIO

import numpy as np
import soundfile as sf

from speech_analyzer.processing.constants import (
    MAX_DURATION,
    MAX_FILE_SIZE,
    MAX_SAMPLE_RATE,
    MIN_DURATION,
    MIN_SAMPLE_RATE,
    SUPPORTED_SUBTYPES,
)
from speech_analyzer.processing.models import AudioData


def _validate_audio_info(audio_info: sf._SoundFileInfo) -> None:
    """Validate WAV audio metadata.

    Args:
        audio_info: Metadata returned by soundfile.info().

    Raises:
        ValueError: If the audio format, encoding, channels, sample rate,
            or duration is not supported.
    """
    if audio_info.format != "WAV":
        raise ValueError("Only WAV files are supported.")

    if audio_info.subtype not in SUPPORTED_SUBTYPES:
        raise ValueError("Unsupported audio encoding.")

    if audio_info.channels not in (1, 2):
        raise ValueError("Only mono and stereo audio are supported.")

    if not MIN_SAMPLE_RATE <= audio_info.samplerate <= MAX_SAMPLE_RATE:
        raise ValueError("Sample rate must be between 16 kHz and 48 kHz.")

    if not MIN_DURATION <= audio_info.duration <= MAX_DURATION:
        raise ValueError("Audio duration must be between 0.5 and 120 seconds.")


def load_audio(file_bytes: bytes) -> AudioData:
    """Load and validate a WAV audio file.

    Args:
        file_bytes: Contents of the WAV file as bytes.

    Returns:
        AudioData containing audio samples and basic metadata.

    Raises:
        ValueError: If the file is empty, exceeds the size limit, has an
            unsupported format, contains invalid samples, or cannot be read.
    """
    if not file_bytes:
        raise ValueError("Audio file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("Audio file exceeds the maximum size of 25 MB.")

    try:
        audio_info = sf.info(BytesIO(file_bytes))
        _validate_audio_info(audio_info)

        samples, sample_rate = sf.read(
            BytesIO(file_bytes),
            dtype="float32",
            always_2d=True,
        )

    except (RuntimeError, OSError) as error:
        raise ValueError("Unable to read the audio file.") from error

    if samples.size == 0:
        raise ValueError("Audio file contains no samples.")

    if not np.isfinite(samples).all():
        raise ValueError("Audio contains invalid numerical values.")

    return AudioData(
        samples=samples,
        sample_rate=sample_rate,
        channels=audio_info.channels,
        duration=audio_info.duration,
        subtype=audio_info.subtype,
    )
