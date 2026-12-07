"""Audio preprocessing utilities for channel conversion and resampling."""

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from speech_analyzer.processing.constants import TARGET_SAMPLE_RATE
from speech_analyzer.processing.models import AudioData, ProcessedAudio


def convert_to_mono(samples: np.ndarray) -> np.ndarray:
    """Convert mono or stereo audio samples to mono.

    Args:
        samples: Two-dimensional array of audio samples.

    Returns:
        One-dimensional array containing mono audio samples.

    Raises:
        ValueError: If the input is not a two-dimensional array or has an
            unsupported number of channels.
    """
    if samples.ndim != 2:
        raise ValueError("Audio samples must be a 2D array.")

    if samples.shape[1] == 1:
        return samples[:, 0]

    if samples.shape[1] == 2:
        return np.mean(samples, axis=1)

    raise ValueError("Only mono and stereo audio are supported.")


def resample_audio(
    samples: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample an audio signal to the target sampling rate.

    Args:
        samples: One-dimensional array of audio samples.
        original_sample_rate: Original sampling rate in Hz.
        target_sample_rate: Desired sampling rate in Hz.

    Returns:
        Resampled audio signal as a NumPy array.

    Raises:
        ValueError: If either sampling rate is not positive.
    """
    if original_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive.")

    if original_sample_rate == target_sample_rate:
        return samples

    divisor = gcd(original_sample_rate, target_sample_rate)

    up = target_sample_rate // divisor
    down = original_sample_rate // divisor

    return resample_poly(samples, up, down).astype(np.float32)


def preprocess_audio(
    audio: AudioData,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> ProcessedAudio:
    """Convert audio to mono and resample it.

    Args:
        audio: Audio data loaded from the input file.
        target_sample_rate: Desired sampling rate in Hz.

    Returns:
        Processed audio containing mono samples at the target sampling rate.
    """
    mono_samples = convert_to_mono(audio.samples)

    processed_samples = resample_audio(
        mono_samples,
        original_sample_rate=audio.sample_rate,
        target_sample_rate=target_sample_rate,
    )

    return ProcessedAudio(
        samples=processed_samples,
        sample_rate=target_sample_rate,
    )
