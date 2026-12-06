"""Functions for extracting pitch and formant features from audio."""

import librosa
import numpy as np
import parselmouth

from speech_analyzer.processing.models import ProcessedAudio


def extract_f0(audio: ProcessedAudio) -> dict[str, float | None]:
    """Extract fundamental frequency statistics from audio.

    Args:
        audio: Preprocessed audio containing mono samples and sample rate.

    Returns:
        A dictionary containing mean, median, and standard deviation of F0.
        Values are None if no voiced frames are detected.
    """
    f0, voiced_flag, _ = librosa.pyin(
        audio.samples.astype(np.float32),
        sr=audio.sample_rate,
        fmin=60,
        fmax=500,
        frame_length=2048,
        hop_length=256,
    )

    voiced_f0 = f0[voiced_flag & np.isfinite(f0)]

    if voiced_f0.size == 0:
        return {
            "f0_mean": None,
            "f0_median": None,
            "f0_std": None,
        }

    return {
        "f0_mean": float(np.mean(voiced_f0)),
        "f0_median": float(np.median(voiced_f0)),
        "f0_std": float(np.std(voiced_f0)),
    }


def extract_formants(audio: ProcessedAudio) -> dict[str, float | None]:
    """Extract the first two formants using Praat's Burg method.

    Args:
        audio: Preprocessed audio containing mono samples and sample rate.

    Returns:
        A dictionary containing mean F1 and F2 frequencies in Hz.
        Values are None if valid formant measurements are unavailable.
    """
    sound = parselmouth.Sound(
        audio.samples,
        sampling_frequency=audio.sample_rate,
    )

    formants = sound.to_formant_burg(
        time_step=0.01,
        max_number_of_formants=5,
        maximum_formant=5500,
        window_length=0.025,
        pre_emphasis_from=50,
    )

    pitch = sound.to_pitch_ac(
        time_step=0.01,
        pitch_floor=60,
        pitch_ceiling=500,
    )

    f1_values = []
    f2_values = []

    for time in formants.ts():
        pitch_value = pitch.get_value_at_time(time)

        if not np.isfinite(pitch_value) or pitch_value <= 0:
            continue

        f1 = formants.get_value_at_time(1, time)
        f2 = formants.get_value_at_time(2, time)

        if np.isfinite(f1) and 150 <= f1 <= 1200:
            f1_values.append(f1)

        if np.isfinite(f2) and 500 <= f2 <= 3500:
            f2_values.append(f2)

    return {
        "f1_mean": float(np.mean(f1_values)) if f1_values else None,
        "f2_mean": float(np.mean(f2_values)) if f2_values else None,
    }


def extract_prosody(audio: ProcessedAudio) -> dict[str, float | None]:
    """Extract fundamental frequency and formant features.

    Args:
        audio: Preprocessed audio containing mono samples and sample rate.

    Returns:
        A dictionary combining F0 statistics and mean F1 and F2 values.
    """
    return {
        **extract_f0(audio),
        **extract_formants(audio),
    }
