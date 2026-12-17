"""Data models used throughout the audio processing pipeline."""

from dataclasses import dataclass

import numpy as np


@dataclass
class AudioData:
    """Represent audio data loaded from an input file.

    Attributes:
        samples: Audio samples arranged by sample and channel.
        sample_rate: Original audio sampling rate in Hz.
        channels: Number of audio channels.
        duration: Audio duration in seconds.
        subtype: WAV audio encoding subtype.
    """

    samples: np.ndarray
    sample_rate: int
    channels: int
    duration: float
    subtype: str


@dataclass
class ProcessedAudio:
    """Represent audio after preprocessing.

    Attributes:
        samples: Mono audio samples.
        sample_rate: Sampling rate of the processed audio in Hz.
    """

    samples: np.ndarray
    sample_rate: int


@dataclass
class SpeechTempo:
    """Store speech tempo measurements.

    Attributes:
        speech_rate_wpm: Speech rate in words per minute.
        articulation_rate_wpm: Articulation rate in words per minute.
    """

    speech_rate_wpm: float
    articulation_rate_wpm: float


@dataclass
class AudioFeatures:
    """Store basic acoustic features extracted from audio.

    Attributes:
        duration_seconds: Duration of the audio in seconds.
        rms: Root mean square amplitude.
        pause_count: Number of detected pauses.
        pause_seconds: Total duration of detected pauses in seconds.
    """

    duration_seconds: float
    rms: float
    pause_count: int
    pause_seconds: float

    mfcc_1_mean: float
    mfcc_2_mean: float
    mfcc_3_mean: float

    f0_mean: float
    f0_median: float
    f0_std: float

    f1_mean: float
    f2_mean: float

    speech_rate_wpm: float
    articulation_rate_wpm: float
