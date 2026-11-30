from dataclasses import dataclass

import numpy as np


@dataclass
class AudioData:
    samples: np.ndarray
    sample_rate: int
    channels: int
    duration: float
    subtype: str


@dataclass
class ProcessedAudio:
    samples: np.ndarray
    sample_rate: int


@dataclass
class SpeechTempo:
    speech_rate_wpm: float
    articulation_rate_wpm: float


@dataclass
class AudioFeatures:
    # Basic features
    duration_seconds: float
    rms: float
    pause_count: int
    pause_seconds: float

    # MFCC
    mfcc_1_mean: float
    mfcc_2_mean: float
    mfcc_3_mean: float

    # Fundamental frequency
    f0_mean: float
    f0_median: float
    f0_std: float

    # Formants
    f1_mean: float
    f2_mean: float

    # Speech tempo
    speech_rate_wpm: float
    articulation_rate_wpm: float
