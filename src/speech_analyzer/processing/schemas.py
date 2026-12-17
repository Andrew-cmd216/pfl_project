"""Pydantic schemas for audio analysis results."""

from pydantic import BaseModel


class AudioMetadata(BaseModel):
    """Metadata describing the analyzed audio."""

    duration_seconds: float


class SignalFeatures(BaseModel):
    """Amplitude and silence-related features."""

    rms: float
    pause_count: int
    pause_seconds: float


class MFCCFeatures(BaseModel):
    """Mel-frequency cepstral coefficients."""

    mfcc_1_mean: float
    mfcc_2_mean: float
    mfcc_3_mean: float


class SpectralFeatures(BaseModel):
    """Spectral characteristics of the audio."""

    mfcc: MFCCFeatures


class PitchFeatures(BaseModel):
    """Fundamental frequency statistics."""

    f0_mean: float | None
    f0_median: float | None
    f0_std: float | None


class FormantFeatures(BaseModel):
    """Formant frequency statistics."""

    f1_mean: float | None
    f2_mean: float | None


class ProsodyFeatures(BaseModel):
    """Pitch and formant characteristics."""

    pitch: PitchFeatures
    formants: FormantFeatures


class SpeechFeatures(BaseModel):
    """Speech tempo measurements."""

    word_count: int | None
    speech_rate_wpm: float | None
    articulation_rate_wpm: float | None


class AudioAnalysisResult(BaseModel):
    """Complete result of audio analysis."""

    audio: AudioMetadata
    signal: SignalFeatures
    spectral: SpectralFeatures
    prosody: ProsodyFeatures
    speech: SpeechFeatures
