import librosa
import numpy as np

from speech_analyzer.processing.models import ProcessedAudio


def extract_mfcc(audio: ProcessedAudio) -> dict[str, float]:
    """Extract mean values of MFCC coefficients 1, 2, and 3."""

    mfcc = librosa.feature.mfcc(
        y=audio.samples.astype(np.float32),
        sr=audio.sample_rate,
        n_mfcc=4,
        n_fft=2048,
        hop_length=512,
    )

    return {f"mfcc_{index}_mean": float(np.mean(mfcc[index])) for index in range(1, 4)}
