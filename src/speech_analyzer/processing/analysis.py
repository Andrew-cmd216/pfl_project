"""Audio analysis pipeline combining preprocessing and feature extraction."""

from dataclasses import asdict

from speech_analyzer.processing.audio_loader import load_audio
from speech_analyzer.processing.features import measure_audio
from speech_analyzer.processing.preprocessing import preprocess_audio
from speech_analyzer.processing.prosody import extract_prosody
from speech_analyzer.processing.spectral_features import extract_mfcc
from speech_analyzer.processing.speech_rate import extract_speech_rate


def analyze_audio(
    file_bytes: bytes,
    transcript: str | None = None,
) -> dict:
    """Analyze audio and return all extracted acoustic features."""
    audio = load_audio(file_bytes)
    processed_audio = preprocess_audio(audio)

    basic_features = measure_audio(audio)
    mfcc_features = extract_mfcc(processed_audio)
    prosody_features = extract_prosody(processed_audio)

    result = {
        **asdict(basic_features),
        **mfcc_features,
        **prosody_features,
    }

    if transcript is not None:
        result.update(
            extract_speech_rate(
                transcript=transcript,
                duration_seconds=basic_features.duration_seconds,
                pause_seconds=basic_features.pause_seconds,
            )
        )
    else:
        result.update(
            {
                "word_count": None,
                "speech_rate_wpm": None,
                "articulation_rate_wpm": None,
            }
        )

    return result
