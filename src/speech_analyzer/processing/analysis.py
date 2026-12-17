"""Audio analysis pipeline combining preprocessing and feature extraction."""

from pathlib import Path

from speech_analyzer.processing.audio_loader import load_audio
from speech_analyzer.processing.export import save_result
from speech_analyzer.processing.features import measure_audio
from speech_analyzer.processing.preprocessing import preprocess_audio
from speech_analyzer.processing.prosody import extract_prosody
from speech_analyzer.processing.schemas import (
    AudioAnalysisResult,
    AudioMetadata,
    FormantFeatures,
    MFCCFeatures,
    PitchFeatures,
    ProsodyFeatures,
    SignalFeatures,
    SpectralFeatures,
    SpeechFeatures,
)
from speech_analyzer.processing.spectral_features import extract_mfcc
from speech_analyzer.processing.speech_rate import extract_speech_rate


def analyze_audio(
    file_bytes: bytes,
    transcript: str | None = None,
    output_path: str | Path | None = None,
) -> AudioAnalysisResult:
    """Analyze audio and return structured acoustic features.

    Args:
        file_bytes: Contents of the WAV file.
        transcript: Optional reference transcript.
        output_path: Optional path for saving the JSON result.

    Returns:
        Structured audio analysis result.
    """
    audio = load_audio(file_bytes)
    processed_audio = preprocess_audio(audio)

    basic_features = measure_audio(audio)
    mfcc_features = extract_mfcc(processed_audio)
    prosody_features = extract_prosody(processed_audio)

    if transcript is not None:
        speech_features = extract_speech_rate(
            transcript=transcript,
            duration_seconds=basic_features.duration_seconds,
            pause_seconds=basic_features.pause_seconds,
        )
    else:
        speech_features = {
            "word_count": None,
            "speech_rate_wpm": None,
            "articulation_rate_wpm": None,
        }

    result = AudioAnalysisResult(
        audio=AudioMetadata(
            duration_seconds=basic_features.duration_seconds,
        ),
        signal=SignalFeatures(
            rms=basic_features.rms,
            pause_count=basic_features.pause_count,
            pause_seconds=basic_features.pause_seconds,
        ),
        spectral=SpectralFeatures(
            mfcc=MFCCFeatures(**mfcc_features),
        ),
        prosody=ProsodyFeatures(
            pitch=PitchFeatures(
                f0_mean=prosody_features["f0_mean"],
                f0_median=prosody_features["f0_median"],
                f0_std=prosody_features["f0_std"],
            ),
            formants=FormantFeatures(
                f1_mean=prosody_features["f1_mean"],
                f2_mean=prosody_features["f2_mean"],
            ),
        ),
        speech=SpeechFeatures(**speech_features),
    )

    if output_path is not None:
        save_result(result, output_path)

    return result


def analyze_file(
    file_path: str | Path,
    transcript: str | None = None,
    output_path: str | Path | None = None,
) -> AudioAnalysisResult:
    """Analyze a WAV file from a filesystem path.

    Args:
        file_path: Path to the WAV file.
        transcript: Optional reference transcript.
        output_path: Optional path for saving the JSON result.

    Returns:
        Structured audio analysis result.

    Raises:
        ValueError: If the file cannot be read or is invalid.
    """
    try:
        file_bytes = Path(file_path).read_bytes()
    except OSError as error:
        raise ValueError(f"Unable to read audio file: {file_path}") from error

    return analyze_audio(
        file_bytes,
        transcript=transcript,
        output_path=output_path,
    )
