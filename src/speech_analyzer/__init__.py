"""Speech Analyzer library."""

from speech_analyzer.processing.analysis import analyze_audio, analyze_file
from speech_analyzer.processing.schemas import AudioAnalysisResult

__version__ = "0.1.0"

__all__ = [
    "AudioAnalysisResult",
    "analyze_audio",
    "analyze_file",
]
