"""Utilities for exporting audio analysis results."""

from pathlib import Path

from speech_analyzer.processing.schemas import AudioAnalysisResult


def save_result(
    result: AudioAnalysisResult,
    output_path: str | Path,
) -> None:
    """Save an audio analysis result as a JSON file.

    Args:
        result: Audio analysis result.
        output_path: Destination path for the JSON file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
