"""Functions for calculating speech and articulation rates."""

import re


def extract_speech_rate(
    transcript: str,
    duration_seconds: float,
    pause_seconds: float,
) -> dict[str, float | int | None]:
    """Calculate speech and articulation rates in words per minute.

    Args:
        transcript: Text transcription of the audio.
        duration_seconds: Total audio duration in seconds.
        pause_seconds: Total duration of detected pauses in seconds.

    Returns:
        A dictionary containing the word count, speech rate, and articulation
        rate. Rate values are None if they cannot be calculated.
    """
    words = re.findall(r"\b[\w'-]+\b", transcript, flags=re.UNICODE)
    word_count = len(words)

    if word_count == 0 or duration_seconds <= 0:
        return {
            "word_count": word_count,
            "speech_rate_wpm": None,
            "articulation_rate_wpm": None,
        }

    speech_rate = word_count / duration_seconds * 60

    speaking_duration = duration_seconds - pause_seconds

    articulation_rate = word_count / speaking_duration * 60 if speaking_duration > 0 else None

    return {
        "word_count": word_count,
        "speech_rate_wpm": float(speech_rate),
        "articulation_rate_wpm": (
            float(articulation_rate) if articulation_rate is not None else None
        ),
    }
