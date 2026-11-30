import logging
from dataclasses import asdict

from fastapi import FastAPI, Form, HTTPException, UploadFile

from speech_analyzer.processing.audio_loader import load_audio
from speech_analyzer.processing.constants import MAX_FILE_SIZE
from speech_analyzer.processing.features import measure_audio
from speech_analyzer.processing.preprocessing import preprocess_audio
from speech_analyzer.processing.prosody import extract_prosody
from speech_analyzer.processing.spectral_features import extract_mfcc
from speech_analyzer.processing.speech_rate import extract_speech_rate

logger = logging.getLogger("uvicorn.error").getChild(__name__)

app = FastAPI(
    title="Speech Analyzer",
    description=("REST API for automated extraction and analysis of acoustic speech features."),
    version="0.1.0",
)


@app.get("/", tags=["General"])
async def root() -> dict[str, str]:
    return {
        "name": "Speech Analyzer",
        "version": "0.1.0",
        "description": "API for acoustic speech analysis",
        "documentation": "/docs",
    }


@app.get("/health", tags=["General"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", tags=["Analysis"])
def analyze(
    file: UploadFile,
    transcript: str | None = Form(default=None),
) -> dict:
    """Validate a WAV upload and extract acoustic speech features."""

    data = file.file.read(MAX_FILE_SIZE + 1)

    if len(data) > MAX_FILE_SIZE:
        logger.warning("Rejected oversized WAV upload")
        raise HTTPException(
            status_code=413,
            detail="WAV exceeds 25 MiB.",
        )

    try:
        audio = load_audio(data)
    except ValueError as error:
        logger.warning("Rejected invalid WAV upload")
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    try:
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

    except Exception as error:
        logger.exception("Audio analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Unable to analyze audio.",
        ) from error

    logger.info("WAV analysis completed")
    return result
