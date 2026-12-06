"""FastAPI application for audio analysis."""

import logging

from fastapi import FastAPI, Form, HTTPException, UploadFile

from speech_analyzer.processing.analysis import analyze_audio
from speech_analyzer.processing.constants import MAX_FILE_SIZE
from speech_analyzer.processing.schemas import AudioAnalysisResult

logger = logging.getLogger("uvicorn.error").getChild(__name__)

app = FastAPI(
    title="Speech Analyzer",
    description="REST API for automated extraction and analysis of acoustic speech features.",
    version="0.1.0",
)


@app.get("/", tags=["General"])
async def root() -> dict[str, str]:
    """Return basic information about the application."""
    return {
        "name": "Speech Analyzer",
        "version": "0.1.0",
        "description": "API for acoustic speech analysis",
        "documentation": "/docs",
    }


@app.get("/health", tags=["General"])
async def health_check() -> dict[str, str]:
    """Check whether the API is running."""
    return {"status": "ok"}


@app.get("/ping", tags=["General"])
async def ping() -> dict[str, str]:
    """Check whether the API responds to requests."""
    return {"message": "pong"}


@app.post(
    "/analyze",
    tags=["Analysis"],
    response_model=AudioAnalysisResult,
)
def analyze(
    file: UploadFile,
    transcript: str | None = Form(default=None),
) -> AudioAnalysisResult:
    """Analyze an uploaded WAV file.

    Args:
        file: Uploaded WAV audio file.
        transcript: Optional reference transcript.

    Returns:
        Structured audio analysis result.

    Raises:
        HTTPException: If the file is too large, invalid, or analysis fails.
    """
    data = file.file.read(MAX_FILE_SIZE + 1)

    if len(data) > MAX_FILE_SIZE:
        logger.warning("Rejected oversized WAV upload")
        raise HTTPException(status_code=413, detail="WAV exceeds 25 MiB.")

    try:
        result = analyze_audio(data, transcript)
    except ValueError as error:
        logger.warning("Rejected invalid WAV upload: %s", error)
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception("Audio analysis failed")
        raise HTTPException(
            status_code=500,
            detail="Unable to analyze audio.",
        ) from error

    logger.info("WAV analysis completed")
    return result
