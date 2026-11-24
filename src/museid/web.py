"""Local FastAPI web UI for MuseID."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .analysis import AnalysisError, MusicAnalyzer
from .config import APP_NAME, MAX_UPLOAD_BYTES, VERSION
from .models import models_status

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_SUFFIXES = {
    ".aac",
    ".aif",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".wav",
    ".webm",
    ".wma",
}

app = FastAPI(
    title=f"{APP_NAME} API",
    version=VERSION,
    description="Local music key, genre, tempo and time-signature analysis.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_analyzer = MusicAnalyzer()


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "app": APP_NAME, "version": VERSION}


@app.get("/api/models")
async def model_status() -> dict:
    return {"models": models_status(), "ready": all(item["ready"] for item in models_status())}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file was uploaded.")
    # Keep the client-facing name for display, but never use it as a filesystem path.
    source_name = Path(file.filename).name
    content_type = (file.content_type or "").lower()
    suffix = Path(source_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES and not content_type.startswith("audio/"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload an audio file such as MP3, WAV, FLAC, OGG or M4A.",
        )
    if suffix not in ALLOWED_SUFFIXES:
        suffix = ".audio"

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="museid_", suffix=suffix, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            total = 0
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                    )
                handle.write(chunk)
        result = await run_in_threadpool(
            _analyzer.analyze, temporary_path, source_name=source_name
        )
        return result.model_dump(mode="json")
    except AnalysisError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        log.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
    finally:
        await file.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
