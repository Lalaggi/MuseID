"""FastAPI smoke tests (no model inference required)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from museid import web
from museid.analysis import AnalysisError

client = TestClient(web.app)


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_index_and_static_assets() -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert "MuseID" in index.text

    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_models_endpoint() -> None:
    response = client.get("/api/models")
    assert response.status_code == 200
    payload = response.json()
    assert "models" in payload
    assert "ready" in payload
    assert len(payload["models"]) > 0


def test_rejects_unsupported_upload() -> None:
    response = client.post(
        "/api/analyze",
        files={"file": ("notes.txt", b"definitely not audio", "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_reports_analysis_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AnalysisError("This file contains no usable audio.")

    monkeypatch.setattr(web._analyzer, "analyze", boom)
    response = client.post(
        "/api/analyze",
        files={"file": ("broken.wav", b"RIFFxxxx", "audio/wav")},
    )
    assert response.status_code == 400
    assert "no usable audio" in response.json()["detail"]


def test_upload_preserves_original_display_name(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeResult:
        def model_dump(self, mode: str = "json") -> dict:
            return {"file": captured}

    def fake_analyze(path: Path, *, source_name: str | None = None, **kwargs: object):
        captured["temp_exists"] = Path(path).exists()
        captured["name"] = source_name
        return FakeResult()

    monkeypatch.setattr(web._analyzer, "analyze", fake_analyze)
    response = client.post(
        "/api/analyze",
        files={"file": ("Artist - Track.flac", b"fLaCxxxx", "audio/flac")},
    )
    assert response.status_code == 200
    assert captured["temp_exists"] is True
    assert captured["name"] == "Artist - Track.flac"
    assert response.json()["file"]["name"] == "Artist - Track.flac"


def test_upload_strips_directories_from_display_name(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeResult:
        def model_dump(self, mode: str = "json") -> dict:
            return {"file": captured}

    def fake_analyze(path: Path, *, source_name: str | None = None, **kwargs: object):
        captured["name"] = source_name
        return FakeResult()

    monkeypatch.setattr(web._analyzer, "analyze", fake_analyze)
    response = client.post(
        "/api/analyze",
        files={"file": ("../../evil/song.mp3", b"ID3xxxx", "audio/mpeg")},
    )
    assert response.status_code == 200
    assert captured["name"] == "song.mp3"
