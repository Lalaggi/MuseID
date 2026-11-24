"""Download and load the pretrained Essentia / TensorFlow music models."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

# TF is noisy at import time. museid/__init__.py sets this before we get here.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import essentia  # noqa: E402

essentia.log.infoActive = False
if hasattr(essentia.log, "warningActive"):
    essentia.log.warningActive = False

import essentia.standard as es  # noqa: E402

from .config import MODELS_DIR  # noqa: E402

log = logging.getLogger(__name__)

ESSENTIA_ROOT = "https://essentia.upf.edu/models"

# filename -> (bytes, sha256), pinned against the public Essentia model server.
REMOTE_FILES: dict[str, tuple[int, str]] = {
    "discogs-effnet-bs64-1.pb": (18366619, "3ed9af50d5367c0b9c795b294b00e7599e4943244f4cbd376869f3bfc87721b1"),
    "discogs-effnet-bs64-1.json": (14983, "a35003202384735c33154e20264267f9941705218a7b93202b655a1d408d4ff6"),
    "mtg_jamendo_genre-discogs-effnet-1.pb": (2803280, "a46f94fd85b03b403d6498a820e3ee652e05a24fc2a344d84545ac36224e698e"),
    "mtg_jamendo_genre-discogs-effnet-1.json": (4267, "b0ae89110ddbdba5ed3ad375910b1cffc738436fbb4138ac4c2801b48fc5ec59"),
    "genre_discogs400-discogs-effnet-1.pb": (2057977, "3885ba078a35249af94b8e5e4247689afac40deca4401a4bc888daf5a579c01c"),
    "genre_discogs400-discogs-effnet-1.json": (14951, "2d367319d9b782ffa10f69abf0e805b3ac4e10899025e5bdbaceda3919b243e0"),
    "mood_happy-discogs-effnet-1.pb": (514458, "de322aee7f4da29ecbd149c86e7964bd6fabe41ca85698a0be40a39d49e88633"),
    "mood_happy-discogs-effnet-1.json": (2350, "ed4601bc396b23367d29cf45aa327366cdfdbd3e2baeb7a3f7893237f1ffd9e6"),
    "mood_sad-discogs-effnet-1.pb": (514458, "4865cba49968b6ec295db3e8af6b4a7bb506b1a646628b9f07ee9910d52df82c"),
    "mood_sad-discogs-effnet-1.json": (2334, "7f2c00099ad8255af33e43ab77d1ac2c86a1dd9f46d3e5ea2a9a52246f5033d9"),
    "mood_relaxed-discogs-effnet-1.pb": (514458, "2c5aa6666b58fe80429a2dc677a135e9995922889b5a399af87d1c15f0ebb71d"),
    "mood_relaxed-discogs-effnet-1.json": (2364, "86c0fe1c2c6d49bf08537bc2d3a602204feaede011ed119c1fc6c36270f60e6a"),
    "mood_aggressive-discogs-effnet-1.pb": (514458, "7705284e3a67f23f04d3f2fd75e18a82c0e70db8875b7b6f7061f2432de80858"),
    "mood_aggressive-discogs-effnet-1.json": (2386, "81773e95d78db1b93283d73b2d06344d1ff79685b57d9428a40d47fdfcf537b8"),
    "mood_party-discogs-effnet-1.pb": (514458, "bbd773a27002978179dd6fc5ffb75b7c41e6a7e412b5c5254d51a025e5b9373e"),
    "mood_party-discogs-effnet-1.json": (2350, "a7f15c6e05db7c3e9226646a87162ebb9cc00aea8bdbbc910aedafa7f4a8fdfb"),
    "danceability-discogs-effnet-1.pb": (514458, "e1251f02cdc846445e2bc1fb3fe9963e32728c5c000e009188ae47c8963cb4c4"),
    "danceability-discogs-effnet-1.json": (1989, "589e61dc05f0d7935be4b5fa7ab4341e5dc7cfecc6898f83503558564790cd75"),
    "voice_instrumental-discogs-effnet-1.pb": (514458, "c8033548e17c292874265db62e82a051247768d10375a35a769e7bf695f16acf"),
    "voice_instrumental-discogs-effnet-1.json": (2013, "43ac2c3b055dfaed20f6232e0f10636c287f1c5a6e5bd02c5585860031964c8f"),
    "mood_acoustic-discogs-effnet-1.pb": (514458, "96a48d403f52fe9047214437fe396dd2f46699da765c911cd6dfbd456a20f733"),
    "mood_acoustic-discogs-effnet-1.json": (2380, "45f61055d1d87d5e7f8a413b06b57eca20c3af1a23cf8912e0d916422e5207e1"),
    "mood_electronic-discogs-effnet-1.pb": (514458, "74cb244069c3803d86e6ee7c2817ecac46e37ac2759c457fa2f20d2132a8cb8b"),
    "mood_electronic-discogs-effnet-1.json": (2394, "150c21220b7f383868b60e495163498dbabfc4f73d4d1804f525ef352f2897b9"),
    "mtg_jamendo_instrument-discogs-effnet-1.pb": (2706836, "2e8c3003c722e098da371b6a1f7ad0ce62fac0dcfc09c7c7997d430941196c2a"),
    "mtg_jamendo_instrument-discogs-effnet-1.json": (3382, "7d02204c6451b5615e2968ec6364bbae3b915c886e608f05f00d3a38dc5177c4"),
    "deeptemp-k16-3.pb": (1320120, "21c328332a221695dd6e8572728c617373064df882e8f81da6d88dc3a821e3b3"),
}


@dataclass(frozen=True)
class ModelGroup:
    key: str
    title: str
    files: tuple[str, ...]

    @property
    def pb(self) -> str:
        return next(name for name in self.files if name.endswith(".pb"))


MODEL_GROUPS: dict[str, ModelGroup] = {
    "effnet": ModelGroup(
        "effnet",
        "Discogs-EffNet audio embeddings",
        ("discogs-effnet-bs64-1.pb", "discogs-effnet-bs64-1.json"),
    ),
    "genre_jamendo": ModelGroup(
        "genre_jamendo",
        "MTG-Jamendo genre classifier (87 tags)",
        ("mtg_jamendo_genre-discogs-effnet-1.pb", "mtg_jamendo_genre-discogs-effnet-1.json"),
    ),
    "genre_discogs": ModelGroup(
        "genre_discogs",
        "Discogs-400 style classifier",
        ("genre_discogs400-discogs-effnet-1.pb", "genre_discogs400-discogs-effnet-1.json"),
    ),
    "mood_happy": ModelGroup(
        "mood_happy",
        "Mood: happy",
        ("mood_happy-discogs-effnet-1.pb", "mood_happy-discogs-effnet-1.json"),
    ),
    "mood_sad": ModelGroup(
        "mood_sad",
        "Mood: sad",
        ("mood_sad-discogs-effnet-1.pb", "mood_sad-discogs-effnet-1.json"),
    ),
    "mood_relaxed": ModelGroup(
        "mood_relaxed",
        "Mood: relaxed",
        ("mood_relaxed-discogs-effnet-1.pb", "mood_relaxed-discogs-effnet-1.json"),
    ),
    "mood_aggressive": ModelGroup(
        "mood_aggressive",
        "Mood: aggressive",
        ("mood_aggressive-discogs-effnet-1.pb", "mood_aggressive-discogs-effnet-1.json"),
    ),
    "mood_party": ModelGroup(
        "mood_party",
        "Mood: party",
        ("mood_party-discogs-effnet-1.pb", "mood_party-discogs-effnet-1.json"),
    ),
    "danceability": ModelGroup(
        "danceability",
        "Danceability classifier",
        ("danceability-discogs-effnet-1.pb", "danceability-discogs-effnet-1.json"),
    ),
    "voice_instrumental": ModelGroup(
        "voice_instrumental",
        "Vocal / instrumental classifier",
        ("voice_instrumental-discogs-effnet-1.pb", "voice_instrumental-discogs-effnet-1.json"),
    ),
    "mood_acoustic": ModelGroup(
        "mood_acoustic",
        "Acoustic / electronic classifier",
        ("mood_acoustic-discogs-effnet-1.pb", "mood_acoustic-discogs-effnet-1.json"),
    ),
    "mood_electronic": ModelGroup(
        "mood_electronic",
        "Electronic character classifier",
        ("mood_electronic-discogs-effnet-1.pb", "mood_electronic-discogs-effnet-1.json"),
    ),
    "instrument": ModelGroup(
        "instrument",
        "MTG-Jamendo instrument classifier (40 tags)",
        ("mtg_jamendo_instrument-discogs-effnet-1.pb", "mtg_jamendo_instrument-discogs-effnet-1.json"),
    ),
    "tempo": ModelGroup(
        "tempo",
        "TempoCNN (DeepTemp)",
        ("deeptemp-k16-3.pb",),
    ),
}

HEAD_GROUPS = (
    "genre_jamendo",
    "genre_discogs",
    "mood_happy",
    "mood_sad",
    "mood_relaxed",
    "mood_aggressive",
    "mood_party",
    "danceability",
    "voice_instrumental",
    "mood_acoustic",
    "mood_electronic",
    "instrument",
)

# Folder names on the Essentia model server.
_GROUP_FOLDERS = {
    "effnet": "feature-extractors/discogs-effnet",
    "genre_jamendo": "classification-heads/mtg_jamendo_genre",
    "genre_discogs": "classification-heads/genre_discogs400",
    "mood_happy": "classification-heads/mood_happy",
    "mood_sad": "classification-heads/mood_sad",
    "mood_relaxed": "classification-heads/mood_relaxed",
    "mood_aggressive": "classification-heads/mood_aggressive",
    "mood_party": "classification-heads/mood_party",
    "danceability": "classification-heads/danceability",
    "voice_instrumental": "classification-heads/voice_instrumental",
    "mood_acoustic": "classification-heads/mood_acoustic",
    "mood_electronic": "classification-heads/mood_electronic",
    "instrument": "classification-heads/mtg_jamendo_instrument",
    "tempo": "tempo/tempocnn",
}


class ModelError(RuntimeError):
    """Raised when models cannot be downloaded or loaded."""


def _url(filename: str, group: str) -> str:
    return f"{ESSENTIA_ROOT}/{_GROUP_FOLDERS[group]}/{filename}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(
    url: str,
    dest: Path,
    expected_size: int,
    expected_sha: str,
    callback: Callable[[int], None] | None = None,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    tmp = dest.with_name(dest.name + ".tmp")
    request = urllib.request.Request(url, headers={"User-Agent": "MuseID/0.1"})
    downloaded = 0
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
            total = int(response.headers.get("Content-Length") or expected_size)
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)
                if callback:
                    callback(min(downloaded, total))
        if downloaded != expected_size:
            raise ModelError(
                f"Downloaded {downloaded} bytes for {dest.name}, expected {expected_size}."
            )
        actual = digest.hexdigest()
        if actual != expected_sha:
            raise ModelError(
                f"Checksum mismatch for {dest.name}: got {actual}, expected {expected_sha}."
            )
        tmp.replace(dest)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelError(
            f"Could not download {dest.name} from {url}. Check your internet connection "
            f"or place the file in {dest.parent} manually.\n{exc}"
        ) from exc
    finally:
        for leftover in (part, tmp):
            if leftover.exists():
                leftover.unlink(missing_ok=True)


def ensure_models(
    keys: Iterable[str] | None = None,
    *,
    models_dir: Path | None = None,
    progress: bool = False,
) -> dict[str, Path]:
    """Make sure the requested model files exist and are intact.

    Returns a mapping of filename -> local path.
    """
    directory = (models_dir or MODELS_DIR).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if keys is None:
        groups = list(MODEL_GROUPS.values())
    else:
        groups = [MODEL_GROUPS[key] for key in keys]

    paths: dict[str, Path] = {}
    todo: list[tuple[ModelGroup, str, Path, int, str]] = []
    for group in groups:
        for filename in group.files:
            dest = directory / filename
            paths[filename] = dest
            expected_size, expected_sha = REMOTE_FILES[filename]
            if dest.exists() and dest.stat().st_size == expected_size:
                continue
            todo.append((group, filename, dest, expected_size, expected_sha))

    if not todo:
        return paths

    if progress:
        from rich.progress import (
            BarColumn,
            DownloadColumn,
            Progress,
            TextColumn,
            TimeRemainingColumn,
            TransferSpeedColumn,
        )

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
        ) as bar:
            for group, filename, dest, size, sha in todo:
                task = bar.add_task(f"[cyan]{filename}", total=size)
                _download(
                    _url(filename, group.key),
                    dest,
                    size,
                    sha,
                    callback=lambda done, task=task: bar.update(task, completed=done),
                )
                bar.update(task, completed=size)
    else:
        for group, filename, dest, size, sha in todo:
            log.info("Downloading %s", filename)
            _download(_url(filename, group.key), dest, size, sha)

    return paths


def models_status(models_dir: Path | None = None) -> list[dict]:
    directory = (models_dir or MODELS_DIR).expanduser().resolve()
    status = []
    for group in MODEL_GROUPS.values():
        files = []
        for filename in group.files:
            path = directory / filename
            expected_size, _ = REMOTE_FILES[filename]
            files.append(
                {
                    "name": filename,
                    "ready": path.exists() and path.stat().st_size == expected_size,
                    "size": expected_size,
                }
            )
        status.append(
            {
                "key": group.key,
                "title": group.title,
                "ready": all(item["ready"] for item in files),
                "files": files,
            }
        )
    return status


class ModelBundle:
    """Lazily loaded collection of Essentia TensorFlow models."""

    def __init__(self, models_dir: Path | None = None):
        self.models_dir = (models_dir or MODELS_DIR).expanduser().resolve()
        self._paths: dict[str, Path] | None = None
        self._metadata: dict[str, dict] = {}
        self._effnet = None
        self._heads: dict[str, tuple[object, list[str]]] = {}
        self._tempo = None
        self._loaded = False
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def model_names(self) -> list[str]:
        return [group.title for group in MODEL_GROUPS.values()]

    def load(self, progress: bool = False) -> None:
        with self._lock:
            if self._loaded:
                return
            log.info("Preparing model files in %s", self.models_dir)
            self._paths = ensure_models(models_dir=self.models_dir, progress=progress)
            for group in MODEL_GROUPS.values():
                if group.key == "tempo":
                    continue
                meta_path = self._paths[group.pb.replace(".pb", ".json")]
                import json

                self._metadata[group.key] = json.loads(meta_path.read_text("utf-8"))
            self._effnet = es.TensorflowPredictEffnetDiscogs(
                graphFilename=str(self._paths["discogs-effnet-bs64-1.pb"]),
                output="PartitionedCall:1",
                batchSize=64,
            )
            for key in HEAD_GROUPS:
                group = MODEL_GROUPS[key]
                meta = self._metadata[key]
                input_name = meta["schema"]["inputs"][0]["name"]
                output_name = meta["schema"]["outputs"][0]["name"]
                model = es.TensorflowPredict2D(
                    graphFilename=str(self._paths[group.pb]),
                    input=input_name,
                    output=output_name,
                    batchSize=-1,
                )
                classes = [str(item) for item in meta.get("classes", [])]
                self._heads[key] = (model, classes)
            self._tempo = es.TempoCNN(
                graphFilename=str(self._paths["deeptemp-k16-3.pb"]),
                aggregationMethod="majority",
                batchSize=64,
            )
            self._loaded = True

    def _ready(self) -> None:
        if not self._loaded:
            self.load()

    def embed(self, audio_16k: np.ndarray) -> np.ndarray:
        """Return time-wise 1280-d Discogs-EffNet embeddings."""
        self._ready()
        assert self._effnet is not None
        with self._lock:
            embeddings = self._effnet(np.ascontiguousarray(audio_16k, dtype=np.float32))
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        return embeddings

    def predict(self, key: str, embeddings: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Return (mean prediction, class labels) for a classifier head."""
        self._ready()
        model, classes = self._heads[key]
        with self._lock:
            predictions = model(np.ascontiguousarray(embeddings, dtype=np.float32))
        predictions = np.asarray(predictions, dtype=np.float32)
        if predictions.ndim == 1:
            predictions = predictions.reshape(1, -1)
        return predictions.mean(axis=0), classes

    def tempo(self, audio_11k: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (global BPM, local BPMs, local probabilities)."""
        self._ready()
        assert self._tempo is not None
        with self._lock:
            global_bpm, local_bpm, probabilities = self._tempo(
                np.ascontiguousarray(audio_11k, dtype=np.float32)
            )
        return (
            float(global_bpm),
            np.asarray(local_bpm, dtype=np.float32),
            np.asarray(probabilities, dtype=np.float32),
        )
