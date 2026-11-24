"""Audio probing, decoding and resampling."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from .config import ANALYSIS_SR, MAX_ANALYSIS_SECONDS


class AudioError(RuntimeError):
    """Raised for unreadable, silent or unsupported audio files."""


@dataclass
class AudioMeta:
    duration_sec: float
    sample_rate: int
    channels: int
    codec: str | None = None
    format: str | None = None
    size_bytes: int | None = None
    artist: str | None = None
    title: str | None = None
    album: str | None = None


def _tag(tags: dict, *names: str) -> str | None:
    """Look up the first non-empty tag, case-insensitively."""
    lowered = {str(key).lower(): value for key, value in tags.items()}
    for name in names:
        value = lowered.get(name)
        if value:
            cleaned = str(value).strip()
            if cleaned:
                return cleaned
    return None


def _ffprobe(path: Path) -> AudioMeta | None:
    if not shutil.which("ffprobe"):
        return None
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,duration,bit_rate",
        "-show_entries",
        "format=duration,format_name,size",
        "-show_entries",
        "format_tags=artist,album_artist,title,album",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        payload = json.loads(result.stdout or "{}")
        stream = (payload.get("streams") or [{}])[0]
        fmt = payload.get("format") or {}
        tags = fmt.get("tags") or {}
        duration = float(stream.get("duration") or fmt.get("duration") or 0.0)
        return AudioMeta(
            duration_sec=duration,
            sample_rate=int(stream.get("sample_rate") or 0),
            channels=int(stream.get("channels") or 0),
            codec=stream.get("codec_name"),
            format=fmt.get("format_name"),
            size_bytes=int(fmt["size"]) if fmt.get("size") else path.stat().st_size,
            artist=_tag(tags, "artist", "album_artist", "performer"),
            title=_tag(tags, "title", "track"),
            album=_tag(tags, "album"),
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def _soundfile_probe(path: Path) -> AudioMeta | None:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        return AudioMeta(
            duration_sec=float(info.duration),
            sample_rate=int(info.samplerate),
            channels=int(info.channels),
            codec=info.subtype,
            format=info.format,
            size_bytes=path.stat().st_size,
        )
    except Exception:
        return None


def probe_audio(path: str | Path) -> AudioMeta:
    file_path = Path(path)
    if not file_path.exists():
        raise AudioError(f"Audio file not found: {file_path}")
    meta = _ffprobe(file_path) or _soundfile_probe(file_path)
    if meta is None:
        raise AudioError(
            f"Could not read audio metadata for {file_path.name}. "
            "Install ffmpeg or use a WAV/FLAC/MP3/OGG file."
        )
    if meta.duration_sec <= 0:
        meta.duration_sec = 0.0
    return meta


def _decode_ffmpeg(path: Path, sample_rate: int, max_seconds: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-t",
        str(max_seconds),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=max(60, max_seconds * 4))
    except subprocess.TimeoutExpired as exc:
        raise AudioError(f"Decoding {path.name} timed out.") from exc
    except OSError as exc:
        raise AudioError(f"Could not run ffmpeg: {exc}") from exc
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = message[-1] if message else "unknown ffmpeg error"
        raise AudioError(f"ffmpeg could not decode {path.name}: {detail}")
    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise AudioError(f"No audio samples decoded from {path.name}.")
    return audio


def _decode_librosa(path: Path, sample_rate: int, max_seconds: int) -> np.ndarray:
    try:
        audio, _ = librosa.load(
            str(path), sr=sample_rate, mono=True, duration=float(max_seconds)
        )
    except Exception as exc:  # pragma: no cover - depends on optional codecs
        raise AudioError(
            f"Could not decode {path.name}: {exc}. Try installing ffmpeg."
        ) from exc
    return np.asarray(audio, dtype=np.float32)


def load_audio(
    path: str | Path,
    *,
    sample_rate: int = ANALYSIS_SR,
    max_seconds: int = MAX_ANALYSIS_SECONDS,
) -> tuple[np.ndarray, AudioMeta]:
    """Decode a file to mono float32 at ``sample_rate``.

    ffmpeg is preferred because it handles mp3/m4a/opus/webm/etc. The decoder is
    capped at ``max_seconds`` so very long files stay responsive.
    """
    file_path = Path(path)
    meta = probe_audio(file_path)
    if shutil.which("ffmpeg"):
        audio = _decode_ffmpeg(file_path, sample_rate, max_seconds)
    else:
        audio = _decode_librosa(file_path, sample_rate, max_seconds)

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    if audio.size == 0:
        raise AudioError(f"No audio samples decoded from {file_path.name}.")
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-7:
        raise AudioError(f"{file_path.name} appears to be silent.")
    # Rescale only pathological float audio; normal files are left untouched.
    if peak > 4.0:
        audio = audio / peak
    if meta.duration_sec <= 0:
        meta.duration_sec = audio.size / sample_rate
    return np.ascontiguousarray(audio), meta


def resample(audio: np.ndarray, source_sr: int, target_sr: int) -> np.ndarray:
    if source_sr == target_sr:
        return np.ascontiguousarray(audio, dtype=np.float32)
    resampled = librosa.resample(
        np.asarray(audio, dtype=np.float32),
        orig_sr=source_sr,
        target_sr=target_sr,
        res_type="soxr_hq",
    )
    return np.ascontiguousarray(resampled, dtype=np.float32)


def pad_for_models(audio: np.ndarray, sample_rate: int, min_seconds: float = 4.0) -> np.ndarray:
    """Zero-pad very short clips so the patch-based models can run."""
    target = int(min_seconds * sample_rate)
    if audio.size >= target:
        return audio
    padded = np.zeros(target, dtype=np.float32)
    padded[: audio.size] = audio
    return padded
