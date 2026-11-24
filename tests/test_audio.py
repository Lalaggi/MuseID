"""Audio probing, decoding and filename metadata."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from museid.analysis import display_name_for
from museid.audio import AudioError, load_audio, pad_for_models, probe_audio, resample


def test_probe_sine_wav(sine_wav: Path) -> None:
    meta = probe_audio(sine_wav)
    assert meta.duration_sec == pytest.approx(2.0, abs=0.05)
    assert meta.sample_rate == 44_100
    assert meta.channels == 1
    assert meta.codec
    assert meta.size_bytes == sine_wav.stat().st_size


def test_load_audio_mono_float(sine_wav: Path) -> None:
    audio, meta = load_audio(sine_wav)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert audio.size == pytest.approx(2 * 44_100, abs=200)
    assert meta.duration_sec == pytest.approx(2.0, abs=0.05)
    assert np.max(np.abs(audio)) == pytest.approx(0.25, abs=0.02)


def test_load_audio_rejects_silence(silent_wav: Path) -> None:
    with pytest.raises(AudioError, match="silent"):
        load_audio(silent_wav)


def test_load_audio_rejects_missing(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="not found"):
        load_audio(tmp_path / "missing.wav")


def test_load_audio_rejects_garbage(tmp_path: Path) -> None:
    path = tmp_path / "garbage.wav"
    path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk")
    with pytest.raises(AudioError):
        load_audio(path)


def test_resample_changes_length() -> None:
    audio = np.zeros(44_100, dtype=np.float32)
    resampled = resample(audio, 44_100, 22_050)
    assert resampled.shape == (22_050,)
    assert resampled.dtype == np.float32


def test_pad_for_models() -> None:
    audio = np.ones(1_000, dtype=np.float32)
    padded = pad_for_models(audio, 16_000, min_seconds=4.0)
    assert padded.size == 64_000
    assert padded[0] == 1.0
    assert padded[-1] == 0.0
    assert pad_for_models(np.ones(100_000, dtype=np.float32), 16_000).size == 100_000


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg missing")
def test_embedded_metadata(sine_wav: Path, tmp_path: Path) -> None:
    tagged = tmp_path / "tagged.flac"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(sine_wav),
            "-metadata",
            "artist=Test Artist",
            "-metadata",
            "title=Test Track",
            "-metadata",
            "album=Test Album",
            str(tagged),
        ],
        check=True,
    )
    meta = probe_audio(tagged)
    assert meta.artist == "Test Artist"
    assert meta.title == "Test Track"
    assert meta.album == "Test Album"

    _, loaded_meta = load_audio(tagged)
    assert loaded_meta.artist == "Test Artist"


def test_display_name_prefers_tags() -> None:
    assert display_name_for("museid_38hg32b9.flac", "Artist", "Track") == "Artist - Track"
    assert display_name_for("museid_38hg32b9.flac", None, "Track") == "Track"
    assert display_name_for("museid_38hg32b9.flac", "Artist", None) == "Artist"
    assert display_name_for("museid_38hg32b9.flac") == "museid_38hg32b9.flac"
    assert display_name_for("x.wav", "  ", "  ") == "x.wav"
