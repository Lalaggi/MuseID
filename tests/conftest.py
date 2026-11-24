"""Shared test helpers: small synthetic audio files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _write(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sample_rate)
    return path


@pytest.fixture
def sine_wav(tmp_path: Path) -> Path:
    sample_rate = 44_100
    t = np.arange(sample_rate * 2, dtype=np.float32) / sample_rate
    audio = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    return _write(tmp_path / "sine.wav", audio, sample_rate)


@pytest.fixture
def silent_wav(tmp_path: Path) -> Path:
    sample_rate = 44_100
    audio = np.zeros(sample_rate, dtype=np.float32)
    return _write(tmp_path / "silence.wav", audio, sample_rate)


@pytest.fixture
def click_track(tmp_path: Path) -> Path:
    """12 seconds of a 120 BPM click with accented downbeats in 4/4."""
    sample_rate = 44_100
    duration = 12.0
    audio = np.zeros(int(sample_rate * duration), dtype=np.float32)
    beat = 0.5  # 120 BPM
    for index in range(int(duration / beat)):
        start = int(index * beat * sample_rate)
        length = int(0.08 * sample_rate)
        end = min(audio.size, start + length)
        t = np.arange(end - start, dtype=np.float32) / sample_rate
        amplitude = 0.9 if index % 4 == 0 else 0.45
        audio[start:end] += amplitude * np.sin(2 * np.pi * 880.0 * t) * np.exp(-t * 35)
    # A quiet pad gives the key estimators something tonal to latch onto.
    t = np.arange(audio.size, dtype=np.float32) / sample_rate
    audio += 0.06 * np.sin(2 * np.pi * 220.0 * t)
    audio += 0.04 * np.sin(2 * np.pi * 261.63 * t)
    return _write(tmp_path / "clicks.wav", audio, sample_rate)
