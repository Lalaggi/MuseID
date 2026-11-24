"""DSP feature estimators: key, tempo, meter and chords."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import museid.features as features
from museid.features import (
    _octave_fold,
    estimate_chords,
    estimate_key,
    estimate_meter,
    estimate_tempo,
)
from museid.schema import ChordResult, KeyResult, TempoResult, TimeSignatureResult

SAMPLE_RATE = 44_100


def _load(path: Path) -> np.ndarray:
    audio, _ = sf.read(str(path), dtype="float32", always_2d=False)
    return np.asarray(audio, dtype=np.float32)


def test_estimate_key_returns_valid_schema(click_track: Path) -> None:
    audio = _load(click_track)
    result = estimate_key(audio, SAMPLE_RATE)
    assert isinstance(result, KeyResult)
    assert result.scale in {"major", "minor"}
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.strength <= 1.0
    assert result.camelot is not None
    assert result.relative is not None
    assert result.profiles
    assert all(profile.label == f"{profile.key} {profile.scale}" for profile in result.profiles)


class _NoTempoModel:
    """Stand-in for a model bundle with no TempoCNN available."""

    def tempo(self, audio: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        raise RuntimeError("no model")


def test_estimate_tempo_falls_back_to_beat_tracker(click_track: Path) -> None:
    audio = _load(click_track)
    result, beats, interval = estimate_tempo(_NoTempoModel(), audio, audio)
    assert isinstance(result, TempoResult)
    assert 110.0 <= result.bpm <= 130.0
    assert result.source == "beat tracker"
    assert result.beat_count > 0
    assert beats.size == result.beat_count
    assert interval == pytest.approx(60.0 / result.bpm, rel=0.05)


class _DoubleTimeModel:
    def tempo(self, audio: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        return (
            173.0,
            np.asarray([173.0, 174.0], dtype=np.float32),
            np.asarray([0.52, 0.28], dtype=np.float32),
        )


def test_estimate_tempo_folds_double_time_to_beat_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_rhythm(method: str = "multifeature"):
        def run(audio: np.ndarray):
            beat = 60.0 / 87.6
            beats = np.arange(0.0, 20.0, beat)
            return 87.6, beats, 1.0, np.asarray([87.6]), np.diff(beats)

        return run

    monkeypatch.setattr(features.es, "RhythmExtractor2013", fake_rhythm)
    audio = np.zeros(SAMPLE_RATE * 20, dtype=np.float32)
    result, _, _ = estimate_tempo(
        _DoubleTimeModel(), audio, np.zeros(11_025 * 20, dtype=np.float32)
    )

    assert result.bpm == pytest.approx(87.6)
    assert result.global_bpm == pytest.approx(173.0)
    assert result.beat_tracker_bpm == pytest.approx(87.6)
    assert result.octave_corrected is True
    assert result.source == "TempoCNN + beat tracker"
    assert result.confidence > 0.5
    # Candidate probabilities are folded into the displayed octave.
    assert all(70.0 <= candidate.bpm <= 100.0 for candidate in result.candidates)


def test_estimate_tempo_keeps_model_when_octaves_do_not_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_rhythm(method: str = "multifeature"):
        def run(audio: np.ndarray):
            beat = 0.6  # 100 BPM
            beats = np.arange(0.0, 20.0, beat)
            return 100.0, beats, 1.0, np.asarray([100.0]), np.diff(beats)

        return run

    monkeypatch.setattr(features.es, "RhythmExtractor2013", fake_rhythm)
    audio = np.zeros(SAMPLE_RATE * 20, dtype=np.float32)
    result, _, _ = estimate_tempo(
        _DoubleTimeModel(), audio, np.zeros(11_025 * 20, dtype=np.float32)
    )

    assert result.bpm == pytest.approx(173.0)
    assert result.octave_corrected is False
    assert result.source == "TempoCNN"


def test_octave_fold_prefers_nearby_octave() -> None:
    assert _octave_fold(173.0, 87.6)[0] == pytest.approx(86.5)
    assert _octave_fold(87.0, 87.6) == pytest.approx((87.0, 1.0))
    # A genuinely unrelated tempo is left alone by the caller's tolerance check.
    assert _octave_fold(150.0, 100.0)[0] == pytest.approx(75.0)
    assert _octave_fold(0.0, 100.0) == (0.0, 1.0)


def test_estimate_meter_returns_ranked_candidates(click_track: Path) -> None:
    audio = _load(click_track)
    _, beats, _ = estimate_tempo(_NoTempoModel(), audio, audio)
    result = estimate_meter(audio, SAMPLE_RATE, beats)
    assert isinstance(result, TimeSignatureResult)
    assert result.value in {"2/4", "3/4", "4/4", "5/4", "6/8", "7/8", "9/8", "12/8"}
    assert 0.0 <= result.confidence <= 1.0
    assert result.candidates
    scores = [candidate.score for candidate in result.candidates]
    assert scores == sorted(scores, reverse=True)
    assert abs(sum(candidate.confidence for candidate in result.candidates) - 1.0) < 0.01


def test_estimate_meter_without_beats_defaults() -> None:
    result = estimate_meter(np.zeros(1000, dtype=np.float32), SAMPLE_RATE, np.empty(0))
    assert result.value == "4/4"
    assert result.confidence <= 0.3


def test_estimate_chords_is_optional_but_well_formed(click_track: Path) -> None:
    audio = _load(click_track)
    result = estimate_chords(audio, SAMPLE_RATE)
    if result is not None:
        assert isinstance(result, ChordResult)
        assert 0.0 <= result.confidence <= 1.0
        assert all(segment.end > segment.start for segment in result.progression)
