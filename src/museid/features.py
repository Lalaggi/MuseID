"""Signal-processing and template-model feature extraction.

The neural classifiers are applied in :mod:`museid.analysis`; this module covers
the key, tempo, meter and chord estimators plus the basic audio features.
"""

from __future__ import annotations

import math
from collections import defaultdict

import essentia.standard as es
import librosa
import numpy as np

from .config import (
    KEY_PROFILES,
    camelot,
    pretty_tag,
    relative_key,
)
from .schema import (
    AudioFeatures,
    ChordResult,
    ChordSegment,
    KeyAlternative,
    KeyProfileResult,
    KeyResult,
    MeterCandidate,
    TagScore,
    TempoCandidate,
    TempoResult,
    TimeSignatureResult,
)

# ---------------------------------------------------------------------------
# Key signature
# ---------------------------------------------------------------------------


def estimate_key(audio: np.ndarray, sample_rate: int) -> KeyResult:
    """Vote across several HPCP key profiles (Krumhansl, Temperley, EDMA...)."""
    votes: dict[str, float] = defaultdict(float)
    strengths: dict[str, list[float]] = defaultdict(list)
    profile_results: list[KeyProfileResult] = []
    parsed_profiles: list[tuple[str, str, str, float]] = []

    for profile in KEY_PROFILES:
        try:
            key, scale, strength = es.KeyExtractor(
                profileType=profile, sampleRate=float(sample_rate)
            )(np.ascontiguousarray(audio, dtype=np.float32))
        except Exception:
            continue
        strength = float(max(0.0, min(1.0, strength)))
        label = f"{key} {scale}"
        votes[label] += strength
        strengths[label].append(strength)
        parsed_profiles.append((profile, key, scale, strength))
        profile_results.append(
            KeyProfileResult(label=label, key=key, scale=scale, strength=strength)
        )

    if not votes:
        raise RuntimeError("Key estimation failed for this audio file.")

    total_weight = sum(votes.values()) or 1.0
    ordered = sorted(votes.items(), key=lambda item: item[1], reverse=True)
    top_label, top_weight = ordered[0]
    top_key, top_scale = top_label.split(" ", 1)
    mean_strength = float(np.mean(strengths[top_label]))
    share = top_weight / total_weight
    confidence = float(max(0.0, min(1.0, share * mean_strength)))

    alternatives = [
        KeyAlternative(
            label=label,
            share=float(weight / total_weight),
            strength=float(np.mean(strengths[label])),
        )
        for label, weight in ordered[1:4]
    ]
    return KeyResult(
        key=top_key,
        scale=top_scale,  # type: ignore[arg-type]
        label=top_label,
        camelot=camelot(top_key, top_scale),
        confidence=confidence,
        strength=mean_strength,
        relative=relative_key(top_key, top_scale) or None,
        profiles=profile_results,
        alternatives=alternatives,
    )


# ---------------------------------------------------------------------------
# Tempo and beat tracking
# ---------------------------------------------------------------------------


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    if cumulative.size == 0 or cumulative[-1] <= 0:
        return float(np.median(values))
    return float(values[int(np.searchsorted(cumulative, cumulative[-1] / 2.0))])


_OCTAVE_FACTORS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _octave_fold(value: float, reference: float) -> tuple[float, float]:
    """Move ``value`` to the octave closest to ``reference``.

    Tempo estimators often agree on the pulse but disagree by a factor of two
    (87 BPM versus 174 BPM). Returns ``(folded_value, factor)``.
    """
    if not reference or reference <= 0 or not value or value <= 0:
        return float(value), 1.0
    best_value = float(value)
    best_factor = 1.0
    best_distance = abs(value - reference)
    for factor in _OCTAVE_FACTORS:
        candidate = value * factor
        if candidate < 20.0 or candidate > 400.0:
            continue
        distance = abs(candidate - reference)
        if distance < best_distance:
            best_distance = distance
            best_value = candidate
            best_factor = factor
    return best_value, best_factor


def estimate_tempo(
    model_bundle,
    audio_44k: np.ndarray,
    audio_11k: np.ndarray,
) -> tuple[TempoResult, np.ndarray, float | None]:
    """Run TempoCNN and a beat tracker.

    TempoCNN emits one tempo estimate per ~6 s patch. A probability-weighted
    median of those patches is less prone to half/double-time errors than the
    model's own majority vote, while the beat tracker supplies beat positions.
    When the two disagree by an octave, the beat tracker's pulse is preferred
    and the model probabilities are folded onto it.
    """
    global_bpm: float | None = None
    local_bpms = np.empty(0, dtype=np.float32)
    local_probs = np.empty(0, dtype=np.float32)
    try:
        global_bpm, local_bpms, local_probs = model_bundle.tempo(audio_11k)
    except Exception:
        pass

    beats = np.empty(0, dtype=np.float32)
    beat_bpm: float | None = None
    beat_interval: float | None = None
    try:
        tracker_bpm, beats, _confidence, _estimates, intervals = es.RhythmExtractor2013(
            method="multifeature"
        )(np.ascontiguousarray(audio_44k, dtype=np.float32))
        beats = np.asarray(beats, dtype=np.float64)
        intervals = np.asarray(intervals, dtype=np.float64)
        if intervals.size:
            median_interval = float(np.median(intervals))
            if median_interval > 0:
                beat_interval = median_interval
                beat_bpm = 60.0 / median_interval
        if beat_bpm is None and tracker_bpm > 0:
            beat_bpm = float(tracker_bpm)
    except Exception:
        pass

    bpm = 0.0
    confidence = 0.0
    source = "beat tracker"
    candidates: list[TempoCandidate] = []

    valid = np.isfinite(local_bpms) & (local_bpms > 0) & np.isfinite(local_probs)
    local_bpms = local_bpms[valid]
    local_probs = local_probs[valid]
    octave_corrected = False
    if local_bpms.size:
        model_bpm = _weighted_median(local_bpms, local_probs)
        bpm = model_bpm
        source = "TempoCNN"
        octave_shift = 0.0
        if beat_bpm:
            folded_model, factor = _octave_fold(model_bpm, beat_bpm)
            close_enough = abs(folded_model - beat_bpm) <= max(4.0, 0.05 * beat_bpm)
            if factor != 1.0 and close_enough:
                # TempoCNN and the beat tracker agree on the pulse class but
                # not the octave. Trust the tracker's actual BPM and fold the
                # model's local estimates onto it.
                bpm = float(beat_bpm)
                octave_shift = bpm - folded_model
                octave_corrected = True
                source = "TempoCNN + beat tracker"

        # Fold each patch prediction into the chosen octave before scoring so
        # half-time and double-time patches support the same tempo.
        folded_bpms = np.asarray(
            [_octave_fold(float(value), bpm)[0] for value in local_bpms],
            dtype=np.float64,
        )
        if octave_shift:
            folded_bpms = folded_bpms + octave_shift

        tolerance = max(2.0, 0.04 * bpm)
        total_prob = float(local_probs.sum()) or 1.0
        confidence = float(
            local_probs[np.abs(folded_bpms - bpm) <= tolerance].sum() / total_prob
        )
        buckets: dict[float, float] = defaultdict(float)
        for value, probability in zip(folded_bpms, local_probs):
            buckets[round(float(value) * 2.0) / 2.0] += float(probability)
        candidates = [
            TempoCandidate(bpm=value, probability=probability / total_prob)
            for value, probability in sorted(
                buckets.items(), key=lambda item: item[1], reverse=True
            )[:5]
        ]
    elif beat_bpm:
        bpm = beat_bpm
        confidence = 0.4
        source = "beat tracker"
        candidates = [TempoCandidate(bpm=bpm, probability=1.0)]

    if bpm <= 0:
        bpm = 120.0
        confidence = 0.0
        source = "fallback"

    return (
        TempoResult(
            bpm=round(float(bpm), 1),
            confidence=float(max(0.0, min(1.0, confidence))),
            source=source,
            octave_corrected=octave_corrected,
            global_bpm=round(float(global_bpm), 1) if global_bpm else None,
            beat_tracker_bpm=round(float(beat_bpm), 1) if beat_bpm else None,
            beat_count=int(beats.size),
            beat_interval_sec=round(float(beat_interval), 4) if beat_interval else None,
            candidates=candidates,
        ),
        beats,
        beat_interval,
    )


# ---------------------------------------------------------------------------
# Time signature
# ---------------------------------------------------------------------------


def _beat_accents(audio: np.ndarray, sample_rate: int, beats: np.ndarray) -> np.ndarray | None:
    if beats.size < 6:
        return None
    hop = 512
    n_fft = 2048
    spectrum = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
    low = spectrum[(freqs >= 35) & (freqs <= 160)].mean(axis=0)
    high = spectrum[(freqs >= 2000) & (freqs <= 9000)].mean(axis=0)
    flux = librosa.onset.onset_strength(
        S=librosa.amplitude_to_db(spectrum, ref=np.max),
        sr=sample_rate,
        hop_length=hop,
    )

    def sample_after_beat(signal: np.ndarray) -> np.ndarray:
        values = []
        for beat in beats:
            start = int((float(beat) - 0.04) * sample_rate / hop)
            end = start + int(0.20 * sample_rate / hop)
            start = max(0, start)
            end = min(len(signal), max(end, start + 1))
            values.append(float(np.max(signal[start:end])) if start < len(signal) else 0.0)
        return np.asarray(values, dtype=np.float64)

    def zscore(values: np.ndarray) -> np.ndarray:
        return (values - values.mean()) / (values.std() + 1e-9)

    accent = (
        0.60 * zscore(np.log1p(sample_after_beat(low)))
        + 0.70 * zscore(np.log1p(sample_after_beat(high)))
        + 0.70 * zscore(sample_after_beat(flux))
    )
    return np.nan_to_num(accent)


_METER_MAP = {
    2: ("2/4", 2, 4),
    3: ("3/4", 3, 4),
    4: ("4/4", 4, 4),
    5: ("5/4", 5, 4),
    6: ("6/8", 6, 8),
    7: ("7/8", 7, 8),
    8: ("8/8", 8, 8),
    9: ("9/8", 9, 8),
    12: ("12/8", 12, 8),
}


def estimate_meter(
    audio: np.ndarray, sample_rate: int, beats: np.ndarray
) -> TimeSignatureResult:
    """Infer bar length from repeating accent patterns across beats.

    This is intentionally a lightweight, explainable estimator: candidate bar
    lengths 2-12 are scored by how much of the beat-accent variance they explain,
    with a prior favouring 4/4 and a complexity penalty. It cannot distinguish
    notated 6/8 from 2/4 when the beat tracker follows the dotted-quarter pulse,
    so treat the result as an estimate and read the candidate list.
    """
    accent = _beat_accents(audio, sample_rate, beats)
    if accent is None or accent.size < 8:
        return TimeSignatureResult(
            value="4/4",
            beats_per_bar=4,
            beat_unit=4,
            confidence=0.2,
            candidates=[],
        )

    scored: list[tuple[int, float]] = []
    n = accent.size
    for beats_per_bar in (2, 3, 4, 5, 6, 7, 9, 12):
        if n < beats_per_bar * 2:
            continue
        positions = np.arange(n) % beats_per_bar
        means = np.asarray(
            [accent[positions == position].mean() for position in range(beats_per_bar)]
        )
        eta_squared = float(
            ((means - accent.mean()) ** 2).mean() / (accent.var() + 1e-9)
        )
        centered = accent - accent.mean()
        autocorrelation = float(
            (centered[:-beats_per_bar] * centered[beats_per_bar:]).mean()
            / (accent.var() + 1e-9)
        )
        prior = {4: 0.12, 3: 0.06, 2: 0.02, 6: 0.01}.get(beats_per_bar, 0.0)
        complexity = 0.055 * max(0, beats_per_bar - 4)
        score = eta_squared + 0.35 * max(0.0, autocorrelation) + prior - complexity
        scored.append((beats_per_bar, score))

    if not scored:
        return TimeSignatureResult(
            value="4/4", beats_per_bar=4, beat_unit=4, confidence=0.2, candidates=[]
        )

    scored.sort(key=lambda item: item[1], reverse=True)
    scores = np.asarray([score for _, score in scored])
    # Softmax over candidate scores (temperature chosen for readable confidence).
    exp_scores = np.exp((scores - scores.max()) / 0.10)
    probabilities = exp_scores / exp_scores.sum()
    candidates = []
    for (beats_per_bar, score), probability in zip(scored, probabilities):
        value, numerator, unit = _METER_MAP.get(beats_per_bar, (f"{beats_per_bar}/4", beats_per_bar, 4))
        candidates.append(
            MeterCandidate(
                value=value,
                beats_per_bar=numerator,
                score=round(float(score), 4),
                confidence=round(float(probability), 3),
            )
        )
    top_value, top_beats, top_unit = _METER_MAP.get(
        scored[0][0], (f"{scored[0][0]}/4", scored[0][0], 4)
    )
    return TimeSignatureResult(
        value=top_value,
        beats_per_bar=top_beats,
        beat_unit=top_unit,
        confidence=float(max(0.0, min(1.0, probabilities[0]))),
        candidates=candidates[:5],
    )


# ---------------------------------------------------------------------------
# Chords, tuning and basic audio features
# ---------------------------------------------------------------------------


def estimate_chords(audio: np.ndarray, sample_rate: int) -> ChordResult | None:
    hop = 4096
    frame_size = 8192
    window = es.Windowing(type="blackmanharris62")
    spectrum = es.Spectrum()
    peaks = es.SpectralPeaks(sampleRate=float(sample_rate), maxFrequency=5000)
    hpcp = es.HPCP(sampleRate=float(sample_rate), size=12)
    frames = []
    for frame in es.FrameGenerator(
        np.ascontiguousarray(audio, dtype=np.float32),
        frameSize=frame_size,
        hopSize=hop,
    ):
        frequencies, magnitudes = peaks(spectrum(window(frame)))
        frames.append(hpcp(frequencies, magnitudes))
    if len(frames) < 3:
        return None
    try:
        chords, strength = es.ChordsDetection(
            hopSize=hop, sampleRate=float(sample_rate), windowSize=2
        )(frames)
    except Exception:
        return None
    if not chords:
        return None

    frame_seconds = hop / sample_rate
    segments: list[ChordSegment] = []
    start = 0
    current = chords[0]
    for index in range(1, len(chords) + 1):
        if index == len(chords) or chords[index] != current:
            end = index
            duration = (end - start) * frame_seconds
            if duration >= 1.0:
                segments.append(
                    ChordSegment(
                        start=round(start * frame_seconds, 2),
                        end=round(end * frame_seconds, 2),
                        chord=current,
                        confidence=float(
                            max(0.0, min(1.0, np.mean(strength[start:end])))
                        ),
                    )
                )
            if index < len(chords):
                start = index
                current = chords[index]

    durations: dict[str, float] = defaultdict(float)
    for segment in segments:
        durations[segment.chord] += segment.end - segment.start
    total = sum(durations.values()) or 1.0
    top_chords = [
        TagScore(
            label=chord,
            display=chord,
            score=round(duration / total, 3),
        )
        for chord, duration in sorted(durations.items(), key=lambda item: item[1], reverse=True)[:6]
    ]
    confidence = float(np.mean([segment.confidence for segment in segments])) if segments else 0.0
    return ChordResult(
        progression=segments[:24],
        top_chords=top_chords,
        confidence=confidence,
        note="Chord recognition is experimental and works best on clear harmony.",
    )


def estimate_tuning(audio: np.ndarray, sample_rate: int) -> tuple[float | None, float | None]:
    try:
        window = es.Windowing(type="blackmanharris62")
        spectrum = es.Spectrum()
        peaks = es.SpectralPeaks(sampleRate=float(sample_rate), maxFrequency=5000)
        all_frequencies: list[float] = []
        all_magnitudes: list[float] = []
        for index, frame in enumerate(
            es.FrameGenerator(
                np.ascontiguousarray(audio, dtype=np.float32),
                frameSize=8192,
                hopSize=16384,
            )
        ):
            if index >= 2000:
                break
            frequencies, magnitudes = peaks(spectrum(window(frame)))
            all_frequencies.extend(float(value) for value in frequencies)
            all_magnitudes.extend(float(value) for value in magnitudes)
        if not all_frequencies:
            return None, None
        tuning, cents = es.TuningFrequency(
            resolution=float(1.0)
        )(all_frequencies, all_magnitudes)
        return round(float(tuning), 2), round(float(cents), 1)
    except Exception:
        return None, None


def basic_features(
    audio: np.ndarray,
    sample_rate: int,
    *,
    duration_sec: float,
    analyzed_sec: float,
    channels: int,
    codec: str | None,
    beat_count: int,
    beat_interval: float | None,
) -> AudioFeatures:
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    peak = float(np.max(np.abs(audio)))
    loudness_dbfs = 20.0 * math.log10(rms + 1e-12)
    peak_dbfs = 20.0 * math.log10(peak + 1e-12)

    frame_rms = librosa.feature.rms(
        y=audio, frame_length=2048, hop_length=1024, center=True
    )[0]
    frame_db = 20.0 * np.log10(frame_rms + 1e-12)
    dynamic_range = float(np.percentile(frame_db, 95) - np.percentile(frame_db, 10))

    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sample_rate, n_fft=4096, hop_length=2048
    )
    onset_envelope = librosa.onset.onset_strength(
        y=audio, sr=sample_rate, hop_length=512
    )
    onsets = librosa.onset.onset_detect(
        onset_envelope=onset_envelope, sr=sample_rate, hop_length=512, units="time"
    )
    tuning_hz, tuning_cents = estimate_tuning(audio, sample_rate)

    return AudioFeatures(
        duration_sec=round(float(duration_sec), 2),
        analyzed_sec=round(float(analyzed_sec), 2),
        sample_rate=int(sample_rate),
        channels=int(channels),
        codec=codec,
        loudness_dbfs=round(loudness_dbfs, 1),
        peak_dbfs=round(peak_dbfs, 1),
        dynamic_range_db=round(dynamic_range, 1),
        spectral_centroid_hz=round(float(np.mean(centroid)), 1),
        onset_rate_per_sec=round(len(onsets) / max(analyzed_sec, 1e-9), 2),
        tuning_hz=tuning_hz,
        tuning_cents=tuning_cents,
        beat_count=int(beat_count),
        beat_interval_sec=round(float(beat_interval), 4) if beat_interval else None,
    )


def tag_from_score(label: str, score: float) -> TagScore:
    return TagScore(
        label=label, display=pretty_tag(label), score=round(float(score), 4)
    )
