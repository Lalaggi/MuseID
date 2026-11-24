"""Pydantic result schema shared by the CLI and web API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FileInfo(BaseModel):
    name: str
    display_name: str
    artist: str | None = None
    title: str | None = None
    album: str | None = None
    duration_sec: float
    analyzed_sec: float
    sample_rate: int
    channels: int
    codec: str | None = None
    format: str | None = None
    size_bytes: int | None = None


class TagScore(BaseModel):
    label: str
    display: str
    score: float


class KeyProfileResult(BaseModel):
    label: str
    key: str
    scale: Literal["major", "minor"]
    strength: float


class KeyAlternative(BaseModel):
    label: str
    share: float
    strength: float


class KeyResult(BaseModel):
    key: str
    scale: Literal["major", "minor"]
    label: str
    camelot: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    strength: float = Field(ge=0.0, le=1.0)
    relative: str | None = None
    profiles: list[KeyProfileResult] = Field(default_factory=list)
    alternatives: list[KeyAlternative] = Field(default_factory=list)


class TempoCandidate(BaseModel):
    bpm: float
    probability: float


class TempoResult(BaseModel):
    bpm: float
    confidence: float = Field(ge=0.0, le=1.0)
    source: str
    octave_corrected: bool = False
    global_bpm: float | None = None
    beat_tracker_bpm: float | None = None
    beat_count: int = 0
    beat_interval_sec: float | None = None
    candidates: list[TempoCandidate] = Field(default_factory=list)


class MeterCandidate(BaseModel):
    value: str
    beats_per_bar: int
    score: float
    confidence: float = Field(ge=0.0, le=1.0)


class TimeSignatureResult(BaseModel):
    value: str
    beats_per_bar: int
    beat_unit: int
    confidence: float = Field(ge=0.0, le=1.0)
    candidates: list[MeterCandidate] = Field(default_factory=list)


class GenreResult(BaseModel):
    label: str
    display: str
    score: float
    tags: list[TagScore] = Field(default_factory=list)
    style: str | None = None
    family: str | None = None
    styles: list[TagScore] = Field(default_factory=list)
    families: list[TagScore] = Field(default_factory=list)


class MoodResult(BaseModel):
    label: str
    display: str
    scores: dict[str, float] = Field(default_factory=dict)
    top: list[TagScore] = Field(default_factory=list)


class TraitScore(BaseModel):
    label: str
    display: str
    score: float = Field(ge=0.0, le=1.0)


class CharacterResult(BaseModel):
    danceability: TraitScore
    acoustic: TraitScore
    electronic: TraitScore
    voice: TraitScore
    tonal: TraitScore


class InstrumentResult(BaseModel):
    tags: list[TagScore] = Field(default_factory=list)


class ChordSegment(BaseModel):
    start: float
    end: float
    chord: str
    confidence: float = Field(ge=0.0, le=1.0)


class ChordResult(BaseModel):
    progression: list[ChordSegment] = Field(default_factory=list)
    top_chords: list[TagScore] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    note: str = "Chord recognition is experimental."


class AudioFeatures(BaseModel):
    duration_sec: float
    analyzed_sec: float
    sample_rate: int
    channels: int
    codec: str | None = None
    loudness_dbfs: float
    peak_dbfs: float
    dynamic_range_db: float
    spectral_centroid_hz: float
    onset_rate_per_sec: float
    tuning_hz: float | None = None
    tuning_cents: float | None = None
    beat_count: int = 0
    beat_interval_sec: float | None = None


class AnalysisResult(BaseModel):
    file: FileInfo
    key: KeyResult
    tempo: TempoResult
    time_signature: TimeSignatureResult
    genre: GenreResult
    mood: MoodResult
    character: CharacterResult
    instruments: InstrumentResult
    audio: AudioFeatures
    chords: ChordResult | None = None
    models: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    analyzed_at: str
    version: str
