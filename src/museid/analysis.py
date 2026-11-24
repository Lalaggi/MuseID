"""High-level analysis pipeline that combines DSP features and ML inference."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .audio import AudioError, load_audio, pad_for_models, resample
from .config import (
    ANALYSIS_SR,
    MAX_ANALYSIS_SECONDS,
    MODEL_SR,
    TEMPO_SR,
    VERSION,
    pretty_tag,
)
from .features import (
    basic_features,
    estimate_chords,
    estimate_key,
    estimate_meter,
    estimate_tempo,
    tag_from_score,
)
from .models import ModelBundle, ModelError
from .schema import (
    AnalysisResult,
    CharacterResult,
    FileInfo,
    GenreResult,
    InstrumentResult,
    MoodResult,
    TagScore,
    TraitScore,
)

log = logging.getLogger(__name__)


class AnalysisError(RuntimeError):
    """User-facing analysis failure."""


# Positive class name for each binary head.
_MOOD_HEADS = {
    "mood_happy": "happy",
    "mood_sad": "sad",
    "mood_relaxed": "relaxed",
    "mood_aggressive": "aggressive",
    "mood_party": "party",
}

_CHORD_LIMIT_SECONDS = 120.0


def display_name_for(
    name: str, artist: str | None = None, title: str | None = None
) -> str:
    """Prefer embedded ``Artist - Title`` tags over a raw filename."""
    artist = (artist or "").strip()
    title = (title or "").strip()
    if artist and title:
        return f"{artist} - {title}"
    if title:
        return title
    if artist:
        return artist
    return name


def _prediction_for(
    bundle: ModelBundle, key: str, embeddings: np.ndarray, positive: str
) -> float:
    predictions, classes = bundle.predict(key, embeddings)
    try:
        index = classes.index(positive)
    except ValueError as exc:
        raise AnalysisError(f"Model {key} has no class named {positive!r}.") from exc
    return float(predictions[index])


def _top_tags(
    classes: list[str],
    scores: np.ndarray,
    *,
    limit: int = 8,
    always: int = 4,
    relative_floor: float = 0.12,
    absolute_floor: float = 0.02,
) -> list[TagScore]:
    if scores.size == 0:
        return []
    order = np.argsort(scores)[::-1]
    top = float(scores[order[0]])
    floor = max(absolute_floor, top * relative_floor)
    result = []
    for rank, index in enumerate(order[:limit]):
        score = float(scores[index])
        if rank >= always and score < floor:
            break
        result.append(tag_from_score(classes[index], score))
    return result


class MusicAnalyzer:
    """Loads the models once and analyses audio files serially.

    TensorFlow/Essentia sessions are not assumed to be thread-safe, so a lock
    serialises inference. The FastAPI server reuses one instance.
    """

    def __init__(self, models_dir: Path | None = None):
        self.bundle = ModelBundle(models_dir=models_dir)
        self._lock = threading.Lock()
        self._loaded = False

    def load(self, progress: bool = False) -> None:
        self.bundle.load(progress=progress)
        self._loaded = True

    def analyze(
        self,
        path: str | Path,
        *,
        max_seconds: int = MAX_ANALYSIS_SECONDS,
        progress: bool = False,
        source_name: str | None = None,
    ) -> AnalysisResult:
        file_path = Path(path)
        if not file_path.exists():
            raise AnalysisError(f"Audio file not found: {file_path}")
        with self._lock:
            if not self._loaded:
                try:
                    self.load(progress=progress)
                except ModelError as exc:
                    raise AnalysisError(str(exc)) from exc
            try:
                return self._analyze_locked(
                    file_path, max_seconds=max_seconds, source_name=source_name
                )
            except AudioError as exc:
                raise AnalysisError(str(exc)) from exc
            except ModelError as exc:
                raise AnalysisError(str(exc)) from exc

    def _analyze_locked(
        self, path: Path, *, max_seconds: int, source_name: str | None = None
    ) -> AnalysisResult:
        warnings: list[str] = []
        try:
            audio44, meta = load_audio(path, sample_rate=ANALYSIS_SR, max_seconds=max_seconds)
        except AudioError:
            raise

        analyzed_sec = audio44.size / ANALYSIS_SR
        if meta.duration_sec > analyzed_sec + 1.0:
            warnings.append(
                f"File is {meta.duration_sec:.0f}s long; analysis used the first "
                f"{analyzed_sec:.0f}s."
            )
        if analyzed_sec < 4.0:
            warnings.append("Short clip: zero padding was added for the neural models.")

        audio16 = resample(audio44, ANALYSIS_SR, MODEL_SR)
        audio11 = resample(audio44, ANALYSIS_SR, TEMPO_SR)
        model_input_16 = pad_for_models(audio16, MODEL_SR, min_seconds=4.0)

        key = estimate_key(audio44, ANALYSIS_SR)
        tempo, beats, beat_interval = estimate_tempo(self.bundle, audio44, audio11)
        meter = estimate_meter(audio44, ANALYSIS_SR, beats)
        audio_features = basic_features(
            audio44,
            ANALYSIS_SR,
            duration_sec=meta.duration_sec,
            analyzed_sec=analyzed_sec,
            channels=meta.channels,
            codec=meta.codec,
            beat_count=tempo.beat_count,
            beat_interval=beat_interval,
        )
        chords = estimate_chords(audio44[: int(_CHORD_LIMIT_SECONDS * ANALYSIS_SR)], ANALYSIS_SR)

        embeddings = self.bundle.embed(model_input_16)

        # --- Genre: MTG-Jamendo multi-label tags + Discogs-400 style detail ---
        jam_scores, jam_classes = self.bundle.predict("genre_jamendo", embeddings)
        jam_tags = _top_tags(jam_classes, jam_scores, limit=8, always=4)
        primary = jam_tags[0] if jam_tags else TagScore(label="unknown", display="Unknown", score=0.0)

        disc_scores, disc_classes = self.bundle.predict("genre_discogs", embeddings)
        disc_tags = _top_tags(
            disc_classes, disc_scores, limit=6, always=4, relative_floor=0.25
        )
        for tag in disc_tags:
            family, _, style = tag.label.partition("---")
            if style:
                tag.label = f"{family}---{style}"
                tag.display = f"{family} \u00b7 {style}"
        families: dict[str, float] = {}
        for label, score in zip(disc_classes, disc_scores):
            family = label.split("---", 1)[0]
            families[family] = max(families.get(family, 0.0), float(score))
        family_tags = [
            TagScore(label=name, display=name, score=round(score, 4))
            for name, score in sorted(families.items(), key=lambda item: item[1], reverse=True)[:4]
        ]
        top_style = disc_tags[0] if disc_tags else None
        genre = GenreResult(
            label=primary.label,
            display=primary.display,
            score=primary.score,
            tags=jam_tags,
            style=top_style.display if top_style else None,
            family=top_style.label.split("---", 1)[0] if top_style else None,
            styles=disc_tags,
            families=family_tags,
        )

        # --- Moods -----------------------------------------------------------
        mood_scores: dict[str, float] = {}
        for head, positive in _MOOD_HEADS.items():
            mood_scores[positive] = _prediction_for(
                self.bundle, head, embeddings, positive
            )
        mood_order = sorted(mood_scores.items(), key=lambda item: item[1], reverse=True)
        mood = MoodResult(
            label=mood_order[0][0],
            display=pretty_tag(mood_order[0][0]),
            scores={name: round(float(score), 4) for name, score in mood_scores.items()},
            top=[
                tag_from_score(name, score)
                for name, score in mood_order[:3]
            ],
        )

        # --- Character / binary traits --------------------------------------
        dance = _prediction_for(self.bundle, "danceability", embeddings, "danceable")
        acoustic = _prediction_for(self.bundle, "mood_acoustic", embeddings, "acoustic")
        electronic = _prediction_for(
            self.bundle, "mood_electronic", embeddings, "electronic"
        )
        vocal = _prediction_for(
            self.bundle, "voice_instrumental", embeddings, "voice"
        )
        def trait(probability: float, positive: str, negative: str) -> TraitScore:
            is_positive = probability >= 0.5
            return TraitScore(
                label=positive if is_positive else negative,
                display=positive if is_positive else negative,
                score=round(float(probability if is_positive else 1.0 - probability), 4),
            )

        character = CharacterResult(
            danceability=trait(dance, "Danceable", "Not danceable"),
            acoustic=trait(acoustic, "Acoustic", "Not acoustic"),
            electronic=trait(electronic, "Electronic", "Not electronic"),
            voice=trait(vocal, "Vocal", "Instrumental"),
            tonal=TraitScore(
                label="Tonal" if key.strength >= 0.5 else "Atonal / ambiguous",
                display="Tonal" if key.strength >= 0.5 else "Atonal / ambiguous",
                score=round(float(key.strength), 4),
            ),
        )

        # --- Instruments -----------------------------------------------------
        inst_scores, inst_classes = self.bundle.predict("instrument", embeddings)
        instruments = InstrumentResult(
            tags=_top_tags(
                inst_classes,
                inst_scores,
                limit=7,
                always=4,
                relative_floor=0.18,
                absolute_floor=0.03,
            )
        )

        if meter.confidence < 0.55:
            warnings.append(
                "Time signature is ambiguous; the best candidate is shown."
            )
        if tempo.confidence < 0.35:
            warnings.append(
                "Tempo confidence is low (half/double-time ambiguity is possible)."
            )
        if key.confidence < 0.35:
            warnings.append(
                "Key confidence is low (relative major/minor or modal music)."
            )
        if chords is not None and chords.confidence < 0.5:
            warnings.append("Chord recognition confidence is low.")

        models_used = [
            "Discogs-EffNet embeddings",
            "MTG-Jamendo genre classifier",
            "Discogs-400 style classifier",
            "Mood heads: happy, sad, relaxed, aggressive, party",
            "Danceability classifier",
            "Vocal/instrumental classifier",
            "Acoustic/electronic classifiers",
            "MTG-Jamendo instrument classifier",
            "TempoCNN (DeepTemp)",
            "Essentia HPCP key profiles (12)",
            "Essentia multifeature beat tracker",
            "Essentia HPCP chord detector",
        ]

        file_name = source_name or path.name
        display_name = display_name_for(file_name, meta.artist, meta.title)

        return AnalysisResult(
            file=FileInfo(
                name=file_name,
                display_name=display_name,
                artist=meta.artist,
                title=meta.title,
                album=meta.album,
                duration_sec=round(float(meta.duration_sec), 2),
                analyzed_sec=round(float(analyzed_sec), 2),
                sample_rate=int(meta.sample_rate),
                channels=int(meta.channels),
                codec=meta.codec,
                format=meta.format,
                size_bytes=meta.size_bytes,
            ),
            key=key,
            tempo=tempo,
            time_signature=meter,
            genre=genre,
            mood=mood,
            character=character,
            instruments=instruments,
            audio=audio_features,
            chords=chords,
            models=models_used,
            warnings=warnings,
            analyzed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            version=VERSION,
        )
