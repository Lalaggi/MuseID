"""Runtime configuration and shared constants."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "MuseID"
VERSION = "0.1.0"

# Directory for downloaded model weights. Override with MUSEID_MODELS_DIR.
MODELS_DIR = Path(
    os.environ.get("MUSEID_MODELS_DIR", Path.cwd() / "models")
).expanduser().resolve()

# Decoded audio is analysed in mono at these rates.
ANALYSIS_SR = 44_100  # beat tracking, key, chords, audio features
MODEL_SR = 16_000  # Discogs-EffNet embeddings and classifiers
TEMPO_SR = 11_025  # TempoCNN

# Long files are truncated for analysis to keep the CLI/web UI responsive.
MAX_ANALYSIS_SECONDS = int(os.environ.get("MUSEID_MAX_SECONDS", "600"))

# Web upload limit (bytes).
MAX_UPLOAD_BYTES = int(os.environ.get("MUSEID_MAX_UPLOAD_MB", "200")) * 1024 * 1024

# Essentia's key profiles. These are all valid for the bundled Essentia build;
# the vote aggregation makes the estimate more robust than any single profile.
KEY_PROFILES = (
    "bgate",
    "krumhansl",
    "temperley",
    "temperley2005",
    "edma",
    "edmm",
    "shaath",
    "tonictriad",
    "thpcp",
    "gomez",
    "noland",
    "braw",
)

NOTE_NAMES_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NOTE_NAMES_FLAT = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")

CAMELOT_MAJOR = (8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7)
CAMELOT_MINOR = (5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4)
# Camelot numbers indexed by pitch class: C=0 ... B=11.
# Major: C=8B, G=9B, D=10B, A=11B, E=12B, B=1B, F#=2B, C#=3B, G#=4B, D#=5B, A#=6B, F=7B
# Minor: A=8A, E=9A, B=10A, F#=11A, C#=12A, G#=1A, D#=2A, A#=3A, F=4A, C=5A, G=6A, D=7A
_CAMELOT_MAJOR_BY_PC = {
    0: 8, 7: 9, 2: 10, 9: 11, 4: 12, 11: 1, 6: 2, 1: 3, 8: 4, 3: 5, 10: 6, 5: 7
}
_CAMELOT_MINOR_BY_PC = {
    9: 8, 4: 9, 11: 10, 6: 11, 1: 12, 8: 1, 3: 2, 10: 3, 5: 4, 0: 5, 7: 6, 2: 7
}

# Display names for the terse MTG-Jamendo labels.
TAG_DISPLAY = {
    "rnb": "R&B",
    "hiphop": "Hip-Hop",
    "triphop": "Trip-Hop",
    "drumnbass": "Drum & Bass",
    "synthpop": "Synth-pop",
    "poprock": "Pop Rock",
    "popfolk": "Pop Folk",
    "classicrock": "Classic Rock",
    "instrumentalpop": "Instrumental Pop",
    "instrumentalrock": "Instrumental Rock",
    "alternativerock": "Alternative Rock",
    "singersongwriter": "Singer-Songwriter",
    "deephouse": "Deep House",
    "darkambient": "Dark Ambient",
    "easylistening": "Easy Listening",
    "worldfusion": "World Fusion",
    "jazzfusion": "Jazz Fusion",
    "rocknroll": "Rock & Roll",
    "newage": "New Age",
    "newwave": "New Wave",
    "electropop": "Electropop",
    "eurodance": "Eurodance",
    "postrock": "Post-Rock",
    "progressive": "Progressive",
    "psychedelic": "Psychedelic",
    "orchestral": "Orchestral",
    "soundtrack": "Soundtrack",
    "chillout": "Chillout",
    "downtempo": "Downtempo",
    "breakbeat": "Breakbeat",
    "hardrock": "Hard Rock",
    "punkrock": "Punk Rock",
    "bossa nova": "Bossa Nova",
    "acousticbassguitar": "Acoustic Bass Guitar",
    "acousticguitar": "Acoustic Guitar",
    "classicalguitar": "Classical Guitar",
    "electricguitar": "Electric Guitar",
    "electricpiano": "Electric Piano",
    "doublebass": "Double Bass",
    "drummachine": "Drum Machine",
    "pipeorgan": "Pipe Organ",
    "saxophone": "Saxophone",
    "synthesizer": "Synthesizer",
    "percussion": "Percussion",
    "orchestra": "Orchestra",
}


def pretty_tag(label: str) -> str:
    """Turn a model label into a human-friendly display string."""
    if label in TAG_DISPLAY:
        return TAG_DISPLAY[label]
    return label.replace("_", " ").replace("-", " ").title().replace("Rnb", "R&B")


def note_to_pc(name: str) -> int | None:
    """Map an Essentia note name to a pitch class (C=0)."""
    normalized = name.replace("♯", "#").replace("♭", "b").strip()
    for names, offset in ((NOTE_NAMES_SHARP, 0), (NOTE_NAMES_FLAT, 0)):
        if normalized in names:
            return names.index(normalized)
    return None


def pc_to_note(pc: int, prefer_flats: bool = False) -> str:
    names = NOTE_NAMES_FLAT if prefer_flats else NOTE_NAMES_SHARP
    return names[pc % 12]


# Minor keys that are conventionally spelled with flats rather than sharps.
_FLAT_MINOR_PCS = {0, 2, 3, 5, 7, 10}  # C, D, Eb, F, G, Bb


def relative_key(key: str, scale: str) -> str:
    pc = note_to_pc(key)
    if pc is None:
        return ""
    if scale == "minor":
        # Relative major is three semitones up.
        rel_pc = (pc + 3) % 12
        prefer_flats = "b" in key or pc in _FLAT_MINOR_PCS
        return f"{pc_to_note(rel_pc, prefer_flats=prefer_flats)} major"
    rel_pc = (pc - 3) % 12
    return f"{pc_to_note(rel_pc, prefer_flats='b' in key)} minor"


def camelot(key: str, scale: str) -> str | None:
    pc = note_to_pc(key)
    if pc is None:
        return None
    if scale == "minor":
        return f"{_CAMELOT_MINOR_BY_PC[pc]}A"
    return f"{_CAMELOT_MAJOR_BY_PC[pc]}B"
