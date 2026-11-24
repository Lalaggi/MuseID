"""Configuration helpers: note names, Camelot codes and display labels."""

from __future__ import annotations

import pytest

from museid.config import (
    camelot,
    note_to_pc,
    pc_to_note,
    pretty_tag,
    relative_key,
)


@pytest.mark.parametrize(
    ("name", "pitch_class"),
    [
        ("C", 0),
        ("C#", 1),
        ("Db", 1),
        ("Eb", 3),
        ("F#", 6),
        ("Bb", 10),
        ("B", 11),
    ],
)
def test_note_to_pc(name: str, pitch_class: int) -> None:
    assert note_to_pc(name) == pitch_class


def test_pc_to_note_prefers_flats() -> None:
    assert pc_to_note(1) == "C#"
    assert pc_to_note(1, prefer_flats=True) == "Db"


@pytest.mark.parametrize(
    ("key", "scale", "expected"),
    [
        ("C", "major", "8B"),
        ("G", "major", "9B"),
        ("Bb", "major", "6B"),
        ("F#", "major", "2B"),
        ("A", "minor", "8A"),
        ("E", "minor", "9A"),
        ("G", "minor", "6A"),
        ("Eb", "minor", "2A"),
    ],
)
def test_camelot(key: str, scale: str, expected: str) -> None:
    assert camelot(key, scale) == expected


def test_camelot_covers_every_pitch_class() -> None:
    for pitch_class in range(12):
        name = pc_to_note(pitch_class)
        assert camelot(name, "major") is not None
        assert camelot(name, "minor") is not None


@pytest.mark.parametrize(
    ("key", "scale", "expected"),
    [
        ("Bb", "major", "G minor"),
        ("C", "major", "A minor"),
        ("A", "minor", "C major"),
        ("G", "minor", "Bb major"),
    ],
)
def test_relative_key(key: str, scale: str, expected: str) -> None:
    assert relative_key(key, scale) == expected


def test_pretty_tag() -> None:
    assert pretty_tag("poprock") == "Pop Rock"
    assert pretty_tag("rnb") == "R&B"
    assert pretty_tag("deephouse") == "Deep House"
