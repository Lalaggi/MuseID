"""Terminal rendering for analysis results."""

from __future__ import annotations

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .schema import AnalysisResult


def _bar(value: float, width: int = 16, color: str = "cyan") -> Text:
    value = max(0.0, min(1.0, value))
    filled = int(round(value * width))
    text = Text()
    text.append("█" * filled, style=color)
    text.append("░" * (width - filled), style="dim")
    text.append(f" {value * 100:4.0f}%", style="bold" if value >= 0.5 else "dim")
    return text


def _confidence(value: float) -> str:
    if value >= 0.75:
        return "high"
    if value >= 0.5:
        return "medium"
    if value >= 0.3:
        return "low"
    return "very low"


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def render_result(result: AnalysisResult, console: Console | None = None) -> None:
    console = console or Console()
    file = result.file
    key = result.key
    tempo = result.tempo
    meter = result.time_signature

    header = Text()
    header.append(file.display_name, style="bold white")
    header.append(
        f"   {_fmt_time(file.duration_sec)}  ·  {file.sample_rate / 1000:.1f} kHz"
        f"  ·  {file.channels} ch"
        + (f"  ·  {file.codec}" if file.codec else ""),
        style="dim",
    )
    if file.display_name != file.name:
        header.append(f"\n{file.name}", style="dim italic")
    console.print()
    console.print(Panel(header, border_style="magenta", padding=(0, 1)))

    summary = Table.grid(expand=True)
    summary.add_column(ratio=1)
    summary.add_column(ratio=1)

    key_text = Text()
    key_text.append(f"{key.label}", style="bold bright_cyan")
    if key.camelot:
        key_text.append(f"   {key.camelot}", style="bold yellow")
    key_text.append(f"\n{_confidence(key.confidence)} confidence", style="dim")
    key_text.append("\n")
    key_text.append_text(_bar(key.confidence))

    tempo_text = Text()
    tempo_text.append(f"{tempo.bpm:.1f}", style="bold bright_green")
    tempo_text.append(" BPM\n", style="bold")
    tempo_text.append(f"{_confidence(tempo.confidence)} confidence · {tempo.source}", style="dim")
    if tempo.octave_corrected and tempo.global_bpm:
        tempo_text.append(f"\nfolded from {tempo.global_bpm:.1f} BPM", style="dim italic")
    tempo_text.append("\n")
    tempo_text.append_text(_bar(tempo.confidence, color="green"))

    meter_text = Text()
    meter_text.append(meter.value, style="bold bright_magenta")
    meter_text.append("\n")
    meter_text.append(
        f"{_confidence(meter.confidence)} confidence\n", style="dim"
    )
    meter_text.append_text(_bar(meter.confidence, color="magenta"))

    genre_text = Text()
    genre_text.append(result.genre.display, style="bold bright_yellow")
    genre_text.append("\n")
    genre_text.append(
        f"match {result.genre.score * 100:.0f}%", style="dim"
    )
    if result.genre.style:
        genre_text.append(f"\n{result.genre.style}", style="dim italic")

    summary.add_row(
        Panel(key_text, title="[bold]Key[/bold]", border_style="cyan"),
        Panel(tempo_text, title="[bold]Tempo[/bold]", border_style="green"),
    )
    summary.add_row(
        Panel(meter_text, title="[bold]Time signature[/bold]", border_style="magenta"),
        Panel(genre_text, title="[bold]Genre[/bold]", border_style="yellow"),
    )
    console.print(summary)

    # Genre tags + style detail
    genre_lines = []
    if result.genre.tags:
        tags = Text()
        for index, tag in enumerate(result.genre.tags):
            if index:
                tags.append("   ")
            tags.append(tag.display, style="bold" if index == 0 else "white")
            tags.append(f" {tag.score * 100:.0f}%", style="dim")
        genre_lines.append(tags)
    if result.genre.families:
        families = Text("Style families: ", style="dim")
        families.append(
            "  ".join(
                f"{item.display} {item.score * 100:.0f}%" for item in result.genre.families
            ),
            style="white",
        )
        genre_lines.append(families)
    if result.genre.styles:
        styles = Text("Discogs styles: ", style="dim")
        styles.append(
            "  ·  ".join(
                f"{item.display} {item.score * 100:.0f}%" for item in result.genre.styles[:4]
            ),
            style="white",
        )
        genre_lines.append(styles)
    if genre_lines:
        console.print(
            Panel(Group(*genre_lines), title="[bold]Genre DNA[/bold]", border_style="yellow")
        )

    # Moods + character
    left = Table.grid(padding=(0, 1))
    left.add_column("mood", style="bold", width=10, no_wrap=True)
    left.add_column("score", no_wrap=True)
    for name, score in result.mood.scores.items():
        left.add_row(name.title(), _bar(score, width=12, color="bright_magenta"))

    right = Table.grid(padding=(0, 1))
    right.add_column("trait", style="dim", width=13, no_wrap=True)
    right.add_column("value", no_wrap=True)
    traits = [
        ("Danceability", result.character.danceability),
        ("Acoustic", result.character.acoustic),
        ("Electronic", result.character.electronic),
        ("Vocal", result.character.voice),
        ("Tonality", result.character.tonal),
    ]
    for name, trait in traits:
        value = Text()
        value.append(trait.label, style="bold")
        value.append(f"  {trait.score * 100:.0f}%", style="dim")
        right.add_row(name, value)

    mood_char = Table.grid(expand=True)
    mood_char.add_column(ratio=1)
    mood_char.add_column(ratio=1)
    mood_char.add_row(
        Panel(left, title="[bold]Mood model scores[/bold]", border_style="magenta"),
        Panel(right, title="[bold]Character[/bold]", border_style="blue"),
    )
    console.print(mood_char)

    # Instruments and chords
    lower = Table.grid(expand=True)
    lower.add_column(ratio=1)
    lower.add_column(ratio=1)
    instrument_table = Table.grid(padding=(0, 1))
    instrument_table.add_column("instrument", style="bold", width=17, no_wrap=True, overflow="ellipsis")
    instrument_table.add_column("score", no_wrap=True)
    for tag in result.instruments.tags[:7]:
        instrument_table.add_row(tag.display, _bar(tag.score, width=12, color="cyan"))
    lower.add_row(
        Panel(
            instrument_table
            if result.instruments.tags
            else Text("No clear instruments.", style="dim"),
            title="[bold]Likely instruments[/bold]",
            border_style="cyan",
        ),
        Panel(
            _chord_panel_text(result),
            title="[bold]Chords (experimental)[/bold]",
            border_style="green",
        ),
    )
    console.print(lower)

    # Audio profile
    audio = result.audio
    profile = Table(show_header=False, box=None, padding=(0, 1))
    profile.add_column(style="dim")
    profile.add_column(style="white")
    profile.add_column(style="dim")
    profile.add_column(style="white")
    profile.add_row(
        "Loudness", f"{audio.loudness_dbfs:.1f} dBFS",
        "Peak", f"{audio.peak_dbfs:.1f} dBFS",
    )
    profile.add_row(
        "Dynamic range", f"{audio.dynamic_range_db:.1f} dB",
        "Brightness", f"{audio.spectral_centroid_hz:.0f} Hz",
    )
    profile.add_row(
        "Onset rate", f"{audio.onset_rate_per_sec:.1f}/s",
        "Tuning", f"{audio.tuning_hz:.1f} Hz" if audio.tuning_hz else "n/a",
    )
    profile.add_row(
        "Beats", str(audio.beat_count),
        "Beat interval", f"{audio.beat_interval_sec:.3f}s" if audio.beat_interval_sec else "n/a",
    )
    console.print(Panel(profile, title="[bold]Audio profile[/bold]", border_style="blue"))

    if result.warnings:
        warning_text = "\n".join(f"• {warning}" for warning in result.warnings)
        console.print(Panel(warning_text, title="[bold]Notes[/bold]", border_style="yellow"))
    console.print(
        Text(
            "Essentia / TensorFlow models · "
            f"MuseID {result.version} · all inference local",
            style="dim",
        )
    )
    console.print()


def _chord_panel_text(result: AnalysisResult) -> Text | Group:
    if result.chords is None or not result.chords.progression:
        return Text("No reliable chord sequence.", style="dim")
    lines = []
    top = "  ".join(
        f"{tag.label} {tag.score * 100:.0f}%" for tag in result.chords.top_chords[:5]
    )
    lines.append(Text(top, style="bold"))
    lines.append(Text())
    for segment in result.chords.progression[:9]:
        line = Text()
        line.append(f"{_fmt_time(segment.start):>5}  ", style="dim")
        line.append(segment.chord, style="bold bright_green")
        line.append(f"  {segment.end - segment.start:.1f}s", style="dim")
        lines.append(line)
    return Group(*lines)
