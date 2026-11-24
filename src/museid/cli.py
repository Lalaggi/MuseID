"""Command-line interface for MuseID."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .analysis import AnalysisError, MusicAnalyzer
from .config import APP_NAME, MAX_ANALYSIS_SECONDS, MODELS_DIR, VERSION
from .models import MODEL_GROUPS, ensure_models, models_status
from .report import render_result

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Local music intelligence: key, genre, tempo, time signature and more.",
)
console = Console()
err_console = Console(stderr=True)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s: %(message)s",
    )


@app.callback()
def callback() -> None:
    """MuseID analyses an audio file entirely on this machine."""


@app.command()
def analyze(
    audio: Path = typer.Argument(..., exists=True, readable=True, help="Audio file to analyse."),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON to stdout."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Also write the JSON result to this path."
    ),
    max_seconds: int = typer.Option(
        MAX_ANALYSIS_SECONDS,
        "--max-seconds",
        min=5,
        help="Maximum number of seconds to analyse.",
    ),
    models_dir: Optional[Path] = typer.Option(
        None, "--models-dir", help="Directory containing the downloaded models."
    ),
) -> None:
    """Analyse one audio file and print key, genre, tempo, meter and more."""
    _configure_logging()
    if audio.is_dir():
        raise typer.BadParameter("Expected an audio file, got a directory.")

    analyzer = MusicAnalyzer(models_dir=models_dir)
    try:
        # If this is the first run, download with a progress bar unless stdout
        # must remain pure JSON.
        if not analyzer.bundle.loaded:
            ready = all(item["ready"] for item in models_status(models_dir or MODELS_DIR))
            if not ready:
                if as_json:
                    ensure_models(models_dir=models_dir, progress=False)
                else:
                    console.print(
                        "[dim]First run: downloading ~34 MB of music models…[/dim]"
                    )
                    ensure_models(models_dir=models_dir, progress=True)
        result = analyzer.analyze(
            audio,
            max_seconds=max_seconds,
            progress=False,
        )
    except (AnalysisError, RuntimeError, ValueError) as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from exc

    payload = result.model_dump(mode="json")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if as_json:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        render_result(result, console)
        if output is not None:
            console.print(f"[dim]JSON written to {output}[/dim]\n")


@app.command("download-models")
def download_models(
    models_dir: Optional[Path] = typer.Option(
        None, "--models-dir", help="Directory to store the downloaded models."
    ),
    force: bool = typer.Option(False, "--force", help="Re-download files even if they exist."),
) -> None:
    """Download all pretrained models into the local model cache."""
    _configure_logging()
    directory = (models_dir or MODELS_DIR).expanduser().resolve()
    if force and directory.exists():
        for group in MODEL_GROUPS.values():
            for filename in group.files:
                (directory / filename).unlink(missing_ok=True)
    console.print(f"[dim]Model directory: {directory}[/dim]")
    try:
        ensure_models(models_dir=directory, progress=True)
    except Exception as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1) from exc
    console.print("[bold green]Models are ready.[/bold green]")


@app.command()
def models(
    models_dir: Optional[Path] = typer.Option(
        None, "--models-dir", help="Directory containing the downloaded models."
    ),
) -> None:
    """Show which models are present and which still need downloading."""
    directory = (models_dir or MODELS_DIR).expanduser().resolve()
    table = Table(title=f"MuseID models — {directory}", show_lines=False)
    table.add_column("Model", style="bold")
    table.add_column("Status")
    table.add_column("Files", justify="right")
    for item in models_status(directory):
        ready = sum(1 for file in item["files"] if file["ready"])
        total = len(item["files"])
        status = "[green]ready[/green]" if item["ready"] else "[yellow]missing[/yellow]"
        table.add_row(item["title"], status, f"{ready}/{total}")
    console.print(table)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", min=1, max=65535, help="Port to listen on."),
    reload: bool = typer.Option(False, "--reload", help="Reload the server on code changes."),
) -> None:
    """Start the local browser UI."""
    _configure_logging()
    import uvicorn

    console.print(f"[bold]MuseID[/bold] running at [cyan]http://{host}:{port}[/cyan]")
    if reload:
        uvicorn.run("museid.web:app", host=host, port=port, reload=True)
    else:
        from .web import app as web_app

        uvicorn.run(web_app, host=host, port=port, log_level="warning")


@app.command()
def doctor() -> None:
    """Check the local runtime, ffmpeg and model cache."""
    _configure_logging()
    table = Table(title="MuseID doctor")
    table.add_column("Check", style="bold")
    table.add_column("Result")
    import sys

    table.add_row("Python", sys.version.split()[0])
    table.add_row("ffmpeg", shutil.which("ffmpeg") or "[red]not found[/red]")
    table.add_row("ffprobe", shutil.which("ffprobe") or "[yellow]not found[/yellow]")
    try:
        import essentia

        table.add_row("Essentia", str(getattr(essentia, "__version__", "unknown")))
    except Exception as exc:  # pragma: no cover
        table.add_row("Essentia", f"[red]{exc}[/red]")
    try:
        import tensorflow as tf

        table.add_row("TensorFlow", tf.__version__)
    except Exception as exc:  # pragma: no cover
        table.add_row("TensorFlow", f"[red]{exc}[/red]")
    try:
        import librosa

        table.add_row("librosa", librosa.__version__)
    except Exception as exc:  # pragma: no cover
        table.add_row("librosa", f"[red]{exc}[/red]")
    directory = MODELS_DIR
    ready = sum(1 for item in models_status(directory) if item["ready"])
    total = len(models_status(directory))
    table.add_row("Models", f"{ready}/{total} ready in {directory}")
    console.print(table)


@app.command()
def version() -> None:
    """Print the MuseID version."""
    console.print(f"{APP_NAME} {VERSION}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
