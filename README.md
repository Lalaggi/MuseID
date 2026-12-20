# MuseID

**Local music intelligence.** Drop in an audio file and MuseID estimates its key
signature, genre, tempo, time signature, mood, instruments, chords and basic
audio features — using pretrained machine-learning models that run entirely on
your machine.

Audio never leaves the device. There is no account, no API key and no cloud
service.

```
$ uv run museid analyze song.mp3
╭──────────────────────────── Song.mp3   2:13 · 44.1 kHz · 2 ch · mp3 ─╮
╭──────────────── Key ────────────────╮╭─────────────── Tempo ────────────────╮
│ Bb major   6B                       ││ 89.0 BPM                             │
│ high confidence                     ││ high confidence · TempoCNN           │
╰─────────────────────────────────────╯╰──────────────────────────────────────╯
```

## Features

| Analysis | Method |
| --- | --- |
| **Key signature** | 12 Essentia HPCP key-profile voters (Krumhansl, Temperley, EDMA, Shaath, Gómez, …), Camelot code and relative key |
| **Tempo** | TempoCNN (DeepTemp) probability-weighted median, plus Essentia multifeature beat tracking; octave (half/double-time) disagreements are folded to the beat pulse |
| **Time signature** | Beat-accent periodicity across candidate bar lengths 2–12, with priors and confidence |
| **Genre** | MTG-Jamendo 87-tag classifier (primary) plus Discogs-400 style family detail |
| **Mood** | Five binary neural heads: happy, sad, relaxed, aggressive, party |
| **Character** | Danceability, acoustic/electronic and vocal/instrumental classifiers; tonality from key strength |
| **Instruments** | MTG-Jamendo 40-tag instrument classifier |
| **Chords** | Essentia HPCP + `ChordsDetection` (experimental, first 120 s) |
| **Audio profile** | Loudness, peak, dynamic range, brightness, onset rate, tuning, beat count |

Results are available as a Rich terminal report, JSON, and a local browser UI.

## Requirements

- Linux, macOS or Windows
- [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on `PATH` (recommended for MP3/M4A/OGG/Opus/WebM)
- ~1 GB of free disk space for Python packages; ~34 MB for model weights
- Python 3.12 is provisioned automatically by `uv`

MuseID uses an older pinned Python (3.12.13) because the Essentia-TensorFlow
wheel is built for it. `.python-version` and `uv.lock` keep the environment
reproducible.

## Install

```bash
# Debian/Ubuntu, if ffmpeg is not already installed:
sudo apt install ffmpeg

cd MuseID
uv sync
```

`uv sync` creates `.venv` with Python 3.12.13 and installs Essentia, TensorFlow,
librosa, FastAPI and the CLI.

On first analysis MuseID downloads the model weights into `./models` and pins
each file by size and SHA-256. To download ahead of time:

```bash
uv run museid download-models
uv run museid models
```

## Track names and tags

MuseID reads `artist`, `title` and `album` tags with `ffprobe`. When both an
artist and a title are present, reports and the web UI show **Artist - Title**;
otherwise they fall back to the original filename. The web server keeps the
uploaded name for display even though analysis happens on a temporary file, so
you will never see an internal name such as `museid_38hg32b9` in the results.

## CLI

```bash
# Human-readable report
uv run museid analyze track.mp3

# Machine-readable JSON to stdout
uv run museid analyze track.flac --json

# Write JSON to a file as well
uv run museid analyze song.ogg -o results/song.json

# Limit analysis to the first 90 seconds (default: 600)
uv run museid analyze long_mix.wav --max-seconds 90

# Use a different model cache
uv run museid analyze song.m4a --models-dir /data/museid-models
```

The command exits non-zero with a clear message when a file is unreadable,
silent or unsupported.

### Local web UI

```bash
uv run museid serve
# then open http://127.0.0.1:8000
```

The server binds to `127.0.0.1` by default and accepts drag-and-drop or file
uploads up to 200 MB. Analysis is serialised so one TensorFlow session is
reused. API endpoints:

- `GET /api/health` — liveness and version
- `GET /api/models` — per-model download status
- `POST /api/analyze` — multipart upload in the `file` field; returns the same
  JSON schema as `museid analyze --json`

### Other commands

```bash
uv run museid doctor       # Python, ffmpeg, Essentia, TensorFlow, librosa, model cache
uv run museid models       # which model groups are ready
uv run museid version
```

## Example JSON

```json
{
  "file": {
    "name": "song.mp3",
    "display_name": "The Artist - The Track",
    "artist": "The Artist",
    "title": "The Track",
    "duration_sec": 213.4,
    "analyzed_sec": 213.4
  },
  "key": {
    "key": "Bb", "scale": "major", "label": "Bb major",
    "camelot": "6B", "confidence": 0.78, "strength": 0.91,
    "relative": "G minor"
  },
  "tempo": {
    "bpm": 87.6, "confidence": 0.80, "source": "TempoCNN + beat tracker",
    "octave_corrected": true, "global_bpm": 173.0,
    "beat_tracker_bpm": 87.6, "beat_count": 196,
    "candidates": [{ "bpm": 87.5, "probability": 0.52 }]
  },
  "time_signature": { "value": "4/4", "confidence": 0.47 },
  "genre": { "label": "pop", "display": "Pop", "score": 0.66 },
  "mood": {
    "label": "relaxed",
    "scores": { "happy": 0.48, "sad": 0.74, "relaxed": 0.75,
                "aggressive": 0.0, "party": 0.11 }
  }
}
```

`file.display_name` is `"Artist - Title"` when the file has embedded tags, and
falls back to the original filename otherwise. The web UI and terminal report
use it, so uploads never show the server's temporary filename.

The full schema lives in [`src/museid/schema.py`](src/museid/schema.py).

## How it works

1. **Decode** the file with `ffmpeg` to mono float32 at 44.1 kHz (librosa is the
   fallback when ffmpeg is unavailable). Input is capped at
   `MUSEID_MAX_SECONDS` (default 600) for responsiveness.
2. **DSP / template models** estimate key, tempo, beats, meter, chords, tuning
   and basic audio features.
3. **Neural inference** resamples to 16 kHz, computes Discogs-EffNet embeddings,
   and runs the genre, mood, character and instrument classifier heads over
   those embeddings. TempoCNN runs separately at 11.025 kHz.
4. **Aggregate** scores across time, combine model evidence, attach warnings
   and serialise to the shared Pydantic schema.

### Why these methods

- **Key**: no single key profile is reliable across genres; weighting 12 voters
  by their own strength and measuring agreement gives a useful confidence.
  The tonal/atonal neural head was evaluated and omitted because it
  misclassified clearly tonal pieces; tonality is derived from key strength.
- **Tempo**: TempoCNN's per-patch estimates are combined by
  probability-weighted median rather than its internal majority vote. If the
  model and the beat tracker agree on the pulse but differ by an octave
  (e.g. 173 vs 87.6 BPM), MuseID folds the model probabilities onto the beat
  tracker's pulse and reports that tempo. The raw model tempo is retained in
  `global_bpm` and `octave_corrected` is set for transparency.
- **Time signature**: the estimator tests repeating accent patterns at
  candidate bar lengths and reports a softmax confidence. It is explainable but
  deliberately conservative.
- **Genre**: MTG-Jamendo's 87 tags are broad and robust; Discogs-400 adds
  detailed style families, which are noisier on individual tracks.

## Models and attribution

All weights come from the [Essentia model catalog](https://essentia.upf.edu/models.html)
by the Music Technology Group, Universitat Pompeu Fabra:

- Discogs-EffNet (`discogs-effnet-bs64-1`) — embeddings and style features
- MTG-Jamendo genre (`mtg_jamendo_genre-discogs-effnet-1`, 87 tags)
- Discogs-400 genre (`genre_discogs400-discogs-effnet-1`, 400 styles)
- Mood heads: happy, sad, relaxed, aggressive, party
- Danceability, voice/instrumental, acoustic, electronic
- MTG-Jamendo instrument (`mtg_jamendo_instrument-discogs-effnet-1`, 40 tags)
- TempoCNN / DeepTemp (`deeptemp-k16-3`)

**License:** three separate components, three separate licenses:

- **MuseID code** (this repo): MIT — see [LICENSE](LICENSE).
- **Essentia library** (the `essentia-tensorflow` dependency): **AGPLv3**
  for non-commercial use, from MTG-UPF. It is installed as a separate package
  and is not redistributed by this repo; if you distribute a bundled build
  combining MuseID with Essentia, AGPL terms apply to that combined
  distribution. MTG also sells commercial Essentia licenses.
- **Model weights and their training data**: published by MTG-UPF under
  **CC BY-NC-SA 4.0** (non-commercial, share-alike, attribution). They are
  downloaded at runtime and are not redistributed in this repository; each
  weight is verified against a pinned SHA-256 digest in
  [`src/museid/models.py`](src/museid/models.py).

So the MIT code license does not clear commercial use of the models: using
MuseID with these weights commercially requires MTG's permission (a
proprietary license). See MTG's
[licensing page](https://essentia.upf.edu/licensing_information.html).

Model cache location: `./models` by default, or `$MUSEID_MODELS_DIR`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `MUSEID_MODELS_DIR` | `./models` | Model weight cache |
| `MUSEID_MAX_SECONDS` | `600` | Maximum audio seconds analysed |
| `MUSEID_MAX_UPLOAD_MB` | `200` | Web upload limit |

## Limitations

- **Time signature** is an estimate from beat accents. 6/8 versus 2/4 and
  3/4 versus 6/8 can be ambiguous; read the candidate list and confidence.
- **Chords** are experimental. They work best on clear, sustained harmony and
  are computed only for the first 120 seconds.
- **Genre** labels are dataset taxonomies, not truths. A track can legitimately
  sit between tags; multi-label scores are more informative than the top label.
- **Mood** heads are binary classifiers trained on Western popular music; they
  do not cover the full emotional range and can disagree with each other.
- **Tempo** octave disagreements are resolved in favour of the beat tracker.
  This fixes most double-time errors, but a genuinely fast track (for example
  drum & bass around 174 BPM) can still be interpreted as 87 BPM. Check
  `global_bpm`, `beat_tracker_bpm` and the candidate list when the pulse matters.
- **Embedded tags** are read with `ffprobe`. WAV files without metadata, or
  formats with non-standard tags, fall back to the filename.
- **Long files** are truncated to the first 10 minutes by default.
- Analysis is CPU-friendly but the first run pays a model-download and
  TensorFlow startup cost. Expect a few seconds per track afterwards.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

Tests use synthetic audio and temporary files, and do not download model
weights. They cover config/Camelot mapping, metadata extraction, audio decoding,
key/tempo/meter/chord estimators including octave correction, the model registry,
and the FastAPI upload/error paths.

Project layout:

```
src/museid/
  analysis.py   orchestration and result construction
  audio.py      ffmpeg/ffprobe decoding, resampling
  features.py   key, tempo, meter, chords, audio features
  models.py     pinned model registry, download, TensorFlow inference
  schema.py     shared Pydantic schema
  report.py     Rich terminal renderer
  cli.py        Typer commands
  web.py        FastAPI app and API
  static/       local browser UI
tests/
```

## Privacy

There is no telemetry and no upload endpoint other than your own local server.
The only network access is the one-time model download from
`essentia.upf.edu` (and `librosa` sample data if you use the test samples).
Uploaded audio is written to a temporary file, analysed, then deleted.
