"""MuseID — local music analysis with machine-learning models."""

from __future__ import annotations

import os

# Keep TensorFlow's C++ logging quiet before essentia/tensorflow import.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Silence Essentia's info banner before importing essentia.standard elsewhere.
try:
    import essentia as _essentia

    _essentia.log.infoActive = False
    if hasattr(_essentia.log, "warningActive"):
        _essentia.log.warningActive = False
except Exception:  # pragma: no cover - Essentia is a hard dependency at runtime
    pass

__version__ = "0.1.0"
