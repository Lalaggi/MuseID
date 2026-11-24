"""Model registry integrity and offline status helpers."""

from __future__ import annotations

from pathlib import Path

from museid.models import (
    HEAD_GROUPS,
    MODEL_GROUPS,
    REMOTE_FILES,
    ModelBundle,
    ensure_models,
    models_status,
)


def test_every_group_file_is_pinned() -> None:
    referenced = set()
    for group in MODEL_GROUPS.values():
        assert group.files
        assert group.pb in group.files
        assert group.pb.endswith(".pb")
        referenced.update(group.files)
    assert referenced <= set(REMOTE_FILES)


def test_pinned_metadata_is_well_formed() -> None:
    for filename, (size, digest) in REMOTE_FILES.items():
        assert size > 0, filename
        assert len(digest) == 64, filename
        int(digest, 16)
        assert filename.endswith((".pb", ".json"))


def test_head_groups_exist() -> None:
    assert HEAD_GROUPS
    for key in HEAD_GROUPS:
        assert key in MODEL_GROUPS


def test_models_status_reports_missing(tmp_path: Path) -> None:
    status = models_status(tmp_path)
    assert len(status) == len(MODEL_GROUPS)
    assert all(item["ready"] is False for item in status)
    assert all(item["files"] for item in status)


def test_models_status_reports_truncated_file(tmp_path: Path) -> None:
    group = MODEL_GROUPS["tempo"]
    (tmp_path / group.pb).write_bytes(b"truncated")
    status = {item["key"]: item for item in models_status(tmp_path)}
    assert status["tempo"]["ready"] is False
    assert status["tempo"]["files"][0]["size"] == REMOTE_FILES[group.pb][0]


def test_ensure_models_noop_without_groups(tmp_path: Path) -> None:
    paths = ensure_models(keys=[], models_dir=tmp_path, progress=False)
    assert paths == {}
    assert tmp_path.exists()


def test_bundle_starts_unloaded(tmp_path: Path) -> None:
    bundle = ModelBundle(models_dir=tmp_path)
    assert bundle.loaded is False
    assert bundle.model_names
