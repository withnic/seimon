"""Integration tests for seimon.features.ju_import.repository on tmp_path."""

import os
import subprocess
from pathlib import Path

import pytest
from ju_export_helpers import (
    make_empty_project,
    make_ju_export,
    make_script_project,
    manifest_line,
    read_project_json,
    write_wav,
)

from seimon.features.ju_import.repository import JuImportRepository
from seimon.features.ju_import.service import new_empty_project
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import Project, UtteranceStatus
from seimon.features.script.repository import ScriptRepository
from seimon.shared.errors import SecurityBoundaryError, SeimonError, ValidationError

NOW = "2026-12-15T12:00:00+09:00"


def _prepare_and_apply(project_dir: Path, dataset_dir: Path, repo: JuImportRepository) -> Project:
    project = ScriptRepository().load_project(project_dir)
    prepared = repo.prepare(project, dataset_dir)
    return repo.apply(project_dir, project, prepared, NOW)


def _audio_files(project_dir: Path) -> list[str]:
    audio = project_dir / "audio"
    return sorted(p.name for p in audio.iterdir()) if audio.exists() else []


def _make_link(link: Path, target: Path, *, is_dir: bool) -> None:
    """Create a symlink, falling back to a directory junction on Windows, else skip."""
    try:
        os.symlink(target, link, target_is_directory=is_dir)
        return
    except OSError:
        pass
    if is_dir and os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
        )
        return
    pytest.skip("Cannot create a symlink in this environment")


# ---- importing and merging --------------------------------------------------------------


def test_import_adds_wavs_and_utterances_to_existing_project(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    dataset = make_ju_export(
        tmp_path / "ju",
        [
            manifest_line("b", recorded_at="2026-12-02T00:00:00Z"),
            manifest_line("a", recorded_at="2026-12-01T00:00:00Z"),
        ],
    )

    result = _prepare_and_apply(project_dir, dataset, JuImportRepository())

    assert [u.id for u in result.utterances] == ["001", "002", "003"]
    assert [u.source_id for u in result.utterances] == [None, "ju:a", "ju:b"]
    assert result.updated_at == NOW
    added = result.utterances[1]
    assert added.status == UtteranceStatus.RECORDED
    assert added.duration_sec == pytest.approx(0.3)
    assert added.recorded_at == "2026-12-01T00:00:00Z"
    assert (project_dir / "audio" / "002.wav").read_bytes() == (
        dataset / "audio" / "a.wav"
    ).read_bytes()
    assert _audio_files(project_dir) == ["002.wav", "003.wav"]

    data = read_project_json(project_dir)
    assert "source_id" not in data["utterances"][0]
    assert data["utterances"][2]["source_id"] == "ju:b"
    assert ScriptRepository().load_project(project_dir) == result


def test_second_import_changes_nothing_and_edited_text_updates_only_text(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    entries = [manifest_line("a", "最初の文言"), manifest_line("b")]
    dataset = make_ju_export(tmp_path / "ju", entries)
    repo = JuImportRepository()
    first = _prepare_and_apply(project_dir, dataset, repo)
    manifest_bytes = (project_dir / "project.json").read_bytes()
    wav_bytes = (project_dir / "audio" / "002.wav").read_bytes()

    project = ScriptRepository().load_project(project_dir)
    prepared = repo.prepare(project, dataset)
    assert not prepared.plan.has_changes
    assert len(prepared.plan.skip) == 2
    again = repo.apply(project_dir, project, prepared, "2027-01-01T00:00:00+09:00")
    assert again == first
    assert (project_dir / "project.json").read_bytes() == manifest_bytes

    edited = make_ju_export(
        tmp_path / "ju2",
        [manifest_line("a", "直した文言"), manifest_line("b")],
        wavs=[],
    )
    write_wav(edited / "audio" / "a.wav", 1.0)
    write_wav(edited / "audio" / "b.wav", 1.0)
    project = ScriptRepository().load_project(project_dir)
    prepared = repo.prepare(project, edited)
    assert prepared.plan.update == [("002", "直した文言")]
    assert prepared.plan.add == []
    updated = repo.apply(project_dir, project, prepared, NOW)

    target = updated.utterances[1]
    assert target.text == "直した文言"
    assert target.duration_sec == first.utterances[1].duration_sec
    assert target.recorded_at == first.utterances[1].recorded_at
    assert (project_dir / "audio" / "002.wav").read_bytes() == wav_bytes
    assert len(updated.utterances) == 3


# ---- per-utterance rejections -----------------------------------------------------------


def test_invalid_wavs_and_file_names_reject_only_that_utterance(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_empty_project(project_dir)
    ids = ["ok", "rate", "stereo", "short", "long", "truncated", "missing", "garbage"]
    entries = [manifest_line(i) for i in ids]
    entries.append(manifest_line("path", file_name="audio/../path.wav"))
    dataset = make_ju_export(tmp_path / "ju", entries, wavs=["ok"])
    audio = dataset / "audio"
    write_wav(audio / "rate.wav", 1.0, sample_rate=8000)
    write_wav(audio / "stereo.wav", 1.0, channels=2)
    write_wav(audio / "short.wav", 0.1)
    write_wav(audio / "long.wav", 31.0)
    write_wav(audio / "truncated.wav", 1.0)
    full = (audio / "truncated.wav").read_bytes()
    (audio / "truncated.wav").write_bytes(full[:1045])
    (audio / "garbage.wav").write_bytes(b"not a wav file")
    write_wav(audio / "path.wav")

    repo = JuImportRepository()
    project = ScriptRepository().load_project(project_dir)
    prepared = repo.prepare(project, dataset)

    assert [u.ju_id for u in prepared.plan.add] == ["ok"]
    rejected_lines = [line for line, _ in prepared.plan.reject]
    assert rejected_lines == list(range(2, 10))
    assert "'file_name'" in prepared.plan.reject[-1][1]

    result = repo.apply(project_dir, project, prepared, NOW)
    assert [u.source_id for u in result.utterances] == ["ju:ok"]
    assert _audio_files(project_dir) == ["001.wav"]


def test_symlinked_wav_is_rejected(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_empty_project(project_dir)
    outside = tmp_path / "outside"
    write_wav(outside / "linked.wav")
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("linked")], wavs=[])
    (dataset / "audio").mkdir()
    try:
        _make_link(dataset / "audio" / "linked.wav", outside / "linked.wav", is_dir=False)
    except pytest.skip.Exception:
        (dataset / "audio").rmdir()
        _make_link(dataset / "audio", outside, is_dir=True)

    project = ScriptRepository().load_project(project_dir)
    prepared = JuImportRepository().prepare(project, dataset)
    assert prepared.plan.add == []
    assert len(prepared.plan.reject) == 1
    assert "invalid audio" in prepared.plan.reject[0][1]


# ---- whole-import failures --------------------------------------------------------------


def test_manifest_missing_too_large_or_not_utf8_stops(tmp_path: Path) -> None:
    project = new_empty_project("demo", "ja", NOW)
    repo = JuImportRepository()

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValidationError, match="ju の書き出しフォルダではありません"):
        repo.prepare(project, empty_dir)
    with pytest.raises(ValidationError, match="ju の書き出しフォルダではありません"):
        repo.prepare(project, tmp_path / "does-not-exist")

    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])
    size = (dataset / "ju_manifest.jsonl").stat().st_size
    with pytest.raises(ValidationError, match="size limit"):
        JuImportRepository(max_manifest_bytes=size - 1).prepare(project, dataset)
    assert JuImportRepository(max_manifest_bytes=size).prepare(project, dataset).plan.add

    (dataset / "ju_manifest.jsonl").write_bytes(b"\xef\xbb\xbf" + b'{"a": "\xff"}\n')
    with pytest.raises(ValidationError, match="UTF-8"):
        repo.prepare(project, dataset)


def test_manifest_with_bom_is_accepted(tmp_path: Path) -> None:
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])
    manifest = dataset / "ju_manifest.jsonl"
    manifest.write_bytes(b"\xef\xbb\xbf" + manifest.read_bytes())
    prepared = JuImportRepository().prepare(new_empty_project("demo", "ja", NOW), dataset)
    assert [u.ju_id for u in prepared.plan.add] == ["a"]
    assert prepared.plan.reject == []


def test_symlinked_manifest_is_a_boundary_violation(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    make_ju_export(outside, [manifest_line("a")])
    dataset = tmp_path / "ju"
    dataset.mkdir()
    link = dataset / "ju_manifest.jsonl"
    try:
        os.symlink(outside / "ju_manifest.jsonl", link)
    except OSError:
        # Without symlink privilege on Windows, a junction named like the manifest is still a
        # real link out of the dataset folder and must be rejected before it is read.
        _make_link(link, outside, is_dir=True)
    try:
        with pytest.raises(SecurityBoundaryError):
            JuImportRepository().prepare(new_empty_project("demo", "ja", NOW), dataset)
    finally:
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            link.rmdir()


def test_apply_aborts_when_project_changed_after_planning(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])
    repo = JuImportRepository()
    project = ScriptRepository().load_project(project_dir)
    prepared = repo.prepare(project, dataset)

    changed = ScriptRepository().load_project(project_dir)
    changed.utterances[0].text = "別の人が直した"
    ScriptRepository().save_project(project_dir, changed)
    assert ScriptRepository().load_project(project_dir).updated_at == project.updated_at
    before = (project_dir / "project.json").read_bytes()

    with pytest.raises(ValidationError, match="プロジェクトが変更されました"):
        repo.apply(project_dir, project, prepared, NOW)
    assert (project_dir / "project.json").read_bytes() == before
    assert _audio_files(project_dir) == []


def test_apply_aborts_when_a_target_wav_already_exists(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a"), manifest_line("b")])
    leftover = project_dir / "audio" / "003.wav"
    write_wav(leftover, 1.0)
    leftover_bytes = leftover.read_bytes()
    before = (project_dir / "project.json").read_bytes()

    repo = JuImportRepository()
    project = ScriptRepository().load_project(project_dir)
    prepared = repo.prepare(project, dataset)
    with pytest.raises(ValidationError, match="audio/003.wav"):
        repo.apply(project_dir, project, prepared, NOW)

    assert _audio_files(project_dir) == ["003.wav"]
    assert leftover.read_bytes() == leftover_bytes
    assert (project_dir / "project.json").read_bytes() == before


class FailingWavRepository(WavRepository):
    """WavRepository whose Nth write fails after the file may have been partially handled."""

    def __init__(self, fail_on_write: int) -> None:
        self._fail_on_write = fail_on_write
        self.writes = 0

    def write_wav_atomic(self, project_dir, audio_relpath, buffer, expected_spec=None):  # type: ignore[override]
        self.writes += 1
        if self.writes == self._fail_on_write:
            raise ValidationError("simulated disk full")
        return super().write_wav_atomic(project_dir, audio_relpath, buffer, expected_spec)


class FailingScriptRepository(ScriptRepository):
    """ScriptRepository whose project.json writes fail."""

    def save_project(self, project_dir, project):  # type: ignore[override]
        raise ValidationError("simulated project.json write failure")

    def save_new_project(self, project_dir, project):  # type: ignore[override]
        raise ValidationError("simulated project.json write failure")


def test_failure_during_audio_writes_removes_written_audio(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    entries = [manifest_line(i) for i in ("a", "b", "c")]
    dataset = make_ju_export(tmp_path / "ju", entries)
    before = (project_dir / "project.json").read_bytes()

    wav_repo = FailingWavRepository(fail_on_write=3)
    with pytest.raises(ValidationError, match="simulated disk full"):
        _prepare_and_apply(project_dir, dataset, JuImportRepository(wav_repo=wav_repo))

    assert wav_repo.writes == 3
    assert _audio_files(project_dir) == []
    assert (project_dir / "project.json").read_bytes() == before


def test_failure_writing_project_json_removes_written_audio(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a"), manifest_line("b")])
    before = (project_dir / "project.json").read_bytes()

    repo = JuImportRepository(script_repo=FailingScriptRepository())
    with pytest.raises(ValidationError, match="simulated project.json"):
        _prepare_and_apply(project_dir, dataset, repo)

    assert _audio_files(project_dir) == []
    assert (project_dir / "project.json").read_bytes() == before


# ---- creating a new project -------------------------------------------------------------


def _create(project_dir: Path, dataset: Path, repo: JuImportRepository | None = None) -> Project:
    active = repo if repo is not None else JuImportRepository()
    base = new_empty_project("ju data", "ja", NOW)
    prepared = active.prepare(base, dataset)
    return active.create(project_dir, base, prepared, NOW)


def test_create_new_project_in_missing_or_empty_directory(tmp_path: Path) -> None:
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a"), manifest_line("b")])

    missing = tmp_path / "new1"
    result = _create(missing, dataset)
    assert [u.id for u in result.utterances] == ["001", "002"]
    assert ScriptRepository().load_project(missing) == result
    assert _audio_files(missing) == ["001.wav", "002.wav"]

    empty = tmp_path / "new2"
    empty.mkdir()
    assert _create(empty, dataset).project_name == "ju data"
    assert (empty / "project.json").is_file()


def test_create_refuses_non_empty_dir_missing_parent_and_zero_additions(tmp_path: Path) -> None:
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])

    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "note.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValidationError, match="not empty"):
        _create(occupied, dataset)
    assert sorted(p.name for p in occupied.iterdir()) == ["note.txt"]

    with pytest.raises(ValidationError, match="Parent directory"):
        _create(tmp_path / "no-parent" / "proj", dataset)
    assert not (tmp_path / "no-parent").exists()

    nothing = make_ju_export(tmp_path / "ju-bad", [manifest_line("a", file_name="x.wav")])
    with pytest.raises(ValidationError, match="No utterances"):
        _create(tmp_path / "new", nothing)
    assert not (tmp_path / "new").exists()


def test_create_refuses_linked_project_directory(tmp_path: Path) -> None:
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    _make_link(link, real, is_dir=True)
    try:
        with pytest.raises(SeimonError):
            _create(link, dataset)
        assert list(real.iterdir()) == []
    finally:
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            link.rmdir()


@pytest.mark.parametrize("failing", ["wav", "json"])
def test_create_failure_removes_audio_and_created_directory(tmp_path: Path, failing: str) -> None:
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a"), manifest_line("b")])

    def failing_repo() -> JuImportRepository:
        if failing == "wav":
            return JuImportRepository(wav_repo=FailingWavRepository(fail_on_write=2))
        return JuImportRepository(script_repo=FailingScriptRepository())

    missing = tmp_path / "new"
    with pytest.raises(ValidationError, match="simulated"):
        _create(missing, dataset, failing_repo())
    assert not missing.exists()

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValidationError, match="simulated"):
        _create(empty, dataset, failing_repo())
    assert empty.is_dir()
    assert list(empty.iterdir()) == []
