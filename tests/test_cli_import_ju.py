"""Integration tests for the `seimon import-ju` CLI command."""

import io
from pathlib import Path

import pytest
from ju_export_helpers import (
    FakeClock,
    make_ju_export,
    make_script_project,
    manifest_line,
    read_project_json,
    write_wav,
)

from seimon.cli.app import run_cli


def _run(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    code = run_cli(["import-ju", *argv], clock=FakeClock(), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_dry_run_shows_plan_and_writes_nothing(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    entries = [manifest_line("a"), manifest_line("b", file_name="b.wav")]
    dataset = make_ju_export(tmp_path / "ju", entries)
    before = (project_dir / "project.json").read_bytes()

    code, out, _ = _run([str(project_dir), str(dataset)])

    assert code == 0
    assert "add=1, update=0, skip=0, reject=1" in out
    assert "rejected line 2:" in out
    assert "--apply" in out
    assert (project_dir / "project.json").read_bytes() == before
    assert not (project_dir / "audio" / "002.wav").exists()


def test_apply_imports_then_second_apply_changes_nothing(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a"), manifest_line("b")])

    code, out, _ = _run([str(project_dir), str(dataset), "--apply"])
    assert code == 0
    assert "reopen" in out
    data = read_project_json(project_dir)
    assert [u["id"] for u in data["utterances"]] == ["001", "002", "003"]
    assert (project_dir / "audio" / "003.wav").is_file()
    manifest_bytes = (project_dir / "project.json").read_bytes()

    code, out, _ = _run([str(project_dir), str(dataset), "--apply"])
    assert code == 0
    assert "skip=2" in out
    assert "Nothing to import" in out
    assert (project_dir / "project.json").read_bytes() == manifest_bytes

    status_out = io.StringIO()
    assert run_cli(["status", str(project_dir)], out=status_out) == 0
    assert "Recorded: 2" in status_out.getvalue()


def test_reject_list_is_truncated_to_twenty(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    entries = [manifest_line(f"x{i}", source="other") for i in range(25)]
    dataset = make_ju_export(tmp_path / "ju", entries, wavs=[])

    code, out, _ = _run([str(project_dir), str(dataset)])
    assert code == 0
    assert out.count("  rejected line ") == 20
    assert "rejected line 21:" not in out
    assert "and 5 more" in out


def test_new_creates_project_only_with_apply(tmp_path: Path) -> None:
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])
    target = tmp_path / "fresh"

    code, out, _ = _run([str(target), str(dataset), "--new", "--name", "mine"])
    assert code == 0
    assert "add=1" in out
    assert not target.exists()

    code, out, _ = _run(
        [str(target), str(dataset), "--new", "--name", "mine", "--language", "en", "--apply"]
    )
    assert code == 0
    data = read_project_json(target)
    assert data["project_name"] == "mine"
    assert data["language"] == "en"
    assert data["utterances"][0]["source_id"] == "ju:a"


@pytest.mark.parametrize(
    "extra",
    [
        ["--new"],
        ["--name", "x"],
        ["--language", "ja"],
    ],
)
def test_argument_errors_exit_2(tmp_path: Path, extra: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        _run([str(tmp_path / "p"), str(tmp_path / "ju"), *extra])
    assert exc_info.value.code == 2


def test_failures_exit_1(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    make_script_project(project_dir)

    empty = tmp_path / "empty"
    empty.mkdir()
    code, _, err = _run([str(project_dir), str(empty)])
    assert code == 1
    assert "ju の書き出しフォルダではありません" in err

    bad_utf8 = tmp_path / "bad-utf8"
    bad_utf8.mkdir()
    (bad_utf8 / "ju_manifest.jsonl").write_bytes(b"\xff\xfe")
    assert _run([str(project_dir), str(bad_utf8)])[0] == 1

    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])
    write_wav(project_dir / "audio" / "002.wav", 1.0)
    code, _, err = _run([str(project_dir), str(dataset), "--apply"])
    assert code == 1
    assert "audio/002.wav" in err

    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "x.txt").write_text("x", encoding="utf-8")
    assert _run([str(occupied), str(dataset), "--new", "--name", "n"])[0] == 1

    nothing = make_ju_export(tmp_path / "ju-none", [manifest_line("a", source="x")], wavs=[])
    code, _, _ = _run([str(tmp_path / "new"), str(nothing), "--new", "--name", "n", "--apply"])
    assert code == 1
    assert not (tmp_path / "new").exists()


def test_project_audio_boundary_violation_exits_3(tmp_path: Path) -> None:
    import os
    import subprocess

    project_dir = tmp_path / "proj"
    make_script_project(project_dir)
    dataset = make_ju_export(tmp_path / "ju", [manifest_line("a")])
    outside = tmp_path / "outside"
    outside.mkdir()
    audio = project_dir / "audio"
    audio.rmdir()
    try:
        os.symlink(outside, audio, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            pytest.skip("Cannot create a directory symlink in this environment")
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(audio), str(outside)],
            check=True,
            capture_output=True,
        )
    try:
        code, _, err = _run([str(project_dir), str(dataset), "--apply"])
        assert code == 3
        assert "Error:" in err
        assert list(outside.iterdir()) == []
    finally:
        if audio.is_symlink():
            audio.unlink()
        elif audio.exists():
            audio.rmdir()
