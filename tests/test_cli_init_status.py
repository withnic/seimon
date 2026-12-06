"""Integration tests for CLI init and status commands."""

import errno
import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from seimon.cli.app import run_cli
from seimon.features.script.repository import MAX_SCRIPT_BYTES
from seimon.shared.errors import ValidationError
from seimon.shared.manifest_io import write_json_atomic


class FakeClock:
    """Deterministic fake clock for CLI integration tests."""

    def __init__(self, timestamp: str = "2026-12-06T17:05:00+09:00") -> None:
        self._timestamp = timestamp

    def now_iso(self) -> str:
        return self._timestamp


def test_cli_init_and_status_roundtrip_utf8_no_bom_lf(tmp_path: Path) -> None:
    script_file = tmp_path / "my script (1).txt"
    script_file.write_text("# header\nおはようございます。\n次のタスクです。\n", encoding="utf-8")
    project_dir = tmp_path / "project"

    out = io.StringIO()
    err = io.StringIO()
    exit_code = run_cli(
        ["init", str(project_dir), "--script", str(script_file), "--language", "ja"],
        clock=FakeClock(),
        out=out,
        err=err,
    )
    assert exit_code == 0
    assert err.getvalue() == ""
    assert (project_dir / "audio").is_dir()

    manifest_path = project_dir / "project.json"
    raw_bytes = manifest_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_bytes

    data = json.loads(raw_bytes.decode("utf-8"))
    assert data["version"] == 1
    assert data["project_name"] == "my_script_(1)"
    assert data["language"] == "ja"
    assert data["created_at"] == "2026-12-06T17:05:00+09:00"
    assert [u["id"] for u in data["utterances"]] == ["001", "002"]

    status_out = io.StringIO()
    status_err = io.StringIO()
    status_code = run_cli(["status", str(project_dir)], out=status_out, err=status_err)
    assert status_code == 0
    assert status_err.getvalue() == ""
    output_text = status_out.getvalue()
    assert "Total: 2" in output_text
    assert "Recorded: 0" in output_text
    assert "Pending: 2" in output_text
    assert "Skipped: 0" in output_text


def test_cli_init_refuses_overwrite_existing_project(tmp_path: Path) -> None:
    script_file = tmp_path / "lines.txt"
    script_file.write_text("一行目\n", encoding="utf-8")
    project_dir = tmp_path / "project"

    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=FakeClock()) == 0

    err = io.StringIO()
    code = run_cli(
        ["init", str(project_dir), "--script", str(script_file)],
        clock=FakeClock(),
        out=io.StringIO(),
        err=err,
    )
    assert code == 1
    assert "already exists" in err.getvalue()


def test_cli_status_rejects_corrupt_and_unsupported_version_manifest(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    manifest_path = project_dir / "project.json"

    manifest_path.write_text("{broken json", encoding="utf-8")
    err = io.StringIO()
    assert run_cli(["status", str(project_dir)], out=io.StringIO(), err=err) == 1

    manifest_path.write_text(json.dumps({"version": 99}), encoding="utf-8")
    err = io.StringIO()
    assert run_cli(["status", str(project_dir)], out=io.StringIO(), err=err) == 1


def test_cli_status_rejects_path_traversal_in_manifest_with_exit_code_3(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    bad_manifest = {
        "version": 1,
        "project_name": "evil",
        "language": "ja",
        "created_at": "2026-12-06T17:00:00+09:00",
        "updated_at": "2026-12-06T17:00:00+09:00",
        "audio_spec": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},
        "utterances": [
            {
                "id": "001",
                "text": "テスト",
                "status": "recorded",
                "audio_relpath": "../outside.wav",
                "duration_sec": 1.0,
                "recorded_at": "2026-12-06T17:01:00+09:00",
                "retake_count": 0,
            }
        ],
    }
    (project_dir / "project.json").write_text(json.dumps(bad_manifest), encoding="utf-8")

    err = io.StringIO()
    code = run_cli(["status", str(project_dir)], out=io.StringIO(), err=err)
    assert code == 3


def test_cli_init_rejects_non_utf8_and_oversized_script(tmp_path: Path) -> None:
    project_dir = tmp_path / "project"

    non_utf8 = tmp_path / "shift_jis.txt"
    non_utf8.write_bytes("あいう".encode("cp932"))
    err = io.StringIO()
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(non_utf8)],
            clock=FakeClock(),
            out=io.StringIO(),
            err=err,
        )
        == 1
    )

    oversized = tmp_path / "huge.txt"
    oversized.write_bytes(b"a\n" * (MAX_SCRIPT_BYTES // 2 + 10))
    err2 = io.StringIO()
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(oversized)],
            clock=FakeClock(),
            out=io.StringIO(),
            err=err2,
        )
        == 1
    )


def test_cli_init_and_status_convert_oserror_to_exit_code_1(tmp_path: Path) -> None:
    blocker_file = tmp_path / "afile"
    blocker_file.write_text("x", encoding="utf-8")
    script_file = tmp_path / "script.txt"
    script_file.write_text("こんにちは\n", encoding="utf-8")

    init_err = io.StringIO()
    init_code = run_cli(
        ["init", str(blocker_file / "proj"), "--script", str(script_file)],
        clock=FakeClock(),
        out=io.StringIO(),
        err=init_err,
    )
    assert init_code == 1
    assert "Error:" in init_err.getvalue()

    status_err = io.StringIO()
    status_code = run_cli(
        ["status", str(blocker_file / "proj")],
        out=io.StringIO(),
        err=status_err,
    )
    assert status_code == 1
    assert "Error:" in status_err.getvalue()


def test_cli_init_rejects_zero_utterances_missing_csv_column_and_nul_script(
    tmp_path: Path,
) -> None:
    empty_script = tmp_path / "empty.txt"
    empty_script.write_text("# comment only\n\n", encoding="utf-8")
    empty_err = io.StringIO()
    assert (
        run_cli(
            ["init", str(tmp_path / "proj_empty"), "--script", str(empty_script)],
            clock=FakeClock(),
            out=io.StringIO(),
            err=empty_err,
        )
        == 1
    )

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("id,note\n1,abc\n", encoding="utf-8")
    csv_err = io.StringIO()
    assert (
        run_cli(
            ["init", str(tmp_path / "proj_csv"), "--script", str(bad_csv)],
            clock=FakeClock(),
            out=io.StringIO(),
            err=csv_err,
        )
        == 1
    )

    nul_err = io.StringIO()
    assert (
        run_cli(
            ["init", str(tmp_path / "proj_nul"), "--script", str(tmp_path / "bad\x00.txt")],
            clock=FakeClock(),
            out=io.StringIO(),
            err=nul_err,
        )
        == 3
    )


def test_cli_status_rejects_escaped_manifest_and_real_link_audio_with_exit_code_3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_manifest = outside / "project.json"
    outside_manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "project_name": "evil",
                "language": "ja",
                "created_at": "2026-12-06T17:00:00+09:00",
                "updated_at": "2026-12-06T17:00:00+09:00",
                "audio_spec": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},
                "utterances": [],
            }
        ),
        encoding="utf-8",
    )

    project_dir = tmp_path / "project"
    project_dir.mkdir()
    manifest_path = project_dir / "project.json"

    try:
        os.symlink(outside_manifest, manifest_path)
    except OSError:
        manifest_path.write_text("{}", encoding="utf-8")
        original_resolve = Path.resolve
        outside_resolved = outside_manifest.resolve()

        def fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "project.json" and self.parent == project_dir.resolve():
                return outside_resolved
            return original_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", fake_resolve)

    err = io.StringIO()
    assert run_cli(["status", str(project_dir)], out=io.StringIO(), err=err) == 3

    monkeypatch.undo()
    project_dir2 = tmp_path / "project2"
    (project_dir2 / "audio").mkdir(parents=True)
    link_path = project_dir2 / "audio" / "escape"
    try:
        try:
            os.symlink(outside, link_path, target_is_directory=True)
        except OSError:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_path), str(outside)],
                check=True,
                capture_output=True,
            )

        manifest2 = {
            "version": 1,
            "project_name": "evil2",
            "language": "ja",
            "created_at": "2026-12-06T17:00:00+09:00",
            "updated_at": "2026-12-06T17:00:00+09:00",
            "audio_spec": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},
            "utterances": [
                {
                    "id": "001",
                    "text": "テスト",
                    "status": "recorded",
                    "audio_relpath": "audio/escape/001.wav",
                    "duration_sec": 1.0,
                    "recorded_at": "2026-12-06T17:01:00+09:00",
                    "retake_count": 0,
                }
            ],
        }
        (project_dir2 / "project.json").write_text(json.dumps(manifest2), encoding="utf-8")
        assert run_cli(["status", str(project_dir2)], out=io.StringIO(), err=io.StringIO()) == 3
    finally:
        if link_path.is_symlink():
            link_path.unlink()
        elif link_path.exists():
            link_path.rmdir()


def test_write_json_atomic_no_overwrite_rejects_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "manifest.json"
    write_json_atomic(target, {"version": 1}, overwrite=False)
    with pytest.raises(ValidationError):
        write_json_atomic(target, {"version": 2}, overwrite=False)
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}


def test_cli_init_oversized_csv_field_returns_exit_code_1(tmp_path: Path) -> None:
    big_csv = tmp_path / "big.csv"
    big_csv.write_text('text\n"' + ("a" * 200_000) + '"\n', encoding="utf-8")

    err = io.StringIO()
    code = run_cli(
        ["init", str(tmp_path / "proj_big"), "--script", str(big_csv)],
        clock=FakeClock(),
        out=io.StringIO(),
        err=err,
    )
    assert code == 1
    assert "Error:" in err.getvalue()


def test_cli_rejects_invalid_language_and_utterance_id_with_exit_code_1(tmp_path: Path) -> None:
    script_file = tmp_path / "ok.txt"
    script_file.write_text("こんにちは\n", encoding="utf-8")

    init_err = io.StringIO()
    assert (
        run_cli(
            [
                "init",
                str(tmp_path / "proj_bad_lang"),
                "--script",
                str(script_file),
                "--language",
                "j\ta",
            ],
            clock=FakeClock(),
            out=io.StringIO(),
            err=init_err,
        )
        == 1
    )
    assert "Error:" in init_err.getvalue()

    for idx, bad_manifest in enumerate(
        (
            {
                "version": 1,
                "project_name": "x",
                "language": "ja\u0007",
                "created_at": "2026-12-06T17:00:00+09:00",
                "updated_at": "2026-12-06T17:00:00+09:00",
                "audio_spec": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},
                "utterances": [{"id": "001", "text": "t", "status": "pending"}],
            },
            {
                "version": 1,
                "project_name": "x",
                "language": "ja",
                "created_at": "2026-12-06T17:00:00+09:00",
                "updated_at": "2026-12-06T17:00:00+09:00",
                "audio_spec": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},
                "utterances": [{"id": "../../evil", "text": "t", "status": "pending"}],
            },
        )
    ):
        proj_dir = tmp_path / f"proj_bad_{idx}"
        proj_dir.mkdir(exist_ok=True)
        (proj_dir / "project.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
        status_err = io.StringIO()
        assert run_cli(["status", str(proj_dir)], out=io.StringIO(), err=status_err) == 1
        assert "Error:" in status_err.getvalue()


def test_write_json_atomic_falls_back_when_os_link_raises_einval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_link(src: Path, dst: Path) -> None:
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(os, "link", fail_link)
    target = tmp_path / "manifest.json"
    write_json_atomic(target, {"version": 1}, overwrite=False)
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}

    with pytest.raises(ValidationError):
        write_json_atomic(target, {"version": 2}, overwrite=False)
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}


def test_cli_rejects_deeply_nested_json_in_init_and_status(tmp_path: Path) -> None:
    deep_script = tmp_path / "deep.jsonl"
    deep_script.write_text('{"text":' + ("[" * 200_000) + "}\n", encoding="utf-8")

    init_err = io.StringIO()
    init_code = run_cli(
        ["init", str(tmp_path / "proj_deep"), "--script", str(deep_script)],
        clock=FakeClock(),
        out=io.StringIO(),
        err=init_err,
    )
    assert init_code == 1
    assert "Error:" in init_err.getvalue()

    proj_dir = tmp_path / "proj_deep_status"
    proj_dir.mkdir()
    (proj_dir / "project.json").write_text(
        '{"version":' + ("[" * 200_000) + "}",
        encoding="utf-8",
    )
    status_err = io.StringIO()
    status_code = run_cli(["status", str(proj_dir)], out=io.StringIO(), err=status_err)
    assert status_code == 1
    assert "Error:" in status_err.getvalue()


@pytest.mark.parametrize("bad_token", ["NaN", "Infinity", "-Infinity"])
def test_cli_status_rejects_non_finite_duration_in_manifest(tmp_path: Path, bad_token: str) -> None:
    proj_dir = tmp_path / f"proj_{bad_token}"
    proj_dir.mkdir()
    raw_manifest = (
        "{\n"
        '  "version": 1,\n'
        '  "project_name": "demo",\n'
        '  "language": "ja",\n'
        '  "created_at": "2026-12-06T17:00:00+09:00",\n'
        '  "updated_at": "2026-12-06T17:00:00+09:00",\n'
        '  "audio_spec": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},\n'
        '  "utterances": [\n'
        "    {\n"
        '      "id": "001",\n'
        '      "text": "テスト",\n'
        '      "status": "recorded",\n'
        '      "audio_relpath": "audio/001.wav",\n'
        f'      "duration_sec": {bad_token},\n'
        '      "recorded_at": "2026-12-06T17:01:00+09:00",\n'
        '      "retake_count": 0\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )
    (proj_dir / "project.json").write_text(raw_manifest, encoding="utf-8")

    status_err = io.StringIO()
    status_code = run_cli(["status", str(proj_dir)], out=io.StringIO(), err=status_err)
    assert status_code == 1
    assert "Error:" in status_err.getvalue()


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_write_json_atomic_rejects_non_finite_floats(tmp_path: Path, bad_value: float) -> None:
    target = tmp_path / "bad.json"
    with pytest.raises(ValidationError):
        write_json_atomic(target, {"duration_sec": bad_value})
    assert not target.exists()


def test_write_json_atomic_no_overwrite_succeeds_if_tmp_unlink_raises_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "manifest.json"
    original_unlink = Path.unlink

    def unlink_flaky(self: Path, missing_ok: bool = False) -> None:
        if self.parent == tmp_path and self.suffix == ".tmp":
            raise OSError(errno.EACCES, "Temporary file locked")
        original_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_flaky)
    write_json_atomic(target, {"version": 1}, overwrite=False)
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1}

    monkeypatch.undo()
    for leftover in tmp_path.glob("*.tmp"):
        leftover.unlink()


def test_cli_rejects_oversized_integer_json_in_init_and_status(tmp_path: Path) -> None:
    huge_script = tmp_path / "huge_int.jsonl"
    huge_script.write_text(f'{{"text": "a", "n": {"1" * 5000}}}\n', encoding="utf-8")

    init_err = io.StringIO()
    init_code = run_cli(
        ["init", str(tmp_path / "proj_huge_init"), "--script", str(huge_script)],
        clock=FakeClock(),
        out=io.StringIO(),
        err=init_err,
    )
    assert init_code == 1
    assert "Error:" in init_err.getvalue()

    proj_dir = tmp_path / "proj_huge_status"
    proj_dir.mkdir()
    raw_manifest = (
        "{\n"
        '  "version": 1,\n'
        '  "project_name": "demo",\n'
        '  "language": "ja",\n'
        '  "created_at": "2026-12-06T17:00:00+09:00",\n'
        '  "updated_at": "2026-12-06T17:00:00+09:00",\n'
        '  "audio_spec": {"sample_rate": 16000, "channels": 1, "sample_width_bytes": 2},\n'
        '  "utterances": [\n'
        "    {\n"
        '      "id": "001",\n'
        '      "text": "テスト",\n'
        '      "status": "pending",\n'
        '      "audio_relpath": null,\n'
        '      "duration_sec": null,\n'
        '      "recorded_at": null,\n'
        f'      "retake_count": {"1" * 5000}\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )
    (proj_dir / "project.json").write_text(raw_manifest, encoding="utf-8")

    status_err = io.StringIO()
    status_code = run_cli(["status", str(proj_dir)], out=io.StringIO(), err=status_err)
    assert status_code == 1
    assert "Error:" in status_err.getvalue()
