"""Integration tests for CLI init and status commands."""

import io
import json
from pathlib import Path

from seimon.cli.app import run_cli
from seimon.features.script.repository import MAX_SCRIPT_BYTES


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
