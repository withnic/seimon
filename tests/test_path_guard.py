"""Security boundary tests for seimon.shared.path_guard."""

import os
import subprocess
from pathlib import Path

import pytest

from seimon.shared.errors import SecurityBoundaryError
from seimon.shared.path_guard import (
    ensure_within_root,
    reject_nul_bytes,
    resolve_within_root,
    sanitize_filename,
)


def test_resolve_within_root_accepts_valid_relative_paths(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    resolved = resolve_within_root(root, "audio/001.wav")
    assert resolved == root.resolve() / "audio" / "001.wav"


@pytest.mark.parametrize(
    "bad_rel",
    [
        "",
        "   ",
        "../outside.wav",
        "audio/../../outside.wav",
        "..\\outside.wav",
        "/etc/passwd",
        "\\Windows\\System32\\cmd.exe",
        "C:\\temp\\evil.wav",
        "C:evil.wav",
        "audio/001\x00.wav",
    ],
)
def test_resolve_within_root_rejects_traversal_absolute_and_nul(
    tmp_path: Path, bad_rel: str
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    with pytest.raises(SecurityBoundaryError):
        resolve_within_root(root, bad_rel)


def test_reject_nul_bytes_raises_on_nul() -> None:
    with pytest.raises(SecurityBoundaryError):
        reject_nul_bytes("foo\x00bar")


def test_resolve_within_root_rejects_symlink_escape_via_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    root_resolved = root.resolve()
    outside_target = (outside / "secret.wav").resolve()

    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "escape.wav":
            return outside_target
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    with pytest.raises(SecurityBoundaryError):
        resolve_within_root(root_resolved, "audio/escape.wav")


def test_resolve_within_root_rejects_real_link_escape(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    audio_dir = root / "audio"
    outside = tmp_path / "outside"
    audio_dir.mkdir(parents=True)
    outside.mkdir()
    link_path = audio_dir / "escape"

    try:
        try:
            os.symlink(outside, link_path, target_is_directory=True)
        except OSError:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_path), str(outside)],
                check=True,
                capture_output=True,
            )

        with pytest.raises(SecurityBoundaryError):
            resolve_within_root(root, "audio/escape/x.wav")
    finally:
        if link_path.is_symlink():
            link_path.unlink()
        elif link_path.exists():
            link_path.rmdir()


def test_ensure_within_root_rejects_outside_and_traversal(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()

    with pytest.raises(SecurityBoundaryError):
        ensure_within_root(root, outside / "file.wav")

    with pytest.raises(SecurityBoundaryError):
        ensure_within_root(root, root / ".." / "outside" / "file.wav")

    assert ensure_within_root(root, root / "audio" / "001.wav") == (
        root.resolve() / "audio" / "001.wav"
    )


def test_sanitize_filename_handles_invalid_and_reserved_names() -> None:
    assert sanitize_filename("my:voice*script?.txt") == "my_voice_script_.txt"
    assert sanitize_filename("   ...   ") == "seimon_project"
    assert sanitize_filename("CON") == "seimon_project"
    assert sanitize_filename("com1.txt") == "seimon_project"
    with pytest.raises(SecurityBoundaryError):
        sanitize_filename("bad\x00name")
