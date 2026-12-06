"""Infra and security tests for seimon.features.recording.repository."""

import builtins
import os
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from seimon.features.recording.model import AudioBuffer
from seimon.features.recording.repository import SoundDeviceAudioDevice, WavRepository
from seimon.shared.errors import AudioDeviceError, SecurityBoundaryError, ValidationError


def _make_buffer(
    duration_sec: float = 1.0,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width_bytes: int = 2,
    fill_byte: bytes = b"\x01\x00",
) -> AudioBuffer:
    frames = int(round(duration_sec * sample_rate))
    return AudioBuffer(
        pcm_bytes=fill_byte * (frames * channels),
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width_bytes,
    )


def _write_raw_wav(
    path: Path,
    *,
    sample_rate: int,
    channels: int,
    sample_width_bytes: int,
    frames: bytes,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width_bytes)
        wf.setframerate(sample_rate)
        wf.writeframes(frames)


def test_wav_repository_write_and_read_roundtrip(tmp_path: Path) -> None:
    repo = WavRepository()
    buf = _make_buffer(1.25, fill_byte=b"\x02\x00")
    meta = repo.write_wav_atomic(tmp_path, "audio/001.wav", buf)

    assert meta.sample_rate == 16000
    assert meta.channels == 1
    assert meta.sample_width_bytes == 2
    assert meta.frame_count == 20000
    assert meta.duration_sec == 1.25

    header_meta = repo.read_wav_metadata(tmp_path, "audio/001.wav")
    assert header_meta == meta

    loaded_buf, loaded_meta = repo.read_wav(tmp_path, "audio/001.wav")
    assert loaded_meta == meta
    assert loaded_buf == buf
    assert list((tmp_path / "audio").glob("*.tmp")) == []


@pytest.mark.parametrize(
    ("sr", "ch", "sw", "frame_count"),
    [
        (8000, 1, 2, 8000),  # 8kHz rejected
        (16000, 2, 2, 16000),  # stereo rejected
        (16000, 1, 1, 16000),  # 8-bit rejected
        (16000, 1, 2, 1600),  # 0.1s (< 0.2s) rejected
        (16000, 1, 2, 481600),  # 30.1s (> 30.0s) rejected
    ],
)
def test_wav_repository_rejects_invalid_wav_files(
    tmp_path: Path, sr: int, ch: int, sw: int, frame_count: int
) -> None:
    repo = WavRepository()
    wav_path = tmp_path / "audio" / "bad.wav"
    _write_raw_wav(
        wav_path,
        sample_rate=sr,
        channels=ch,
        sample_width_bytes=sw,
        frames=(b"\x01" * sw) * (frame_count * ch),
    )

    with pytest.raises(ValidationError):
        repo.read_wav_metadata(tmp_path, "audio/bad.wav")
    with pytest.raises(ValidationError):
        repo.read_wav(tmp_path, "audio/bad.wav")


def test_wav_repository_rejects_corrupt_and_missing_wav(tmp_path: Path) -> None:
    repo = WavRepository()
    with pytest.raises(ValidationError):
        repo.read_wav_metadata(tmp_path, "audio/missing.wav")

    corrupt = tmp_path / "audio" / "corrupt.wav"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"NOT_A_WAV")
    with pytest.raises(ValidationError):
        repo.read_wav_metadata(tmp_path, "audio/corrupt.wav")


def test_wav_repository_atomic_replace_preserves_existing_wav_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = WavRepository()
    original_buf = _make_buffer(0.5, fill_byte=b"\x11\x00")
    repo.write_wav_atomic(tmp_path, "audio/003.wav", original_buf)
    target_path = tmp_path / "audio" / "003.wav"
    original_bytes = target_path.read_bytes()

    # Invalid replacement buffer must not touch existing WAV
    with pytest.raises(ValidationError):
        repo.write_wav_atomic(tmp_path, "audio/003.wav", _make_buffer(0.1))
    assert target_path.read_bytes() == original_bytes

    # Failure during os.replace must preserve existing WAV and clean up tmp files
    def fail_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(ValidationError):
        repo.write_wav_atomic(tmp_path, "audio/003.wav", _make_buffer(0.8, fill_byte=b"\x22\x00"))
    assert target_path.read_bytes() == original_bytes
    assert list((tmp_path / "audio").glob("*.tmp")) == []


def test_wav_repository_delete_wav(tmp_path: Path) -> None:
    repo = WavRepository()
    assert repo.delete_wav(tmp_path, "audio/001.wav") is False
    repo.write_wav_atomic(tmp_path, "audio/001.wav", _make_buffer(0.5))
    assert (tmp_path / "audio" / "001.wav").is_file()
    assert repo.delete_wav(tmp_path, "audio/001.wav") is True
    assert not (tmp_path / "audio" / "001.wav").exists()


@pytest.mark.parametrize(
    "bad_rel",
    [
        "../outside.wav",
        "audio/../../outside.wav",
        "/tmp/abs.wav",
        "C:\\temp\\abs.wav",
        "project.json",
        "audio",
        "audio/001\x00.wav",
    ],
)
def test_wav_repository_rejects_path_traversal_and_non_audio_paths(
    tmp_path: Path, bad_rel: str
) -> None:
    repo = WavRepository()
    buf = _make_buffer(0.5)
    with pytest.raises(SecurityBoundaryError):
        repo.write_wav_atomic(tmp_path, bad_rel, buf)
    with pytest.raises(SecurityBoundaryError):
        repo.read_wav_metadata(tmp_path, bad_rel)
    with pytest.raises(SecurityBoundaryError):
        repo.delete_wav(tmp_path, bad_rel)


def test_wav_repository_rejects_real_link_escape(tmp_path: Path) -> None:
    repo = WavRepository()
    project_dir = tmp_path / "project"
    audio_dir = project_dir / "audio"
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
            repo.write_wav_atomic(project_dir, "audio/escape/001.wav", _make_buffer(0.5))
        with pytest.raises(SecurityBoundaryError):
            repo.read_wav_metadata(project_dir, "audio/escape/001.wav")
    finally:
        if link_path.is_symlink():
            link_path.unlink()
        elif link_path.exists():
            link_path.rmdir()


def test_sounddevice_audio_device_lazy_import_and_error_translation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Importing the repository module must not force-import sounddevice at module load time
    assert "seimon.features.recording.repository" in sys.modules

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    device = SoundDeviceAudioDevice()
    with pytest.raises(AudioDeviceError) as exc_info:
        device.check_device()
    assert exc_info.value.exit_code == 4


def test_wav_repository_rejects_internal_audio_links_preserving_existing_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = WavRepository()
    project_dir = tmp_path / "project"
    buf_001 = _make_buffer(0.6, fill_byte=b"\x11\x00")
    repo.write_wav_atomic(project_dir, "audio/001.wav", buf_001)
    original_001_bytes = (project_dir / "audio" / "001.wav").read_bytes()

    audio_dir = project_dir / "audio"
    alias_dir = audio_dir / "alias"
    try:
        try:
            os.symlink(audio_dir, alias_dir, target_is_directory=True)
        except OSError:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(alias_dir), str(audio_dir)],
                check=True,
                capture_output=True,
            )

        with pytest.raises(SecurityBoundaryError):
            repo.write_wav_atomic(project_dir, "audio/alias/001.wav", _make_buffer(0.8))
        with pytest.raises(SecurityBoundaryError):
            repo.read_wav_metadata(project_dir, "audio/alias/001.wav")
        with pytest.raises(SecurityBoundaryError):
            repo.delete_wav(project_dir, "audio/alias/001.wav")
        assert (project_dir / "audio" / "001.wav").read_bytes() == original_001_bytes
    finally:
        if alias_dir.is_symlink():
            alias_dir.unlink()
        elif alias_dir.exists():
            alias_dir.rmdir()

    target_003 = audio_dir / "003.wav"
    created_file_symlink = False
    try:
        os.symlink(audio_dir / "001.wav", target_003)
        created_file_symlink = True
    except OSError:
        real_is_symlink = Path.is_symlink

        def fake_is_symlink(self: Path) -> bool:
            if self == target_003:
                return True
            return real_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

    try:
        with pytest.raises(SecurityBoundaryError):
            repo.write_wav_atomic(project_dir, "audio/003.wav", _make_buffer(0.8))
        with pytest.raises(SecurityBoundaryError):
            repo.read_wav_metadata(project_dir, "audio/003.wav")
        with pytest.raises(SecurityBoundaryError):
            repo.delete_wav(project_dir, "audio/003.wav")
        assert (project_dir / "audio" / "001.wav").read_bytes() == original_001_bytes
    finally:
        if created_file_symlink:
            target_003.unlink(missing_ok=True)


def test_sounddevice_audio_device_lists_and_selects_input_output_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_stream_kwargs: list[dict[str, Any]] = []
    captured_play_kwargs: list[dict[str, Any]] = []
    wait_calls = 0

    class FakeInputStream:
        def __init__(self, **kwargs: Any) -> None:
            captured_stream_kwargs.append(kwargs)

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    class FakeSoundDevice:
        InputStream = FakeInputStream

        @staticmethod
        def query_hostapis() -> list[dict[str, Any]]:
            return [{"name": "MME"}, {"name": "WASAPI"}]

        @staticmethod
        def query_devices() -> list[dict[str, Any]]:
            return [
                {
                    "index": 0,
                    "name": "USB Mic",
                    "hostapi": 1,
                    "max_input_channels": 2,
                    "max_output_channels": 0,
                    "default_samplerate": 48000.0,
                },
                {
                    "index": 1,
                    "name": "Headphones",
                    "hostapi": 1,
                    "max_input_channels": 0,
                    "max_output_channels": 2,
                    "default_samplerate": 48000.0,
                },
                {
                    "index": 2,
                    "name": "Headset",
                    "hostapi": 0,
                    "max_input_channels": 1,
                    "max_output_channels": 2,
                    "default_samplerate": 16000.0,
                },
            ]

        @staticmethod
        def play(_samples: Any, **kwargs: Any) -> None:
            captured_play_kwargs.append(kwargs)

        @staticmethod
        def wait() -> None:
            nonlocal wait_calls
            wait_calls += 1

    fake_numpy = SimpleNamespace(frombuffer=lambda raw, dtype: raw)
    monkeypatch.setitem(sys.modules, "sounddevice", FakeSoundDevice)
    monkeypatch.setitem(sys.modules, "numpy", fake_numpy)

    device = SoundDeviceAudioDevice()
    inputs, outputs = device.list_devices()
    assert [d.index for d in inputs] == [0, 2]
    assert inputs[0].name == "USB Mic"
    assert inputs[0].hostapi == "WASAPI"
    assert [d.index for d in outputs] == [1, 2]
    assert outputs[0].name == "Headphones"

    with pytest.raises(ValidationError):
        device.set_input_device(-1)
    with pytest.raises(ValidationError):
        device.set_output_device(-2)

    device.set_input_device(0)
    device.set_output_device(1)
    assert device.input_device == 0
    assert device.output_device == 1

    from seimon.features.script.model import AudioSpec

    device.start_recording(AudioSpec())
    with pytest.raises(AudioDeviceError, match="while recording"):
        device.set_input_device(2)
    device.stop_recording()
    assert captured_stream_kwargs[-1]["device"] == 0

    device.play(_make_buffer(0.5))
    assert captured_play_kwargs[-1]["device"] == 1
    assert wait_calls == 1

    # Resetting back to system default omits explicit device keyword
    device.set_input_device(None)
    device.set_output_device(None)
    device.start_recording(AudioSpec())
    device.stop_recording()
    device.play(_make_buffer(0.5))
    assert "device" not in captured_stream_kwargs[-1]
    assert "device" not in captured_play_kwargs[-1]


def test_sounddevice_audio_device_list_devices_translates_query_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenSoundDevice:
        @staticmethod
        def query_devices() -> list[dict[str, Any]]:
            raise RuntimeError("PortAudio query failed")

        @staticmethod
        def query_hostapis() -> list[dict[str, Any]]:
            return []

    monkeypatch.setitem(sys.modules, "sounddevice", BrokenSoundDevice)
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace())

    device = SoundDeviceAudioDevice()
    with pytest.raises(AudioDeviceError) as exc_info:
        device.list_devices()
    assert exc_info.value.exit_code == 4
