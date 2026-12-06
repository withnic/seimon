"""Integration tests for CLI `init -> record -> status` workflow."""

import io
import json
from pathlib import Path

import pytest

from seimon.cli.app import run_cli
from seimon.features.recording.model import AudioBuffer
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import AudioSpec
from seimon.features.script.repository import ScriptRepository
from seimon.shared.errors import AudioDeviceError, ValidationError


class FakeClock:
    """Deterministic incrementing fake clock."""

    def __init__(self) -> None:
        self._step = 0

    def now_iso(self) -> str:
        self._step += 1
        return f"2026-12-06T18:00:{self._step:02d}+09:00"


class FakeAudioDevice:
    """Fake AudioDevice returning deterministic PCM buffers without real hardware."""

    def __init__(
        self,
        takes: list[AudioBuffer],
        *,
        fail_on_take_index: int | None = None,
    ) -> None:
        self._takes = list(takes)
        self._take_index = 0
        self._fail_on_take_index = fail_on_take_index
        self._recording = False
        self.played_buffers: list[AudioBuffer] = []

    def check_device(self) -> None:
        return None

    def start_recording(self, audio_spec: AudioSpec) -> None:
        if self._recording:
            raise AudioDeviceError("Already recording")
        if self._fail_on_take_index is not None and self._take_index == self._fail_on_take_index:
            raise AudioDeviceError("Simulated microphone disconnect")
        self._recording = True

    def stop_recording(self) -> AudioBuffer:
        if not self._recording:
            raise AudioDeviceError("Not recording")
        self._recording = False
        buf = self._takes[min(self._take_index, len(self._takes) - 1)]
        self._take_index += 1
        return buf

    def play(self, buffer: AudioBuffer) -> None:
        self.played_buffers.append(buffer)


def _pcm(duration_sec: float, fill_byte: bytes = b"\x01\x00") -> AudioBuffer:
    frames = int(round(duration_sec * 16000))
    return AudioBuffer(pcm_bytes=fill_byte * frames, sample_rate=16000, channels=1)


def test_cli_init_record_retake_resume_and_status_end_to_end(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n二発話目\n三発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"

    clock = FakeClock()
    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=clock) == 0

    # Session 1:
    # - 001: Enter (start), Enter (stop), 'p' (play), 'n' (save & next)
    # - 002: 's' (skip)
    # - 003: 'q' (quit / pause before recording)
    take_001_v1 = _pcm(1.0, b"\x01\x00")
    device1 = FakeAudioDevice([take_001_v1])
    out1 = io.StringIO()
    err1 = io.StringIO()
    code1 = run_cli(
        ["record", str(project_dir)],
        clock=clock,
        audio_device=device1,
        inp=io.StringIO("\n\np\nn\ns\nq\n"),
        out=out1,
        err=err1,
    )
    assert code1 == 0
    assert err1.getvalue() == ""
    assert device1.played_buffers == [take_001_v1]

    # Session 2 (resume): starts automatically at 003 (first pending)
    take_003 = _pcm(1.5, b"\x03\x00")
    device2 = FakeAudioDevice([take_003])
    code2 = run_cli(
        ["record", str(project_dir)],
        clock=clock,
        audio_device=device2,
        inp=io.StringIO("\n\n\n"),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code2 == 0

    # Session 3 (--id 001): retake 001 -> first take reviewed with 'r', second take confirmed
    take_001_discarded = _pcm(0.8, b"\x09\x00")
    take_001_v2 = _pcm(2.0, b"\x02\x00")
    device3 = FakeAudioDevice([take_001_discarded, take_001_v2])
    code3 = run_cli(
        ["record", str(project_dir), "--id", "001"],
        clock=clock,
        audio_device=device3,
        inp=io.StringIO("\n\nr\n\n\nn\n"),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code3 == 0

    # Session 4 (--from 002): re-record skipped 002, then quit before overwriting 003
    take_002 = _pcm(1.2, b"\x04\x00")
    device4 = FakeAudioDevice([take_002])
    code4 = run_cli(
        ["record", str(project_dir), "--from", "002"],
        clock=clock,
        audio_device=device4,
        inp=io.StringIO("\n\nn\nq\n"),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code4 == 0

    # Verify manifest and WAV files on disk
    manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    u1, u2, u3 = manifest["utterances"]
    assert u1["status"] == "recorded"
    assert u1["retake_count"] == 1
    assert u1["duration_sec"] == 2.0
    assert u2["status"] == "recorded"
    assert u2["retake_count"] == 0
    assert u2["duration_sec"] == 1.2
    assert u3["status"] == "recorded"
    assert u3["retake_count"] == 0
    assert u3["duration_sec"] == 1.5

    wav_repo = WavRepository()
    loaded_001, _ = wav_repo.read_wav(project_dir, "audio/001.wav")
    assert loaded_001 == take_001_v2

    # Status output reflects all 3 recorded utterances
    status_out = io.StringIO()
    assert run_cli(["status", str(project_dir)], out=status_out, err=io.StringIO()) == 0
    assert "Recorded: 3" in status_out.getvalue()
    assert "Pending: 0" in status_out.getvalue()
    assert "Skipped: 0" in status_out.getvalue()


def test_cli_record_device_error_returns_exit_code_4_and_preserves_wav(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    clock = FakeClock()
    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=clock) == 0

    # Record good initial WAV
    good_buf = _pcm(1.0, b"\x05\x00")
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=FakeAudioDevice([good_buf]),
            inp=io.StringIO("\n\nn\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    wav_before = (project_dir / "audio" / "001.wav").read_bytes()
    manifest_before = (project_dir / "project.json").read_text(encoding="utf-8")

    # Simulate device disconnect during retake of 001
    err = io.StringIO()
    code = run_cli(
        ["record", str(project_dir), "--id", "001"],
        clock=clock,
        audio_device=FakeAudioDevice([_pcm(1.0)], fail_on_take_index=0),
        inp=io.StringIO("\n"),
        out=io.StringIO(),
        err=err,
    )
    assert code == 4
    assert "Error:" in err.getvalue()
    assert (project_dir / "audio" / "001.wav").read_bytes() == wav_before
    assert (project_dir / "project.json").read_text(encoding="utf-8") == manifest_before


def test_cli_record_rejects_invalid_and_conflicting_flags(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    clock = FakeClock()
    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=clock) == 0

    err1 = io.StringIO()
    assert (
        run_cli(
            ["record", str(project_dir), "--id", "999"],
            clock=clock,
            audio_device=FakeAudioDevice([]),
            inp=io.StringIO(""),
            out=io.StringIO(),
            err=err1,
        )
        == 1
    )
    assert "Error:" in err1.getvalue()

    err2 = io.StringIO()
    assert (
        run_cli(
            ["record", str(project_dir), "--id", "001", "--from", "001"],
            clock=clock,
            audio_device=FakeAudioDevice([]),
            inp=io.StringIO(""),
            out=io.StringIO(),
            err=err2,
        )
        == 1
    )
    assert "Error:" in err2.getvalue()


def test_cli_record_rejects_short_take_without_crashing_session(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    clock = FakeClock()
    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=clock) == 0

    bad_take = _pcm(0.1, b"\x09\x00")
    good_take = _pcm(1.0, b"\x02\x00")
    device = FakeAudioDevice([bad_take, good_take])
    out = io.StringIO()
    err = io.StringIO()

    code = run_cli(
        ["record", str(project_dir)],
        clock=clock,
        audio_device=device,
        inp=io.StringIO("\n\n\n\nn\n"),
        out=out,
        err=err,
    )
    assert code == 0
    assert err.getvalue() == ""
    assert "Recording rejected:" in out.getvalue()

    manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    u1 = manifest["utterances"][0]
    assert u1["status"] == "recorded"
    assert u1["duration_sec"] == 1.0
    assert u1["retake_count"] == 0

    loaded_001, _ = WavRepository().read_wav(project_dir, "audio/001.wav")
    assert loaded_001 == good_take


def test_cli_record_discard_updates_manifest_before_deleting_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    clock = FakeClock()
    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=clock) == 0

    good_take = _pcm(1.0, b"\x03\x00")
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=FakeAudioDevice([good_take]),
            inp=io.StringIO("\n\nn\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    wav_path = project_dir / "audio" / "001.wav"
    assert wav_path.is_file()

    # If save_project fails during discard, existing WAV must remain intact
    def fail_save(*_args: object, **_kwargs: object) -> None:
        raise ValidationError("Simulated manifest save failure")

    with monkeypatch.context() as m:
        m.setattr(ScriptRepository, "save_project", fail_save)
        err_fail = io.StringIO()
        code_fail = run_cli(
            ["record", str(project_dir), "--id", "001"],
            clock=clock,
            audio_device=FakeAudioDevice([]),
            inp=io.StringIO("d\n"),
            out=io.StringIO(),
            err=err_fail,
        )
        assert code_fail == 1
        assert wav_path.is_file()

    # Normal discard resets manifest fields and deletes WAV
    code_ok = run_cli(
        ["record", str(project_dir), "--id", "001"],
        clock=clock,
        audio_device=FakeAudioDevice([]),
        inp=io.StringIO("d\nq\n"),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code_ok == 0
    assert not wav_path.exists()

    manifest = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    u1 = manifest["utterances"][0]
    assert u1["status"] == "pending"
    assert u1["audio_relpath"] is None
    assert u1["duration_sec"] is None
    assert u1["recorded_at"] is None


def test_cli_record_stops_stream_on_interrupt_during_capture(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    clock = FakeClock()
    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=clock) == 0

    class InterruptOnSecondRead(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        def readline(self, size: int = -1) -> str:
            self._calls += 1
            if self._calls == 1:
                return "\n"
            raise KeyboardInterrupt

    device = FakeAudioDevice([_pcm(1.0)])
    with pytest.raises(KeyboardInterrupt):
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=device,
            inp=InterruptOnSecondRead(),
            out=io.StringIO(),
            err=io.StringIO(),
        )
    assert device._recording is False
