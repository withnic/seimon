"""Integration and security tests for CLI `init -> record -> export` workflow."""

import csv
import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from seimon.cli.app import run_cli
from seimon.features.export.repository import _WAV_HEADER_OVERHEAD_BYTES
from seimon.features.recording.model import MAX_RECORDING_DURATION_SEC, AudioBuffer, WavMetadata
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import AudioSpec
from seimon.shared.errors import ValidationError


class FakeClock:
    """Deterministic incrementing fake clock."""

    def __init__(self) -> None:
        self._step = 0

    def now_iso(self) -> str:
        self._step += 1
        return f"2026-12-06T18:00:{self._step:02d}+09:00"


class FakeAudioDevice:
    """Fake AudioDevice returning deterministic PCM buffers without real hardware."""

    def __init__(self, takes: list[AudioBuffer]) -> None:
        self._takes = list(takes)
        self._take_index = 0
        self._recording = False

    def check_device(self) -> None:
        return None

    def start_recording(self, audio_spec: AudioSpec) -> None:
        self._recording = True

    def stop_recording(self) -> AudioBuffer:
        self._recording = False
        buf = self._takes[min(self._take_index, len(self._takes) - 1)]
        self._take_index += 1
        return buf

    def play(self, buffer: AudioBuffer) -> None:
        return None


def _pcm(duration_sec: float, fill_byte: bytes = b"\x01\x00") -> AudioBuffer:
    frames = int(round(duration_sec * 16000))
    return AudioBuffer(pcm_bytes=fill_byte * frames, sample_rate=16000, channels=1)


def _init_and_record_three(tmp_path: Path) -> tuple[Path, FakeClock]:
    script_file = tmp_path / "script.txt"
    script_file.write_text(
        '最初のセリフ、"引用"とカンマ,あり\n二番目のセリフ\n三番目のセリフ\n',
        encoding="utf-8",
    )
    project_dir = tmp_path / "project"
    clock = FakeClock()
    assert run_cli(["init", str(project_dir), "--script", str(script_file)], clock=clock) == 0

    device = FakeAudioDevice(
        [
            _pcm(1.0, b"\x01\x00"),
            _pcm(1.2, b"\x02\x00"),
            _pcm(1.4, b"\x03\x00"),
        ]
    )
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=device,
            inp=io.StringIO("\n\nn\n\n\nn\n\n\nn\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    return project_dir, clock


def test_cli_init_record_export_and_reexport_cleanup(tmp_path: Path) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    out_dir = tmp_path / "export_out"

    out = io.StringIO()
    err = io.StringIO()
    code = run_cli(
        [
            "export",
            str(project_dir),
            "--out",
            str(out_dir),
            "--eval-ratio",
            "0.34",
            "--seed",
            "42",
        ],
        clock=clock,
        out=out,
        err=err,
    )
    assert code == 0
    assert err.getvalue() == ""
    assert "total=3" in out.getvalue()

    bundle = out_dir / "whisper_lora"
    nb_path = bundle / "train_colab.ipynb"
    cfg_path = bundle / "train_config.json"
    csv_path = bundle / "dataset" / "metadata.csv"
    audio_dir = bundle / "dataset" / "audio"

    assert nb_path.is_file()
    assert cfg_path.is_file()
    assert csv_path.is_file()
    for uid in ("001", "002", "003"):
        assert (audio_dir / f"{uid}.wav").is_file()

    # Verify UTF-8 without BOM and LF-only line endings on all text outputs
    for text_file in (nb_path, cfg_path, csv_path):
        raw = text_file.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in raw
        text_file.read_text(encoding="utf-8")

    # Verify JSON payloads
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["base_model"] == "openai/whisper-large-v3-turbo"
    assert cfg["training"]["eval_ratio"] == 0.34
    assert cfg["colab"]["drive_root"] == "/content/drive/MyDrive/whisper_lora"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5

    # Verify CSV rows and exported WAVs match source WAVs & AudioSpec
    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert [r["file_name"] for r in rows] == ["audio/001.wav", "audio/002.wav", "audio/003.wav"]
    assert rows[0]["transcription"] == '最初のセリフ、"引用"とカンマ,あり'

    wav_repo = WavRepository()
    for uid in ("001", "002", "003"):
        src_bytes = (project_dir / "audio" / f"{uid}.wav").read_bytes()
        dst_bytes = (audio_dir / f"{uid}.wav").read_bytes()
        assert dst_bytes == src_bytes
        meta = wav_repo.read_wav_metadata(bundle / "dataset", f"audio/{uid}.wav")
        assert meta.sample_rate == 16000
        assert meta.channels == 1
        assert meta.sample_width_bytes == 2

    # Place stale WAV and discard utterance 002, then re-export -> stale WAVs must be removed
    stale_wav = audio_dir / "999.wav"
    stale_wav.write_bytes(b"stale")
    assert (
        run_cli(
            ["record", str(project_dir), "--id", "002"],
            clock=clock,
            audio_device=FakeAudioDevice([]),
            inp=io.StringIO("d\nq\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    assert run_cli(["export", str(project_dir), "--out", str(out_dir)], clock=clock) == 0
    assert not stale_wav.exists()
    assert not (audio_dir / "002.wav").exists()
    assert (audio_dir / "001.wav").is_file()
    assert (audio_dir / "003.wav").is_file()


def test_cli_export_fails_on_missing_or_corrupt_source_wav(tmp_path: Path) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    out_dir = tmp_path / "export_out"

    # Missing source WAV
    (project_dir / "audio" / "002.wav").unlink()
    err_missing = io.StringIO()
    assert (
        run_cli(
            ["export", str(project_dir), "--out", str(out_dir)],
            clock=clock,
            out=io.StringIO(),
            err=err_missing,
        )
        == 1
    )
    assert "Error:" in err_missing.getvalue()
    assert not (out_dir / "whisper_lora").exists()

    # Corrupt source WAV
    (project_dir / "audio" / "002.wav").write_bytes(b"NOT_A_VALID_WAV")
    err_corrupt = io.StringIO()
    assert (
        run_cli(
            ["export", str(project_dir), "--out", str(out_dir)],
            clock=clock,
            out=io.StringIO(),
            err=err_corrupt,
        )
        == 1
    )
    assert "Error:" in err_corrupt.getvalue()
    assert not (out_dir / "whisper_lora").exists()


@pytest.mark.parametrize(
    "bad_relpath",
    [
        "../outside.wav",
        "audio/../../outside.wav",
        "/tmp/abs.wav",
    ],
)
def test_cli_export_rejects_traversal_audio_relpath_with_exit_code_3(
    tmp_path: Path, bad_relpath: str
) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    manifest_path = project_dir / "project.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["utterances"][0]["audio_relpath"] = bad_relpath
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    err = io.StringIO()
    code = run_cli(
        ["export", str(project_dir), "--out", str(tmp_path / "export_out")],
        clock=clock,
        out=io.StringIO(),
        err=err,
    )
    assert code == 3
    assert "Error:" in err.getvalue()


def test_cli_export_rejects_symlink_or_junction_escape_with_exit_code_3(tmp_path: Path) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    escape_dir = project_dir / "audio" / "escape"

    try:
        try:
            os.symlink(outside, escape_dir, target_is_directory=True)
        except OSError:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(escape_dir), str(outside)],
                check=True,
                capture_output=True,
            )

        # Copy valid WAV into outside and point utterance 001 to audio/escape/001.wav
        (outside / "001.wav").write_bytes((project_dir / "audio" / "001.wav").read_bytes())
        manifest_path = project_dir / "project.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["utterances"][0]["audio_relpath"] = "audio/escape/001.wav"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        err = io.StringIO()
        code = run_cli(
            ["export", str(project_dir), "--out", str(tmp_path / "export_out")],
            clock=clock,
            out=io.StringIO(),
            err=err,
        )
        assert code == 3
        assert "Error:" in err.getvalue()
    finally:
        if escape_dir.is_symlink():
            escape_dir.unlink()
        elif escape_dir.exists():
            escape_dir.rmdir()


def test_cli_export_rejects_output_symlink_or_junction_escape(tmp_path: Path) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    out_dir = tmp_path / "export_out"
    out_dir.mkdir()
    outside = tmp_path / "outside_export"
    outside.mkdir()
    bundle_link = out_dir / "whisper_lora"

    try:
        try:
            os.symlink(outside, bundle_link, target_is_directory=True)
        except OSError:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(bundle_link), str(outside)],
                check=True,
                capture_output=True,
            )

        err = io.StringIO()
        code = run_cli(
            ["export", str(project_dir), "--out", str(out_dir)],
            clock=clock,
            out=io.StringIO(),
            err=err,
        )
        assert code == 3
        assert "Error:" in err.getvalue()
        assert list(outside.iterdir()) == []
    finally:
        if bundle_link.is_symlink():
            bundle_link.unlink()
        elif bundle_link.exists():
            bundle_link.rmdir()


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--eval-ratio", "0.5"],
        ["--drive-root", "../bad"],
    ],
)
def test_cli_export_rejects_invalid_options_with_exit_code_1(
    tmp_path: Path, extra_args: list[str]
) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    err = io.StringIO()
    code = run_cli(
        ["export", str(project_dir), "--out", str(tmp_path / "export_out"), *extra_args],
        clock=clock,
        out=io.StringIO(),
        err=err,
    )
    assert code == 1
    assert "Error:" in err.getvalue()


def test_cli_reexport_preserves_stale_wavs_when_metadata_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    out_dir = tmp_path / "export_out"
    assert run_cli(["export", str(project_dir), "--out", str(out_dir)], clock=clock) == 0

    bundle = out_dir / "whisper_lora"
    audio_dir = bundle / "dataset" / "audio"
    csv_path = bundle / "dataset" / "metadata.csv"
    stale_wav = audio_dir / "999.wav"
    stale_wav.write_bytes(b"stale")
    original_metadata = csv_path.read_bytes()

    assert (
        run_cli(
            ["record", str(project_dir), "--id", "002"],
            clock=clock,
            audio_device=FakeAudioDevice([]),
            inp=io.StringIO("d\nq\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    def _fail_metadata_write(_target: Path, _text: str) -> None:
        raise ValidationError("simulated metadata write failure")

    monkeypatch.setattr(
        "seimon.features.export.repository._write_text_atomic",
        _fail_metadata_write,
    )

    err = io.StringIO()
    code = run_cli(
        ["export", str(project_dir), "--out", str(out_dir)],
        clock=clock,
        out=io.StringIO(),
        err=err,
    )
    assert code == 1
    assert "simulated metadata write failure" in err.getvalue()
    assert stale_wav.is_file()
    assert (audio_dir / "002.wav").is_file()
    assert csv_path.read_bytes() == original_metadata


def test_cli_export_rejects_oversized_source_wav_on_fresh_and_reexport(tmp_path: Path) -> None:
    max_bytes = int(MAX_RECORDING_DURATION_SEC * 16000 * 1 * 2) + _WAV_HEADER_OVERHEAD_BYTES

    # Fresh export case: source WAV header is valid, but trailing junk exceeds max_bytes.
    fresh_root = tmp_path / "fresh_case"
    fresh_root.mkdir()
    project_dir, clock = _init_and_record_three(fresh_root)
    out_dir = fresh_root / "export_out"
    wav_001 = project_dir / "audio" / "001.wav"
    with wav_001.open("ab") as f:
        f.write(b"\x00" * (max_bytes + 1))

    err_fresh = io.StringIO()
    code_fresh = run_cli(
        ["export", str(project_dir), "--out", str(out_dir)],
        clock=clock,
        out=io.StringIO(),
        err=err_fresh,
    )
    assert code_fresh == 1
    assert "Error:" in err_fresh.getvalue()
    assert "exceeds maximum allowed size" in err_fresh.getvalue()
    assert not (out_dir / "whisper_lora" / "dataset" / "audio" / "001.wav").exists()

    # Re-export case: existing metadata.csv must stay unchanged when oversized WAV fails.
    reexport_root = tmp_path / "reexport_case"
    reexport_root.mkdir()
    re_project_dir, re_clock = _init_and_record_three(reexport_root)
    re_out_dir = reexport_root / "export_out"
    assert run_cli(["export", str(re_project_dir), "--out", str(re_out_dir)], clock=re_clock) == 0

    csv_path = re_out_dir / "whisper_lora" / "dataset" / "metadata.csv"
    original_metadata = csv_path.read_bytes()

    wav_002 = re_project_dir / "audio" / "002.wav"
    with wav_002.open("ab") as f:
        f.write(b"\x00" * (max_bytes + 1))

    err_re = io.StringIO()
    code_re = run_cli(
        ["export", str(re_project_dir), "--out", str(re_out_dir)],
        clock=re_clock,
        out=io.StringIO(),
        err=err_re,
    )
    assert code_re == 1
    assert "Error:" in err_re.getvalue()
    assert "exceeds maximum allowed size" in err_re.getvalue()
    assert csv_path.read_bytes() == original_metadata


def test_cli_export_rejects_source_wav_swapped_after_initial_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir, clock = _init_and_record_three(tmp_path)
    out_dir = tmp_path / "export_out"
    assert run_cli(["export", str(project_dir), "--out", str(out_dir)], clock=clock) == 0

    bundle = out_dir / "whisper_lora"
    audio_dir = bundle / "dataset" / "audio"
    csv_path = bundle / "dataset" / "metadata.csv"
    stale_wav = audio_dir / "999.wav"
    stale_wav.write_bytes(b"stale")
    original_metadata = csv_path.read_bytes()
    original_002 = (audio_dir / "002.wav").read_bytes()

    original_read = WavRepository.read_wav_metadata

    def _swap_after_header_check(
        self: WavRepository,
        proj_dir: Path,
        audio_relpath: str,
        expected_spec: AudioSpec | None = None,
    ) -> WavMetadata:
        meta = original_read(self, proj_dir, audio_relpath, expected_spec=expected_spec)
        if audio_relpath == "audio/002.wav":
            (proj_dir / "audio" / "002.wav").write_bytes(b"CORRUPTED_AFTER_HEADER_CHECK")
        return meta

    monkeypatch.setattr(WavRepository, "read_wav_metadata", _swap_after_header_check)

    err = io.StringIO()
    code = run_cli(
        ["export", str(project_dir), "--out", str(out_dir)],
        clock=clock,
        out=io.StringIO(),
        err=err,
    )
    assert code == 1
    assert "Error:" in err.getvalue()
    assert csv_path.read_bytes() == original_metadata
    assert stale_wav.is_file()
    assert (audio_dir / "002.wav").read_bytes() == original_002
