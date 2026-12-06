"""End-to-end integration tests for init -> record -> retake -> export -> train -> eval."""

import builtins
import io
import json
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from seimon.cli.app import run_cli
from seimon.features.evaluation.model import EvalExecutionResult
from seimon.features.recording.model import AudioBuffer
from seimon.features.script.model import AudioSpec, UtteranceStatus
from seimon.features.training.model import TrainingPlan, TrainingResult
from seimon.gui.controller import GuiController
from seimon.shared.errors import (
    AudioDeviceError,
    SecurityBoundaryError,
    TrainingRuntimeError,
    ValidationError,
)


class FakeClock:
    """Deterministic clock producing monotonically increasing ISO timestamps."""

    def __init__(self) -> None:
        self._tick = 0

    def now_iso(self) -> str:
        self._tick += 1
        return f"2026-12-06T20:10:{self._tick:02d}+09:00"


class FakeAudioDevice:
    """In-memory audio device returning preconfigured PCM takes."""

    def __init__(self, takes: list[AudioBuffer]) -> None:
        self._takes = list(takes)
        self._idx = 0
        self._recording = False
        self.played: list[AudioBuffer] = []

    def check_device(self) -> None:
        return None

    def start_recording(self, audio_spec: AudioSpec) -> None:
        if self._recording:
            raise AudioDeviceError("Already recording")
        self._recording = True

    def stop_recording(self) -> AudioBuffer:
        if not self._recording:
            raise AudioDeviceError("Not recording")
        self._recording = False
        buf = self._takes[min(self._idx, len(self._takes) - 1)]
        self._idx += 1
        return buf

    def play(self, buffer: AudioBuffer) -> None:
        self.played.append(buffer)


class FakeTrainerBackend:
    """Fake TrainerBackend creating dummy adapter & merged model artifacts."""

    def check_available(self) -> None:
        return None

    def run(self, plan: TrainingPlan, progress_cb: Any = None) -> TrainingResult:
        project_dir = Path(plan.project_dir)
        adapter_dir = project_dir / plan.lora_adapter_relpath
        merged_dir = project_dir / plan.merged_model_relpath
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")
        if progress_cb is not None:
            progress_cb("step 1: loss=0.1000")
        return TrainingResult(
            train_loss=0.1,
            global_step=1,
            lora_adapter_dir=str(adapter_dir),
            merged_model_dir=str(merged_dir),
        )


class FakeTranscriberBackend:
    """Fake TranscriberBackend returning deterministic transcriptions per model."""

    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self._mapping = mapping
        self.calls: list[tuple[str, list[str], str]] = []

    def transcribe_batch(
        self,
        model_path_or_id: str,
        audio_paths: Sequence[Path],
        language: str,
    ) -> list[str]:
        self.calls.append((model_path_or_id, [p.name for p in audio_paths], language))
        normalized = model_path_or_id.replace("\\", "/")
        for key, outputs in self._mapping.items():
            if normalized == key or normalized.endswith(key):
                return outputs[: len(audio_paths)]
        raise AssertionError(f"Unexpected model_path_or_id: {model_path_or_id!r}")


def _pcm(duration_sec: float, fill: bytes = b"\x01\x00") -> AudioBuffer:
    frames = int(round(duration_sec * 16000))
    return AudioBuffer(pcm_bytes=fill * frames, sample_rate=16000, channels=1)


def test_e2e_cli_init_record_retake_export_train_eval(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text(
        "おはようございます\n次のタスクへ進みます\n最後の確認です\n",
        encoding="utf-8",
        newline="\n",
    )
    project_dir = tmp_path / "project"
    export_parent = tmp_path / "colab_out"

    clock = FakeClock()
    audio_device = FakeAudioDevice(
        [
            _pcm(1.0, b"\x01\x00"),  # 001 initial
            _pcm(1.1, b"\x02\x00"),  # 002 initial
            _pcm(1.2, b"\x03\x00"),  # 003 initial
            _pcm(1.5, b"\x04\x00"),  # 001 retake
        ]
    )
    trainer = FakeTrainerBackend()

    # 1. init
    out = io.StringIO()
    err = io.StringIO()
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)], clock=clock, out=out, err=err
        )
        == 0
    )

    # 2. record all 3 utterances
    record_stdin = io.StringIO("\n\n\n\n\n\n\n\n\n")
    out = io.StringIO()
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=audio_device,
            inp=record_stdin,
            out=out,
            err=err,
        )
        == 0
    )

    # 3. retake utterance 001
    retake_stdin = io.StringIO("\n\n\n")
    out = io.StringIO()
    assert (
        run_cli(
            ["record", str(project_dir), "--id", "001"],
            clock=clock,
            audio_device=audio_device,
            inp=retake_stdin,
            out=out,
            err=err,
        )
        == 0
    )

    # 4. export whisper_lora/
    out = io.StringIO()
    assert (
        run_cli(
            [
                "export",
                str(project_dir),
                "--out",
                str(export_parent),
                "--eval-ratio",
                "0.34",
                "--seed",
                "42",
            ],
            clock=clock,
            out=out,
            err=err,
        )
        == 0
    )
    bundle_root = export_parent / "whisper_lora"
    assert (bundle_root / "dataset" / "metadata.csv").is_file()
    assert (bundle_root / "train_config.json").is_file()
    assert (bundle_root / "train_colab.ipynb").is_file()

    # 5. train locally
    out = io.StringIO()
    assert (
        run_cli(
            ["train", str(project_dir)],
            clock=clock,
            trainer_backend=trainer,
            out=out,
            err=err,
        )
        == 0
    )
    assert (project_dir / "outputs" / "merged_model" / "config.json").is_file()

    # Inspect validation sample prepared in outputs/dataset/metadata.csv
    metadata_lines = (
        (project_dir / "outputs" / "dataset" / "metadata.csv")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    val_transcriptions = [
        line.split(",")[1] for line in metadata_lines[1:] if line.endswith(",validation")
    ]
    assert len(val_transcriptions) == 1
    expected_ref = val_transcriptions[0]

    transcriber = FakeTranscriberBackend(
        {
            "merged_model": [expected_ref],  # CER = 0.0
            "openai/whisper-large-v3-turbo": ["誤認識テスト"],  # CER > 0.0
        }
    )

    # 6. eval with --compare-base
    out = io.StringIO()
    rc = run_cli(
        [
            "eval",
            str(project_dir),
            "--model",
            "outputs/merged_model",
            "--compare-base",
            "openai/whisper-large-v3-turbo",
        ],
        clock=clock,
        transcriber_backend=transcriber,
        out=out,
        err=err,
    )
    assert rc == 0, err.getvalue()
    stdout_text = out.getvalue()
    assert "corpus_cer=0.0000" in stdout_text
    assert "CER Delta" in stdout_text
    assert "Saved evaluation report" not in stdout_text
    assert stdout_text.count("Report saved:") == 1

    report_path = project_dir / "outputs" / "eval_report.json"
    assert report_path.is_file()
    raw_bytes = report_path.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_bytes

    report_data = json.loads(raw_bytes.decode("utf-8"))
    assert report_data["version"] == 1
    assert report_data["language"] == "ja"
    assert report_data["target_summary"]["model_id"] == "outputs/merged_model"
    assert report_data["target_summary"]["corpus_cer"] == 0.0
    assert report_data["base_summary"]["model_id"] == "openai/whisper-large-v3-turbo"
    assert report_data["cer_delta"] < 0
    assert len(report_data["samples"]) == 1
    assert report_data["samples"][0]["reference"] == expected_ref


def test_e2e_cli_eval_falls_back_to_project_json_split(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n二発話目\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    clock = FakeClock()
    audio_device = FakeAudioDevice([_pcm(0.8), _pcm(0.9)])
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)],
            clock=clock,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=audio_device,
            inp=io.StringIO("\n\n\n\n\n\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    assert not (project_dir / "outputs" / "dataset" / "metadata.csv").exists()

    transcriber = FakeTranscriberBackend({"custom-model": ["二発話目", "一発話目"]})
    out = io.StringIO()
    err = io.StringIO()
    rc = run_cli(
        ["eval", str(project_dir), "--model", "custom-model"],
        clock=clock,
        transcriber_backend=transcriber,
        out=out,
        err=err,
    )
    assert rc == 0, err.getvalue()
    report = json.loads((project_dir / "outputs" / "eval_report.json").read_text(encoding="utf-8"))
    assert report["version"] == 1
    assert report["target_summary"]["sample_count"] == 1
    assert report["base_summary"] is None
    assert report["cer_delta"] is None


def test_e2e_gui_controller_full_pipeline(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("最初の発話\n二番目の発話\n", encoding="utf-8")
    project_dir = tmp_path / "gui_proj"
    export_parent = tmp_path / "gui_export"

    clock = FakeClock()
    audio_device = FakeAudioDevice([_pcm(1.0), _pcm(1.1), _pcm(1.4)])
    trainer = FakeTrainerBackend()
    transcriber = FakeTranscriberBackend(
        {
            "outputs/merged_model": ["二番目の発話"],
            "openai/whisper-large-v3-turbo": ["別テキスト"],
        }
    )
    logs: list[str] = []
    controller = GuiController(
        clock=clock,
        audio_device=audio_device,
        trainer_backend=trainer,
        transcriber_backend=transcriber,
        on_log=logs.append,
    )

    project = controller.create_project_from_script(project_dir, script_file)
    assert len(project.utterances) == 2

    controller.start_recording()
    controller.stop_recording()
    controller.start_recording()
    retake = controller.stop_recording()
    assert retake.retake_count == 1

    nxt = controller.select_next_pending()
    assert nxt is not None and nxt.id == "002"
    controller.start_recording()
    controller.stop_recording()
    assert all(u.status == UtteranceStatus.RECORDED for u in controller.project.utterances)  # type: ignore[union-attr]

    export_res = controller.export_bundle(export_parent)
    assert (Path(export_res.bundle_root) / "train_colab.ipynb").is_file()

    train_res = controller.run_training()
    assert Path(train_res.merged_model_dir).is_dir()

    eval_res = controller.run_evaluation(compare_base="openai/whisper-large-v3-turbo")
    assert isinstance(eval_res, EvalExecutionResult)
    assert Path(eval_res.report_path).is_file()
    assert eval_res.report.cer_delta is not None
    assert eval_res.report.cer_delta <= 0
    assert any("Evaluation finished" in line for line in logs)


def test_e2e_cli_eval_exit_codes_for_empty_validation_and_missing_ml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("単一発話\n追加発話\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    clock = FakeClock()
    audio_device = FakeAudioDevice([_pcm(1.0), _pcm(1.0)])
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)],
            clock=clock,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    # Create outputs/merged_model so zero-utterance and missing-ML checks reach their targets
    (project_dir / "outputs" / "merged_model").mkdir(parents=True, exist_ok=True)

    # Zero recorded utterances -> exit code 1 (ValidationError)
    err = io.StringIO()
    rc_zero = run_cli(
        ["eval", str(project_dir), "--model", "outputs/merged_model"],
        clock=clock,
        transcriber_backend=FakeTranscriberBackend({"outputs/merged_model": []}),
        out=io.StringIO(),
        err=err,
    )
    assert rc_zero == 1

    # Record both utterances so validation split succeeds, then simulate missing torch/transformers
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=audio_device,
            inp=io.StringIO("\n\n\n\n\n\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"torch", "transformers", "soundfile"}:
            raise ImportError(f"Simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    err_ml = io.StringIO()
    rc_missing_ml = run_cli(
        ["eval", str(project_dir), "--model", "outputs/merged_model"],
        clock=clock,
        out=io.StringIO(),
        err=err_ml,
    )
    assert rc_missing_ml == TrainingRuntimeError.exit_code == 5
    assert "uv sync --extra train" in err_ml.getvalue()


def test_e2e_cli_eval_rejects_traversal_nul_and_symlink_escape(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一\n二\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    clock = FakeClock()
    audio_device = FakeAudioDevice([_pcm(1.0), _pcm(1.0)])
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)],
            clock=clock,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=audio_device,
            inp=io.StringIO("\n\n\n\n\n\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    transcriber = FakeTranscriberBackend({"outputs/merged_model": ["二"]})

    # Path traversal in --model / --out / --dataset-dir -> exit code 3
    for argv in (
        ["eval", str(project_dir), "--model", "../evil_model"],
        ["eval", str(project_dir), "--model", "openai/whisper-tiny", "--out", "../escape.json"],
        [
            "eval",
            str(project_dir),
            "--model",
            "openai/whisper-tiny",
            "--dataset-dir",
            "../bad_ds",
        ],
        ["eval", str(project_dir), "--model", "bad\x00model"],
    ):
        err = io.StringIO()
        rc = run_cli(
            argv,
            clock=clock,
            transcriber_backend=transcriber,
            out=io.StringIO(),
            err=err,
        )
        assert rc == SecurityBoundaryError.exit_code == 3, (
            f"Expected exit code 3 for {argv}: {err.getvalue()}"
        )

    # Symlink or Windows directory junction escape at outputs/eval_report.json or outputs/
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outputs_link = project_dir / "outputs"
    try:
        os.symlink(outside_dir, outputs_link, target_is_directory=True)
    except OSError:
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(outputs_link), str(outside_dir)],
            check=True,
            capture_output=True,
        )

    err_link = io.StringIO()
    rc_link = run_cli(
        ["eval", str(project_dir), "--model", "outputs/merged_model"],
        clock=clock,
        transcriber_backend=transcriber,
        out=io.StringIO(),
        err=err_link,
    )
    assert rc_link == SecurityBoundaryError.exit_code == 3


def _create_dir_link(link_path: Path, target_dir: Path) -> None:
    try:
        os.symlink(target_dir, link_path, target_is_directory=True)
    except OSError:
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            check=True,
            capture_output=True,
        )


def test_e2e_cli_eval_out_relative_path_always_uses_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一\n二\n", encoding="utf-8")
    project_dir = tmp_path / "proj"
    workdir = tmp_path / "workdir"
    workdir.mkdir()

    clock = FakeClock()
    audio_device = FakeAudioDevice([_pcm(1.0), _pcm(1.0)])
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)],
            clock=clock,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=audio_device,
            inp=io.StringIO("\n\n\n\n\n\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    monkeypatch.chdir(workdir)
    transcriber = FakeTranscriberBackend({"openai/whisper-tiny": ["二"]})

    # 1. No existing report.json inside project_dir -> writes to CWD/report.json
    err = io.StringIO()
    rc = run_cli(
        ["eval", str(project_dir), "--model", "openai/whisper-tiny", "--out", "report.json"],
        clock=clock,
        transcriber_backend=transcriber,
        out=io.StringIO(),
        err=err,
    )
    assert rc == 0, err.getvalue()
    cwd_report = workdir / "report.json"
    proj_report = project_dir / "report.json"
    assert cwd_report.is_file()
    assert not proj_report.exists()

    # 2. Existing report.json inside project_dir -> still writes only to CWD/report.json
    sentinel = '{"sentinel": true}\n'
    proj_report.write_text(sentinel, encoding="utf-8")
    cwd_report.unlink()

    rc_with_existing = run_cli(
        ["eval", str(project_dir), "--model", "openai/whisper-tiny", "--out", "report.json"],
        clock=clock,
        transcriber_backend=transcriber,
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert rc_with_existing == 0
    assert cwd_report.is_file()
    assert proj_report.read_text(encoding="utf-8") == sentinel

    # 3. CWD-relative path targeting a symlink/junction inside project_dir -> exit code 3
    monkeypatch.chdir(tmp_path)
    outside_dir = tmp_path / "outside_out"
    outside_dir.mkdir()
    _create_dir_link(project_dir / "outputs", outside_dir)

    err_link = io.StringIO()
    rc_link = run_cli(
        [
            "eval",
            str(project_dir),
            "--model",
            "openai/whisper-tiny",
            "--out",
            "proj/outputs/custom.json",
        ],
        clock=clock,
        transcriber_backend=transcriber,
        out=io.StringIO(),
        err=err_link,
    )
    assert rc_link == SecurityBoundaryError.exit_code == 3


def test_e2e_cli_eval_rejects_missing_local_model_paths(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一\n二\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    clock = FakeClock()
    audio_device = FakeAudioDevice([_pcm(1.0), _pcm(1.0)])
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)],
            clock=clock,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=audio_device,
            inp=io.StringIO("\n\n\n\n\n\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    transcriber = FakeTranscriberBackend({"outputs/merged_model": ["二"]})

    # Default outputs/merged_model before training -> ValidationError (exit code 1)
    err_default = io.StringIO()
    rc_default = run_cli(
        ["eval", str(project_dir), "--model", "outputs/merged_model"],
        clock=clock,
        transcriber_backend=transcriber,
        out=io.StringIO(),
        err=err_default,
    )
    assert rc_default == ValidationError.exit_code == 1
    assert "train" in err_default.getvalue()
    assert transcriber.calls == []

    # Non-existent absolute path in --model -> ValidationError (exit code 1)
    missing_abs = tmp_path / "does_not_exist_model"
    err_abs = io.StringIO()
    rc_abs = run_cli(
        ["eval", str(project_dir), "--model", str(missing_abs)],
        clock=clock,
        transcriber_backend=transcriber,
        out=io.StringIO(),
        err=err_abs,
    )
    assert rc_abs == ValidationError.exit_code == 1
    assert "train" in err_abs.getvalue()
    assert transcriber.calls == []

    # Non-existent absolute path in --compare-base -> ValidationError (exit code 1)
    (project_dir / "outputs" / "merged_model").mkdir(parents=True, exist_ok=True)
    err_base = io.StringIO()
    rc_base = run_cli(
        [
            "eval",
            str(project_dir),
            "--model",
            "outputs/merged_model",
            "--compare-base",
            str(missing_abs),
        ],
        clock=clock,
        transcriber_backend=transcriber,
        out=io.StringIO(),
        err=err_base,
    )
    assert rc_base == ValidationError.exit_code == 1
    assert "train" in err_base.getvalue()
    assert transcriber.calls == []


def test_e2e_cli_eval_rejects_symlink_or_junction_model_path(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一\n二\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    clock = FakeClock()
    audio_device = FakeAudioDevice([_pcm(1.0), _pcm(1.0)])
    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)],
            clock=clock,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )
    assert (
        run_cli(
            ["record", str(project_dir)],
            clock=clock,
            audio_device=audio_device,
            inp=io.StringIO("\n\n\n\n\n\n"),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    outside_model = tmp_path / "outside_model"
    outside_model.mkdir()
    proj_linked_model = project_dir / "linked_model"
    abs_linked_model = tmp_path / "abs_linked_model"
    _create_dir_link(proj_linked_model, outside_model)
    _create_dir_link(abs_linked_model, outside_model)

    transcriber = FakeTranscriberBackend({"linked_model": ["二"], "abs_linked_model": ["二"]})

    for model_arg in ("linked_model", str(abs_linked_model)):
        err = io.StringIO()
        rc = run_cli(
            ["eval", str(project_dir), "--model", model_arg],
            clock=clock,
            transcriber_backend=transcriber,
            out=io.StringIO(),
            err=err,
        )
        assert rc == SecurityBoundaryError.exit_code == 3, (
            f"Expected exit code 3 for {model_arg}: {err.getvalue()}"
        )
    assert transcriber.calls == []
