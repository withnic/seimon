"""Integration and security tests for CLI 'train', GuiController.run_training, and runtime."""

import builtins
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from seimon.cli.app import run_cli
from seimon.features.recording.model import AudioBuffer
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import AudioSpec
from seimon.features.script.repository import ScriptRepository
from seimon.features.script.service import create_project
from seimon.features.training.model import TrainConfig, TrainingPlan, TrainingResult
from seimon.features.training.repository import (
    HuggingFaceWhisperLoRATrainer,
    ProgressCallback,
    _replace_dir_safely,
)
from seimon.gui.controller import GuiController
from seimon.shared.errors import SecurityBoundaryError, TrainingRuntimeError, ValidationError
from seimon.shared.path_guard import resolve_guarded_child


class FakeClock:
    def __init__(self) -> None:
        self._step = 0

    def now_iso(self) -> str:
        self._step += 1
        return f"2026-12-06T20:00:{self._step:02d}+09:00"


class FakeTrainerBackend:
    """In-memory fake TrainerBackend recording calls and writing placeholder output dirs."""

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.plans: list[TrainingPlan] = []
        self.fail_with = fail_with

    def check_available(self) -> None:
        return None

    def run(
        self,
        plan: TrainingPlan,
        progress_cb: ProgressCallback | None = None,
    ) -> TrainingResult:
        self.plans.append(plan)
        if progress_cb is not None:
            progress_cb("step 1: loss=0.4200")
        if self.fail_with is not None:
            raise self.fail_with

        project_dir = Path(plan.project_dir)
        adapter_dir = project_dir / plan.lora_adapter_relpath
        merged_dir = project_dir / plan.merged_model_relpath
        adapter_dir.mkdir(parents=True, exist_ok=True)
        merged_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (merged_dir / "config.json").write_text("{}", encoding="utf-8")

        return TrainingResult(
            train_loss=0.42,
            global_step=2,
            lora_adapter_dir=str(adapter_dir),
            merged_model_dir=str(merged_dir),
            used_bf16=False,
            used_fp16=False,
        )


def _pcm(duration_sec: float = 0.6, fill_byte: bytes = b"\x01\x00") -> AudioBuffer:
    frames = int(round(duration_sec * 16000))
    return AudioBuffer(pcm_bytes=fill_byte * frames, sample_rate=16000, channels=1)


def _create_recorded_project(
    project_dir: Path,
    texts: list[str] | None = None,
    *,
    language: str = "ja",
) -> Path:
    clock = FakeClock()
    utterances_text = texts if texts is not None else ["発話一", "発話二", "発話三", "発話四"]
    project = create_project(
        texts=utterances_text,
        project_name="train_proj",
        language=language,
        clock=clock,
    )
    wav_repo = WavRepository()
    for utterance in project.utterances:
        relpath = f"audio/{utterance.id}.wav"
        meta = wav_repo.write_wav_atomic(
            project_dir,
            relpath,
            _pcm(0.6),
            expected_spec=project.audio_spec,
        )
        utterance.audio_relpath = relpath
        utterance.duration_sec = meta.duration_sec
        utterance.recorded_at = clock.now_iso()
        utterance.status = utterance.status.RECORDED

    ScriptRepository().save_new_project(project_dir, project)
    return project_dir


def test_cli_train_auto_prepares_dataset_and_runs_backend(tmp_path: Path) -> None:
    project_dir = _create_recorded_project(tmp_path / "proj", language="ja-JP")
    fake_trainer = FakeTrainerBackend()
    out = io.StringIO()
    err = io.StringIO()

    code = run_cli(
        [
            "train",
            str(project_dir),
            "--base-model",
            "openai/whisper-tiny",
            "--epochs",
            "2",
            "--lr",
            "5e-5",
        ],
        trainer_backend=fake_trainer,
        out=out,
        err=err,
    )
    assert code == 0, err.getvalue()
    assert len(fake_trainer.plans) == 1

    plan = fake_trainer.plans[0]
    assert plan.config.base_model == "openai/whisper-tiny"
    assert plan.config.language == "ja"
    assert plan.config.training.num_train_epochs == 2
    assert plan.config.training.learning_rate == 5e-5
    assert plan.train_count + plan.validation_count == 4
    assert plan.train_count >= 1 and plan.validation_count >= 1

    dataset_dir = project_dir / "outputs" / "dataset"
    assert (dataset_dir / "metadata.csv").is_file()
    with (dataset_dir / "metadata.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert all((dataset_dir / row["file_name"]).is_file() for row in rows)
    assert (project_dir / "outputs" / "lora_adapter" / "adapter_config.json").is_file()
    assert (project_dir / "outputs" / "merged_model" / "config.json").is_file()
    assert "step 1: loss=0.4200" in out.getvalue()
    assert "Training finished (steps=2, train_loss=0.4200)" in out.getvalue()


def test_cli_train_with_explicit_dataset_dir_and_in_project_config(tmp_path: Path) -> None:
    project_dir = _create_recorded_project(tmp_path / "proj")
    custom_dataset = tmp_path / "external_dataset"
    audio_dir = custom_dataset / "audio"
    audio_dir.mkdir(parents=True)

    wav_repo = WavRepository()
    wav_repo.write_wav_atomic(custom_dataset, "audio/001.wav", _pcm(0.5), expected_spec=AudioSpec())
    wav_repo.write_wav_atomic(custom_dataset, "audio/002.wav", _pcm(0.5), expected_spec=AudioSpec())
    (custom_dataset / "metadata.csv").write_text(
        "file_name,transcription,split\n"
        "audio/001.wav,外部データ1,train\n"
        "audio/002.wav,外部データ2,validation\n",
        encoding="utf-8",
        newline="\n",
    )

    cfg_path = project_dir / "train_config.json"
    cfg_data = TrainConfig(base_model="openai/whisper-small", language="ja").to_dict()
    cfg_data["training"]["num_train_epochs"] = 3
    cfg_path.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")

    fake_trainer = FakeTrainerBackend()
    out = io.StringIO()
    err = io.StringIO()

    code = run_cli(
        [
            "train",
            str(project_dir),
            "--dataset-dir",
            str(custom_dataset),
            "--config",
            "train_config.json",
        ],
        trainer_backend=fake_trainer,
        out=out,
        err=err,
    )
    assert code == 0, err.getvalue()
    plan = fake_trainer.plans[0]
    assert Path(plan.dataset_dir) == custom_dataset.resolve()
    assert plan.config.base_model == "openai/whisper-small"
    assert plan.config.training.num_train_epochs == 3
    assert plan.total_count == 2


def test_cli_train_rejects_outside_config_and_junction_escape(tmp_path: Path) -> None:
    project_dir = _create_recorded_project(tmp_path / "proj")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_cfg = outside_dir / "train_config.json"
    outside_cfg.write_text(json.dumps(TrainConfig().to_dict()), encoding="utf-8")

    fake_trainer = FakeTrainerBackend()

    # Outside absolute path -> exit code 3 (SecurityBoundaryError)
    err = io.StringIO()
    code = run_cli(
        ["train", str(project_dir), "--config", str(outside_cfg)],
        trainer_backend=fake_trainer,
        out=io.StringIO(),
        err=err,
    )
    assert code == 3

    # Parent traversal -> exit code 3
    code_rel = run_cli(
        ["train", str(project_dir), "--config", "../outside/train_config.json"],
        trainer_backend=fake_trainer,
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code_rel == 3

    # Real symlink or Windows junction inside project pointing outside -> exit code 3
    link_dir = project_dir / "linked_cfg"
    try:
        try:
            os.symlink(outside_dir, link_dir, target_is_directory=True)
        except OSError:
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_dir), str(outside_dir)],
                check=True,
                capture_output=True,
            )
        code_link = run_cli(
            ["train", str(project_dir), "--config", "linked_cfg/train_config.json"],
            trainer_backend=fake_trainer,
            out=io.StringIO(),
            err=io.StringIO(),
        )
        assert code_link == 3
    finally:
        if link_dir.is_symlink():
            link_dir.unlink()
        elif link_dir.exists():
            link_dir.rmdir()


def test_cli_train_returns_exit_code_1_on_invalid_hyperparams_or_insufficient_data(
    tmp_path: Path,
) -> None:
    project_dir = _create_recorded_project(tmp_path / "proj", texts=["発話一つだけ"])
    fake_trainer = FakeTrainerBackend()

    err = io.StringIO()
    code = run_cli(
        ["train", str(project_dir)],
        trainer_backend=fake_trainer,
        out=io.StringIO(),
        err=err,
    )
    assert code == 1

    valid_proj = _create_recorded_project(tmp_path / "proj2")
    code_lr = run_cli(
        ["train", str(valid_proj), "--lr", "-0.001"],
        trainer_backend=fake_trainer,
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code_lr == 1


def test_missing_ml_dependencies_returns_exit_code_5(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_dir = _create_recorded_project(tmp_path / "proj")
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"torch", "transformers", "peft", "datasets"}:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    for mod in list(sys.modules):
        if mod.split(".")[0] in {"torch", "transformers", "peft", "datasets"}:
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)

    err = io.StringIO()
    code = run_cli(
        ["train", str(project_dir)],
        trainer_backend=HuggingFaceWhisperLoRATrainer(),
        out=io.StringIO(),
        err=err,
    )
    assert code == 5
    assert "uv sync --extra train" in err.getvalue()
    assert not (project_dir / "outputs" / "dataset").exists()


def test_gui_controller_run_training_with_fake_backend(tmp_path: Path) -> None:
    project_dir = _create_recorded_project(tmp_path / "proj")
    fake_trainer = FakeTrainerBackend()
    logs: list[str] = []
    forwarded: list[str] = []

    controller = GuiController(
        clock=FakeClock(),
        trainer_backend=fake_trainer,
        on_log=logs.append,
    )
    controller.open_project(project_dir)
    assert controller.can_train is True

    result = controller.run_training(
        base_model="openai/whisper-tiny",
        epochs=2,
        learning_rate=1e-4,
        on_progress=forwarded.append,
    )
    assert isinstance(result, TrainingResult)
    assert result.global_step == 2
    assert controller.is_busy is False
    assert any("step 1: loss=0.4200" in msg for msg in forwarded)
    assert any("step 1: loss=0.4200" in msg for msg in logs)

    # Error resets is_busy cleanly
    failing_ctrl = GuiController(
        clock=FakeClock(),
        trainer_backend=FakeTrainerBackend(fail_with=TrainingRuntimeError("CUDA OOM")),
    )
    failing_ctrl.open_project(project_dir)
    with pytest.raises(TrainingRuntimeError, match="CUDA OOM"):
        failing_ctrl.run_training()
    assert failing_ctrl.is_busy is False

    # Boundary error on invalid config path stays SecurityBoundaryError
    with pytest.raises(SecurityBoundaryError):
        controller.run_training(config_path="../evil.json")


def test_replace_dir_safely_removes_stale_files_and_rolls_back_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "lora_adapter"
    target.mkdir()
    (target / "stale.bin").write_bytes(b"old")

    staging = tmp_path / ".lora_adapter.staging.1"
    staging.mkdir()
    (staging / "adapter_config.json").write_text("{}", encoding="utf-8")

    _replace_dir_safely(staging, target)
    assert not (target / "stale.bin").exists()
    assert (target / "adapter_config.json").is_file()

    # Rollback keeps original directory when staging rename fails
    staging_fail = tmp_path / ".lora_adapter.staging.2"
    staging_fail.mkdir()
    (staging_fail / "new.bin").write_bytes(b"new")

    original_rename = Path.rename

    def _fail_staging_rename(self: Path, dst: Path | str) -> Path:
        if self == staging_fail:
            raise OSError("simulated cross-device rename failure")
        return original_rename(self, dst)

    monkeypatch.setattr(Path, "rename", _fail_staging_rename)
    with pytest.raises(ValidationError, match="Failed to replace output directory"):
        _replace_dir_safely(staging_fail, target)
    assert (target / "adapter_config.json").is_file()
    assert not (target / "new.bin").exists()


def test_training_infra_converts_oserror_to_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = _create_recorded_project(tmp_path / "proj")

    def _raise_oserror(self: Path, *args: Any, **kwargs: Any) -> Path:
        raise OSError("simulated filesystem error")

    monkeypatch.setattr(Path, "resolve", _raise_oserror)
    with pytest.raises(ValidationError, match="Cannot resolve path"):
        resolve_guarded_child(project_dir, "outputs/dataset")

    err = io.StringIO()
    code = run_cli(
        ["train", str(project_dir), "--dataset-dir", str(tmp_path / "ds")],
        trainer_backend=FakeTrainerBackend(),
        out=io.StringIO(),
        err=err,
    )
    assert code == 1
    assert "Error:" in err.getvalue()


def test_ml_import_helpers_disable_remote_hub_kernels_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    from types import SimpleNamespace

    from seimon.features.evaluation.repository import _import_eval_ml_dependencies
    from seimon.features.training.repository import _import_ml_dependencies

    for name in ("torch", "transformers", "peft", "datasets", "soundfile"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())

    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    _import_ml_dependencies()
    assert os.environ.get("USE_HUB_KERNELS") == "0"

    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    _import_eval_ml_dependencies()
    assert os.environ.get("USE_HUB_KERNELS") == "0"

    # Explicit user override is preserved
    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    _import_ml_dependencies()
    assert os.environ.get("USE_HUB_KERNELS") == "1"
