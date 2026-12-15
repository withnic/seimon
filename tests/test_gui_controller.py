"""Headless tests for GuiController using FakeAudioDevice and FakeClock."""

import csv
import json
import threading
from pathlib import Path

import pytest
from ju_export_helpers import make_ju_export, manifest_line

from seimon.features.ju_import.repository import JuImportRepository
from seimon.features.recording.model import AudioBuffer, AudioDeviceInfo, SessionAction
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import AudioSpec, UtteranceStatus
from seimon.features.script.repository import ScriptRepository
from seimon.gui.controller import GuiController
from seimon.shared.errors import AudioDeviceError, ValidationError


class FakeClock:
    """Deterministic incrementing fake clock."""

    def __init__(self) -> None:
        self._step = 0

    def now_iso(self) -> str:
        self._step += 1
        return f"2026-12-06T19:00:{self._step:02d}+09:00"


class FakeAudioDevice:
    """Fake AudioDevice returning deterministic PCM buffers without hardware."""

    def __init__(
        self,
        takes: list[AudioBuffer],
        *,
        fail_on_start: bool = False,
        fail_on_stop: bool = False,
        start_entered: threading.Event | None = None,
        allow_start: threading.Event | None = None,
    ) -> None:
        self._takes = list(takes)
        self._take_index = 0
        self._fail_on_start = fail_on_start
        self.fail_on_stop = fail_on_stop
        self._start_entered = start_entered
        self._allow_start = allow_start
        self._recording = False
        self.stop_calls = 0
        self.played_buffers: list[AudioBuffer] = []

    @property
    def is_stream_open(self) -> bool:
        return self._recording

    def check_device(self) -> None:
        return None

    def start_recording(self, audio_spec: AudioSpec) -> None:
        if self._recording:
            raise AudioDeviceError("Already recording")
        if self._start_entered is not None:
            self._start_entered.set()
        if self._allow_start is not None:
            self._allow_start.wait(timeout=5.0)
        if self._fail_on_start:
            raise AudioDeviceError("Simulated microphone start failure")
        self._recording = True

    def stop_recording(self) -> AudioBuffer:
        self.stop_calls += 1
        if not self._recording:
            raise AudioDeviceError("Not recording")
        self._recording = False
        if self.fail_on_stop:
            raise AudioDeviceError("Simulated microphone stop failure")
        buf = self._takes[min(self._take_index, len(self._takes) - 1)]
        self._take_index += 1
        return buf

    def play(self, buffer: AudioBuffer) -> None:
        self.played_buffers.append(buffer)


def _pcm(duration_sec: float, fill_byte: bytes = b"\x01\x00") -> AudioBuffer:
    frames = int(round(duration_sec * 16000))
    return AudioBuffer(pcm_bytes=fill_byte * frames, sample_rate=16000, channels=1)


def test_gui_controller_end_to_end_record_play_retake_skip_export(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n二発話目\n三発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    out_dir = tmp_path / "export_out"

    take_001_v1 = _pcm(1.0, b"\x01\x00")
    take_001_v2 = _pcm(1.8, b"\x02\x00")
    take_002 = _pcm(1.2, b"\x03\x00")
    audio_device = FakeAudioDevice([take_001_v1, take_001_v2, take_002])
    clock = FakeClock()
    logs: list[str] = []
    state_changes = 0

    def _on_state() -> None:
        nonlocal state_changes
        state_changes += 1

    controller = GuiController(
        clock=clock,
        audio_device=audio_device,
        on_log=logs.append,
        on_state_change=_on_state,
    )

    project = controller.create_project_from_script(project_dir, script_file)
    assert project.project_name == "script"
    assert controller.selected_utterance_id == "001"
    assert state_changes > 0

    # Record 001 (initial take)
    assert controller.start_recording() == "001"
    assert controller.is_recording is True
    outcome_1 = controller.stop_recording()
    assert controller.is_recording is False
    assert outcome_1.action == SessionAction.CONFIRM
    assert outcome_1.retake_count == 0
    assert controller.selected_utterance is not None
    assert controller.selected_utterance.status == UtteranceStatus.RECORDED

    # Play back 001
    controller.play_selected()
    assert audio_device.played_buffers == [take_001_v1]

    # Individual retake on 001 -> retake_count == 1
    assert controller.start_recording() == "001"
    outcome_retake = controller.stop_recording()
    assert outcome_retake.action == SessionAction.RETAKE
    assert outcome_retake.retake_count == 1
    assert controller.selected_utterance.duration_sec == pytest.approx(1.8, abs=1e-5)

    controller.play_selected()
    assert audio_device.played_buffers == [take_001_v1, take_001_v2]

    # Advance to next pending (002) and record it
    nxt = controller.select_next_pending()
    assert nxt is not None and nxt.id == "002"
    controller.start_recording()
    outcome_2 = controller.stop_recording()
    assert outcome_2.utterance_id == "002"
    assert outcome_2.retake_count == 0

    # Advance to 003 and skip it
    nxt2 = controller.select_next_pending()
    assert nxt2 is not None and nxt2.id == "003"
    skip_outcome = controller.skip_selected()
    assert skip_outcome.action == SessionAction.SKIP
    assert controller.select_next_pending() is None

    # Navigate back to previous utterance (002)
    prev = controller.select_previous()
    assert prev is not None and prev.id == "002"
    assert controller.select_utterance("001").id == "001"
    assert controller.select_previous() is None

    summary = controller.get_summary()
    assert summary is not None
    assert (summary.total, summary.recorded, summary.pending, summary.skipped) == (3, 2, 0, 1)

    # Export whisper_lora bundle
    export_result = controller.export_bundle(out_dir, eval_ratio=0.4, seed=42)
    bundle_root = Path(export_result.bundle_root)
    assert bundle_root == out_dir / "whisper_lora"
    assert (bundle_root / "train_colab.ipynb").is_file()
    assert (bundle_root / "train_config.json").is_file()
    assert (bundle_root / "dataset" / "audio" / "001.wav").is_file()
    assert (bundle_root / "dataset" / "audio" / "002.wav").is_file()
    assert not (bundle_root / "dataset" / "audio" / "003.wav").exists()

    with (bundle_root / "dataset" / "metadata.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["file_name"] for r in rows] == ["audio/001.wav", "audio/002.wav"]

    # Reopen persisted project in a fresh controller
    reopened = GuiController(clock=clock, audio_device=audio_device).open_project(project_dir)
    assert [u.status for u in reopened.utterances] == [
        UtteranceStatus.RECORDED,
        UtteranceStatus.RECORDED,
        UtteranceStatus.SKIPPED,
    ]
    assert reopened.utterances[0].retake_count == 1
    assert any("Exported whisper_lora" in line for line in logs)


def test_gui_controller_guards_double_recording_and_unrecorded_play(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("テスト発話\n二番目\n", encoding="utf-8")
    project_dir = tmp_path / "project"

    audio_device = FakeAudioDevice([_pcm(1.0)])
    controller = GuiController(clock=FakeClock(), audio_device=audio_device)
    controller.create_project_from_script(project_dir, script_file)

    # Cannot play unrecorded utterance
    with pytest.raises(ValidationError, match="no recording"):
        controller.play_selected()
    assert controller.is_playing is False

    # Cannot stop recording when idle
    with pytest.raises(ValidationError, match="not in progress"):
        controller.stop_recording()

    # Start recording -> double start rejected
    controller.start_recording()
    with pytest.raises(ValidationError, match="already in progress"):
        controller.start_recording()
    assert controller.is_recording is True

    # Other actions blocked while recording
    with pytest.raises(ValidationError, match="while recording is in progress"):
        controller.skip_selected()
    with pytest.raises(ValidationError, match="while recording is in progress"):
        controller.select_utterance("002")

    # Normal stop still succeeds
    outcome = controller.stop_recording()
    assert outcome.utterance_id == "001"
    assert controller.is_recording is False


def test_gui_controller_rejects_missing_project_and_recovers_from_errors(tmp_path: Path) -> None:
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    with pytest.raises(ValidationError):
        controller.open_project(tmp_path / "does_not_exist")

    script_file = tmp_path / "script.txt"
    script_file.write_text("正常な発話\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    # Device start failure leaves controller clean
    failing_start_dev = FakeAudioDevice([_pcm(1.0)], fail_on_start=True)
    ctrl_fail_start = GuiController(clock=FakeClock(), audio_device=failing_start_dev)
    ctrl_fail_start.create_project_from_script(project_dir, script_file)
    with pytest.raises(AudioDeviceError):
        ctrl_fail_start.start_recording()
    assert ctrl_fail_start.is_recording is False

    # Retake failing audio validation (too short) preserves old WAV & metadata
    good_buf = _pcm(1.1, b"\x04\x00")
    bad_short_buf = _pcm(0.05, b"\x09\x00")
    ctrl_retake = GuiController(
        clock=FakeClock(),
        audio_device=FakeAudioDevice([good_buf, bad_short_buf]),
    )
    ctrl_retake.open_project(project_dir)
    ctrl_retake.start_recording()
    ctrl_retake.stop_recording()

    ctrl_retake.start_recording()
    with pytest.raises(ValidationError):
        ctrl_retake.stop_recording()
    assert ctrl_retake.is_recording is False
    assert ctrl_retake.is_busy is False

    wav_repo = WavRepository()
    preserved_buf, _ = wav_repo.read_wav(project_dir, "audio/001.wav")
    assert preserved_buf == good_buf
    assert ctrl_retake.selected_utterance is not None
    assert ctrl_retake.selected_utterance.retake_count == 0

    # Discard removes WAV and resets status to pending
    discard_outcome = ctrl_retake.discard_selected()
    assert discard_outcome.action == SessionAction.DISCARD
    assert not (project_dir / "audio" / "001.wav").exists()
    persisted = json.loads((project_dir / "project.json").read_text(encoding="utf-8"))
    assert persisted["utterances"][0]["status"] == "pending"
    assert persisted["utterances"][0]["audio_relpath"] is None


def test_gui_controller_cancel_and_ml_extension_hooks(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("拡張フック確認\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    # Default controller has Phase 5 training and Phase 6 evaluation enabled
    default_ctrl = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    default_ctrl.create_project_from_script(project_dir, script_file)
    assert default_ctrl.can_train is True
    assert default_ctrl.can_evaluate is True

    with pytest.raises(ValidationError):
        default_ctrl.run_training()
    with pytest.raises(ValidationError):
        default_ctrl.run_evaluation()

    # Cancel active recording leaves state clean
    default_ctrl.start_recording()
    assert default_ctrl.is_recording is True
    default_ctrl.cancel_recording_if_active()
    assert default_ctrl.is_recording is False

    # Injected Phase 5/6 runners forward progress to logs and callback
    logs: list[str] = []
    forwarded: list[str] = []

    def fake_train(*, project_dir: Path, project: object, on_progress: object, **kwargs: object):
        assert callable(on_progress)
        on_progress("epoch 1/1")
        return {"status": "trained", "epochs": kwargs.get("epochs", 1)}

    def fake_eval(*, project_dir: Path, project: object, on_progress: object, **kwargs: object):
        assert callable(on_progress)
        on_progress("cer=0.05")
        return {"corpus_cer": 0.05}

    hook_ctrl = GuiController(
        clock=FakeClock(),
        audio_device=FakeAudioDevice([_pcm(1.0)]),
        train_runner=fake_train,
        eval_runner=fake_eval,
        on_log=logs.append,
    )
    hook_ctrl.open_project(project_dir)
    assert hook_ctrl.can_train is True
    assert hook_ctrl.can_evaluate is True

    train_res = hook_ctrl.run_training(on_progress=forwarded.append, epochs=3)
    eval_res = hook_ctrl.run_evaluation(on_progress=forwarded.append)
    assert train_res == {"status": "trained", "epochs": 3}
    assert eval_res == {"corpus_cer": 0.05}
    assert forwarded == ["epoch 1/1", "cer=0.05"]
    assert logs[-2:] == ["epoch 1/1", "cer=0.05"]


def test_gui_controller_rejects_stop_while_recording_is_starting(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("起動競合テスト\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    start_entered = threading.Event()
    allow_start = threading.Event()
    audio_device = FakeAudioDevice(
        [_pcm(1.0, b"\x05\x00")],
        start_entered=start_entered,
        allow_start=allow_start,
    )
    controller = GuiController(clock=FakeClock(), audio_device=audio_device)
    controller.create_project_from_script(project_dir, script_file)

    start_errors: list[BaseException] = []
    start_results: list[str] = []

    def _run_start() -> None:
        try:
            start_results.append(controller.start_recording())
        except BaseException as exc:
            start_errors.append(exc)

    worker = threading.Thread(target=_run_start, daemon=True)
    worker.start()

    assert start_entered.wait(timeout=2.0) is True
    assert controller.is_busy is True
    assert controller.is_recording is False

    with pytest.raises(ValidationError, match="not in progress"):
        controller.stop_recording()
    with pytest.raises(ValidationError, match="already in progress"):
        controller.start_recording()

    assert controller.is_busy is True
    assert controller.is_recording is False

    allow_start.set()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert start_errors == []
    assert start_results == ["001"]
    assert controller.is_recording is True
    assert controller.is_busy is False

    outcome = controller.stop_recording()
    assert outcome.utterance_id == "001"
    assert controller.is_recording is False
    assert controller.is_busy is False


def test_gui_controller_recovers_from_stop_recording_device_error(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("停止エラー回復テスト\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    good_buf = _pcm(1.1, b"\x04\x00")
    retake_buf = _pcm(1.4, b"\x06\x00")
    audio_device = FakeAudioDevice([good_buf, retake_buf])
    controller = GuiController(clock=FakeClock(), audio_device=audio_device)
    controller.create_project_from_script(project_dir, script_file)

    controller.start_recording()
    first_outcome = controller.stop_recording()
    assert first_outcome.retake_count == 0

    original_wav_bytes = (project_dir / "audio" / "001.wav").read_bytes()
    original_project_json = (project_dir / "project.json").read_text(encoding="utf-8")

    audio_device.fail_on_stop = True
    controller.start_recording()
    with pytest.raises(AudioDeviceError, match="stop failure"):
        controller.stop_recording()

    assert controller.is_recording is False
    assert controller.is_busy is False
    assert (project_dir / "audio" / "001.wav").read_bytes() == original_wav_bytes
    assert (project_dir / "project.json").read_text(encoding="utf-8") == original_project_json
    assert controller.selected_utterance is not None
    assert controller.selected_utterance.retake_count == 0

    audio_device.fail_on_stop = False
    controller.start_recording()
    recovered_outcome = controller.stop_recording()
    assert recovered_outcome.action == SessionAction.RETAKE
    assert recovered_outcome.retake_count == 1
    assert controller.is_recording is False
    assert controller.is_busy is False


def test_gui_controller_cancel_recording_waits_for_start_and_closes_stream(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("終了時キャンセルテスト\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    start_entered = threading.Event()
    allow_start = threading.Event()
    audio_device = FakeAudioDevice(
        [_pcm(1.0, b"\x07\x00")],
        start_entered=start_entered,
        allow_start=allow_start,
    )
    controller = GuiController(clock=FakeClock(), audio_device=audio_device)
    controller.create_project_from_script(project_dir, script_file)

    start_errors: list[BaseException] = []

    def _run_start() -> None:
        try:
            controller.start_recording()
        except BaseException as exc:
            start_errors.append(exc)

    worker = threading.Thread(target=_run_start, daemon=True)
    worker.start()

    assert start_entered.wait(timeout=2.0) is True
    assert controller.is_busy is True
    assert controller.is_recording is False

    # While start_recording is still initializing the device, cancel must be a no-op
    controller.cancel_recording_if_active()
    assert audio_device.stop_calls == 0
    assert controller.is_busy is True
    assert controller.is_recording is False

    allow_start.set()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert start_errors == []
    assert controller.is_recording is True
    assert controller.is_busy is False
    assert audio_device.is_stream_open is True

    # Once start finishes, cancel cleanly stops and closes the open stream
    controller.cancel_recording_if_active()
    assert audio_device.stop_calls == 1
    assert audio_device.is_stream_open is False
    assert controller.is_recording is False
    assert controller.is_busy is False


def test_gui_controller_refreshes_and_selects_audio_devices(tmp_path: Path) -> None:
    class DeviceSelectableFakeAudio(FakeAudioDevice):
        def __init__(self, takes: list[AudioBuffer]) -> None:
            super().__init__(takes)
            self.inputs = [
                AudioDeviceInfo(
                    index=1,
                    name="Desk USB Mic",
                    hostapi="WASAPI",
                    max_input_channels=1,
                    max_output_channels=0,
                    default_samplerate=48000.0,
                ),
                AudioDeviceInfo(
                    index=3,
                    name="Built-in Mic",
                    hostapi="MME",
                    max_input_channels=2,
                    max_output_channels=0,
                    default_samplerate=44100.0,
                ),
            ]
            self.outputs = [
                AudioDeviceInfo(
                    index=2,
                    name="Studio Headphones",
                    hostapi="WASAPI",
                    max_input_channels=0,
                    max_output_channels=2,
                    default_samplerate=48000.0,
                ),
            ]
            self.selected_in: int | None = None
            self.selected_out: int | None = None

        def list_devices(self) -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
            return list(self.inputs), list(self.outputs)

        def set_input_device(self, device_index: int | None) -> None:
            self.selected_in = device_index

        def set_output_device(self, device_index: int | None) -> None:
            self.selected_out = device_index

    audio_dev = DeviceSelectableFakeAudio([_pcm(1.0)])
    logs: list[str] = []
    controller = GuiController(
        clock=FakeClock(),
        audio_device=audio_dev,
        on_log=logs.append,
    )

    inputs, outputs = controller.refresh_audio_devices()
    assert [d.index for d in inputs] == [1, 3]
    assert [d.index for d in outputs] == [2]

    controller.set_input_device(1)
    controller.set_output_device(2)
    assert controller.selected_input_device == 1
    assert controller.selected_output_device == 2
    assert audio_dev.selected_in == 1
    assert audio_dev.selected_out == 2
    assert any("Desk USB Mic" in line for line in logs)
    assert any("Studio Headphones" in line for line in logs)

    with pytest.raises(ValidationError, match="Unknown input device"):
        controller.set_input_device(99)
    with pytest.raises(ValidationError, match="Unknown output device"):
        controller.set_output_device(99)

    script_file = tmp_path / "script.txt"
    script_file.write_text("デバイステスト\n", encoding="utf-8")
    controller.create_project_from_script(tmp_path / "proj", script_file)

    controller.start_recording()
    with pytest.raises(ValidationError, match="while recording is in progress"):
        controller.set_input_device(3)
    with pytest.raises(ValidationError, match="while recording is in progress"):
        controller.set_output_device(None)
    controller.stop_recording()

    # Unplugged selected input device resets to None (system default) on refresh
    audio_dev.inputs = [audio_dev.inputs[1]]
    controller.refresh_audio_devices()
    assert controller.selected_input_device is None
    assert audio_dev.selected_in is None
    assert controller.selected_output_device == 2


def test_gui_controller_auto_tune_training_and_ai_consultation_report(tmp_path: Path) -> None:
    from dataclasses import replace

    from seimon.features.evaluation.model import (
        EvalExecutionResult,
        EvalReport,
        EvalSample,
        ModelEvalSummary,
    )
    from seimon.features.training.model import TrainingResult

    lines = [f"セリフ番号 {i:02d} です。" for i in range(1, 51)]
    script_file = tmp_path / "script50.txt"
    script_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    project_dir = tmp_path / "proj50"

    wav_repo = WavRepository()
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    project = controller.create_project_from_script(project_dir, script_file)
    for utt in project.utterances:
        relpath = f"audio/{utt.id}.wav"
        wav_repo.write_wav_atomic(project_dir, relpath, _pcm(1.0))
        utt.status = UtteranceStatus.RECORDED
        utt.audio_relpath = relpath
        utt.duration_sec = 1.0
        utt.recorded_at = "2026-12-06T19:00:00+09:00"
    controller._script_repo.save_project(project_dir, project)

    captured_plans = []

    class CapturingTrainer:
        def check_available(self) -> None:
            return None

        def run(self, plan, progress_cb=None):
            captured_plans.append(plan)
            if progress_cb is not None:
                progress_cb("step 12: epoch=1.0")
            adapter_dir = project_dir / "outputs" / "lora_adapter"
            merged_dir = project_dir / "outputs" / "merged_model"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            merged_dir.mkdir(parents=True, exist_ok=True)
            return TrainingResult(
                train_loss=0.1234,
                global_step=96,
                lora_adapter_dir=str(adapter_dir),
                merged_model_dir=str(merged_dir),
                used_bf16=True,
                used_fp16=False,
            )

    class CapturingTranscriber:
        def transcribe_batch(self, model_path_or_id, audio_paths, language):
            if model_path_or_id == "openai/whisper-large-v3-turbo":
                return ["ミスした認識" for _ in audio_paths]
            return ["セリフ番号 01 です。" for _ in audio_paths]

    ctrl = GuiController(
        clock=FakeClock(),
        audio_device=FakeAudioDevice([_pcm(1.0)]),
        trainer_backend=CapturingTrainer(),
        transcriber_backend=CapturingTranscriber(),
    )
    ctrl.open_project(project_dir)

    # Report before training/eval still works cleanly
    initial_report = ctrl.build_ai_consultation_report()
    assert "recording_script" not in initial_report
    assert "script50" in initial_report
    assert "録音済 50 件" in initial_report

    ctrl.run_training(preset="small")
    assert len(captured_plans) == 1
    tr = captured_plans[0].config.training
    assert tr.num_train_epochs == 8
    assert tr.per_device_train_batch_size == 4
    assert tr.gradient_accumulation_steps == 1
    assert tr.warmup_steps == 9

    eval_out = ctrl.run_evaluation(
        model="outputs/merged_model",
        compare_base="openai/whisper-large-v3-turbo",
    )
    assert isinstance(eval_out, EvalExecutionResult)

    # Also simulate an error line recorded into consultation report
    ctrl.record_log("[ERROR] サンプルエラー: test error")
    full_report = ctrl.build_ai_consultation_report()
    assert "AI 相談用" in full_report
    assert "学習=45 件 / 検証=5 件" in full_report
    assert "ステップ数=96" in full_report
    assert "文字の正確さ" in full_report
    assert "サンプル比較:" in full_report
    assert "[ERROR] サンプルエラー: test error" in full_report

    # Silence unused-import lint by verifying EvalReport shape compatibility
    dummy = replace(
        eval_out.report,
        target_summary=ModelEvalSummary("m", 1, 0.0, 0.0),
        samples=[EvalSample("001", "audio/001.wav", "a", "a", 0.0)],
    )
    assert isinstance(dummy, EvalReport)


# ---- ju import -------------------------------------------------------------------------


def _ju_export(root: Path, ids: list[str]) -> Path:
    return make_ju_export(root, [manifest_line(ju_id) for ju_id in ids])


def test_gui_controller_rejects_ju_import_while_recording(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    ju_dir = _ju_export(tmp_path / "ju", ["a1"])
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    controller.create_project_from_script(project_dir, script_file)

    controller.start_recording()
    with pytest.raises(ValidationError, match="recording"):
        controller.plan_ju_import(ju_dir)
    with pytest.raises(ValidationError, match="recording"):
        controller.create_project_from_ju(tmp_path / "new", ju_dir, "new")
    controller.cancel_recording_if_active()

    request = controller.plan_ju_import(ju_dir)
    controller.start_recording()
    with pytest.raises(ValidationError, match="recording"):
        controller.apply_ju_import(request)
    controller.cancel_recording_if_active()
    assert not (tmp_path / "new").exists()
    assert len(json.loads((project_dir / "project.json").read_text("utf-8"))["utterances"]) == 1


def test_gui_controller_requires_open_project_for_ju_import(tmp_path: Path) -> None:
    ju_dir = _ju_export(tmp_path / "ju", ["a1"])
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    with pytest.raises(ValidationError, match="No project"):
        controller.plan_ju_import(ju_dir)
    assert controller.is_busy is False


def test_gui_controller_ju_import_replaces_project_and_keeps_selection(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n二発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    ju_dir = _ju_export(tmp_path / "ju", ["a1", "a2"])
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    controller.create_project_from_script(project_dir, script_file)
    controller.select_utterance("002")
    before = controller.project

    request = controller.plan_ju_import(ju_dir)
    assert len(request.plan.add) == 2
    assert controller.is_busy is False
    result = controller.apply_ju_import(request)

    assert controller.project is result
    assert controller.project is not before
    assert [u.id for u in result.utterances] == ["001", "002", "003", "004"]
    assert [u.source_id for u in result.utterances[2:]] == ["ju:a1", "ju:a2"]
    assert controller.selected_utterance_id == "002"
    summary = controller.get_summary()
    assert summary is not None and summary.total == 4 and summary.recorded == 2
    assert (project_dir / "audio" / "003.wav").is_file()

    # Saving afterwards (skip) must keep the imported utterances on disk.
    controller.skip_selected()
    saved = json.loads((project_dir / "project.json").read_text("utf-8"))
    assert len(saved["utterances"]) == 4

    again = controller.plan_ju_import(ju_dir)
    assert len(again.plan.add) == 0
    assert again.plan.has_changes is False


def test_gui_controller_ju_plan_uses_project_json_on_disk(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    ju_dir = _ju_export(tmp_path / "ju", ["a1", "a2"])
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    controller.create_project_from_script(project_dir, script_file)

    # Simulate a CLI import of a1 while the GUI is open.
    repo = JuImportRepository()
    disk = ScriptRepository().load_project(project_dir)
    first_only = _ju_export(tmp_path / "ju_first", ["a1"])
    repo.apply(project_dir, disk, repo.prepare(disk, first_only), "2026-12-15T00:00:00+09:00")

    request = controller.plan_ju_import(ju_dir)
    assert [ju.ju_id for ju in request.plan.add] == ["a2"]
    result = controller.apply_ju_import(request)
    assert [u.source_id for u in result.utterances] == [None, "ju:a1", "ju:a2"]


def test_gui_controller_ju_apply_rejects_project_changed_after_plan(tmp_path: Path) -> None:
    script_file = tmp_path / "script.txt"
    script_file.write_text("一発話目\n", encoding="utf-8")
    project_dir = tmp_path / "project"
    ju_dir = _ju_export(tmp_path / "ju", ["a1"])
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))
    controller.create_project_from_script(project_dir, script_file)

    request = controller.plan_ju_import(ju_dir)
    controller.skip_selected()
    with pytest.raises(ValidationError):
        controller.apply_ju_import(request)
    assert controller.is_busy is False
    project = controller.project
    assert project is not None
    assert len(project.utterances) == 1


def test_gui_controller_creates_project_from_ju_and_opens_it(tmp_path: Path) -> None:
    ju_dir = _ju_export(tmp_path / "ju", ["a1", "a2", "a3"])
    project_dir = tmp_path / "from_ju"
    logs: list[str] = []
    controller = GuiController(
        clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]), on_log=logs.append
    )

    project = controller.create_project_from_ju(project_dir, ju_dir, "ju-demo", "ja")

    assert controller.project is project
    assert controller.project_dir == project_dir
    assert project.project_name == "ju-demo"
    assert [u.source_id for u in project.utterances] == ["ju:a1", "ju:a2", "ju:a3"]
    assert controller.selected_utterance_id == "001"
    assert controller.is_busy is False
    saved = json.loads((project_dir / "project.json").read_text("utf-8"))
    assert len(saved["utterances"]) == 3
    assert any("from ju" in line for line in logs)


def test_gui_controller_new_project_from_ju_rejects_non_empty_dir(tmp_path: Path) -> None:
    ju_dir = _ju_export(tmp_path / "ju", ["a1"])
    project_dir = tmp_path / "busy_dir"
    project_dir.mkdir()
    (project_dir / "keep.txt").write_text("x", encoding="utf-8")
    controller = GuiController(clock=FakeClock(), audio_device=FakeAudioDevice([_pcm(1.0)]))

    with pytest.raises(ValidationError, match="not empty"):
        controller.plan_new_project_from_ju(project_dir, ju_dir, "demo")
    assert controller.project is None
    assert controller.is_busy is False
