"""Headless-testable GUI controller mediating Presentation and Core/Infra layers."""

import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from seimon.features.conversion.model import (
    DEFAULT_CONVERSION_FORMAT,
    DEFAULT_GGML_DTYPE,
)
from seimon.features.conversion.repository import (
    ConverterBackend,
    GgmlWhisperConverter,
    resolve_conversion_paths,
)
from seimon.features.conversion.service import build_conversion_plan
from seimon.features.evaluation.model import DEFAULT_EVAL_MODEL_RELPATH
from seimon.features.evaluation.repository import (
    HuggingFaceWhisperTranscriber,
    TranscriberBackend,
    evaluate_project,
)
from seimon.features.export.model import (
    DEFAULT_BASE_MODEL,
    DEFAULT_DRIVE_ROOT,
    DEFAULT_EVAL_RATIO,
    DEFAULT_SEED,
    ExportOptions,
    ExportResult,
)
from seimon.features.export.repository import ExportRepository
from seimon.features.export.service import build_export_plan
from seimon.features.ju_import.model import ImportPlan
from seimon.features.ju_import.repository import JuImportRepository, PreparedImport
from seimon.features.ju_import.service import new_empty_project
from seimon.features.recording.model import AudioDeviceInfo, RecordingOutcome
from seimon.features.recording.repository import (
    AudioDevice,
    SoundDeviceAudioDevice,
    WavRepository,
)
from seimon.features.recording.service import (
    commit_recording,
    discard_recording,
    expected_audio_relpath,
    find_utterance,
    mark_skipped,
    validate_audio_buffer,
)
from seimon.features.script.model import (
    Project,
    ProjectStatusSummary,
    Utterance,
    UtteranceStatus,
)
from seimon.features.script.repository import ScriptRepository
from seimon.features.script.service import (
    create_project,
    parse_script,
    summarize_project,
)
from seimon.features.training.model import TrainingPlan
from seimon.features.training.repository import (
    HuggingFaceWhisperLoRATrainer,
    TrainerBackend,
    prepare_training_plan,
)
from seimon.features.training.service import estimate_training_steps
from seimon.shared.clock import Clock, SystemClock
from seimon.shared.errors import SeimonError, ValidationError


def _pick_initial_utterance_id(project: Project) -> str | None:
    """Return the first pending utterance ID, or the first utterance ID if none are pending."""
    for utterance in project.utterances:
        if utterance.status == UtteranceStatus.PENDING:
            return utterance.id
    if project.utterances:
        return project.utterances[0].id
    return None


@dataclass(frozen=True)
class JuImportRequest:
    """A ju import plan prepared by the controller, waiting for the user's confirmation."""

    project_dir: Path
    base: Project
    prepared: PreparedImport
    is_new_project: bool

    @property
    def plan(self) -> ImportPlan:
        """The merge plan (add / update / skip / reject)."""
        return self.prepared.plan


class GuiController:
    """State coordinator and facade for the seimon desktop GUI without tkinter dependencies."""

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        audio_device: AudioDevice | None = None,
        script_repo: ScriptRepository | None = None,
        wav_repo: WavRepository | None = None,
        export_repo: ExportRepository | None = None,
        trainer_backend: TrainerBackend | None = None,
        transcriber_backend: TranscriberBackend | None = None,
        converter_backend: ConverterBackend | None = None,
        ju_import_repo: JuImportRepository | None = None,
        train_runner: Callable[..., Any] | None = None,
        eval_runner: Callable[..., Any] | None = None,
        convert_runner: Callable[..., Any] | None = None,
        on_log: Callable[[str], None] | None = None,
        on_state_change: Callable[[], None] | None = None,
    ) -> None:
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._audio_device: AudioDevice = (
            audio_device if audio_device is not None else SoundDeviceAudioDevice()
        )
        self._script_repo: ScriptRepository = (
            script_repo if script_repo is not None else ScriptRepository()
        )
        self._wav_repo: WavRepository = wav_repo if wav_repo is not None else WavRepository()
        self._export_repo: ExportRepository = (
            export_repo if export_repo is not None else ExportRepository()
        )
        self._trainer_backend: TrainerBackend = (
            trainer_backend if trainer_backend is not None else HuggingFaceWhisperLoRATrainer()
        )
        self._transcriber_backend: TranscriberBackend = (
            transcriber_backend
            if transcriber_backend is not None
            else HuggingFaceWhisperTranscriber()
        )
        self._converter_backend: ConverterBackend = (
            converter_backend if converter_backend is not None else GgmlWhisperConverter()
        )
        self._ju_import_repo: JuImportRepository = (
            ju_import_repo
            if ju_import_repo is not None
            else JuImportRepository(wav_repo=self._wav_repo, script_repo=self._script_repo)
        )
        self._train_runner = train_runner
        self._eval_runner = eval_runner
        self._convert_runner = convert_runner
        self._on_log = on_log
        self._on_state_change = on_state_change

        self._lock = threading.RLock()
        self._project: Project | None = None
        self._project_dir: Path | None = None
        self._selected_utterance_id: str | None = None
        self._is_recording = False
        self._is_playing = False
        self._is_busy = False
        self._recording_utterance_id: str | None = None
        self._input_devices: list[AudioDeviceInfo] = []
        self._output_devices: list[AudioDeviceInfo] = []
        self._selected_input_device: int | None = None
        self._selected_output_device: int | None = None
        self._devices_loaded = False
        self._recent_logs: list[str] = []
        self._last_training_plan: TrainingPlan | None = None
        self._last_training_result: Any | None = None
        self._last_eval_result: Any | None = None
        self._last_conversion_result: Any | None = None

    @property
    def input_devices(self) -> list[AudioDeviceInfo]:
        """Discovered audio input (microphone) devices."""
        with self._lock:
            return list(self._input_devices)

    @property
    def output_devices(self) -> list[AudioDeviceInfo]:
        """Discovered audio output (speaker/headphone) devices."""
        with self._lock:
            return list(self._output_devices)

    @property
    def selected_input_device(self) -> int | None:
        """Selected input device index, or None for system default."""
        with self._lock:
            return self._selected_input_device

    @property
    def selected_output_device(self) -> int | None:
        """Selected output device index, or None for system default."""
        with self._lock:
            return self._selected_output_device

    @property
    def project(self) -> Project | None:
        """Currently loaded project, if any."""
        with self._lock:
            return self._project

    @property
    def project_dir(self) -> Path | None:
        """Directory of the currently loaded project, if any."""
        with self._lock:
            return self._project_dir

    @property
    def selected_utterance_id(self) -> str | None:
        """ID of the currently selected utterance, if any."""
        with self._lock:
            return self._selected_utterance_id

    @property
    def selected_utterance(self) -> Utterance | None:
        """Currently selected Utterance object, if any."""
        with self._lock:
            if self._project is None or self._selected_utterance_id is None:
                return None
            for utterance in self._project.utterances:
                if utterance.id == self._selected_utterance_id:
                    return utterance
            return None

    @property
    def is_recording(self) -> bool:
        """Whether an audio recording is currently active."""
        with self._lock:
            return self._is_recording

    @property
    def is_playing(self) -> bool:
        """Whether audio playback is currently active."""
        with self._lock:
            return self._is_playing

    @property
    def is_busy(self) -> bool:
        """Whether a non-recording background operation (playback/export/train/eval) is active."""
        with self._lock:
            return self._is_busy or self._is_playing

    @property
    def can_train(self) -> bool:
        """Whether local Whisper LoRA training is enabled."""
        return True

    @property
    def can_evaluate(self) -> bool:
        """Whether CER evaluation is enabled."""
        return True

    @property
    def can_convert(self) -> bool:
        """Whether HF Whisper -> GGML conversion is enabled."""
        return True

    def set_callbacks(
        self,
        *,
        on_log: Callable[[str], None] | None = None,
        on_state_change: Callable[[], None] | None = None,
    ) -> None:
        """Register or replace UI log and state-change callbacks."""
        with self._lock:
            self._on_log = on_log
            self._on_state_change = on_state_change

    def _emit_log(self, message: str) -> None:
        with self._lock:
            self._recent_logs.append(message)
            if len(self._recent_logs) > 60:
                self._recent_logs = self._recent_logs[-60:]
            callback = self._on_log
        if callback is not None:
            callback(message)

    def record_log(self, message: str) -> None:
        """Record an external UI log line (e.g. error summary) for AI consultation reports."""
        with self._lock:
            self._recent_logs.append(message)
            if len(self._recent_logs) > 60:
                self._recent_logs = self._recent_logs[-60:]

    def _notify_state_change(self) -> None:
        with self._lock:
            callback = self._on_state_change
        if callback is not None:
            callback()

    def _guard_idle(self) -> None:
        if self._is_recording:
            raise ValidationError("Cannot perform this action while recording is in progress")
        if self._is_playing:
            raise ValidationError("Cannot perform this action while playback is in progress")
        if self._is_busy:
            raise ValidationError("Another operation is already in progress")

    def _require_project_idle(self) -> tuple[Project, Path]:
        self._guard_idle()
        if self._project is None or self._project_dir is None:
            raise ValidationError("No project is currently loaded")
        return self._project, self._project_dir

    def _require_selected_idle(self) -> tuple[Project, Path, Utterance]:
        project, project_dir = self._require_project_idle()
        if self._selected_utterance_id is None:
            raise ValidationError("No utterance is currently selected")
        utterance = find_utterance(project, self._selected_utterance_id)
        return project, project_dir, utterance

    def get_summary(self) -> ProjectStatusSummary | None:
        """Return progress summary for the active project, or None if no project is loaded."""
        with self._lock:
            if self._project is None:
                return None
            return summarize_project(self._project)

    def refresh_audio_devices(self) -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
        """Query available audio input/output devices and reset stale selections."""
        with self._lock:
            self._guard_idle()
            audio_device = self._audio_device
            prev_in = self._selected_input_device
            prev_out = self._selected_output_device

        list_fn = getattr(audio_device, "list_devices", None)
        inputs, outputs = list_fn() if callable(list_fn) else ([], [])
        input_list = list(inputs)
        output_list = list(outputs)

        in_ids = {d.index for d in input_list}
        out_ids = {d.index for d in output_list}
        next_in = prev_in if prev_in in in_ids else None
        next_out = prev_out if prev_out in out_ids else None

        if prev_in is not None and next_in is None:
            setter = getattr(audio_device, "set_input_device", None)
            if callable(setter):
                setter(None)
        if prev_out is not None and next_out is None:
            setter = getattr(audio_device, "set_output_device", None)
            if callable(setter):
                setter(None)

        with self._lock:
            self._input_devices = input_list
            self._output_devices = output_list
            self._selected_input_device = next_in
            self._selected_output_device = next_out
            self._devices_loaded = True

        self._notify_state_change()
        return list(input_list), list(output_list)

    def _select_audio_device(
        self,
        *,
        kind: str,
        device_index: int | None,
        devices: list[AudioDeviceInfo],
        setter_name: str,
    ) -> str:
        if device_index is not None and (isinstance(device_index, bool) or device_index < 0):
            raise ValidationError(f"Invalid {kind} device index: {device_index!r}")

        chosen_label = "システム既定"
        if device_index is not None:
            matched = next((d for d in devices if d.index == device_index), None)
            if self._devices_loaded and matched is None:
                raise ValidationError(f"Unknown {kind} device index: {device_index}")
            chosen_label = matched.name if matched is not None else f"#{device_index}"

        setter = getattr(self._audio_device, setter_name, None)
        if callable(setter):
            setter(device_index)
        return chosen_label

    def set_input_device(self, device_index: int | None) -> None:
        """Select input (microphone) device index, or None for system default."""
        with self._lock:
            self._guard_idle()
            chosen_label = self._select_audio_device(
                kind="input",
                device_index=device_index,
                devices=self._input_devices,
                setter_name="set_input_device",
            )
            self._selected_input_device = device_index
        self._emit_log(f"入力デバイス（マイク）を変更しました: {chosen_label}")
        self._notify_state_change()

    def set_output_device(self, device_index: int | None) -> None:
        """Select output (playback) device index, or None for system default."""
        with self._lock:
            self._guard_idle()
            chosen_label = self._select_audio_device(
                kind="output",
                device_index=device_index,
                devices=self._output_devices,
                setter_name="set_output_device",
            )
            self._selected_output_device = device_index
        self._emit_log(f"出力デバイスを変更しました: {chosen_label}")
        self._notify_state_change()

    def create_project_from_script(
        self,
        project_dir: str | Path,
        script_path: str | Path,
        project_name: str | None = None,
        language: str = "ja",
    ) -> Project:
        """Create a new project from a script file and open it as active."""
        with self._lock:
            self._guard_idle()
            self._is_busy = True
        self._notify_state_change()

        try:
            project_dir_path = Path(project_dir)
            script_file_path = Path(script_path)
            content, ext = self._script_repo.read_script_file(script_file_path)
            texts = parse_script(content, ext)
            resolved_name = (
                project_name
                if project_name is not None
                else self._script_repo.derive_project_name(script_file_path)
            )
            project = create_project(
                texts=texts,
                project_name=resolved_name,
                language=language,
                clock=self._clock,
            )
            self._script_repo.save_new_project(project_dir_path, project)

            with self._lock:
                self._project = project
                self._project_dir = project_dir_path
                self._selected_utterance_id = _pick_initial_utterance_id(project)

            self._emit_log(
                f"Created project '{project.project_name}' "
                f"({len(project.utterances)} utterances) at {project_dir_path}"
            )
            return project
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def open_project(self, project_dir: str | Path) -> Project:
        """Load an existing project directory and select the first pending utterance."""
        with self._lock:
            self._guard_idle()
            self._is_busy = True
        self._notify_state_change()

        try:
            project_dir_path = Path(project_dir)
            project = self._script_repo.load_project(project_dir_path)
            with self._lock:
                self._project = project
                self._project_dir = project_dir_path
                self._selected_utterance_id = _pick_initial_utterance_id(project)

            self._emit_log(
                f"Opened project '{project.project_name}' ({len(project.utterances)} utterances)"
            )
            return project
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def plan_ju_import(self, ju_dir: str | Path) -> JuImportRequest:
        """Plan importing a ju export into the open project, re-reading project.json from disk."""
        with self._lock:
            _, project_dir = self._require_project_idle()
            self._is_busy = True
        self._notify_state_change()

        try:
            base = self._script_repo.load_project(project_dir)
            prepared = self._ju_import_repo.prepare(base, Path(ju_dir))
            plan = prepared.plan
            self._emit_log(
                f"ju import plan: add={len(plan.add)}, update={len(plan.update)}, "
                f"skip={len(plan.skip)}, reject={len(plan.reject)}"
            )
            return JuImportRequest(
                project_dir=project_dir,
                base=base,
                prepared=prepared,
                is_new_project=False,
            )
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def plan_new_project_from_ju(
        self,
        project_dir: str | Path,
        ju_dir: str | Path,
        name: str,
        language: str = "ja",
    ) -> JuImportRequest:
        """Plan creating a new project that contains only the utterances of a ju export."""
        with self._lock:
            self._guard_idle()
            self._is_busy = True
        self._notify_state_change()

        try:
            project_dir_path = Path(project_dir)
            self._ju_import_repo.check_new_project_dir(project_dir_path)
            base = new_empty_project(name, language, self._clock.now_iso())
            prepared = self._ju_import_repo.prepare(base, Path(ju_dir))
            plan = prepared.plan
            self._emit_log(
                f"ju new project plan: add={len(plan.add)}, skip={len(plan.skip)}, "
                f"reject={len(plan.reject)}"
            )
            return JuImportRequest(
                project_dir=project_dir_path,
                base=base,
                prepared=prepared,
                is_new_project=True,
            )
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def apply_ju_import(self, request: JuImportRequest) -> Project:
        """Write a confirmed ju import plan and replace the controller's project with the result."""
        with self._lock:
            self._guard_idle()
            if not request.is_new_project and request.project_dir != self._project_dir:
                raise ValidationError(
                    "The open project changed after planning; import from ju again"
                )
            self._is_busy = True
        self._notify_state_change()

        try:
            plan = request.plan
            if request.is_new_project:
                result = self._ju_import_repo.create(
                    request.project_dir, request.base, request.prepared, self._clock.now_iso()
                )
            else:
                result = self._ju_import_repo.apply(
                    request.project_dir, request.base, request.prepared, self._clock.now_iso()
                )

            with self._lock:
                previous_id = self._selected_utterance_id if not request.is_new_project else None
                self._project = result
                self._project_dir = request.project_dir
                if previous_id is not None and any(u.id == previous_id for u in result.utterances):
                    self._selected_utterance_id = previous_id
                else:
                    self._selected_utterance_id = _pick_initial_utterance_id(result)

            if request.is_new_project:
                self._emit_log(
                    f"Created project '{result.project_name}' from ju "
                    f"({len(result.utterances)} utterances) at {request.project_dir}"
                )
            else:
                self._emit_log(
                    f"Imported from ju: added {len(plan.add)}, updated {len(plan.update)}"
                )
            return result
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def create_project_from_ju(
        self,
        project_dir: str | Path,
        ju_dir: str | Path,
        name: str,
        language: str = "ja",
    ) -> Project:
        """Create a new project from a ju export without a confirmation step and open it."""
        request = self.plan_new_project_from_ju(project_dir, ju_dir, name, language)
        return self.apply_ju_import(request)

    def select_utterance(self, utterance_id: str) -> Utterance:
        """Select a specific utterance by ID."""
        with self._lock:
            project, _ = self._require_project_idle()
            utterance = find_utterance(project, utterance_id)
            self._selected_utterance_id = utterance.id
        self._notify_state_change()
        return utterance

    def select_previous(self) -> Utterance | None:
        """Select the previous utterance in sequence, returning None if already at start."""
        with self._lock:
            project, _ = self._require_project_idle()
            if not project.utterances:
                return None
            if self._selected_utterance_id is None:
                self._selected_utterance_id = project.utterances[0].id
                chosen = project.utterances[0]
            else:
                current_idx = next(
                    (
                        idx
                        for idx, item in enumerate(project.utterances)
                        if item.id == self._selected_utterance_id
                    ),
                    0,
                )
                if current_idx <= 0:
                    return None
                chosen = project.utterances[current_idx - 1]
                self._selected_utterance_id = chosen.id
        self._notify_state_change()
        return chosen

    def select_next_pending(self) -> Utterance | None:
        """Select the next pending utterance after current selection (wrapping around)."""
        with self._lock:
            project, _ = self._require_project_idle()
            utterances = project.utterances
            if not utterances:
                return None

            current_idx = -1
            if self._selected_utterance_id is not None:
                current_idx = next(
                    (
                        idx
                        for idx, item in enumerate(utterances)
                        if item.id == self._selected_utterance_id
                    ),
                    -1,
                )

            ordered_indices = [
                *range(current_idx + 1, len(utterances)),
                *range(0, max(current_idx + 1, 0)),
            ]
            chosen: Utterance | None = None
            for idx in ordered_indices:
                candidate = utterances[idx]
                if candidate.status == UtteranceStatus.PENDING:
                    chosen = candidate
                    self._selected_utterance_id = candidate.id
                    break
        if chosen is not None:
            self._notify_state_change()
        return chosen

    def start_recording(self) -> str:
        """Start capturing audio for the currently selected utterance."""
        with self._lock:
            if self._is_recording:
                raise ValidationError("Recording is already in progress")
            project, _, utterance = self._require_selected_idle()
            self._is_busy = True
            audio_spec = project.audio_spec
            target_id = utterance.id
        self._notify_state_change()

        try:
            self._audio_device.start_recording(audio_spec)
        except Exception:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()
            raise

        with self._lock:
            self._is_recording = True
            self._recording_utterance_id = target_id
            self._is_busy = False
        self._notify_state_change()

        self._emit_log(f"Recording started for [{target_id}]...")
        return target_id

    def stop_recording(self) -> RecordingOutcome:
        """Stop capturing, validate PCM audio, atomically save WAV, and update project.json."""
        with self._lock:
            if not self._is_recording or self._recording_utterance_id is None:
                raise ValidationError("Recording is not in progress")
            if self._is_busy:
                raise ValidationError("Another operation is already in progress")
            if self._project is None or self._project_dir is None:
                raise ValidationError("No project is currently loaded")
            project = self._project
            project_dir = self._project_dir
            utterance_id = self._recording_utterance_id
            self._is_busy = True
        self._notify_state_change()

        try:
            buffer = self._audio_device.stop_recording()
            metadata = validate_audio_buffer(buffer, expected_spec=project.audio_spec)
            relpath = expected_audio_relpath(utterance_id)
            self._wav_repo.write_wav_atomic(
                project_dir,
                relpath,
                buffer,
                expected_spec=project.audio_spec,
            )
            with self._lock:
                outcome = commit_recording(project, utterance_id, metadata, self._clock)
            self._script_repo.save_project(project_dir, project)
            self._emit_log(
                f"Saved [{outcome.utterance_id}] ({outcome.duration_sec:.2f}s, "
                f"retakes={outcome.retake_count})"
            )
            return outcome
        finally:
            with self._lock:
                self._is_recording = False
                self._recording_utterance_id = None
                self._is_busy = False
            self._notify_state_change()

    def cancel_recording_if_active(self) -> None:
        """Stop any active recording stream cleanly without persisting (for shutdown cleanup)."""
        with self._lock:
            if not self._is_recording or self._is_busy:
                return
            self._is_busy = True
        try:
            self._audio_device.stop_recording()
        except SeimonError:
            pass
        finally:
            with self._lock:
                self._is_recording = False
                self._recording_utterance_id = None
                self._is_busy = False
            self._notify_state_change()

    def play_selected(self) -> None:
        """Play back the existing WAV recording for the selected utterance."""
        with self._lock:
            project, project_dir, utterance = self._require_selected_idle()
            if utterance.audio_relpath is None:
                raise ValidationError(f"Utterance '{utterance.id}' has no recording to play")
            audio_relpath = utterance.audio_relpath
            audio_spec = project.audio_spec
            utterance_id = utterance.id
            self._is_playing = True
        self._notify_state_change()

        try:
            buffer, _ = self._wav_repo.read_wav(
                project_dir,
                audio_relpath,
                expected_spec=audio_spec,
            )
            self._emit_log(f"Playing [{utterance_id}]...")
            self._audio_device.play(buffer)
        finally:
            with self._lock:
                self._is_playing = False
            self._notify_state_change()

    def skip_selected(self) -> RecordingOutcome:
        """Mark the selected utterance as skipped and persist project.json."""
        with self._lock:
            project, project_dir, utterance = self._require_selected_idle()
            utterance_id = utterance.id
            self._is_busy = True
        self._notify_state_change()

        try:
            with self._lock:
                outcome = mark_skipped(project, utterance_id, self._clock)
            self._script_repo.save_project(project_dir, project)
            self._emit_log(f"Skipped [{utterance_id}]")
            return outcome
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def discard_selected(self) -> RecordingOutcome:
        """Reset the selected utterance to pending, save project.json, and remove old WAV."""
        with self._lock:
            project, project_dir, utterance = self._require_selected_idle()
            utterance_id = utterance.id
            old_relpath = utterance.audio_relpath
            self._is_busy = True
        self._notify_state_change()

        try:
            with self._lock:
                outcome = discard_recording(project, utterance_id, self._clock)
            self._script_repo.save_project(project_dir, project)
            if old_relpath is not None:
                self._wav_repo.delete_wav(project_dir, old_relpath)
            self._emit_log(f"Discarded recording for [{utterance_id}]")
            return outcome
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def export_bundle(
        self,
        out_dir: str | Path,
        *,
        eval_ratio: float = DEFAULT_EVAL_RATIO,
        seed: int = DEFAULT_SEED,
        base_model: str = DEFAULT_BASE_MODEL,
        drive_root: str = DEFAULT_DRIVE_ROOT,
    ) -> ExportResult:
        """Export recorded utterances and Colab notebook into <out_dir>/whisper_lora/."""
        with self._lock:
            project, project_dir = self._require_project_idle()
            self._is_busy = True
        self._notify_state_change()

        try:
            options = ExportOptions(
                base_model=base_model,
                language=project.language,
                eval_ratio=eval_ratio,
                seed=seed,
                drive_root=drive_root,
            )
            plan = build_export_plan(project, options)
            result = self._export_repo.export_bundle(
                project_dir,
                Path(out_dir),
                plan,
                expected_spec=project.audio_spec,
            )
            self._emit_log(
                f"Exported whisper_lora to {result.bundle_root} "
                f"(total={result.total_count}, train={result.train_count}, "
                f"validation={result.validation_count})"
            )
            return result
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def run_training(
        self,
        *,
        dataset_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        base_model: str | None = None,
        epochs: int | None = None,
        learning_rate: float | None = None,
        auto_tune: bool = False,
        preset: str | None = None,
        export_gguf: bool = False,
        export_ggml: bool = False,
        ggml_dtype: str = DEFAULT_GGML_DTYPE,
        on_progress: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Prepare dataset/config and execute local Whisper LoRA training."""
        with self._lock:
            project, project_dir = self._require_project_idle()
            runner = self._train_runner
            backend = self._trainer_backend
            converter = self._converter_backend
            self._is_busy = True
        self._notify_state_change()

        def _forward_progress(message: str) -> None:
            self._emit_log(message)
            if on_progress is not None:
                on_progress(message)

        try:
            if runner is not None:
                runner_kwargs = dict(kwargs)
                if epochs is not None:
                    runner_kwargs["epochs"] = epochs
                if base_model is not None:
                    runner_kwargs["base_model"] = base_model
                if learning_rate is not None:
                    runner_kwargs["learning_rate"] = learning_rate
                if dataset_dir is not None:
                    runner_kwargs["dataset_dir"] = dataset_dir
                if config_path is not None:
                    runner_kwargs["config_path"] = config_path
                if auto_tune:
                    runner_kwargs["auto_tune"] = auto_tune
                if preset is not None:
                    runner_kwargs["preset"] = preset
                if export_gguf:
                    runner_kwargs["export_gguf"] = export_gguf
                    runner_kwargs["ggml_dtype"] = ggml_dtype
                if export_ggml:
                    runner_kwargs["export_ggml"] = export_ggml
                    runner_kwargs["ggml_dtype"] = ggml_dtype
                result = runner(
                    project_dir=project_dir,
                    project=project,
                    on_progress=_forward_progress,
                    **runner_kwargs,
                )
                with self._lock:
                    self._last_training_result = result
                return result

            plan = prepare_training_plan(
                project_dir,
                project,
                dataset_dir=Path(dataset_dir) if dataset_dir is not None else None,
                config_path=Path(config_path) if config_path is not None else None,
                base_model=base_model,
                num_train_epochs=epochs,
                learning_rate=learning_rate,
                auto_tune=auto_tune,
                preset=preset,
                pre_prepare_check=backend.check_available,
            )
            tr = plan.config.training
            _, total_steps = estimate_training_steps(plan.train_count, tr)
            eff_batch = tr.per_device_train_batch_size * tr.gradient_accumulation_steps
            _forward_progress(
                f"Prepared training plan (model={plan.config.base_model}, "
                f"train={plan.train_count}, validation={plan.validation_count}, "
                f"epochs={tr.num_train_epochs}, lr={tr.learning_rate:g}, "
                f"batch={eff_batch}, warmup={tr.warmup_steps}/{total_steps})"
            )
            result = backend.run(plan, progress_cb=_forward_progress)
            if export_gguf:
                _, default_gguf_out = resolve_conversion_paths(
                    project_dir,
                    Path(result.merged_model_dir),
                    None,
                    output_format="gguf",
                )
                conv_plan = build_conversion_plan(
                    result.merged_model_dir,
                    str(default_gguf_out),
                    dtype=ggml_dtype,
                    output_format="gguf",
                )
                conv_result = converter.convert(conv_plan, progress_cb=_forward_progress)
                result = replace(result, gguf_model_path=conv_result.output_path)
                with self._lock:
                    self._last_conversion_result = conv_result

            if export_ggml:
                _, default_ggml_out = resolve_conversion_paths(
                    project_dir,
                    Path(result.merged_model_dir),
                    None,
                    output_format="ggml",
                )
                conv_plan = build_conversion_plan(
                    result.merged_model_dir,
                    str(default_ggml_out),
                    dtype=ggml_dtype,
                    output_format="ggml",
                )
                conv_result = converter.convert(conv_plan, progress_cb=_forward_progress)
                result = replace(result, ggml_model_path=conv_result.output_path)
                with self._lock:
                    self._last_conversion_result = conv_result

            with self._lock:
                self._last_training_plan = plan
                self._last_training_result = result
            finish_msg = (
                f"Training finished (steps={result.global_step}, "
                f"loss={result.train_loss:.4f}, merged={result.merged_model_dir}"
            )
            if getattr(result, "gguf_model_path", None) is not None:
                finish_msg += f", gguf={result.gguf_model_path}"
            if result.ggml_model_path is not None:
                finish_msg += f", ggml={result.ggml_model_path}"
            finish_msg += ")"
            _forward_progress(finish_msg)
            return result
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def run_conversion(
        self,
        *,
        model_dir: str | Path | None = None,
        out_path: str | Path | None = None,
        dtype: str = DEFAULT_GGML_DTYPE,
        output_format: str = DEFAULT_CONVERSION_FORMAT,
        on_progress: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Convert an HF Whisper model directory to GGUF (.gguf) or GGML (.bin)."""
        with self._lock:
            self._guard_idle()
            project_dir = self._project_dir
            runner = self._convert_runner
            converter = self._converter_backend
            self._is_busy = True
        self._notify_state_change()

        def _forward_progress(message: str) -> None:
            self._emit_log(message)
            if on_progress is not None:
                on_progress(message)

        try:
            if runner is not None:
                runner_kwargs = dict(kwargs)
                if model_dir is not None:
                    runner_kwargs["model_dir"] = model_dir
                if out_path is not None:
                    runner_kwargs["out_path"] = out_path
                runner_kwargs["dtype"] = dtype
                runner_kwargs["output_format"] = output_format
                result = runner(
                    project_dir=project_dir,
                    on_progress=_forward_progress,
                    **runner_kwargs,
                )
                with self._lock:
                    self._last_conversion_result = result
                return result

            model_arg = Path(model_dir) if model_dir is not None else None
            out_arg = Path(out_path) if out_path is not None else None
            resolved_model, resolved_out = resolve_conversion_paths(
                project_dir,
                model_arg,
                out_arg,
                output_format=output_format,
            )
            plan = build_conversion_plan(
                str(resolved_model),
                str(resolved_out),
                dtype=dtype,
                output_format=output_format,
            )
            converter.check_available()
            result = converter.convert(plan, progress_cb=_forward_progress)
            with self._lock:
                self._last_conversion_result = result
            return result
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def run_evaluation(
        self,
        *,
        model: str | Path | None = None,
        compare_base: str | None = None,
        dataset_dir: str | Path | None = None,
        out_path: str | Path | None = None,
        on_progress: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Evaluate transcription CER against validation split and save eval_report.json."""
        with self._lock:
            project, project_dir = self._require_project_idle()
            runner = self._eval_runner
            backend = self._transcriber_backend
            self._is_busy = True
        self._notify_state_change()

        def _forward_progress(message: str) -> None:
            self._emit_log(message)
            if on_progress is not None:
                on_progress(message)

        try:
            if runner is not None:
                runner_kwargs = dict(kwargs)
                if model is not None:
                    runner_kwargs["model"] = model
                if compare_base is not None:
                    runner_kwargs["compare_base"] = compare_base
                if dataset_dir is not None:
                    runner_kwargs["dataset_dir"] = dataset_dir
                if out_path is not None:
                    runner_kwargs["out_path"] = out_path
                result = runner(
                    project_dir=project_dir,
                    project=project,
                    on_progress=_forward_progress,
                    **runner_kwargs,
                )
                with self._lock:
                    self._last_eval_result = result
                return result

            model_arg = str(model) if model is not None else DEFAULT_EVAL_MODEL_RELPATH
            result = evaluate_project(
                project_dir,
                project,
                model_path_or_id=model_arg,
                transcriber=backend,
                clock=self._clock,
                compare_base=compare_base,
                dataset_dir=Path(dataset_dir) if dataset_dir is not None else None,
                out_path=Path(out_path) if out_path is not None else None,
                progress_cb=_forward_progress,
            )
            with self._lock:
                self._last_eval_result = result
            summary = result.report.target_summary
            msg = (
                f"Evaluation finished (samples={summary.sample_count}, "
                f"corpus_cer={summary.corpus_cer:.4f}, mean_cer={summary.mean_cer:.4f})"
            )
            if result.report.cer_delta is not None:
                msg += f", cer_delta={result.report.cer_delta:+.4f}"
            msg += f", report={result.report_path}"
            _forward_progress(msg)
            return result
        finally:
            with self._lock:
                self._is_busy = False
            self._notify_state_change()

    def build_ai_consultation_report(self) -> str:
        """Build a plain-language diagnostic report that users can paste directly to an AI."""
        with self._lock:
            project = self._project
            last_plan = self._last_training_plan
            last_train = self._last_training_result
            last_eval = self._last_eval_result
            logs = list(self._recent_logs[-30:])

        lines = [
            "# seimon 状態・結果レポート（AI 相談用）",
            "",
            "以下の結果をもとに、①学習の効果が出ているか、②次にやるべきこと、",
            "③エラーが出ている場合は原因と対処法を、専門用語をかみ砕いて教えてください。",
            "",
            "## 1. プロジェクト・録音状況",
        ]

        if project is None:
            lines.append("- プロジェクト: 未読み込み")
        else:
            summary = summarize_project(project)
            lines.extend(
                [
                    f"- プロジェクト名: {project.project_name} (言語: {project.language})",
                    f"- 発話数: 合計 {summary.total} 件 / 録音済 {summary.recorded} 件 / "
                    f"未録音 {summary.pending} 件 / スキップ {summary.skipped} 件",
                    f"- 合計録音時間: {summary.total_duration_sec:.1f} 秒",
                ]
            )

        lines.extend(["", "## 2. 学習の結果"])
        if last_plan is None and last_train is None:
            lines.append("- このセッションでのローカル学習結果: まだ実行されていません")
        else:
            if last_plan is not None:
                tr = last_plan.config.training
                eff_batch = tr.per_device_train_batch_size * tr.gradient_accumulation_steps
                lines.append(
                    f"- 設定: モデル={last_plan.config.base_model}, "
                    f"学習={last_plan.train_count} 件 / 検証={last_plan.validation_count} 件, "
                    f"エポック={tr.num_train_epochs}, 学習率={tr.learning_rate:g}, "
                    f"実効バッチ={eff_batch}, ウォームアップ={tr.warmup_steps}"
                )
            if last_train is not None and hasattr(last_train, "global_step"):
                lines.append(
                    f"- 学習完了: ステップ数={last_train.global_step}, "
                    f"最終損失(loss)={last_train.train_loss:.4f}, "
                    f"bf16={last_train.used_bf16}, fp16={last_train.used_fp16}"
                )
            elif last_train is not None:
                lines.append(f"- 学習結果: {last_train}")

        lines.extend(["", "## 3. 評価（文字起こし精度）の結果"])
        if last_eval is None or not hasattr(last_eval, "report"):
            lines.append("- このセッションでの評価結果: まだ実行されていません")
        else:
            report = last_eval.report
            target = report.target_summary
            target_acc = max(0.0, (1.0 - target.corpus_cer) * 100.0)
            lines.append(
                f"- 評価対象 [{target.model_id}] ({target.sample_count} 件): "
                f"文字の正確さ {target_acc:.1f}% (CER={target.corpus_cer:.4f})"
            )
            if report.base_summary is not None and report.cer_delta is not None:
                base = report.base_summary
                base_acc = max(0.0, (1.0 - base.corpus_cer) * 100.0)
                diff_pct = -report.cer_delta * 100.0
                lines.append(
                    f"- 元モデル [{base.model_id}]: "
                    f"文字の正確さ {base_acc:.1f}% (CER={base.corpus_cer:.4f}) / "
                    f"変化 {diff_pct:+.1f}% (CER差分={report.cer_delta:+.4f})"
                )
            lines.append("- サンプル比較:")
            for sample in report.samples[:20]:
                sample_line = (
                    f"  * [{sample.utterance_id}] 正解:「{sample.reference}」"
                    f" / 学習後:「{sample.hypothesis}」(CER={sample.cer:.4f})"
                )
                if sample.base_hypothesis is not None and sample.base_cer is not None:
                    sample_line += (
                        f" / 元モデル:「{sample.base_hypothesis}」(CER={sample.base_cer:.4f})"
                    )
                lines.append(sample_line)

        lines.extend(["", "## 4. 直近の実行ログ・エラー"])
        if not logs:
            lines.append("- ログはまだありません")
        else:
            lines.extend(logs)

        return "\n".join(lines) + "\n"
