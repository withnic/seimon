"""Infra layer for train_config loading, local dataset prep, and Hugging Face LoRA training."""

import csv
import io
import json
import os
import shutil
import tempfile
import uuid
import wave
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from seimon.features.export.model import ExportOptions
from seimon.features.export.service import build_export_plan
from seimon.features.recording.model import (
    MAX_RECORDING_DURATION_SEC,
    AudioBuffer,
    WavMetadata,
)
from seimon.features.recording.repository import WavRepository
from seimon.features.recording.service import validate_audio_buffer, validate_wav_metadata
from seimon.features.script.model import AudioSpec, Project
from seimon.features.training.model import (
    DEFAULT_DATASET_RELPATH,
    DatasetRowSummary,
    TrainConfig,
    TrainingPlan,
    TrainingResult,
)
from seimon.features.training.service import (
    apply_train_config_overrides,
    build_training_plan,
    estimate_training_steps,
    get_preset_hyperparams,
    normalize_whisper_language,
    parse_train_config_dict,
    resolve_precision_flags,
)
from seimon.shared.errors import (
    SecurityBoundaryError,
    SeimonError,
    TrainingRuntimeError,
    ValidationError,
)
from seimon.shared.path_guard import (
    ensure_within_root,
    is_link_or_junction,
    reject_links_under,
    reject_nul_bytes,
    resolve_guarded_child,
    resolve_within_root,
)

ProgressCallback = Callable[[str], None]

_MAX_CONFIG_BYTES = 1 * 1024 * 1024  # 1 MiB
_MAX_METADATA_CSV_BYTES = 10 * 1024 * 1024  # 10 MiB
_WAV_HEADER_OVERHEAD_BYTES = 65536


class TrainerBackend(Protocol):
    """Protocol abstracting local Whisper LoRA training execution."""

    def check_available(self) -> None:
        """Verify that required ML runtime dependencies are importable."""
        ...

    def run(
        self,
        plan: TrainingPlan,
        progress_cb: ProgressCallback | None = None,
    ) -> TrainingResult:
        """Execute LoRA fine-tuning and save adapter + merged HF model."""
        ...


def _cleanup_tmp(tmp_path: Path | None) -> None:
    if tmp_path is not None:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(f"Non-standard JSON constant is not allowed: {token}")


def _read_bounded_utf8_text(path: Path, max_bytes: int, label: str) -> str:
    try:
        exists_as_file = path.exists() and path.is_file()
    except OSError as exc:
        raise ValidationError(f"Cannot access {label} '{path}': {exc}") from exc

    if not exists_as_file:
        raise ValidationError(f"{label} does not exist: {path}")

    try:
        with path.open("rb") as f:
            raw_bytes = f.read(max_bytes + 1)
    except OSError as exc:
        raise ValidationError(f"Failed to read {label} '{path}': {exc}") from exc

    if len(raw_bytes) > max_bytes:
        raise ValidationError(f"{label} '{path}' exceeds maximum allowed size ({max_bytes} bytes)")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{label} '{path}' is not valid UTF-8: {exc}") from exc

    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def _write_bytes_atomic(target: Path, payload: bytes) -> None:
    tmp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except SeimonError:
        _cleanup_tmp(tmp_path)
        raise
    except OSError as exc:
        _cleanup_tmp(tmp_path)
        raise ValidationError(f"Failed to write file '{target}': {exc}") from exc
    except BaseException:
        _cleanup_tmp(tmp_path)
        raise


def _write_text_atomic(target: Path, text: str) -> None:
    tmp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except SeimonError:
        _cleanup_tmp(tmp_path)
        raise
    except OSError as exc:
        _cleanup_tmp(tmp_path)
        raise ValidationError(f"Failed to write text file '{target}': {exc}") from exc
    except BaseException:
        _cleanup_tmp(tmp_path)
        raise


def _read_and_validate_wav_bytes(src_path: Path, expected_spec: AudioSpec | None) -> bytes:
    """Read a WAV file with size bound and validate its header and PCM frames in memory."""
    spec = expected_spec if expected_spec is not None else AudioSpec()
    max_pcm_bytes = int(
        MAX_RECORDING_DURATION_SEC * spec.sample_rate * spec.channels * spec.sample_width_bytes
    )
    max_bytes = max_pcm_bytes + _WAV_HEADER_OVERHEAD_BYTES

    try:
        with src_path.open("rb") as f:
            raw_bytes = f.read(max_bytes + 1)
    except OSError as exc:
        raise ValidationError(f"Failed to read source WAV '{src_path}': {exc}") from exc

    if len(raw_bytes) > max_bytes:
        raise ValidationError(
            f"Source WAV '{src_path}' exceeds maximum allowed size ({max_bytes} bytes)"
        )

    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            if wf.getcomptype() != "NONE":
                raise ValidationError(
                    f"Unsupported compressed WAV format '{wf.getcomptype()}' in '{src_path}'"
                )
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            sample_width_bytes = wf.getsampwidth()
            frame_count = wf.getnframes()
            duration_sec = round(frame_count / sample_rate, 6) if sample_rate > 0 else 0.0
            metadata = WavMetadata(
                sample_rate=sample_rate,
                channels=channels,
                sample_width_bytes=sample_width_bytes,
                frame_count=frame_count,
                duration_sec=duration_sec,
            )
            validate_wav_metadata(metadata, expected_spec=expected_spec)
            pcm_bytes = wf.readframes(frame_count)
    except SeimonError:
        raise
    except (OSError, wave.Error, EOFError) as exc:
        raise ValidationError(f"Invalid WAV file '{src_path}': {exc}") from exc

    buffer = AudioBuffer(
        pcm_bytes=pcm_bytes,
        sample_rate=metadata.sample_rate,
        channels=metadata.channels,
        sample_width_bytes=metadata.sample_width_bytes,
    )
    validate_audio_buffer(buffer, expected_spec=expected_spec)
    return raw_bytes


def _read_wav_as_float32(
    wav_path: Path,
    expected_spec: AudioSpec | None = None,
) -> tuple[np.ndarray, int]:
    """Validate and decode a 16-bit PCM WAV file into normalized float32 mono samples."""
    raw_bytes = _read_and_validate_wav_bytes(wav_path, expected_spec)
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            pcm_bytes = wf.readframes(wf.getnframes())
    except (OSError, wave.Error, EOFError) as exc:
        raise ValidationError(f"Invalid WAV file '{wav_path}': {exc}") from exc
    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    return samples, sample_rate


def _replace_dir_safely(staging_dir: Path, target_dir: Path) -> None:
    """Atomically replace target_dir with staging_dir without leaving stale files."""
    if is_link_or_junction(target_dir):
        raise SecurityBoundaryError(
            f"Symlink or junction is not allowed at output path: {target_dir}"
        )

    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            if not target_dir.is_dir():
                raise ValidationError(f"Output path exists and is not a directory: {target_dir}")
            backup_dir = target_dir.parent / f".{target_dir.name}.old.{uuid.uuid4().hex[:8]}"
            target_dir.rename(backup_dir)

        try:
            staging_dir.rename(target_dir)
        except OSError:
            if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                try:
                    backup_dir.rename(target_dir)
                except OSError:
                    pass
            raise

        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(f"Failed to replace output directory '{target_dir}': {exc}") from exc


def _resolve_config_within_project(project_dir: Path, config_path: Path) -> Path:
    reject_nul_bytes(project_dir)
    reject_nul_bytes(config_path)

    if ".." in config_path.parts:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed: {config_path}")

    try:
        root_resolved = project_dir.resolve()

        if config_path.is_absolute():
            resolved = ensure_within_root(project_dir, config_path)
            rel_lexical = resolved.relative_to(root_resolved)
            reject_links_under(root_resolved, root_resolved / rel_lexical, str(config_path))
            if config_path.is_relative_to(project_dir):
                reject_links_under(
                    root_resolved,
                    root_resolved / config_path.relative_to(project_dir),
                    str(config_path),
                )
            elif config_path.is_relative_to(root_resolved):
                reject_links_under(root_resolved, config_path, str(config_path))
            return resolved

        candidate_in_project = project_dir / config_path
        has_in_project = candidate_in_project.exists() or candidate_in_project.is_symlink()
        has_in_cwd = config_path.exists() or config_path.is_symlink()

        if has_in_project or not has_in_cwd:
            return resolve_guarded_child(project_dir, config_path.as_posix())

        resolved = ensure_within_root(project_dir, config_path)
        rel_lexical = resolved.relative_to(root_resolved)
        reject_links_under(root_resolved, root_resolved / rel_lexical, str(config_path))
        return resolved
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(f"Cannot inspect config path '{config_path}': {exc}") from exc


def load_train_config(project_dir: Path, config_path: Path) -> TrainConfig:
    """Load and validate train_config.json located within project_dir."""
    guarded_path = _resolve_config_within_project(project_dir, config_path)
    raw_text = _read_bounded_utf8_text(guarded_path, _MAX_CONFIG_BYTES, "train_config.json")

    try:
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except SeimonError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ValidationError(f"Invalid JSON in '{guarded_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValidationError(f"JSON root in '{guarded_path}' must be an object")

    return parse_train_config_dict(data)


def prepare_local_dataset(
    project_dir: Path,
    project: Project,
    config: TrainConfig,
    *,
    pre_write_check: Callable[[], None] | None = None,
) -> tuple[Path, tuple[DatasetRowSummary, ...]]:
    """Prepare <project_dir>/outputs/dataset/ from recorded utterances."""
    reject_nul_bytes(project_dir)

    export_options = ExportOptions(
        base_model=config.base_model,
        language=config.language,
        eval_ratio=config.training.eval_ratio,
        seed=config.training.seed,
        task=config.task,
        lora_r=config.lora.r,
        lora_alpha=config.lora.lora_alpha,
        lora_dropout=config.lora.lora_dropout,
        lora_target_modules=config.lora.target_modules,
        learning_rate=config.training.learning_rate,
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        warmup_steps=config.training.warmup_steps,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        gradient_checkpointing=config.training.gradient_checkpointing,
    )
    export_plan = build_export_plan(project, export_options)
    if pre_write_check is not None:
        pre_write_check()

    wav_repo = WavRepository()
    for entry in export_plan.entries:
        wav_repo.read_wav_metadata(
            project_dir,
            entry.src_relpath,
            expected_spec=project.audio_spec,
        )

    try:
        resolve_guarded_child(project_dir, "outputs")
        dataset_dir = resolve_guarded_child(project_dir, DEFAULT_DATASET_RELPATH)
        audio_out_dir = resolve_guarded_child(project_dir, f"{DEFAULT_DATASET_RELPATH}/audio")
        audio_out_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = resolve_guarded_child(
            project_dir, f"{DEFAULT_DATASET_RELPATH}/metadata.csv"
        )
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(
            f"Cannot prepare local dataset directory under '{project_dir}': {exc}"
        ) from exc

    expected_wav_names = {f"{entry.utterance_id}.wav" for entry in export_plan.entries}
    rows: list[DatasetRowSummary] = []

    for entry in export_plan.entries:
        rel_wav = f"{DEFAULT_DATASET_RELPATH}/audio/{entry.utterance_id}.wav"
        try:
            src_path = wav_repo.resolve_audio_path(project_dir, entry.src_relpath)
            target_wav = resolve_guarded_child(project_dir, rel_wav)
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot inspect local dataset WAV path for '{entry.utterance_id}': {exc}"
            ) from exc

        raw_bytes = _read_and_validate_wav_bytes(src_path, project.audio_spec)
        _write_bytes_atomic(target_wav, raw_bytes)
        rows.append(
            DatasetRowSummary(
                file_name=entry.export_file_name,
                transcription=entry.transcription,
                split=entry.split.value,
            )
        )

    _write_text_atomic(metadata_path, export_plan.metadata_csv)

    try:
        for item in sorted(audio_out_dir.iterdir(), key=lambda p: p.name):
            if is_link_or_junction(item):
                raise SecurityBoundaryError(
                    f"Symlink or junction is not allowed in dataset audio directory: {item.name}"
                )
            resolve_within_root(audio_out_dir, item.name)
            if (
                item.is_file()
                and item.suffix.lower() == ".wav"
                and item.name not in expected_wav_names
            ):
                item.unlink()
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(
            f"Failed to clean stale WAV files in '{audio_out_dir}': {exc}"
        ) from exc

    return dataset_dir, tuple(rows)


def load_dataset_rows(
    dataset_dir: Path,
    *,
    expected_spec: AudioSpec | None = None,
) -> tuple[DatasetRowSummary, ...]:
    """Read and validate dataset/metadata.csv and referenced WAV files under dataset_dir."""
    reject_nul_bytes(dataset_dir)
    if ".." in dataset_dir.parts:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed: {dataset_dir}")

    try:
        is_dir = dataset_dir.exists() and dataset_dir.is_dir()
    except OSError as exc:
        raise ValidationError(f"Cannot inspect dataset directory '{dataset_dir}': {exc}") from exc

    if not is_dir:
        raise ValidationError(f"Dataset directory does not exist: {dataset_dir}")

    metadata_path = resolve_guarded_child(dataset_dir, "metadata.csv")
    raw_csv = _read_bounded_utf8_text(metadata_path, _MAX_METADATA_CSV_BYTES, "metadata.csv")

    rows: list[DatasetRowSummary] = []
    try:
        reader = csv.DictReader(raw_csv.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
        fieldnames = reader.fieldnames or []
        required = {"file_name", "transcription", "split"}
        if not required.issubset(set(fieldnames)):
            missing = ", ".join(sorted(required - set(fieldnames)))
            raise ValidationError(f"metadata.csv is missing required columns: {missing}")

        for line_no, record in enumerate(reader, start=2):
            if None in record:
                raise ValidationError(f"Malformed CSV row at line {line_no} in metadata.csv")
            file_name = record.get("file_name")
            transcription = record.get("transcription")
            split = record.get("split")
            if not isinstance(file_name, str) or not isinstance(transcription, str):
                raise ValidationError(f"Invalid metadata.csv row at line {line_no}")
            if not isinstance(split, str):
                raise ValidationError(f"Missing 'split' column value at line {line_no}")
            rows.append(
                DatasetRowSummary(
                    file_name=file_name,
                    transcription=transcription,
                    split=split,
                )
            )
    except SeimonError:
        raise
    except csv.Error as exc:
        raise ValidationError(f"Failed to parse metadata.csv in '{dataset_dir}': {exc}") from exc

    wav_repo = WavRepository()
    for row in rows:
        resolve_guarded_child(dataset_dir, row.file_name)
        wav_repo.read_wav_metadata(dataset_dir, row.file_name, expected_spec=expected_spec)

    return tuple(rows)


def prepare_training_plan(
    project_dir: Path,
    project: Project,
    *,
    dataset_dir: Path | None = None,
    config_path: Path | None = None,
    base_model: str | None = None,
    num_train_epochs: int | None = None,
    learning_rate: float | None = None,
    auto_tune: bool = False,
    preset: str | None = None,
    pre_prepare_check: Callable[[], None] | None = None,
) -> TrainingPlan:
    """Resolve config, prepare or inspect dataset, and build a validated TrainingPlan."""
    reject_nul_bytes(project_dir)

    if config_path is not None:
        config = load_train_config(project_dir, config_path)
    else:
        config = TrainConfig(language=normalize_whisper_language(project.language))

    effective_config = apply_train_config_overrides(
        config,
        base_model=base_model,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
    )

    if dataset_dir is not None:
        rows = load_dataset_rows(dataset_dir, expected_spec=project.audio_spec)
        if pre_prepare_check is not None:
            pre_prepare_check()
        try:
            resolved_dataset_dir = dataset_dir.resolve()
        except OSError as exc:
            raise ValidationError(
                f"Cannot resolve dataset directory '{dataset_dir}': {exc}"
            ) from exc
    else:
        resolved_dataset_dir, rows = prepare_local_dataset(
            project_dir,
            project,
            effective_config,
            pre_write_check=pre_prepare_check,
        )

    effective_preset = preset if preset is not None else ("auto" if auto_tune else "manual")
    if effective_preset != "manual" and config_path is None:
        train_rows_count = sum(1 for row in rows if row.split == "train")
        if train_rows_count >= 1:
            tuned_training = get_preset_hyperparams(
                effective_preset,
                train_rows_count,
                base=effective_config.training,
            )
            tuned_config = apply_train_config_overrides(
                replace(effective_config, training=tuned_training),
                num_train_epochs=num_train_epochs,
                learning_rate=learning_rate,
            )
            _, total_steps = estimate_training_steps(train_rows_count, tuned_config.training)
            clipped_warmup = (
                0
                if total_steps <= 2
                else min(tuned_config.training.warmup_steps, max(1, total_steps // 5))
            )
            effective_config = replace(
                tuned_config,
                training=replace(tuned_config.training, warmup_steps=clipped_warmup),
            )

    try:
        resolved_project_dir = project_dir.resolve()
    except OSError as exc:
        raise ValidationError(f"Cannot resolve project directory '{project_dir}': {exc}") from exc

    return build_training_plan(
        config=effective_config,
        project_dir=str(resolved_project_dir),
        dataset_dir=str(resolved_dataset_dir),
        dataset_rows=rows,
    )


def _import_ml_dependencies() -> tuple[Any, Any, Any, Any]:
    """Lazily import ML libraries so lightweight environments work without GPU/torch."""
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    try:
        import datasets
        import peft
        import torch
        import transformers
    except ImportError as exc:
        raise TrainingRuntimeError(
            "Local Whisper LoRA training requires ML dependencies "
            "(torch, transformers, peft, datasets, accelerate, soundfile). "
            f"Install them with 'uv sync --extra train'. ({exc})"
        ) from exc
    return torch, transformers, peft, datasets


class HuggingFaceWhisperLoRATrainer:
    """TrainerBackend implementation using Hugging Face Transformers + PEFT LoRA."""

    def check_available(self) -> None:
        """Verify that ML dependencies are installed before preparing/running training."""
        _import_ml_dependencies()

    def run(
        self,
        plan: TrainingPlan,
        progress_cb: ProgressCallback | None = None,
    ) -> TrainingResult:
        """Execute Whisper LoRA training and save adapter + merged model."""
        torch, transformers, peft, datasets = _import_ml_dependencies()

        def _notify(message: str) -> None:
            if progress_cb is not None:
                progress_cb(message)

        project_dir = Path(plan.project_dir)
        dataset_dir = Path(plan.dataset_dir)
        reject_nul_bytes(project_dir)
        reject_nul_bytes(dataset_dir)

        if ".." in project_dir.parts or ".." in dataset_dir.parts:
            raise SecurityBoundaryError("Parent traversal ('..') is not allowed in training paths")

        resolve_guarded_child(dataset_dir, "metadata.csv")
        checkpoints_dir = resolve_guarded_child(project_dir, plan.checkpoints_relpath)
        adapter_dir = resolve_guarded_child(project_dir, plan.lora_adapter_relpath)
        merged_dir = resolve_guarded_child(project_dir, plan.merged_model_relpath)

        cfg = plan.config
        cuda_available = bool(torch.cuda.is_available())
        bf16_supported = bool(cuda_available and torch.cuda.is_bf16_supported())
        use_bf16, use_fp16 = resolve_precision_flags(
            cfg,
            cuda_available=cuda_available,
            bf16_supported=bf16_supported,
        )

        Dataset = datasets.Dataset
        LoraConfig = peft.LoraConfig
        get_peft_model = peft.get_peft_model
        Seq2SeqTrainer = transformers.Seq2SeqTrainer
        Seq2SeqTrainingArguments = transformers.Seq2SeqTrainingArguments
        TrainerCallback = transformers.TrainerCallback
        WhisperForConditionalGeneration = transformers.WhisperForConditionalGeneration
        WhisperProcessor = transformers.WhisperProcessor

        class _DataCollatorSpeechSeq2SeqWithPadding:
            def __init__(self, processor: Any, decoder_start_token_id: int | None) -> None:
                self.processor = processor
                self.decoder_start_token_id = decoder_start_token_id

            def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
                input_features = [{"input_features": f["input_features"]} for f in features]
                batch = self.processor.feature_extractor.pad(
                    input_features,
                    return_tensors="pt",
                )
                label_features = [{"input_ids": f["labels"]} for f in features]
                labels_batch = self.processor.tokenizer.pad(
                    label_features,
                    return_tensors="pt",
                )
                labels = labels_batch["input_ids"].masked_fill(
                    labels_batch.attention_mask.ne(1),
                    -100,
                )
                if (
                    self.decoder_start_token_id is not None
                    and labels.shape[1] > 0
                    and (labels[:, 0] == self.decoder_start_token_id).all().cpu().item()
                ):
                    labels = labels[:, 1:]
                batch["labels"] = labels
                return batch

        class _ProgressTrainerCallback(TrainerCallback):  # type: ignore[misc, valid-type]
            def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any):
                if logs:
                    parts = [
                        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in logs.items()
                    ]
                    _notify(f"step {state.global_step}: " + ", ".join(parts))

        adapter_staging: Path | None = None
        merged_staging: Path | None = None
        try:
            _notify(f"Loading dataset from {dataset_dir}...")
            expected_spec = AudioSpec()
            dataset_rows = load_dataset_rows(dataset_dir, expected_spec=expected_spec)
            train_records = [
                {"file_name": row.file_name, "transcription": row.transcription}
                for row in dataset_rows
                if row.split == "train"
            ]
            eval_records = [
                {"file_name": row.file_name, "transcription": row.transcription}
                for row in dataset_rows
                if row.split == "validation"
            ]

            if len(train_records) < 1 or len(eval_records) < 1:
                raise ValidationError(
                    f"Dataset must contain both train and validation rows "
                    f"(found train={len(train_records)}, validation={len(eval_records)})"
                )

            train_raw = Dataset.from_list(train_records)
            eval_raw = Dataset.from_list(eval_records)

            _notify(
                f"Loading Whisper model '{cfg.base_model}' "
                f"(language={cfg.language}, bf16={use_bf16}, fp16={use_fp16})..."
            )
            processor = WhisperProcessor.from_pretrained(
                cfg.base_model,
                language=cfg.language,
                task=cfg.task,
            )

            def prepare_sample(batch: dict[str, Any]) -> dict[str, Any]:
                wav_path = resolve_guarded_child(dataset_dir, batch["file_name"])
                audio_array, sample_rate = _read_wav_as_float32(wav_path, expected_spec)
                features = processor.feature_extractor(
                    audio_array,
                    sampling_rate=sample_rate,
                )
                batch["input_features"] = features.input_features[0]
                batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids
                return batch

            train_dataset = train_raw.map(prepare_sample, remove_columns=train_raw.column_names)
            eval_dataset = eval_raw.map(prepare_sample, remove_columns=eval_raw.column_names)

            model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model)
            model.generation_config.language = cfg.language
            model.generation_config.task = cfg.task
            model.generation_config.forced_decoder_ids = None
            model.config.use_cache = False
            decoder_start_token_id = model.config.decoder_start_token_id

            if cfg.training.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

            peft_config = LoraConfig(
                r=cfg.lora.r,
                lora_alpha=cfg.lora.lora_alpha,
                lora_dropout=cfg.lora.lora_dropout,
                target_modules=list(cfg.lora.target_modules),
                bias="none",
            )
            model = get_peft_model(model, peft_config)

            checkpoints_dir.mkdir(parents=True, exist_ok=True)
            adapter_dir.parent.mkdir(parents=True, exist_ok=True)
            merged_dir.parent.mkdir(parents=True, exist_ok=True)

            training_args_kwargs: dict[str, Any] = {
                "output_dir": str(checkpoints_dir),
                "learning_rate": cfg.training.learning_rate,
                "num_train_epochs": cfg.training.num_train_epochs,
                "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
                "per_device_eval_batch_size": cfg.training.per_device_eval_batch_size,
                "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
                "warmup_steps": cfg.training.warmup_steps,
                "bf16": use_bf16,
                "fp16": use_fp16,
                "gradient_checkpointing": cfg.training.gradient_checkpointing,
                "eval_strategy": "epoch",
                "save_strategy": "epoch",
                "logging_steps": min(10, max(1, len(train_dataset))),
                "remove_unused_columns": False,
                "seed": cfg.training.seed,
                "report_to": "none",
            }
            if cfg.training.gradient_checkpointing:
                training_args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

            training_args = Seq2SeqTrainingArguments(**training_args_kwargs)

            callbacks = [_ProgressTrainerCallback()] if progress_cb is not None else []
            trainer = Seq2SeqTrainer(
                args=training_args,
                model=model,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                data_collator=_DataCollatorSpeechSeq2SeqWithPadding(
                    processor,
                    decoder_start_token_id,
                ),
                processing_class=processor.feature_extractor,
                callbacks=callbacks,
            )

            _notify("Starting Whisper LoRA training...")
            train_output = trainer.train()

            _notify(f"Saving LoRA adapter to {adapter_dir}...")
            adapter_staging = Path(
                tempfile.mkdtemp(prefix=f".{adapter_dir.name}.staging.", dir=adapter_dir.parent)
            )
            model.save_pretrained(str(adapter_staging))
            _replace_dir_safely(adapter_staging, adapter_dir)
            adapter_staging = None

            _notify(f"Merging LoRA weights and saving model to {merged_dir}...")
            merged_model = model.merge_and_unload()
            merged_staging = Path(
                tempfile.mkdtemp(prefix=f".{merged_dir.name}.staging.", dir=merged_dir.parent)
            )
            merged_model.save_pretrained(str(merged_staging))
            processor.save_pretrained(str(merged_staging))
            _replace_dir_safely(merged_staging, merged_dir)
            merged_staging = None

            train_loss = float(getattr(train_output, "training_loss", 0.0))
            global_step = int(getattr(train_output, "global_step", 0))
            _notify(f"Training complete (global_step={global_step}, train_loss={train_loss:.4f}).")
            return TrainingResult(
                train_loss=train_loss,
                global_step=global_step,
                lora_adapter_dir=str(adapter_dir),
                merged_model_dir=str(merged_dir),
                used_bf16=use_bf16,
                used_fp16=use_fp16,
            )
        except SeimonError:
            raise
        except Exception as exc:
            raise TrainingRuntimeError(f"Whisper LoRA training failed: {exc}") from exc
        finally:
            for staging in (adapter_staging, merged_staging):
                if staging is not None and staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
