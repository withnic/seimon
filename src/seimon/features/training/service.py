"""Pure Core validation and planning logic for local Whisper LoRA training."""

import math
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from seimon.features.script.service import validate_language
from seimon.features.training.model import (
    DEFAULT_CHECKPOINTS_RELPATH,
    DEFAULT_LORA_ADAPTER_RELPATH,
    DEFAULT_MERGED_MODEL_RELPATH,
    MAX_BASE_MODEL_LENGTH,
    MIN_DATASET_ROWS,
    TRAIN_CONFIG_SCHEMA_VERSION,
    DatasetRowSummary,
    LoraSettings,
    TrainConfig,
    TrainingHyperparams,
    TrainingPlan,
)
from seimon.shared.errors import SecurityBoundaryError, ValidationError

_DISALLOWED_TEXT_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})
_BASE_MODEL_FORBIDDEN_CHARS = frozenset("\"'`;\\")
_DATASET_FILE_NAME_RE = re.compile(r"audio/[0-9]{3,}\.wav")
_ALLOWED_TASKS = frozenset({"transcribe", "translate"})
_ALLOWED_SPLITS = frozenset({"train", "validation"})


def _reject_control_chars(value: str, label: str) -> None:
    for ch in value:
        if ch == "\ufeff" or unicodedata.category(ch) in _DISALLOWED_TEXT_CATEGORIES:
            raise ValidationError(f"{label} must not contain control characters")


def _validate_int(value: Any, label: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{label} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValidationError(f"{label} must be >= {minimum}, got {value}")
    return value


def _validate_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{label} must be a boolean, got {value!r}")
    return value


def _validate_finite_float(
    value: Any,
    label: str,
    *,
    min_exclusive: float | None = None,
    min_inclusive: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{label} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValidationError(f"{label} must be finite, got {value!r}")
    if min_exclusive is not None and not (num > min_exclusive):
        raise ValidationError(f"{label} must be > {min_exclusive}, got {num}")
    if min_inclusive is not None and not (num >= min_inclusive):
        raise ValidationError(f"{label} must be >= {min_inclusive}, got {num}")
    if max_exclusive is not None and not (num < max_exclusive):
        raise ValidationError(f"{label} must be < {max_exclusive}, got {num}")
    return num


def normalize_whisper_language(raw: str) -> str:
    """Validate language code and normalize regional codes (e.g. 'ja-JP') to primary subtag."""
    validated = validate_language(raw)
    return re.split(r"[-_]", validated, maxsplit=1)[0].lower()


def validate_base_model(raw: str) -> str:
    """Validate Hugging Face model ID or local model identifier string."""
    if not isinstance(raw, str):
        raise ValidationError("base_model must be a string")
    _reject_control_chars(raw, "base_model")

    cleaned = raw.strip()
    if not cleaned:
        raise ValidationError("base_model must not be empty")
    if len(cleaned) > MAX_BASE_MODEL_LENGTH:
        raise ValidationError(
            f"base_model exceeds maximum length ({len(cleaned)} > {MAX_BASE_MODEL_LENGTH})"
        )
    if ".." in cleaned or any(ch in _BASE_MODEL_FORBIDDEN_CHARS for ch in cleaned):
        raise ValidationError(f"base_model contains invalid characters: {cleaned!r}")
    return cleaned


def validate_lora_settings(lora: LoraSettings) -> LoraSettings:
    """Validate LoRA parameters (rank, alpha, dropout, target_modules)."""
    if not isinstance(lora, LoraSettings):
        raise ValidationError("lora must be a LoraSettings instance")

    r = _validate_int(lora.r, "lora.r", minimum=1)
    lora_alpha = _validate_int(lora.lora_alpha, "lora.lora_alpha", minimum=1)
    lora_dropout = _validate_finite_float(
        lora.lora_dropout,
        "lora.lora_dropout",
        min_inclusive=0.0,
        max_exclusive=1.0,
    )

    if isinstance(lora.target_modules, (str, bytes)) or not isinstance(
        lora.target_modules, (tuple, list)
    ):
        raise ValidationError("lora.target_modules must be a non-empty sequence of strings")

    cleaned_modules: list[str] = []
    for mod in lora.target_modules:
        if not isinstance(mod, str):
            raise ValidationError("lora.target_modules entries must be strings")
        _reject_control_chars(mod, "lora.target_modules")
        mod_clean = mod.strip()
        if not mod_clean:
            raise ValidationError("lora.target_modules must not contain empty strings")
        cleaned_modules.append(mod_clean)

    if not cleaned_modules:
        raise ValidationError("lora.target_modules must not be empty")

    return LoraSettings(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=tuple(cleaned_modules),
    )


def validate_training_hyperparams(training: TrainingHyperparams) -> TrainingHyperparams:
    """Validate Seq2SeqTrainer hyperparameters and precision flags."""
    if not isinstance(training, TrainingHyperparams):
        raise ValidationError("training must be a TrainingHyperparams instance")

    learning_rate = _validate_finite_float(
        training.learning_rate,
        "training.learning_rate",
        min_exclusive=0.0,
    )
    num_train_epochs = _validate_int(
        training.num_train_epochs, "training.num_train_epochs", minimum=1
    )
    per_device_train_batch_size = _validate_int(
        training.per_device_train_batch_size,
        "training.per_device_train_batch_size",
        minimum=1,
    )
    per_device_eval_batch_size = _validate_int(
        training.per_device_eval_batch_size,
        "training.per_device_eval_batch_size",
        minimum=1,
    )
    gradient_accumulation_steps = _validate_int(
        training.gradient_accumulation_steps,
        "training.gradient_accumulation_steps",
        minimum=1,
    )
    warmup_steps = _validate_int(training.warmup_steps, "training.warmup_steps", minimum=0)
    fp16 = _validate_bool(training.fp16, "training.fp16")
    bf16 = _validate_bool(training.bf16, "training.bf16")
    gradient_checkpointing = _validate_bool(
        training.gradient_checkpointing,
        "training.gradient_checkpointing",
    )
    if fp16 and bf16:
        raise ValidationError("training.fp16 and training.bf16 cannot both be True")

    eval_ratio = _validate_finite_float(
        training.eval_ratio,
        "training.eval_ratio",
        min_exclusive=0.0,
        max_exclusive=0.5,
    )
    seed = _validate_int(training.seed, "training.seed")

    return TrainingHyperparams(
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=warmup_steps,
        fp16=fp16,
        bf16=bf16,
        gradient_checkpointing=gradient_checkpointing,
        eval_ratio=eval_ratio,
        seed=seed,
    )


def validate_train_config(config: TrainConfig) -> TrainConfig:
    """Validate and normalize a complete TrainConfig instance."""
    if not isinstance(config, TrainConfig):
        raise ValidationError("config must be a TrainConfig instance")

    version = _validate_int(config.version, "version", minimum=1)
    if version != TRAIN_CONFIG_SCHEMA_VERSION:
        raise ValidationError(
            f"Unsupported train_config version: {version} (expected {TRAIN_CONFIG_SCHEMA_VERSION})"
        )

    base_model = validate_base_model(config.base_model)
    language = normalize_whisper_language(config.language)

    if not isinstance(config.task, str) or config.task not in _ALLOWED_TASKS:
        raise ValidationError(f"task must be 'transcribe' or 'translate', got {config.task!r}")

    lora = validate_lora_settings(config.lora)
    training = validate_training_hyperparams(config.training)

    return TrainConfig(
        version=version,
        base_model=base_model,
        language=language,
        task=config.task,
        lora=lora,
        training=training,
    )


def parse_train_config_dict(data: dict[str, Any]) -> TrainConfig:
    """Parse a train_config.json dictionary into a validated TrainConfig."""
    if not isinstance(data, dict):
        raise ValidationError("train_config root must be a JSON object")

    defaults = TrainConfig()
    if "version" not in data:
        raise ValidationError("train_config is missing required field 'version'")

    lora_raw = data.get("lora", {})
    if not isinstance(lora_raw, dict):
        raise ValidationError("train_config 'lora' must be an object")

    training_raw = data.get("training", {})
    if not isinstance(training_raw, dict):
        raise ValidationError("train_config 'training' must be an object")

    target_modules_raw = lora_raw.get("target_modules", defaults.lora.target_modules)
    if isinstance(target_modules_raw, (str, bytes)) or not isinstance(
        target_modules_raw, (list, tuple)
    ):
        raise ValidationError("lora.target_modules must be a non-empty list of strings")

    lora = LoraSettings(
        r=lora_raw.get("r", defaults.lora.r),
        lora_alpha=lora_raw.get("lora_alpha", defaults.lora.lora_alpha),
        lora_dropout=lora_raw.get("lora_dropout", defaults.lora.lora_dropout),
        target_modules=tuple(target_modules_raw),
    )

    training = TrainingHyperparams(
        learning_rate=training_raw.get("learning_rate", defaults.training.learning_rate),
        num_train_epochs=training_raw.get("num_train_epochs", defaults.training.num_train_epochs),
        per_device_train_batch_size=training_raw.get(
            "per_device_train_batch_size", defaults.training.per_device_train_batch_size
        ),
        per_device_eval_batch_size=training_raw.get(
            "per_device_eval_batch_size", defaults.training.per_device_eval_batch_size
        ),
        gradient_accumulation_steps=training_raw.get(
            "gradient_accumulation_steps", defaults.training.gradient_accumulation_steps
        ),
        warmup_steps=training_raw.get("warmup_steps", defaults.training.warmup_steps),
        fp16=training_raw.get("fp16", defaults.training.fp16),
        bf16=training_raw.get("bf16", defaults.training.bf16),
        gradient_checkpointing=training_raw.get(
            "gradient_checkpointing", defaults.training.gradient_checkpointing
        ),
        eval_ratio=training_raw.get("eval_ratio", defaults.training.eval_ratio),
        seed=training_raw.get("seed", defaults.training.seed),
    )

    config = TrainConfig(
        version=data["version"],
        base_model=data.get("base_model", defaults.base_model),
        language=data.get("language", defaults.language),
        task=data.get("task", defaults.task),
        lora=lora,
        training=training,
    )
    return validate_train_config(config)


def apply_train_config_overrides(
    config: TrainConfig,
    *,
    base_model: str | None = None,
    language: str | None = None,
    num_train_epochs: int | None = None,
    learning_rate: float | None = None,
) -> TrainConfig:
    """Return a re-validated TrainConfig with optional CLI/GUI overrides applied."""
    updated_training = TrainingHyperparams(
        learning_rate=(
            learning_rate if learning_rate is not None else config.training.learning_rate
        ),
        num_train_epochs=(
            num_train_epochs if num_train_epochs is not None else config.training.num_train_epochs
        ),
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        warmup_steps=config.training.warmup_steps,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        gradient_checkpointing=config.training.gradient_checkpointing,
        eval_ratio=config.training.eval_ratio,
        seed=config.training.seed,
    )
    updated = TrainConfig(
        version=config.version,
        base_model=base_model if base_model is not None else config.base_model,
        language=language if language is not None else config.language,
        task=config.task,
        lora=config.lora,
        training=updated_training,
    )
    return validate_train_config(updated)


def validate_output_relpath(relpath: str, label: str) -> str:
    """Validate that a relative output path is non-empty, POSIX-safe, and has no traversal."""
    if not isinstance(relpath, str):
        raise ValidationError(f"{label} must be a string")
    if "\x00" in relpath:
        raise SecurityBoundaryError(f"{label} contains NUL byte")
    _reject_control_chars(relpath, label)

    normalized = relpath.replace("\\", "/").strip()
    if not normalized:
        raise ValidationError(f"{label} must not be empty")
    if normalized.startswith("/"):
        raise SecurityBoundaryError(f"{label} must be a relative path: {relpath!r}")

    segments = [seg for seg in normalized.split("/") if seg != ""]
    if not segments:
        raise ValidationError(f"{label} must not be empty")
    if ":" in segments[0]:
        raise SecurityBoundaryError(f"{label} must not include a drive prefix: {relpath!r}")
    if any(seg in {".", ".."} for seg in segments):
        raise SecurityBoundaryError(f"{label} contains invalid traversal segment: {relpath!r}")

    return "/".join(segments)


def validate_dataset_rows(rows: Sequence[DatasetRowSummary]) -> tuple[int, int]:
    """Validate metadata.csv rows and return (train_count, validation_count)."""
    if len(rows) < MIN_DATASET_ROWS:
        raise ValidationError(
            f"At least {MIN_DATASET_ROWS} dataset entries are required for training "
            f"(found {len(rows)})"
        )

    seen_files: set[str] = set()
    train_count = 0
    validation_count = 0

    for row in rows:
        if not isinstance(row, DatasetRowSummary):
            raise ValidationError("Dataset rows must be DatasetRowSummary instances")
        if "\x00" in row.file_name:
            raise SecurityBoundaryError("Dataset file_name contains NUL byte")
        if _DATASET_FILE_NAME_RE.fullmatch(row.file_name) is None:
            raise ValidationError(
                f"Invalid dataset file_name {row.file_name!r}; expected 'audio/<id>.wav'"
            )
        if row.file_name in seen_files:
            raise ValidationError(f"Duplicate dataset file_name: {row.file_name!r}")
        seen_files.add(row.file_name)

        if not isinstance(row.transcription, str):
            raise ValidationError("Dataset transcription must be a string")
        _reject_control_chars(row.transcription, "transcription")
        if not row.transcription.strip():
            raise ValidationError(f"Dataset transcription for '{row.file_name}' must not be empty")

        if row.split not in _ALLOWED_SPLITS:
            raise ValidationError(
                f"Invalid dataset split {row.split!r} for '{row.file_name}'; "
                "expected 'train' or 'validation'"
            )
        if row.split == "train":
            train_count += 1
        else:
            validation_count += 1

    if train_count < 1 or validation_count < 1:
        raise ValidationError(
            f"Both 'train' and 'validation' splits require at least 1 sample "
            f"(got train={train_count}, validation={validation_count})"
        )

    return train_count, validation_count


def resolve_precision_flags(
    config: TrainConfig,
    *,
    cuda_available: bool,
    bf16_supported: bool,
) -> tuple[bool, bool]:
    """Resolve effective (bf16, fp16) flags based on config and runtime GPU capabilities."""
    if not cuda_available:
        return False, False
    if config.training.bf16:
        if bf16_supported:
            return True, False
        return False, True
    if config.training.fp16:
        return False, True
    return False, False


def _validate_dir_label(path_str: str, label: str) -> str:
    if not isinstance(path_str, str):
        raise ValidationError(f"{label} must be a string")
    if "\x00" in path_str:
        raise SecurityBoundaryError(f"{label} contains NUL byte")
    _reject_control_chars(path_str, label)
    cleaned = path_str.strip()
    if not cleaned:
        raise ValidationError(f"{label} must not be empty")
    return cleaned


def build_training_plan(
    *,
    config: TrainConfig,
    project_dir: str,
    dataset_dir: str,
    dataset_rows: Sequence[DatasetRowSummary],
    checkpoints_relpath: str = DEFAULT_CHECKPOINTS_RELPATH,
    lora_adapter_relpath: str = DEFAULT_LORA_ADAPTER_RELPATH,
    merged_model_relpath: str = DEFAULT_MERGED_MODEL_RELPATH,
) -> TrainingPlan:
    """Validate training config, dataset split counts, and relative output paths."""
    validated_config = validate_train_config(config)
    clean_project_dir = _validate_dir_label(project_dir, "project_dir")
    clean_dataset_dir = _validate_dir_label(dataset_dir, "dataset_dir")
    train_count, validation_count = validate_dataset_rows(dataset_rows)

    clean_checkpoints = validate_output_relpath(checkpoints_relpath, "checkpoints_relpath")
    clean_adapter = validate_output_relpath(lora_adapter_relpath, "lora_adapter_relpath")
    clean_merged = validate_output_relpath(merged_model_relpath, "merged_model_relpath")

    if clean_adapter == clean_merged:
        raise ValidationError("lora_adapter_relpath and merged_model_relpath must be distinct")

    return TrainingPlan(
        config=validated_config,
        project_dir=clean_project_dir,
        dataset_dir=clean_dataset_dir,
        train_count=train_count,
        validation_count=validation_count,
        checkpoints_relpath=clean_checkpoints,
        lora_adapter_relpath=clean_adapter,
        merged_model_relpath=clean_merged,
    )
