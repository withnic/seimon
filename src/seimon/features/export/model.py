"""Domain models and constants for whisper_lora export."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

EXPORT_BUNDLE_DIRNAME = "whisper_lora"
TRAIN_CONFIG_SCHEMA_VERSION = 1
DEFAULT_BASE_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_LANGUAGE = "ja"
DEFAULT_TASK = "transcribe"
DEFAULT_EVAL_RATIO = 0.1
DEFAULT_SEED = 42
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/whisper_lora"
MIN_RECORDED_UTTERANCES = 2
MAX_BASE_MODEL_LENGTH = 200
MAX_DRIVE_ROOT_LENGTH = 512


class SplitName(StrEnum):
    """Dataset split label for exported utterances."""

    TRAIN = "train"
    VALIDATION = "validation"


@dataclass(frozen=True)
class ExportOptions:
    """Configuration options for exporting a whisper_lora training bundle."""

    base_model: str = DEFAULT_BASE_MODEL
    language: str = DEFAULT_LANGUAGE
    eval_ratio: float = DEFAULT_EVAL_RATIO
    seed: int = DEFAULT_SEED
    drive_root: str = DEFAULT_DRIVE_ROOT
    task: str = DEFAULT_TASK
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    learning_rate: float = 1e-4
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 20
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True


@dataclass(frozen=True)
class ExportEntry:
    """Single exported utterance entry mapping source audio to dataset split."""

    utterance_id: str
    src_relpath: str
    export_file_name: str
    transcription: str
    split: SplitName


@dataclass(frozen=True)
class ExportPlan:
    """Complete pure-data plan for writing a whisper_lora export bundle."""

    options: ExportOptions
    entries: tuple[ExportEntry, ...]
    train_count: int
    validation_count: int
    metadata_csv: str
    train_config: dict[str, Any]
    notebook: dict[str, Any]


@dataclass(frozen=True)
class ExportResult:
    """Summary of files written and cleaned up during bundle export."""

    bundle_root: str
    total_count: int
    train_count: int
    validation_count: int
    generated_files: tuple[str, ...]
    removed_stale_wavs: tuple[str, ...] = ()
