"""Domain models and constants for local Whisper LoRA training."""

from dataclasses import dataclass, field
from typing import Any

TRAIN_CONFIG_SCHEMA_VERSION = 1
DEFAULT_BASE_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_LANGUAGE = "ja"
DEFAULT_TASK = "transcribe"

DEFAULT_LORA_R = 16
DEFAULT_LORA_ALPHA = 32
DEFAULT_LORA_DROPOUT = 0.05
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ("q_proj", "v_proj")

DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_NUM_TRAIN_EPOCHS = 5
DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE = 4
DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE = 4
DEFAULT_GRADIENT_ACCUMULATION_STEPS = 4
DEFAULT_WARMUP_STEPS = 20
DEFAULT_FP16 = False
DEFAULT_BF16 = True
DEFAULT_GRADIENT_CHECKPOINTING = True
DEFAULT_EVAL_RATIO = 0.1
DEFAULT_SEED = 42

DEFAULT_DATASET_RELPATH = "outputs/dataset"
DEFAULT_CHECKPOINTS_RELPATH = "outputs/checkpoints"
DEFAULT_LORA_ADAPTER_RELPATH = "outputs/lora_adapter"
DEFAULT_MERGED_MODEL_RELPATH = "outputs/merged_model"

MIN_DATASET_ROWS = 2
MAX_BASE_MODEL_LENGTH = 200


@dataclass(frozen=True)
class LoraSettings:
    """PEFT LoRA adapter configuration for Whisper attention projections."""

    r: int = DEFAULT_LORA_R
    lora_alpha: int = DEFAULT_LORA_ALPHA
    lora_dropout: float = DEFAULT_LORA_DROPOUT
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES


@dataclass(frozen=True)
class TrainingHyperparams:
    """Seq2SeqTrainer hyperparameters for Whisper LoRA fine-tuning."""

    learning_rate: float = DEFAULT_LEARNING_RATE
    num_train_epochs: int = DEFAULT_NUM_TRAIN_EPOCHS
    per_device_train_batch_size: int = DEFAULT_PER_DEVICE_TRAIN_BATCH_SIZE
    per_device_eval_batch_size: int = DEFAULT_PER_DEVICE_EVAL_BATCH_SIZE
    gradient_accumulation_steps: int = DEFAULT_GRADIENT_ACCUMULATION_STEPS
    warmup_steps: int = DEFAULT_WARMUP_STEPS
    fp16: bool = DEFAULT_FP16
    bf16: bool = DEFAULT_BF16
    gradient_checkpointing: bool = DEFAULT_GRADIENT_CHECKPOINTING
    eval_ratio: float = DEFAULT_EVAL_RATIO
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class TrainConfig:
    """Complete Whisper LoRA training configuration matching train_config.json."""

    version: int = TRAIN_CONFIG_SCHEMA_VERSION
    base_model: str = DEFAULT_BASE_MODEL
    language: str = DEFAULT_LANGUAGE
    task: str = DEFAULT_TASK
    lora: LoraSettings = field(default_factory=LoraSettings)
    training: TrainingHyperparams = field(default_factory=TrainingHyperparams)

    def to_dict(self) -> dict[str, Any]:
        """Serialize TrainConfig into the train_config.json schema dictionary."""
        return {
            "version": self.version,
            "base_model": self.base_model,
            "language": self.language,
            "task": self.task,
            "lora": {
                "r": self.lora.r,
                "lora_alpha": self.lora.lora_alpha,
                "lora_dropout": self.lora.lora_dropout,
                "target_modules": list(self.lora.target_modules),
            },
            "training": {
                "learning_rate": self.training.learning_rate,
                "num_train_epochs": self.training.num_train_epochs,
                "per_device_train_batch_size": self.training.per_device_train_batch_size,
                "per_device_eval_batch_size": self.training.per_device_eval_batch_size,
                "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
                "warmup_steps": self.training.warmup_steps,
                "fp16": self.training.fp16,
                "bf16": self.training.bf16,
                "gradient_checkpointing": self.training.gradient_checkpointing,
                "eval_ratio": self.training.eval_ratio,
                "seed": self.training.seed,
            },
        }


@dataclass(frozen=True)
class DatasetRowSummary:
    """Pure metadata representation of a single row in dataset/metadata.csv."""

    file_name: str
    transcription: str
    split: str


@dataclass(frozen=True)
class TrainingPlan:
    """Validated logical plan for executing local Whisper LoRA training."""

    config: TrainConfig
    project_dir: str
    dataset_dir: str
    train_count: int
    validation_count: int
    checkpoints_relpath: str = DEFAULT_CHECKPOINTS_RELPATH
    lora_adapter_relpath: str = DEFAULT_LORA_ADAPTER_RELPATH
    merged_model_relpath: str = DEFAULT_MERGED_MODEL_RELPATH

    @property
    def total_count(self) -> int:
        """Total number of train + validation dataset rows."""
        return self.train_count + self.validation_count


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of a completed Whisper LoRA training and merge run."""

    train_loss: float
    global_step: int
    lora_adapter_dir: str
    merged_model_dir: str
    used_bf16: bool = False
    used_fp16: bool = False
    ggml_model_path: str | None = None
    gguf_model_path: str | None = None
