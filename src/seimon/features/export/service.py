"""Pure Core logic for whisper_lora dataset splitting, metadata CSV, config, and Colab ipynb."""

import csv
import json
import math
import random
import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from seimon.features.export.model import (
    MAX_BASE_MODEL_LENGTH,
    MAX_DRIVE_ROOT_LENGTH,
    MIN_RECORDED_UTTERANCES,
    TRAIN_CONFIG_SCHEMA_VERSION,
    ExportEntry,
    ExportOptions,
    ExportPlan,
    SplitName,
)
from seimon.features.script.model import Project, UtteranceStatus
from seimon.features.script.service import validate_language, validate_utterance_id
from seimon.shared.errors import ValidationError

_DISALLOWED_TEXT_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})
_DRIVE_ROOT_FORBIDDEN_CHARS = frozenset("\"'`;$(){}|&<>#\\")
_BASE_MODEL_FORBIDDEN_CHARS = frozenset("\"'`;\\")
_EXPORT_FILE_NAME_RE = re.compile(r"audio/[0-9]{3,}\.wav")


class _LineBuffer:
    """Minimal in-memory writable text buffer for csv.writer without importing io."""

    def __init__(self) -> None:
        self._parts: list[str] = []

    def write(self, text: str) -> int:
        self._parts.append(text)
        return len(text)

    def getvalue(self) -> str:
        return "".join(self._parts)


def _reject_control_chars(value: str, label: str) -> None:
    for ch in value:
        if ch == "\ufeff" or unicodedata.category(ch) in _DISALLOWED_TEXT_CATEGORIES:
            raise ValidationError(f"{label} must not contain control characters")


def validate_drive_root(raw: str) -> str:
    """Validate Google Drive POSIX root path and reject traversal/injection characters."""
    if not isinstance(raw, str):
        raise ValidationError("drive_root must be a string")
    _reject_control_chars(raw, "drive_root")

    if not raw or not raw.startswith("/"):
        raise ValidationError("drive_root must be a non-empty POSIX path starting with '/'")

    if any(ch in _DRIVE_ROOT_FORBIDDEN_CHARS for ch in raw):
        raise ValidationError("drive_root contains forbidden characters")

    cleaned = raw.rstrip("/") if len(raw) > 1 else raw
    if cleaned == "/" or not cleaned:
        raise ValidationError("drive_root must point to a subdirectory under '/'")
    if len(cleaned) > MAX_DRIVE_ROOT_LENGTH:
        raise ValidationError(
            f"drive_root exceeds maximum length ({len(cleaned)} > {MAX_DRIVE_ROOT_LENGTH})"
        )

    segments = cleaned[1:].split("/")
    if any(seg in {"", ".", ".."} for seg in segments):
        raise ValidationError(f"drive_root contains invalid path segment: {raw!r}")

    return cleaned


def validate_base_model(raw: str) -> str:
    """Validate Hugging Face model ID or model identifier string."""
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


def _validate_positive_int(value: Any, label: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{label} must be an integer >= {minimum}, got {value!r}")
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


def validate_export_options(options: ExportOptions) -> ExportOptions:
    """Validate and normalize ExportOptions."""
    base_model = validate_base_model(options.base_model)
    language = validate_language(options.language)
    language = re.split(r"[-_]", language, maxsplit=1)[0].lower()
    drive_root = validate_drive_root(options.drive_root)
    eval_ratio = _validate_finite_float(
        options.eval_ratio,
        "eval_ratio",
        min_exclusive=0.0,
        max_exclusive=0.5,
    )
    if isinstance(options.seed, bool) or not isinstance(options.seed, int):
        raise ValidationError(f"seed must be an integer, got {options.seed!r}")

    if not isinstance(options.task, str) or options.task not in {"transcribe", "translate"}:
        raise ValidationError(f"task must be 'transcribe' or 'translate', got {options.task!r}")

    lora_r = _validate_positive_int(options.lora_r, "lora_r", minimum=1)
    lora_alpha = _validate_positive_int(options.lora_alpha, "lora_alpha", minimum=1)
    lora_dropout = _validate_finite_float(
        options.lora_dropout,
        "lora_dropout",
        min_inclusive=0.0,
        max_exclusive=1.0,
    )
    if not options.lora_target_modules:
        raise ValidationError("lora_target_modules must not be empty")
    cleaned_modules: list[str] = []
    for mod in options.lora_target_modules:
        if not isinstance(mod, str):
            raise ValidationError("lora_target_modules entries must be strings")
        _reject_control_chars(mod, "lora_target_modules")
        mod_clean = mod.strip()
        if not mod_clean:
            raise ValidationError("lora_target_modules must not contain empty strings")
        cleaned_modules.append(mod_clean)

    learning_rate = _validate_finite_float(
        options.learning_rate,
        "learning_rate",
        min_exclusive=0.0,
    )
    num_train_epochs = _validate_positive_int(
        options.num_train_epochs, "num_train_epochs", minimum=1
    )
    per_device_train_batch_size = _validate_positive_int(
        options.per_device_train_batch_size,
        "per_device_train_batch_size",
        minimum=1,
    )
    per_device_eval_batch_size = _validate_positive_int(
        options.per_device_eval_batch_size,
        "per_device_eval_batch_size",
        minimum=1,
    )
    gradient_accumulation_steps = _validate_positive_int(
        options.gradient_accumulation_steps,
        "gradient_accumulation_steps",
        minimum=1,
    )
    warmup_steps = _validate_positive_int(options.warmup_steps, "warmup_steps", minimum=0)

    for bool_name, bool_val in (
        ("fp16", options.fp16),
        ("bf16", options.bf16),
        ("gradient_checkpointing", options.gradient_checkpointing),
    ):
        if not isinstance(bool_val, bool):
            raise ValidationError(f"{bool_name} must be a boolean")

    return ExportOptions(
        base_model=base_model,
        language=language,
        eval_ratio=eval_ratio,
        seed=options.seed,
        drive_root=drive_root,
        task=options.task,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_target_modules=tuple(cleaned_modules),
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=warmup_steps,
        fp16=options.fp16,
        bf16=options.bf16,
        gradient_checkpointing=options.gradient_checkpointing,
    )


def render_metadata_csv(entries: Sequence[ExportEntry]) -> str:
    """Render Hugging Face audiofolder metadata.csv with LF endings and POSIX file_name."""
    buf = _LineBuffer()
    writer = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(["file_name", "transcription", "split"])
    for entry in entries:
        if _EXPORT_FILE_NAME_RE.fullmatch(entry.export_file_name) is None:
            raise ValidationError(
                f"Invalid export file_name {entry.export_file_name!r}; expected 'audio/<id>.wav'"
            )
        writer.writerow([entry.export_file_name, entry.transcription, entry.split.value])
    return buf.getvalue()


def build_train_config(options: ExportOptions) -> dict[str, Any]:
    """Build train_config.json dictionary conforming to 02_data_modeling.md §2.3."""
    validated = validate_export_options(options)
    return {
        "version": TRAIN_CONFIG_SCHEMA_VERSION,
        "base_model": validated.base_model,
        "language": validated.language,
        "task": validated.task,
        "lora": {
            "r": validated.lora_r,
            "lora_alpha": validated.lora_alpha,
            "lora_dropout": validated.lora_dropout,
            "target_modules": list(validated.lora_target_modules),
        },
        "training": {
            "learning_rate": validated.learning_rate,
            "num_train_epochs": validated.num_train_epochs,
            "per_device_train_batch_size": validated.per_device_train_batch_size,
            "per_device_eval_batch_size": validated.per_device_eval_batch_size,
            "gradient_accumulation_steps": validated.gradient_accumulation_steps,
            "warmup_steps": validated.warmup_steps,
            "fp16": validated.fp16,
            "bf16": validated.bf16,
            "gradient_checkpointing": validated.gradient_checkpointing,
            "eval_ratio": validated.eval_ratio,
            "seed": validated.seed,
        },
        "colab": {
            "drive_root": validated.drive_root,
        },
    }


def _to_notebook_source(lines: Sequence[str]) -> list[str]:
    """Format cell source lines in standard nbformat line-list style with LF endings."""
    if not lines:
        return []
    formatted = [f"{line}\n" for line in lines[:-1]]
    formatted.append(lines[-1])
    return formatted


def _markdown_cell(cell_id: str, lines: Sequence[str]) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _to_notebook_source(lines),
    }


def _code_cell(cell_id: str, lines: Sequence[str]) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": _to_notebook_source(lines),
    }


def build_colab_notebook(options: ExportOptions) -> dict[str, Any]:
    """Build a valid nbformat 4.5 Google Colab notebook dictionary with safe JSON embedding."""
    validated = validate_export_options(options)
    drive_root_literal = json.dumps(validated.drive_root, ensure_ascii=False)
    base_model_literal = json.dumps(validated.base_model, ensure_ascii=False)
    language_literal = json.dumps(validated.language, ensure_ascii=False)
    drive_display = (
        validated.drive_root.removeprefix("/content/drive/")
        if validated.drive_root.startswith("/content/drive/")
        else validated.drive_root
    )

    cells = [
        _markdown_cell(
            "seimon-overview",
            [
                "# Whisper LoRA Fine-Tuning (seimon)",
                "",
                (
                    "このノートブックは `seimon` が生成したデータセット (`whisper_lora/`) を"
                    "使って Google Colab で Whisper LoRA 学習を行うためのテンプレートです。"
                ),
                "",
                "## 事前準備",
                (
                    "1. ローカルで出力された `whisper_lora/` フォルダを "
                    f"Google Drive の `{drive_display}` にアップロードしてください。"
                ),
                f"   - 設定済みパス: `{validated.drive_root}`",
                f"   - ベースモデル: `{validated.base_model}` / 言語: `{validated.language}`",
                (
                    "2. Colab メニュー「ランタイム」→「ランタイムのタイプを変更」から "
                    "**GPU**（T4 / L4 / A100 等）を選択してください。"
                ),
                (
                    "3. 上から順にセルを実行すると、学習後にアダプタ (`outputs/lora_adapter/`) "
                    "とマージ済みモデル (`outputs/merged_model/`) が Drive 上に保存されます。"
                ),
            ],
        ),
        _code_cell(
            "seimon-drive-mount",
            [
                "import os",
                "from pathlib import Path",
                "from google.colab import drive",
                "",
                'drive.mount("/content/drive")',
                f"DRIVE_ROOT = {drive_root_literal}",
                "os.chdir(DRIVE_ROOT)",
                'assert Path("train_config.json").is_file(), "train_config.json not found"',
                'assert Path("dataset/metadata.csv").is_file(), "dataset/metadata.csv not found"',
                'print("Working directory:", Path.cwd())',
            ],
        ),
        _code_cell(
            "seimon-install-deps",
            [
                "%pip install -q transformers peft datasets accelerate soundfile librosa jiwer",
            ],
        ),
        _code_cell(
            "seimon-load-dataset",
            [
                "import json",
                "import os",
                "",
                'os.environ.setdefault("USE_HUB_KERNELS", "0")',
                "from datasets import Audio, load_dataset",
                "from transformers import WhisperProcessor",
                "",
                f"DEFAULT_BASE_MODEL = {base_model_literal}",
                f"DEFAULT_LANGUAGE = {language_literal}",
                "",
                'with open("train_config.json", "r", encoding="utf-8") as f:',
                "    train_config = json.load(f)",
                "",
                'base_model = train_config.get("base_model", DEFAULT_BASE_MODEL)',
                'language = train_config.get("language", DEFAULT_LANGUAGE)',
                'task = train_config.get("task", "transcribe")',
                "",
                'raw_dataset = load_dataset("audiofolder", data_dir="dataset")',
                'full_split = raw_dataset["train"].cast_column(',
                '    "audio", Audio(sampling_rate=16000)',
                ")",
                "",
                "# audiofolder loads all rows into 'train'; split using the 'split' column.",
                'train_raw = full_split.filter(lambda row: row["split"] == "train")',
                'eval_raw = full_split.filter(lambda row: row["split"] == "validation")',
                'print(f"Train samples: {len(train_raw)}, Validation samples: {len(eval_raw)}")',
                "",
                "processor = WhisperProcessor.from_pretrained(",
                "    base_model, language=language, task=task",
                ")",
                "",
                "def prepare_sample(batch):",
                '    audio = batch["audio"]',
                "    features = processor.feature_extractor(",
                '        audio["array"], sampling_rate=audio["sampling_rate"]',
                "    )",
                '    batch["input_features"] = features.input_features[0]',
                '    batch["labels"] = processor.tokenizer(batch["transcription"]).input_ids',
                "    return batch",
                "",
                "train_dataset = train_raw.map(",
                "    prepare_sample, remove_columns=train_raw.column_names",
                ")",
                "eval_dataset = eval_raw.map(",
                "    prepare_sample, remove_columns=eval_raw.column_names",
                ")",
            ],
        ),
        _code_cell(
            "seimon-train-lora",
            [
                "from dataclasses import dataclass",
                "import os",
                "",
                'os.environ.setdefault("USE_HUB_KERNELS", "0")',
                "import torch",
                "from peft import LoraConfig, get_peft_model",
                "from transformers import (",
                "    Seq2SeqTrainer,",
                "    Seq2SeqTrainingArguments,",
                "    WhisperForConditionalGeneration,",
                ")",
                "",
                "@dataclass",
                "class DataCollatorSpeechSeq2SeqWithPadding:",
                "    processor: WhisperProcessor",
                "    decoder_start_token_id: int | None",
                "",
                "    def __call__(self, features):",
                "        input_features = [",
                '            {"input_features": f["input_features"]} for f in features',
                "        ]",
                "        batch = self.processor.feature_extractor.pad(",
                '            input_features, return_tensors="pt"',
                "        )",
                '        label_features = [{"input_ids": f["labels"]} for f in features]',
                "        labels_batch = self.processor.tokenizer.pad(",
                '            label_features, return_tensors="pt"',
                "        )",
                '        labels = labels_batch["input_ids"].masked_fill(',
                "            labels_batch.attention_mask.ne(1), -100",
                "        )",
                "        if (",
                "            self.decoder_start_token_id is not None",
                "            and labels.shape[1] > 0",
                "            and (labels[:, 0] == self.decoder_start_token_id).all().cpu().item()",
                "        ):",
                "            labels = labels[:, 1:]",
                '        batch["labels"] = labels',
                "        return batch",
                "",
                'lora_cfg = train_config["lora"]',
                'train_cfg = train_config["training"]',
                "",
                "has_cuda = torch.cuda.is_available()",
                "use_bf16 = has_cuda and torch.cuda.is_bf16_supported()",
                "use_fp16 = has_cuda and not use_bf16",
                "",
                "model = WhisperForConditionalGeneration.from_pretrained(base_model)",
                "model.generation_config.language = language",
                "model.generation_config.task = task",
                "model.generation_config.forced_decoder_ids = None",
                "model.config.use_cache = False",
                "",
                "peft_config = LoraConfig(",
                '    r=lora_cfg["r"],',
                '    lora_alpha=lora_cfg["lora_alpha"],',
                '    lora_dropout=lora_cfg["lora_dropout"],',
                '    target_modules=lora_cfg["target_modules"],',
                '    bias="none",',
                ")",
                "model = get_peft_model(model, peft_config)",
                "model.print_trainable_parameters()",
                "",
                "training_args = Seq2SeqTrainingArguments(",
                '    output_dir="outputs/checkpoints",',
                '    learning_rate=train_cfg["learning_rate"],',
                '    num_train_epochs=train_cfg["num_train_epochs"],',
                '    per_device_train_batch_size=train_cfg["per_device_train_batch_size"],',
                '    per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],',
                '    gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],',
                '    warmup_steps=train_cfg["warmup_steps"],',
                "    bf16=use_bf16,",
                "    fp16=use_fp16,",
                '    gradient_checkpointing=train_cfg["gradient_checkpointing"],',
                '    gradient_checkpointing_kwargs={"use_reentrant": False},',
                '    eval_strategy="epoch",',
                '    save_strategy="epoch",',
                "    logging_steps=10,",
                "    remove_unused_columns=False,",
                '    seed=train_cfg["seed"],',
                ")",
                "",
                "trainer = Seq2SeqTrainer(",
                "    args=training_args,",
                "    model=model,",
                "    train_dataset=train_dataset,",
                "    eval_dataset=eval_dataset,",
                "    data_collator=DataCollatorSpeechSeq2SeqWithPadding(",
                "        processor=processor,",
                "        decoder_start_token_id=model.config.decoder_start_token_id,",
                "    ),",
                "    processing_class=processor.feature_extractor,",
                ")",
                "trainer.train()",
            ],
        ),
        _code_cell(
            "seimon-save-and-test",
            [
                "from pathlib import Path",
                "",
                'adapter_dir = Path("outputs/lora_adapter")',
                'merged_dir = Path("outputs/merged_model")',
                "adapter_dir.mkdir(parents=True, exist_ok=True)",
                "merged_dir.mkdir(parents=True, exist_ok=True)",
                "",
                "model.save_pretrained(str(adapter_dir))",
                "merged_model = model.merge_and_unload()",
                "merged_model.save_pretrained(str(merged_dir))",
                "processor.save_pretrained(str(merged_dir))",
                'print("Saved adapter to", adapter_dir, "and merged model to", merged_dir)',
                "",
                "# Quick 1-sample inference check on validation set",
                "sample = eval_raw[0]",
                "inputs = processor.feature_extractor(",
                '    sample["audio"]["array"],',
                '    sampling_rate=sample["audio"]["sampling_rate"],',
                '    return_tensors="pt",',
                ")",
                "device = next(merged_model.parameters()).device",
                "input_features = inputs.input_features.to(device, dtype=merged_model.dtype)",
                "with torch.no_grad():",
                "    predicted_ids = merged_model.generate(input_features)",
                "hypothesis = processor.tokenizer.batch_decode(",
                "    predicted_ids, skip_special_tokens=True",
                ")[0]",
                'print("Reference :", sample["transcription"])',
                'print("Hypothesis:", hypothesis)',
            ],
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def build_export_plan(project: Project, options: ExportOptions | None = None) -> ExportPlan:
    """Build a deterministic export plan from a Project's recorded utterances."""
    effective_options = options if options is not None else ExportOptions(language=project.language)
    validated = validate_export_options(effective_options)

    recorded = [u for u in project.utterances if u.status == UtteranceStatus.RECORDED]
    if len(recorded) < MIN_RECORDED_UTTERANCES:
        raise ValidationError(
            f"At least {MIN_RECORDED_UTTERANCES} recorded utterances are required for export "
            f"(found {len(recorded)})"
        )

    indices = list(range(len(recorded)))
    random.Random(validated.seed).shuffle(indices)
    val_count = min(
        max(1, round(len(recorded) * validated.eval_ratio)),
        len(recorded) - 1,
    )
    val_indices = set(indices[:val_count])

    entries: list[ExportEntry] = []
    for idx, utterance in enumerate(recorded):
        utterance_id = validate_utterance_id(utterance.id)
        if not utterance.audio_relpath:
            raise ValidationError(f"Recorded utterance '{utterance_id}' is missing audio_relpath")
        split = SplitName.VALIDATION if idx in val_indices else SplitName.TRAIN
        entries.append(
            ExportEntry(
                utterance_id=utterance_id,
                src_relpath=utterance.audio_relpath,
                export_file_name=f"audio/{utterance_id}.wav",
                transcription=utterance.text,
                split=split,
            )
        )

    metadata_csv = render_metadata_csv(entries)
    train_config = build_train_config(validated)
    notebook = build_colab_notebook(validated)

    return ExportPlan(
        options=validated,
        entries=tuple(entries),
        train_count=len(entries) - val_count,
        validation_count=val_count,
        metadata_csv=metadata_csv,
        train_config=train_config,
        notebook=notebook,
    )
