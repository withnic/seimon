"""Unit tests for seimon.features.training Core models and service validation."""

import math
from typing import Any

import pytest

from seimon.features.training.model import (
    DEFAULT_BASE_MODEL,
    DEFAULT_BF16,
    DEFAULT_GRADIENT_CHECKPOINTING,
    DEFAULT_LANGUAGE,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_R,
    DatasetRowSummary,
    LoraSettings,
    TrainConfig,
    TrainingHyperparams,
)
from seimon.features.training.service import (
    apply_train_config_overrides,
    build_training_plan,
    describe_auto_tune_summary,
    describe_dataset_size_advice,
    describe_preset_summary,
    estimate_training_steps,
    get_preset_hyperparams,
    normalize_whisper_language,
    parse_train_config_dict,
    recommend_training_hyperparams,
    resolve_precision_flags,
    validate_dataset_rows,
    validate_train_config,
)
from seimon.shared.errors import SecurityBoundaryError, ValidationError


def test_default_train_config_matches_spec() -> None:
    cfg = validate_train_config(TrainConfig())
    assert cfg.base_model == DEFAULT_BASE_MODEL == "openai/whisper-large-v3-turbo"
    assert cfg.language == DEFAULT_LANGUAGE == "ja"
    assert cfg.task == "transcribe"
    assert cfg.lora.r == DEFAULT_LORA_R == 16
    assert cfg.lora.lora_alpha == DEFAULT_LORA_ALPHA == 32
    assert cfg.training.bf16 is DEFAULT_BF16 is True
    assert cfg.training.fp16 is False
    assert cfg.training.gradient_checkpointing is DEFAULT_GRADIENT_CHECKPOINTING is True
    assert cfg.training.eval_ratio == 0.1
    assert cfg.training.learning_rate == 1e-4
    assert cfg.training.num_train_epochs == 5


def test_normalize_whisper_language() -> None:
    assert normalize_whisper_language("ja") == "ja"
    assert normalize_whisper_language("ja-JP") == "ja"
    assert normalize_whisper_language("en_US") == "en"
    with pytest.raises(ValidationError):
        normalize_whisper_language("ja\n")


@pytest.mark.parametrize(
    "bad_lr",
    [0.0, -1e-4, float("nan"), float("inf"), float("-inf"), True, "1e-4"],
)
def test_validate_train_config_rejects_invalid_learning_rate(bad_lr: Any) -> None:
    cfg = TrainConfig(training=TrainingHyperparams(learning_rate=bad_lr))
    with pytest.raises(ValidationError, match="learning_rate"):
        validate_train_config(cfg)


@pytest.mark.parametrize("bad_epochs", [0, -1, False, 1.5])
def test_validate_train_config_rejects_invalid_epochs(bad_epochs: Any) -> None:
    cfg = TrainConfig(training=TrainingHyperparams(num_train_epochs=bad_epochs))
    with pytest.raises(ValidationError, match="num_train_epochs"):
        validate_train_config(cfg)


@pytest.mark.parametrize(
    "field_name,bad_val",
    [
        ("per_device_train_batch_size", 0),
        ("per_device_eval_batch_size", 0),
        ("gradient_accumulation_steps", 0),
        ("warmup_steps", -1),
    ],
)
def test_validate_train_config_rejects_invalid_batch_or_steps(
    field_name: str, bad_val: int
) -> None:
    kwargs: dict[str, Any] = {field_name: bad_val}
    cfg = TrainConfig(training=TrainingHyperparams(**kwargs))
    with pytest.raises(ValidationError, match=field_name):
        validate_train_config(cfg)


@pytest.mark.parametrize(
    "bad_ratio",
    [0.0, -0.1, 0.5, 0.75, math.nan, math.inf, True],
)
def test_validate_train_config_rejects_out_of_range_eval_ratio(bad_ratio: Any) -> None:
    cfg = TrainConfig(training=TrainingHyperparams(eval_ratio=bad_ratio))
    with pytest.raises(ValidationError, match="eval_ratio"):
        validate_train_config(cfg)


def test_validate_train_config_rejects_both_fp16_and_bf16() -> None:
    cfg = TrainConfig(training=TrainingHyperparams(fp16=True, bf16=True))
    with pytest.raises(ValidationError, match="cannot both be True"):
        validate_train_config(cfg)


@pytest.mark.parametrize(
    "lora_kwargs",
    [
        {"r": 0},
        {"r": -2},
        {"lora_alpha": 0},
        {"lora_dropout": -0.01},
        {"lora_dropout": 1.0},
        {"lora_dropout": float("nan")},
        {"target_modules": ()},
        {"target_modules": ("",)},
        {"target_modules": "q_proj"},
    ],
)
def test_validate_train_config_rejects_invalid_lora(lora_kwargs: dict[str, Any]) -> None:
    cfg = TrainConfig(lora=LoraSettings(**lora_kwargs))
    with pytest.raises(ValidationError, match="lora"):
        validate_train_config(cfg)


@pytest.mark.parametrize(
    "bad_model",
    ["", "   ", "openai/../secret", 'bad"model', "bad\nmodel", "a" * 201],
)
def test_validate_train_config_rejects_invalid_base_model(bad_model: str) -> None:
    cfg = TrainConfig(base_model=bad_model)
    with pytest.raises(ValidationError, match="base_model"):
        validate_train_config(cfg)


def test_parse_train_config_dict_and_overrides() -> None:
    raw = TrainConfig(language="ja-JP").to_dict()
    parsed = parse_train_config_dict(raw)
    assert parsed.language == "ja"

    overridden = apply_train_config_overrides(
        parsed,
        base_model="openai/whisper-tiny",
        num_train_epochs=2,
        learning_rate=5e-5,
    )
    assert overridden.base_model == "openai/whisper-tiny"
    assert overridden.training.num_train_epochs == 2
    assert overridden.training.learning_rate == 5e-5

    with pytest.raises(ValidationError, match="version"):
        parse_train_config_dict({"base_model": "openai/whisper-tiny"})


def test_resolve_precision_flags_fallbacks() -> None:
    bf16_cfg = TrainConfig(training=TrainingHyperparams(bf16=True, fp16=False))
    assert resolve_precision_flags(bf16_cfg, cuda_available=False, bf16_supported=False) == (
        False,
        False,
    )
    assert resolve_precision_flags(bf16_cfg, cuda_available=True, bf16_supported=True) == (
        True,
        False,
    )
    assert resolve_precision_flags(bf16_cfg, cuda_available=True, bf16_supported=False) == (
        False,
        True,
    )

    fp16_cfg = TrainConfig(training=TrainingHyperparams(bf16=False, fp16=True))
    assert resolve_precision_flags(fp16_cfg, cuda_available=True, bf16_supported=True) == (
        False,
        True,
    )


def test_build_training_plan_and_output_path_validation() -> None:
    rows = (
        DatasetRowSummary(file_name="audio/001.wav", transcription="テスト1", split="train"),
        DatasetRowSummary(file_name="audio/002.wav", transcription="テスト2", split="validation"),
    )
    plan = build_training_plan(
        config=TrainConfig(),
        project_dir="project",
        dataset_dir="project/outputs/dataset",
        dataset_rows=rows,
    )
    assert plan.total_count == 2
    assert plan.train_count == 1
    assert plan.validation_count == 1
    assert plan.lora_adapter_relpath == "outputs/lora_adapter"
    assert plan.merged_model_relpath == "outputs/merged_model"

    with pytest.raises(SecurityBoundaryError):
        build_training_plan(
            config=TrainConfig(),
            project_dir="project",
            dataset_dir="project/outputs/dataset",
            dataset_rows=rows,
            lora_adapter_relpath="../escape",
        )

    with pytest.raises(SecurityBoundaryError):
        build_training_plan(
            config=TrainConfig(),
            project_dir="project",
            dataset_dir="project/outputs/dataset",
            dataset_rows=rows,
            merged_model_relpath="/abs/escape",
        )

    with pytest.raises(ValidationError, match="distinct"):
        build_training_plan(
            config=TrainConfig(),
            project_dir="project",
            dataset_dir="project/outputs/dataset",
            dataset_rows=rows,
            lora_adapter_relpath="outputs/same",
            merged_model_relpath="outputs/same",
        )


def test_validate_dataset_rows_rejects_missing_split_or_invalid_entries() -> None:
    with pytest.raises(ValidationError, match="train"):
        validate_dataset_rows(
            [
                DatasetRowSummary("audio/001.wav", "一", "train"),
                DatasetRowSummary("audio/002.wav", "二", "train"),
            ]
        )

    with pytest.raises(ValidationError, match="file_name"):
        validate_dataset_rows(
            [
                DatasetRowSummary("../001.wav", "一", "train"),
                DatasetRowSummary("audio/002.wav", "二", "validation"),
            ]
        )

    with pytest.raises(SecurityBoundaryError):
        validate_dataset_rows(
            [
                DatasetRowSummary("audio/001\x00.wav", "一", "train"),
                DatasetRowSummary("audio/002.wav", "二", "validation"),
            ]
        )


@pytest.mark.parametrize("train_count", [10, 45, 150, 600])
def test_recommend_training_hyperparams_scales_steps_and_warmup_for_dataset_size(
    train_count: int,
) -> None:
    tuned = recommend_training_hyperparams(train_count)
    _, total_steps = estimate_training_steps(train_count, tuned)
    assert total_steps >= 10
    assert tuned.warmup_steps < total_steps
    assert tuned.warmup_steps >= 1

    # 45-sample small dataset avoids warmup > total_steps under-training trap
    if train_count == 45:
        assert tuned.num_train_epochs == 8
        assert tuned.per_device_train_batch_size == 4
        assert tuned.gradient_accumulation_steps == 1
        assert total_steps == 96
        assert tuned.warmup_steps == 9


def test_recommend_training_hyperparams_rejects_invalid_count_and_builds_guide() -> None:
    with pytest.raises(ValidationError):
        recommend_training_hyperparams(0)
    assert "2 件以上" in describe_auto_tune_summary(1)
    guide = describe_auto_tune_summary(50)
    assert "学習 45 件 / 検証 5 件" in guide
    assert "計 96 ステップ" in guide
    assert "100〜300 発話" in guide


@pytest.mark.parametrize(
    ("preset", "expected_epochs", "expected_batch", "expected_accum"),
    [
        ("tiny", 10, 2, 1),
        ("small", 8, 4, 1),
        ("medium", 5, 4, 2),
        ("large", 3, 4, 4),
    ],
)
def test_get_preset_hyperparams_and_advice_levels(
    preset: str,
    expected_epochs: int,
    expected_batch: int,
    expected_accum: int,
) -> None:
    hp = get_preset_hyperparams(preset, 45)
    assert hp.num_train_epochs == expected_epochs
    assert hp.per_device_train_batch_size == expected_batch
    assert hp.gradient_accumulation_steps == expected_accum

    manual = get_preset_hyperparams("manual", 45)
    assert manual == TrainingHyperparams()

    with pytest.raises(ValidationError, match="Unknown training preset"):
        get_preset_hyperparams("invalid_preset", 45)

    assert "最低 2 件以上" in describe_dataset_size_advice(1)
    assert "お試し" in describe_dataset_size_advice(10)
    assert "少量" in describe_dataset_size_advice(50)
    assert "おすすめの実用ライン" in describe_dataset_size_advice(150)
    assert "大量データ" in describe_dataset_size_advice(350)
    assert "手動設定" in describe_preset_summary("manual", 50)
