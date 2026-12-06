"""Unit tests for seimon.features.export Core logic (service and model)."""

import ast
import csv
import io
import json

import pytest

from seimon.features.export.model import (
    DEFAULT_BASE_MODEL,
    DEFAULT_DRIVE_ROOT,
    ExportEntry,
    ExportOptions,
    SplitName,
)
from seimon.features.export.service import (
    build_colab_notebook,
    build_export_plan,
    build_train_config,
    render_metadata_csv,
    validate_drive_root,
    validate_export_options,
)
from seimon.features.script.model import AudioSpec, Project, Utterance, UtteranceStatus
from seimon.shared.errors import ValidationError


def _make_project(
    statuses: list[UtteranceStatus],
    texts: list[str] | None = None,
) -> Project:
    utterances: list[Utterance] = []
    for idx, status in enumerate(statuses, start=1):
        uid = f"{idx:03d}"
        text = texts[idx - 1] if texts is not None else f"発話テキスト{uid}"
        if status == UtteranceStatus.RECORDED:
            utterances.append(
                Utterance(
                    id=uid,
                    text=text,
                    status=UtteranceStatus.RECORDED,
                    audio_relpath=f"audio/{uid}.wav",
                    duration_sec=1.5,
                    recorded_at="2026-12-06T18:00:00+09:00",
                    retake_count=0,
                )
            )
        else:
            utterances.append(
                Utterance(
                    id=uid,
                    text=text,
                    status=status,
                )
            )
    return Project(
        version=1,
        project_name="test_proj",
        language="ja",
        created_at="2026-12-06T17:00:00+09:00",
        updated_at="2026-12-06T18:00:00+09:00",
        audio_spec=AudioSpec(),
        utterances=utterances,
    )


def test_deterministic_split_with_same_seed_and_minimum_one_per_split() -> None:
    proj_10 = _make_project([UtteranceStatus.RECORDED] * 10)
    plan_a = build_export_plan(proj_10, ExportOptions(eval_ratio=0.2, seed=42))
    plan_b = build_export_plan(proj_10, ExportOptions(eval_ratio=0.2, seed=42))

    assert plan_a.entries == plan_b.entries
    assert plan_a.train_count == 8
    assert plan_a.validation_count == 2

    # Small counts (2 and 3 recorded) must still guarantee >= 1 in both splits
    for count in (2, 3):
        proj_small = _make_project([UtteranceStatus.RECORDED] * count)
        plan_small = build_export_plan(proj_small, ExportOptions(eval_ratio=0.1, seed=42))
        assert plan_small.train_count >= 1
        assert plan_small.validation_count >= 1
        assert plan_small.train_count + plan_small.validation_count == count


def test_export_excludes_pending_and_skipped_utterances() -> None:
    proj = _make_project(
        [
            UtteranceStatus.RECORDED,
            UtteranceStatus.PENDING,
            UtteranceStatus.SKIPPED,
            UtteranceStatus.RECORDED,
        ]
    )
    plan = build_export_plan(proj)
    assert [e.utterance_id for e in plan.entries] == ["001", "004"]
    assert plan.train_count == 1
    assert plan.validation_count == 1


@pytest.mark.parametrize(
    "statuses",
    [
        [],
        [UtteranceStatus.PENDING, UtteranceStatus.SKIPPED],
        [UtteranceStatus.RECORDED],
        [UtteranceStatus.RECORDED, UtteranceStatus.PENDING, UtteranceStatus.SKIPPED],
    ],
)
def test_export_rejects_fewer_than_two_recorded_utterances(
    statuses: list[UtteranceStatus],
) -> None:
    proj = _make_project(statuses)
    with pytest.raises(ValidationError):
        build_export_plan(proj)


@pytest.mark.parametrize(
    "bad_ratio",
    [0.0, -0.1, 0.5, 0.9, 1.0, float("nan"), float("inf"), float("-inf")],
)
def test_validate_export_options_rejects_out_of_bounds_eval_ratio(bad_ratio: float) -> None:
    with pytest.raises(ValidationError):
        validate_export_options(ExportOptions(eval_ratio=bad_ratio))


def test_metadata_csv_posix_format_lf_and_japanese_escaping() -> None:
    entries = [
        ExportEntry(
            utterance_id="001",
            src_relpath="audio/001.wav",
            export_file_name="audio/001.wav",
            transcription='こんにちは、"Whisper"とカンマ,のテストです。',
            split=SplitName.TRAIN,
        ),
        ExportEntry(
            utterance_id="002",
            src_relpath="audio/002.wav",
            export_file_name="audio/002.wav",
            transcription="通常の日本語テキスト",
            split=SplitName.VALIDATION,
        ),
    ]
    csv_text = render_metadata_csv(entries)

    assert "\r" not in csv_text
    lines = csv_text.split("\n")
    assert lines[0] == "file_name,transcription,split"

    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[0]["file_name"] == "audio/001.wav"
    assert rows[0]["transcription"] == 'こんにちは、"Whisper"とカンマ,のテストです。'
    assert rows[0]["split"] == "train"
    assert rows[1]["file_name"] == "audio/002.wav"
    assert rows[1]["transcription"] == "通常の日本語テキスト"
    assert rows[1]["split"] == "validation"


def test_train_config_matches_data_modeling_schema() -> None:
    cfg = build_train_config(ExportOptions())
    assert cfg == {
        "version": 1,
        "base_model": DEFAULT_BASE_MODEL,
        "language": "ja",
        "task": "transcribe",
        "lora": {
            "r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
        },
        "training": {
            "learning_rate": 1e-4,
            "num_train_epochs": 5,
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "gradient_accumulation_steps": 4,
            "warmup_steps": 20,
            "fp16": False,
            "bf16": True,
            "gradient_checkpointing": True,
            "eval_ratio": 0.1,
            "seed": 42,
        },
        "colab": {
            "drive_root": DEFAULT_DRIVE_ROOT,
        },
    }


def test_colab_notebook_structure_and_required_cells() -> None:
    nb = build_colab_notebook(ExportOptions())
    # Must round-trip cleanly as valid JSON
    nb_roundtrip = json.loads(json.dumps(nb, ensure_ascii=False))
    assert nb_roundtrip["nbformat"] == 4
    assert nb_roundtrip["nbformat_minor"] == 5

    cells = nb_roundtrip["cells"]
    assert len(cells) >= 6
    assert cells[0]["cell_type"] == "markdown"

    all_sources = "\n".join("".join(cell["source"]) for cell in cells)
    for expected_snippet in (
        "/content/drive/MyDrive/whisper_lora",
        'drive.mount("/content/drive")',
        'load_dataset("audiofolder", data_dir="dataset")',
        'row["split"] == "train"',
        'row["split"] == "validation"',
        "LoraConfig",
        "Seq2SeqTrainer",
        "decoder_start_token_id",
        "use_reentrant",
        'gradient_checkpointing_kwargs={"use_reentrant": False}',
        "merge_and_unload",
        "outputs/merged_model",
    ):
        assert expected_snippet in all_sources
    assert "bos_token_id" not in all_sources

    # Verify every code cell (excluding IPython magic lines like %pip) is valid Python syntax
    for cell in cells:
        if cell["cell_type"] == "code":
            code_lines = [
                line for line in cell["source"] if not line.lstrip().startswith(("%", "!"))
            ]
            ast.parse("".join(code_lines))


@pytest.mark.parametrize(
    "bad_drive_root",
    [
        "",
        "/",
        "content/drive/MyDrive/whisper_lora",
        "\\content\\drive\\MyDrive\\whisper_lora",
        "/content/drive/../etc",
        "/content/drive/./whisper_lora",
        "/content/drive//whisper_lora",
        '/content/drive"; import os; #',
        "/content/drive'; import os; #",
        "/content/drive/$(id)",
        "/content/drive/`id`",
        "/content/drive/a\nb",
        "/content/drive/a\x00b",
        "/content/drive/a\tb",
    ],
)
def test_validate_drive_root_rejects_malicious_and_invalid_paths(bad_drive_root: str) -> None:
    with pytest.raises(ValidationError):
        validate_drive_root(bad_drive_root)


def test_colab_notebook_embeds_custom_drive_root_safely_via_json_dumps() -> None:
    custom_root = "/content/drive/My Drive/whisper_lora_v2/"
    nb = build_colab_notebook(ExportOptions(drive_root=custom_root))
    overview_src = "".join(nb["cells"][0]["source"])
    assert "My Drive/whisper_lora_v2" in overview_src
    assert "MyDrive/whisper_lora" not in overview_src
    mount_cell_src = "".join(nb["cells"][1]["source"])
    assert 'DRIVE_ROOT = "/content/drive/My Drive/whisper_lora_v2"' in mount_cell_src
    ast.parse(mount_cell_src)


@pytest.mark.parametrize(
    ("raw_lang", "expected_lang"),
    [
        ("ja-JP", "ja"),
        ("zh_CN", "zh"),
        ("EN", "en"),
    ],
)
def test_export_normalizes_regional_language_to_primary_subtag(
    raw_lang: str, expected_lang: str
) -> None:
    opts = validate_export_options(ExportOptions(language=raw_lang))
    assert opts.language == expected_lang

    cfg = build_train_config(ExportOptions(language=raw_lang))
    assert cfg["language"] == expected_lang

    nb = build_colab_notebook(ExportOptions(language=raw_lang))
    load_cell_src = "".join(nb["cells"][3]["source"])
    assert f'DEFAULT_LANGUAGE = "{expected_lang}"' in load_cell_src
    assert 'os.environ.setdefault("USE_HUB_KERNELS", "0")' in load_cell_src
    train_cell_src = "".join(nb["cells"][4]["source"])
    assert 'os.environ.setdefault("USE_HUB_KERNELS", "0")' in train_cell_src
