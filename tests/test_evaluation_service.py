"""Unit tests for evaluation Core logic (Japanese normalization, CER, report building)."""

import pytest

from seimon.features.evaluation.model import EVAL_REPORT_SCHEMA_VERSION, EvalItem
from seimon.features.evaluation.service import (
    build_eval_report,
    calculate_cer,
    compute_cer,
    levenshtein_distance,
    normalize_japanese_text,
    select_validation_items_from_dataset,
    select_validation_items_from_project,
)
from seimon.features.script.service import create_project
from seimon.features.training.model import DatasetRowSummary
from seimon.shared.errors import SecurityBoundaryError, ValidationError


class FakeClock:
    """Deterministic fake clock for evaluation tests."""

    def now_iso(self) -> str:
        return "2026-12-06T20:00:00+09:00"


def test_normalize_japanese_text_nfkc_and_options() -> None:
    raw = "　ＡＢＣ１２３ ﾊﾝｶｸ、テスト。！？  "
    assert normalize_japanese_text(raw) == "ABC123 ハンカク、テスト。!?"
    assert normalize_japanese_text(raw, remove_punctuation=True) == "ABC123 ハンカクテスト"
    assert (
        normalize_japanese_text(raw, remove_punctuation=True, remove_whitespace=True)
        == "ABC123ハンカクテスト"
    )


def test_levenshtein_distance_and_cer_operations() -> None:
    # Exact match
    assert levenshtein_distance("おはようございます", "おはようございます") == 0
    assert calculate_cer("おはようございます", "おはようございます") == 0.0

    # Substitution: あいう -> あえう (1 / 3)
    assert levenshtein_distance("あいう", "あえう") == 1
    assert calculate_cer("あいう", "あえう") == pytest.approx(1 / 3)

    # Insertion: あいう -> あいうえ (1 / 3)
    assert levenshtein_distance("あいう", "あいうえ") == 1
    assert calculate_cer("あいう", "あいうえ") == pytest.approx(1 / 3)

    # Deletion: あいう -> あい (1 / 3)
    assert levenshtein_distance("あいう", "あい") == 1
    assert calculate_cer("あいう", "あい") == pytest.approx(1 / 3)


def test_compute_cer_handles_empty_reference_without_zero_division() -> None:
    cer_both_empty, dist_both_empty, ref_len_empty = compute_cer("", "")
    assert cer_both_empty == 0.0
    assert dist_both_empty == 0
    assert ref_len_empty == 0

    cer_non_empty_hyp, dist_hyp, ref_len_zero = compute_cer("   ", "あい")
    assert cer_non_empty_hyp == 1.0
    assert dist_hyp == 2
    assert ref_len_zero == 0

    cer_punct_only, _, _ = compute_cer("。。", "、", remove_punctuation=True)
    assert cer_punct_only == 0.0


def test_build_eval_report_corpus_cer_and_base_comparison() -> None:
    items = (
        EvalItem("001", "audio/001.wav", "あいうえお"),  # len=5
        EvalItem("002", "audio/002.wav", "かきくけこさしすせそ"),  # len=10
    )
    # target: sample1 dist=1 (cer=0.2), sample2 dist=0 (cer=0.0)
    # target mean_cer = 0.1, corpus_cer = 1 / 15
    target_hyps = ("あいうえか", "かきくけこさしすせそ")
    # base: sample1 dist=2 (cer=0.4), sample2 dist=1 (cer=0.1)
    # base mean_cer = 0.25, corpus_cer = 3 / 15 = 0.2
    base_hyps = ("あいうかか", "かきくけこさしすせさ")

    report = build_eval_report(
        items,
        target_hyps,
        model_id="outputs/merged_model",
        language="ja-JP",
        clock=FakeClock(),
        base_hypotheses=base_hyps,
        base_model_id="openai/whisper-large-v3-turbo",
    )

    assert report.version == EVAL_REPORT_SCHEMA_VERSION
    assert report.language == "ja"
    assert report.created_at == "2026-12-06T20:00:00+09:00"
    assert report.target_summary.sample_count == 2
    assert report.target_summary.mean_cer == pytest.approx(0.1)
    assert report.target_summary.corpus_cer == pytest.approx(1 / 15)

    assert report.base_summary is not None
    assert report.base_summary.mean_cer == pytest.approx(0.25)
    assert report.base_summary.corpus_cer == pytest.approx(3 / 15)
    assert report.cer_delta == pytest.approx((1 / 15) - (3 / 15))
    assert report.cer_delta < 0  # negative delta means improvement

    payload = report.to_dict()
    assert payload["version"] == 1
    assert payload["target_summary"]["model_id"] == "outputs/merged_model"
    assert payload["base_summary"]["model_id"] == "openai/whisper-large-v3-turbo"
    assert len(payload["samples"]) == 2
    assert payload["samples"][0]["base_hypothesis"] == "あいうかか"


def test_build_eval_report_without_base_model_sets_null_fields() -> None:
    items = (EvalItem("001", "audio/001.wav", "テスト"),)
    report = build_eval_report(
        items,
        ("テスト",),
        model_id="outputs/merged_model",
        language="ja",
        clock=FakeClock(),
    )
    payload = report.to_dict()
    assert payload["base_summary"] is None
    assert payload["cer_delta"] is None
    assert payload["samples"][0]["base_hypothesis"] is None
    assert payload["samples"][0]["base_cer"] is None


def test_build_eval_report_validation_errors_and_empty_targets() -> None:
    with pytest.raises(ValidationError, match="0 samples"):
        build_eval_report(
            (),
            (),
            model_id="outputs/merged_model",
            language="ja",
            clock=FakeClock(),
        )

    items = (EvalItem("001", "audio/001.wav", "テスト"),)
    with pytest.raises(ValidationError, match="Hypothesis count"):
        build_eval_report(
            items,
            (),
            model_id="outputs/merged_model",
            language="ja",
            clock=FakeClock(),
        )

    with pytest.raises(ValidationError, match="both be provided"):
        build_eval_report(
            items,
            ("テスト",),
            model_id="outputs/merged_model",
            language="ja",
            clock=FakeClock(),
            base_hypotheses=("テスト",),
        )

    with pytest.raises(SecurityBoundaryError, match="NUL"):
        build_eval_report(
            items,
            ("テスト",),
            model_id="outputs/\x00merged",
            language="ja",
            clock=FakeClock(),
        )


def test_select_validation_items_from_dataset_and_project_errors() -> None:
    rows_no_val = (DatasetRowSummary("audio/001.wav", "テスト", "train"),)
    with pytest.raises(ValidationError, match="No validation samples"):
        select_validation_items_from_dataset(rows_no_val)

    rows_ok = (
        DatasetRowSummary("audio/001.wav", "一", "train"),
        DatasetRowSummary("audio/002.wav", "二", "validation"),
    )
    selected = select_validation_items_from_dataset(rows_ok)
    assert len(selected) == 1
    assert selected[0].utterance_id == "002"
    assert selected[0].reference == "二"

    project = create_project(["一", "二"], project_name="p", language="ja", clock=FakeClock())
    with pytest.raises(ValidationError, match="At least 2 recorded"):
        select_validation_items_from_project(project)
