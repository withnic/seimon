"""Unit tests for seimon.features.script.service and model."""

import pytest

from seimon.features.script.model import MAX_UTTERANCE_LENGTH, UtteranceStatus
from seimon.features.script.service import (
    assign_utterance_ids,
    create_project,
    normalize_utterance_text,
    parse_script,
    project_from_dict,
    project_to_dict,
    summarize_project,
)
from seimon.shared.errors import ValidationError


class FakeClock:
    """Deterministic fake clock for tests."""

    def __init__(self, timestamp: str = "2026-12-06T16:30:00+09:00") -> None:
        self._timestamp = timestamp

    def now_iso(self) -> str:
        return self._timestamp


def test_parse_txt_skips_blank_comments_and_bom() -> None:
    content = (
        "\ufeff# comment line\n\n  おはようございます。 \n"
        "   # indented comment\n次のセリフ\tです。\n"
    )
    result = parse_script(content, ".txt")
    assert result == ["おはようございます。", "次のセリフです。"]


def test_parse_csv_with_text_and_transcription_columns() -> None:
    csv_text = '\ufeffid,text,note\n1,こんにちは,a\n2,"さようなら, また明日",b\n'
    assert parse_script(csv_text, ".csv") == ["こんにちは", "さようなら, また明日"]

    csv_trans = "transcription\nテスト発話\n"
    assert parse_script(csv_trans, ".csv") == ["テスト発話"]


def test_parse_jsonl_with_text_and_transcription_keys() -> None:
    jsonl = '{"text": "一行目"}\n\n{"transcription": "二行目"}\n'
    assert parse_script(jsonl, ".jsonl") == ["一行目", "二行目"]


def test_normalize_utterance_text_removes_control_chars_and_checks_length() -> None:
    assert normalize_utterance_text(" \ufeffabc\x00\t\r\ndef ") == "abcdef"
    exact_500 = "あ" * MAX_UTTERANCE_LENGTH
    assert normalize_utterance_text(exact_500) == exact_500

    with pytest.raises(ValidationError):
        normalize_utterance_text("あ" * (MAX_UTTERANCE_LENGTH + 1))

    with pytest.raises(ValidationError):
        normalize_utterance_text("\x00\t\n   ")


@pytest.mark.parametrize(
    ("content", "ext"),
    [
        ("# only comments\n\n   \n", ".txt"),
        ("id,note\n1,missing\n", ".csv"),
        ("text\n", ".csv"),
        ('{"other": "value"}\n', ".jsonl"),
        ("not-json\n", ".jsonl"),
        ("hello", ".md"),
    ],
)
def test_parse_script_rejects_invalid_or_empty_inputs(content: str, ext: str) -> None:
    with pytest.raises(ValidationError):
        parse_script(content, ext)


def test_assign_utterance_ids_padding() -> None:
    small = assign_utterance_ids(["a", "b"])
    assert [u.id for u in small] == ["001", "002"]

    large = assign_utterance_ids([f"line {i}" for i in range(1000)])
    assert large[0].id == "0001"
    assert large[-1].id == "1000"


def test_create_project_and_summarize() -> None:
    clock = FakeClock("2026-12-06T17:00:00+09:00")
    project = create_project(["一", "二", "三"], "demo_proj", "ja", clock)

    assert project.version == 1
    assert project.created_at == "2026-12-06T17:00:00+09:00"
    assert project.audio_spec.sample_rate == 16000
    assert project.audio_spec.channels == 1
    assert project.audio_spec.sample_width_bytes == 2

    project.utterances[0].status = UtteranceStatus.RECORDED
    project.utterances[0].duration_sec = 2.5
    project.utterances[1].status = UtteranceStatus.SKIPPED

    summary = summarize_project(project)
    assert summary.total == 3
    assert summary.recorded == 1
    assert summary.pending == 1
    assert summary.skipped == 1
    assert summary.total_duration_sec == 2.5


def test_project_from_dict_rejects_duplicate_ids_and_bad_version() -> None:
    clock = FakeClock()
    project = create_project(["a", "b"], "demo", "ja", clock)
    payload = project_to_dict(project)

    bad_version = dict(payload, version=2)
    with pytest.raises(ValidationError):
        project_from_dict(bad_version)

    dup_payload = project_to_dict(project)
    dup_payload["utterances"][1]["id"] = "001"
    with pytest.raises(ValidationError):
        project_from_dict(dup_payload)
