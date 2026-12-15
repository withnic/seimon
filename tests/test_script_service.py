"""Unit tests for seimon.features.script.service and model."""

import pytest

from seimon.features.script.model import (
    MAX_LANGUAGE_LENGTH,
    MAX_PROJECT_NAME_LENGTH,
    MAX_UTTERANCE_LENGTH,
    UtteranceStatus,
)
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


def test_project_from_dict_rejects_invalid_status_and_non_standard_audio_spec() -> None:
    clock = FakeClock()
    project = create_project(["a"], "demo", "ja", clock)

    bad_status_payload = project_to_dict(project)
    bad_status_payload["utterances"][0]["status"] = "done"
    with pytest.raises(ValidationError):
        project_from_dict(bad_status_payload)

    for field, bad_value in (("sample_rate", 44100), ("channels", 2), ("sample_width_bytes", 4)):
        bad_spec_payload = project_to_dict(project)
        bad_spec_payload["audio_spec"][field] = bad_value
        with pytest.raises(ValidationError):
            project_from_dict(bad_spec_payload)


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "bad\nname",
        "bad\tname",
        "bad\x00name",
        "bad\u2028name",
        "a" * (MAX_PROJECT_NAME_LENGTH + 1),
    ],
)
def test_project_name_rejects_control_chars_empty_and_oversized(bad_name: str) -> None:
    clock = FakeClock()
    with pytest.raises(ValidationError):
        create_project(["a"], bad_name, "ja", clock)

    valid_payload = project_to_dict(create_project(["a"], "valid", "ja", clock))
    valid_payload["project_name"] = bad_name
    with pytest.raises(ValidationError):
        project_from_dict(valid_payload)


def test_parse_script_does_not_split_on_u2028() -> None:
    assert parse_script('{"text": "a\u2028b"}\n', ".jsonl") == ["a\u2028b"]
    assert parse_script("a\u2028b\n", ".txt") == ["a\u2028b"]
    assert parse_script("text\na\u2028b\n", ".csv") == ["a\u2028b"]


def test_parse_csv_converts_csv_error_to_validation_error() -> None:
    oversized_csv = 'text\n"' + ("a" * 200_000) + '"\n'
    with pytest.raises(ValidationError):
        parse_script(oversized_csv, ".csv")

    assert parse_script("text\na\x00b\n", ".csv") == ["ab"]


@pytest.mark.parametrize(
    "bad_id",
    [
        "../../evil",
        "CON",
        "a/b",
        "01",
        "abc",
        "001\n",
        "００１",
    ],
)
def test_project_from_dict_rejects_invalid_utterance_id(bad_id: str) -> None:
    clock = FakeClock()
    payload = project_to_dict(create_project(["a"], "demo", "ja", clock))
    payload["utterances"][0]["id"] = bad_id
    with pytest.raises(ValidationError):
        project_from_dict(payload)


def test_project_from_dict_accepts_three_or_more_ascii_digits_id() -> None:
    clock = FakeClock()
    payload = project_to_dict(create_project(["a", "b"], "demo", "ja", clock))
    payload["utterances"][0]["id"] = "001"
    payload["utterances"][1]["id"] = "1000"
    loaded = project_from_dict(payload)
    assert [u.id for u in loaded.utterances] == ["001", "1000"]


@pytest.mark.parametrize(
    "bad_lang",
    [
        "",
        "   ",
        "j\ta",
        "ja\u0007",
        "ja\u2028",
        "ja\n",
        "j",
        "a" * (MAX_LANGUAGE_LENGTH + 1),
        "ja;evil",
        "../ja",
    ],
)
def test_language_rejects_control_chars_and_invalid_formats(bad_lang: str) -> None:
    clock = FakeClock()
    with pytest.raises(ValidationError):
        create_project(["a"], "demo", bad_lang, clock)

    valid_payload = project_to_dict(create_project(["a"], "demo", "ja", clock))
    valid_payload["language"] = bad_lang
    with pytest.raises(ValidationError):
        project_from_dict(valid_payload)


@pytest.mark.parametrize("good_lang", ["ja", "en", "zh-CN", "en_US"])
def test_language_accepts_valid_codes(good_lang: str) -> None:
    clock = FakeClock()
    project = create_project(["a"], "demo", good_lang, clock)
    assert project.language == good_lang
    assert project_from_dict(project_to_dict(project)).language == good_lang


def test_project_from_dict_enforces_status_field_consistency() -> None:
    clock = FakeClock()

    for missing_field in ("audio_relpath", "duration_sec", "recorded_at"):
        payload = project_to_dict(create_project(["a"], "demo", "ja", clock))
        payload["utterances"][0].update(
            {
                "status": "recorded",
                "audio_relpath": "audio/001.wav",
                "duration_sec": 1.2,
                "recorded_at": "2026-12-06T16:30:00+09:00",
            }
        )
        payload["utterances"][0][missing_field] = None
        with pytest.raises(ValidationError):
            project_from_dict(payload)

    for extra_field, extra_value in (
        ("audio_relpath", "audio/001.wav"),
        ("duration_sec", 1.2),
        ("recorded_at", "2026-12-06T16:30:00+09:00"),
    ):
        payload = project_to_dict(create_project(["a"], "demo", "ja", clock))
        payload["utterances"][0][extra_field] = extra_value
        with pytest.raises(ValidationError):
            project_from_dict(payload)

    skipped_none = project_to_dict(create_project(["a"], "demo", "ja", clock))
    skipped_none["utterances"][0]["status"] = "skipped"
    assert project_from_dict(skipped_none).utterances[0].status == UtteranceStatus.SKIPPED

    skipped_with_audio = project_to_dict(create_project(["a"], "demo", "ja", clock))
    skipped_with_audio["utterances"][0].update(
        {
            "status": "skipped",
            "audio_relpath": "audio/001.wav",
            "duration_sec": 1.2,
            "recorded_at": "2026-12-06T16:30:00+09:00",
        }
    )
    assert project_from_dict(skipped_with_audio).utterances[0].status == UtteranceStatus.SKIPPED


def test_parse_jsonl_rejects_deep_nesting_and_non_standard_constants() -> None:
    deep_jsonl = '{"text":' + ("[" * 200_000) + "}"
    with pytest.raises(ValidationError):
        parse_script(deep_jsonl, ".jsonl")

    for bad_const in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValidationError):
            parse_script(f'{{"text": "ok", "extra": {bad_const}}}\n', ".jsonl")


@pytest.mark.parametrize("bad_duration", [float("nan"), float("inf"), float("-inf")])
def test_project_from_dict_rejects_non_finite_duration(bad_duration: float) -> None:
    clock = FakeClock()
    payload = project_to_dict(create_project(["a"], "demo", "ja", clock))
    payload["utterances"][0].update(
        {
            "status": "recorded",
            "audio_relpath": "audio/001.wav",
            "duration_sec": bad_duration,
            "recorded_at": "2026-12-06T16:30:00+09:00",
        }
    )
    with pytest.raises(ValidationError):
        project_from_dict(payload)


def test_parse_jsonl_rejects_oversized_integer_digits() -> None:
    huge_int_jsonl = f'{{"text": "a", "n": {"1" * 5000}}}\n'
    with pytest.raises(ValidationError):
        parse_script(huge_int_jsonl, ".jsonl")


def _base_manifest_dict() -> dict:
    project = create_project(["one", "two"], "demo", "ja", FakeClock())
    return project_to_dict(project)


def test_source_id_absent_is_not_written_and_roundtrips_unchanged() -> None:
    data = _base_manifest_dict()
    assert all("source_id" not in u for u in data["utterances"])
    project = project_from_dict(data)
    assert all(u.source_id is None for u in project.utterances)
    assert project_to_dict(project) == data


def test_source_id_roundtrips_when_present() -> None:
    data = _base_manifest_dict()
    data["utterances"][0]["source_id"] = "ju:rec-1765170000000_3"
    project = project_from_dict(data)
    assert project.utterances[0].source_id == "ju:rec-1765170000000_3"
    assert project.utterances[1].source_id is None
    assert project_to_dict(project) == data


@pytest.mark.parametrize(
    "bad_source_id",
    [None, 123, "", "rec-1", "hf:rec-1", "ju:", "ju:bad id", "ju:con", "ju:" + "a" * 65, "ju:あ"],
)
def test_project_from_dict_rejects_invalid_source_id(bad_source_id: object) -> None:
    data = _base_manifest_dict()
    data["utterances"][0]["source_id"] = bad_source_id
    with pytest.raises(ValidationError):
        project_from_dict(data)


def test_project_from_dict_rejects_duplicate_source_id() -> None:
    data = _base_manifest_dict()
    data["utterances"][0]["source_id"] = "ju:a1"
    data["utterances"][1]["source_id"] = "ju:a1"
    with pytest.raises(ValidationError, match="Duplicate source_id"):
        project_from_dict(data)
