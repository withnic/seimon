"""Unit tests for seimon.features.ju_import Core service."""

import copy
import json

import pytest

from seimon.features.ju_import.model import ImportPlan, JuUtterance
from seimon.features.ju_import.service import (
    apply_plan,
    new_empty_project,
    next_utterance_ids,
    parse_manifest_lines,
    plan_import,
)
from seimon.features.script.model import Project, Utterance, UtteranceStatus
from seimon.features.script.service import project_from_dict, project_to_dict
from seimon.shared.errors import ValidationError

NOW = "2026-12-15T10:00:00+09:00"


def _line(ju_id: str = "rec-1", **overrides: object) -> str:
    obj: dict[str, object] = {
        "source": "ju",
        "id": ju_id,
        "file_name": f"audio/{ju_id}.wav",
        "transcription": f"text {ju_id}",
        "recorded_at": "2026-12-01T10:00:00Z",
    }
    obj.update(overrides)
    return json.dumps(obj, ensure_ascii=False)


def _ju(ju_id: str, text: str = "hello", recorded_at: str = "2026-12-01T10:00:00Z") -> JuUtterance:
    return JuUtterance(
        line_no=1,
        ju_id=ju_id,
        transcription=text,
        recorded_at=recorded_at,
        audio_relpath=f"audio/{ju_id}.wav",
    )


def _project(utterances: list[Utterance]) -> Project:
    project = new_empty_project("demo", "ja", "2026-12-01T00:00:00+09:00")
    project.utterances = utterances
    return project


# ---- parse_manifest_lines ---------------------------------------------------------------


def test_parse_manifest_accepts_valid_lines_and_skips_blank_lines() -> None:
    text = "\r\n".join([_line("a1"), "   ", "", _line("b_2", transcription="  hi\x07 ")]) + "\r"
    accepted, rejected = parse_manifest_lines(text)
    assert rejected == []
    assert [(u.line_no, u.ju_id) for u in accepted] == [(1, "a1"), (4, "b_2")]
    assert accepted[1].transcription == "hi"
    assert accepted[1].audio_relpath == "audio/b_2.wav"


def test_parse_manifest_does_not_split_on_u2028() -> None:
    text = _line("a1", transcription="one two") + "\n" + _line("a2")
    accepted, rejected = parse_manifest_lines(text)
    assert rejected == []
    assert [u.ju_id for u in accepted] == ["a1", "a2"]


@pytest.mark.parametrize(
    ("bad_line", "reason_part"),
    [
        (_line("x", source="hf"), "'source'"),
        (_line("x").replace('"source": "ju", ', ""), "'source'"),
        (_line("bad id"), "invalid 'id'"),
        (_line("CON"), "invalid 'id'"),
        (_line("lpt9"), "invalid 'id'"),
        (_line("a" * 65), "invalid 'id'"),
        (_line("ｘ"), "invalid 'id'"),
        (_line("x", id=5), "invalid 'id'"),
        (_line("x", file_name="audio/../x.wav"), "'file_name'"),
        (_line("x", file_name="audio/X.wav"), "'file_name'"),
        (_line("x", file_name="x.wav"), "'file_name'"),
        (_line("x", transcription=""), "'transcription'"),
        (_line("x", transcription="\x01\x02"), "'transcription'"),
        (_line("x", transcription="あ" * 501), "'transcription'"),
        (_line("x", transcription=None), "'transcription'"),
        (_line("x", recorded_at="2026-12-01T10:00:00"), "'recorded_at'"),
        (_line("x", recorded_at="yesterday"), "'recorded_at'"),
        (_line("x", recorded_at=1765170000), "'recorded_at'"),
        ('{"source": "ju", "id": ', "invalid JSON"),
        ('{"source": "ju", "id": "x", "n": NaN}', "invalid JSON"),
        ("[1, 2]", "JSON object"),
        ("[" * 100000 + "]" * 100000, "invalid JSON"),
    ],
)
def test_parse_manifest_rejects_only_the_bad_line(bad_line: str, reason_part: str) -> None:
    text = "\n".join([_line("ok1"), bad_line, _line("ok2")])
    accepted, rejected = parse_manifest_lines(text)
    assert [u.ju_id for u in accepted] == ["ok1", "ok2"]
    assert len(rejected) == 1
    assert rejected[0][0] == 2
    assert reason_part in rejected[0][1]


def test_parse_manifest_reason_escapes_control_characters() -> None:
    _, rejected = parse_manifest_lines(_line("x", source="j\x1bu"))
    assert "\x1b" not in rejected[0][1]
    assert "\\x1b" in rejected[0][1]


def test_parse_manifest_rejects_later_duplicate_id_case_sensitively() -> None:
    text = "\n".join([_line("Ab"), _line("ab"), _line("Ab", transcription="again")])
    accepted, rejected = parse_manifest_lines(text)
    assert [u.ju_id for u in accepted] == ["Ab", "ab"]
    assert accepted[0].transcription == "text Ab"
    assert rejected[0][0] == 3
    assert "duplicate" in rejected[0][1]


# ---- plan_import ------------------------------------------------------------------------


def _imported(uid: str, ju_id: str, text: str) -> Utterance:
    return Utterance(
        id=uid,
        text=text,
        status=UtteranceStatus.RECORDED,
        audio_relpath=f"audio/{uid}.wav",
        duration_sec=1.0,
        recorded_at="2026-12-01T10:00:00Z",
        source_id=f"ju:{ju_id}",
    )


def test_plan_import_adds_updates_and_skips() -> None:
    project = _project(
        [
            Utterance(id="001", text="script line"),
            _imported("002", "same", "unchanged"),
            _imported("003", "edit", "old text"),
        ]
    )
    plan = plan_import(
        project,
        [_ju("same", "unchanged"), _ju("edit", "new text"), _ju("fresh", "brand new")],
        [(9, "later"), (2, "earlier")],
    )
    assert [u.ju_id for u in plan.add] == ["fresh"]
    assert plan.update == [("003", "new text")]
    assert [u.ju_id for u in plan.skip] == ["same"]
    assert plan.reject == [(2, "earlier"), (9, "later")]
    assert plan.has_changes


def test_plan_import_orders_additions_by_datetime_not_string() -> None:
    # 09:30+09:00 == 00:30Z, earlier than 01:00Z even though the string sorts later.
    utterances = [
        _ju("z-late", recorded_at="2026-12-01T01:00:00Z"),
        _ju("a-early", recorded_at="2026-12-01T09:30:00+09:00"),
        _ju("b-tie", recorded_at="2026-12-01T01:00:00+00:00"),
        _ju("a-tie", recorded_at="2026-12-01T10:00:00+09:00"),
    ]
    plan = plan_import(_project([]), utterances)
    assert [u.ju_id for u in plan.add] == ["a-early", "a-tie", "b-tie", "z-late"]


def test_plan_without_changes() -> None:
    project = _project([_imported("001", "x", "same")])
    plan = plan_import(project, [_ju("x", "same")])
    assert not plan.has_changes
    result = apply_plan(project, plan, {}, NOW)
    assert result == project
    assert result.updated_at == project.updated_at


# ---- next_utterance_ids -----------------------------------------------------------------


def test_next_utterance_ids_from_empty_project() -> None:
    assert next_utterance_ids(_project([]), 3) == ["001", "002", "003"]


def test_next_utterance_ids_rolls_over_999_to_1000() -> None:
    project = _project([Utterance(id="001", text="a"), Utterance(id="999", text="b")])
    assert next_utterance_ids(project, 2) == ["1000", "1001"]


def test_next_utterance_ids_keeps_existing_width() -> None:
    project = _project([Utterance(id="0005", text="a"), Utterance(id="002", text="b")])
    assert next_utterance_ids(project, 1) == ["0006"]
    assert next_utterance_ids(project, 0) == []


# ---- apply_plan -------------------------------------------------------------------------


def test_apply_plan_returns_new_project_without_mutating_input() -> None:
    project = _project([Utterance(id="001", text="script"), _imported("002", "e", "old")])
    snapshot = copy.deepcopy(project)
    plan = ImportPlan(
        add=[_ju("n2", "second", "2026-12-02T00:00:00Z"), _ju("n1", "first")],
        update=[("002", "new")],
    )
    result = apply_plan(project, plan, {"n1": 1.25, "n2": 0.5}, NOW)

    assert project == snapshot
    assert result.updated_at == NOW
    assert [u.id for u in result.utterances] == ["001", "002", "003", "004"]
    assert result.utterances[1].text == "new"
    assert result.utterances[1].status == UtteranceStatus.RECORDED
    added = result.utterances[2]
    assert added.text == "second"
    assert added.source_id == "ju:n2"
    assert added.status == UtteranceStatus.RECORDED
    assert added.audio_relpath == "audio/003.wav"
    assert added.duration_sec == 0.5
    assert added.recorded_at == "2026-12-02T00:00:00Z"
    assert added.retake_count == 0
    # The result serializes and re-validates.
    assert project_from_dict(project_to_dict(result)) == result


def test_apply_plan_requires_duration_and_known_update_target() -> None:
    project = _project([])
    with pytest.raises(ValidationError):
        apply_plan(project, ImportPlan(add=[_ju("n1")]), {}, NOW)
    with pytest.raises(ValidationError):
        apply_plan(project, ImportPlan(update=[("001", "x")]), {}, NOW)


def test_new_empty_project_validates_name_and_language() -> None:
    project = new_empty_project(" demo ", "ja", NOW)
    assert project.project_name == "demo"
    assert project.utterances == []
    with pytest.raises(ValidationError):
        new_empty_project("", "ja", NOW)
    with pytest.raises(ValidationError):
        new_empty_project("demo", "j", NOW)
