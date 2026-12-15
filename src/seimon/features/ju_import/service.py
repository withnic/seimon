"""Pure Core logic for validating ju manifests, planning merges, and applying them."""

import dataclasses
import json
from datetime import datetime
from typing import Any, cast

from seimon.features.ju_import.model import JU_SOURCE_NAME, ImportPlan, JuUtterance
from seimon.features.recording.service import expected_audio_relpath
from seimon.features.script.model import (
    PROJECT_SCHEMA_VERSION,
    AudioSpec,
    Project,
    Utterance,
    UtteranceStatus,
)
from seimon.features.script.service import (
    JU_SOURCE_PREFIX,
    is_valid_ju_id,
    normalize_utterance_text,
    split_lines,
    validate_language,
    validate_project_name,
)
from seimon.shared.errors import ValidationError

_MAX_REPR_LENGTH = 80


def _show(value: object) -> str:
    """Render an input value with control characters escaped and a bounded length."""
    text = repr(value)
    if len(text) > _MAX_REPR_LENGTH:
        return text[: _MAX_REPR_LENGTH - 3] + "..."
    return text


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant is not allowed: {token}")


def ju_source_id(ju_id: str) -> str:
    """Return the utterance source_id for a ju ID."""
    return f"{JU_SOURCE_PREFIX}{ju_id}"


def _parse_aware_datetime(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timezone is missing")
    return parsed


def _validate_manifest_object(decoded: Any) -> JuUtterance | str:
    """Return a JuUtterance (line_no=0) or a rejection reason for a decoded manifest line."""
    if not isinstance(decoded, dict):
        return "line must be a JSON object"
    obj = cast("dict[str, object]", decoded)

    source = obj.get("source")
    if source != JU_SOURCE_NAME:
        return f"'source' must be {JU_SOURCE_NAME!r}, got {_show(source)}"

    ju_id = obj.get("id")
    if not is_valid_ju_id(ju_id):
        return (
            f"invalid 'id' {_show(ju_id)} (expected 1-64 ASCII letters, digits, '_' or '-', "
            "not a Windows reserved name)"
        )

    expected_file = f"audio/{ju_id}.wav"
    file_name = obj.get("file_name")
    if file_name != expected_file:
        return f"'file_name' must be {expected_file!r}, got {_show(file_name)}"

    raw_text = obj.get("transcription")
    if not isinstance(raw_text, str):
        return f"'transcription' must be a string, got {_show(raw_text)}"
    try:
        text = normalize_utterance_text(raw_text)
    except ValidationError as exc:
        return f"invalid 'transcription': {exc}"

    recorded_at = obj.get("recorded_at")
    if not isinstance(recorded_at, str):
        return f"'recorded_at' must be a string, got {_show(recorded_at)}"
    try:
        _parse_aware_datetime(recorded_at)
    except ValueError as exc:
        return f"invalid 'recorded_at' {_show(recorded_at)}: {exc}"

    return JuUtterance(
        line_no=0,
        ju_id=ju_id,
        transcription=text,
        recorded_at=recorded_at,
        audio_relpath=expected_file,
    )


def parse_manifest_lines(text: str) -> tuple[list[JuUtterance], list[tuple[int, str]]]:
    """Validate ju_manifest.jsonl line by line, returning accepted utterances and rejections."""
    accepted: list[JuUtterance] = []
    rejected: list[tuple[int, str]] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(split_lines(text), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError) as exc:
            rejected.append((line_no, f"invalid JSON: {exc}"))
            continue

        result = _validate_manifest_object(obj)
        if isinstance(result, str):
            rejected.append((line_no, result))
            continue
        if result.ju_id in seen_ids:
            rejected.append((line_no, f"duplicate 'id' {_show(result.ju_id)} in manifest"))
            continue
        seen_ids.add(result.ju_id)
        accepted.append(dataclasses.replace(result, line_no=line_no))

    return accepted, rejected


def _add_order_key(utterance: JuUtterance) -> tuple[datetime, str]:
    return _parse_aware_datetime(utterance.recorded_at), utterance.ju_id


def plan_import(
    project: Project,
    utterances: list[JuUtterance],
    rejects: list[tuple[int, str]] | None = None,
) -> ImportPlan:
    """Plan a merge of validated ju utterances into project keyed by source_id."""
    by_source: dict[str, Utterance] = {
        u.source_id: u for u in project.utterances if u.source_id is not None
    }
    plan = ImportPlan(reject=sorted(rejects or [], key=lambda item: item[0]))

    to_add: list[JuUtterance] = []
    for ju in utterances:
        existing = by_source.get(ju_source_id(ju.ju_id))
        if existing is None:
            to_add.append(ju)
        elif existing.text != ju.transcription:
            plan.update.append((existing.id, ju.transcription))
        else:
            plan.skip.append(ju)

    plan.add = sorted(to_add, key=_add_order_key)
    return plan


def next_utterance_ids(project: Project, count: int) -> list[str]:
    """Return count new sequential utterance IDs following the current maximum."""
    if count < 0:
        raise ValidationError("count must be non-negative")
    existing = [u.id for u in project.utterances]
    start = max((int(uid) for uid in existing), default=0) + 1
    width = max([3, *(len(uid) for uid in existing)])
    return [f"{n:0{width}d}" for n in range(start, start + count)]


def apply_plan(
    project: Project,
    plan: ImportPlan,
    durations: dict[str, float],
    now_iso: str,
) -> Project:
    """Return a new Project with plan applied; the input project is not modified."""
    utterances = [dataclasses.replace(u) for u in project.utterances]
    if not plan.has_changes:
        return dataclasses.replace(project, utterances=utterances)

    by_id = {u.id: u for u in utterances}
    for utterance_id, new_text in plan.update:
        target = by_id.get(utterance_id)
        if target is None:
            raise ValidationError(f"Utterance ID '{utterance_id}' does not exist in project")
        target.text = new_text

    new_ids = next_utterance_ids(project, len(plan.add))
    for new_id, ju in zip(new_ids, plan.add, strict=True):
        duration = durations.get(ju.ju_id)
        if duration is None:
            raise ValidationError(f"Missing audio duration for ju ID {ju.ju_id!r}")
        utterances.append(
            Utterance(
                id=new_id,
                text=ju.transcription,
                status=UtteranceStatus.RECORDED,
                audio_relpath=expected_audio_relpath(new_id),
                duration_sec=round(float(duration), 6),
                recorded_at=ju.recorded_at,
                retake_count=0,
                source_id=ju_source_id(ju.ju_id),
            )
        )

    return dataclasses.replace(project, updated_at=now_iso, utterances=utterances)


def new_empty_project(project_name: str, language: str, now_iso: str) -> Project:
    """Create an empty Project to receive imported ju utterances."""
    return Project(
        version=PROJECT_SCHEMA_VERSION,
        project_name=validate_project_name(project_name),
        language=validate_language(language),
        created_at=now_iso,
        updated_at=now_iso,
        audio_spec=AudioSpec(),
        utterances=[],
    )
