"""Pure Core logic for script parsing, validation, project creation, and serialization."""

import csv
import json
import math
import re
import unicodedata
from typing import Any, TypeGuard

from seimon.features.script.model import (
    MAX_LANGUAGE_LENGTH,
    MAX_PROJECT_NAME_LENGTH,
    MAX_UTTERANCE_LENGTH,
    MIN_UTTERANCE_LENGTH,
    PROJECT_SCHEMA_VERSION,
    AudioSpec,
    Project,
    ProjectStatusSummary,
    Utterance,
    UtteranceStatus,
)
from seimon.shared.clock import Clock
from seimon.shared.errors import ValidationError

_SUPPORTED_EXTENSIONS = frozenset({".txt", ".csv", ".jsonl"})


_DISALLOWED_NAME_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})
_UTTERANCE_ID_RE = re.compile(r"[0-9]{3,}")
_LANGUAGE_RE = re.compile(r"[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]{1,8})?")
_JU_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
JU_SOURCE_PREFIX = "ju:"


def is_valid_ju_id(raw: object) -> TypeGuard[str]:
    """Return True if raw is an ASCII ju ID (1-64 chars) that is not a Windows reserved name."""
    return (
        isinstance(raw, str)
        and _JU_ID_RE.fullmatch(raw) is not None
        and raw.upper() not in _WINDOWS_RESERVED_NAMES
    )


def validate_source_id(raw: object) -> str:
    """Validate an utterance source_id of the form 'ju:<ju id>'."""
    if not isinstance(raw, str):
        raise ValidationError(f"source_id must be a string, got {raw!r}")
    if not raw.startswith(JU_SOURCE_PREFIX):
        raise ValidationError(f"source_id must start with {JU_SOURCE_PREFIX!r}: {raw!r}")
    if not is_valid_ju_id(raw[len(JU_SOURCE_PREFIX) :]):
        raise ValidationError(f"source_id has an invalid ju ID: {raw!r}")
    return raw


def validate_utterance_id(raw: str) -> str:
    """Validate that utterance id consists of at least 3 ASCII digits."""
    if not isinstance(raw, str) or _UTTERANCE_ID_RE.fullmatch(raw) is None:
        raise ValidationError(f"Invalid utterance ID: {raw!r} (expected 3 or more ASCII digits)")
    return raw


def validate_language(raw: str) -> str:
    """Validate and trim language code, rejecting control chars and invalid formats."""
    if not isinstance(raw, str):
        raise ValidationError("Language must be a string")

    for ch in raw:
        if ch == "\ufeff" or unicodedata.category(ch) in _DISALLOWED_NAME_CATEGORIES:
            raise ValidationError("Language must not contain control characters")

    cleaned = raw.strip()
    if not cleaned:
        raise ValidationError("Language must not be empty")
    if len(cleaned) > MAX_LANGUAGE_LENGTH:
        raise ValidationError(
            f"Language exceeds maximum length ({len(cleaned)} > {MAX_LANGUAGE_LENGTH})"
        )
    if _LANGUAGE_RE.fullmatch(cleaned) is None:
        raise ValidationError(
            f"Invalid language code: {cleaned!r} (expected e.g. 'ja', 'en', 'zh-CN')"
        )
    return cleaned


def validate_project_name(raw: str) -> str:
    """Validate and trim project_name, rejecting control chars and oversized values."""
    if not isinstance(raw, str):
        raise ValidationError("Project name must be a string")

    for ch in raw:
        if ch == "\ufeff" or unicodedata.category(ch) in _DISALLOWED_NAME_CATEGORIES:
            raise ValidationError("Project name must not contain control characters")

    cleaned = raw.strip()
    if not cleaned:
        raise ValidationError("Project name must not be empty")
    if len(cleaned) > MAX_PROJECT_NAME_LENGTH:
        raise ValidationError(
            f"Project name exceeds maximum length ({len(cleaned)} > {MAX_PROJECT_NAME_LENGTH})"
        )
    return cleaned


def split_lines(content: str) -> list[str]:
    """Split text strictly on LF/CRLF/CR without splitting on U+2028 or other Unicode separators."""
    return content.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def normalize_utterance_text(raw: str) -> str:
    """Strip BOM and control characters, trim whitespace, and validate length (1-500 chars)."""
    if not isinstance(raw, str):
        raise ValidationError("Utterance text must be a string")

    cleaned = "".join(
        ch for ch in raw if ch != "\ufeff" and unicodedata.category(ch) != "Cc"
    ).strip()

    if len(cleaned) < MIN_UTTERANCE_LENGTH:
        raise ValidationError("Utterance text must not be empty after normalization")
    if len(cleaned) > MAX_UTTERANCE_LENGTH:
        raise ValidationError(
            f"Utterance text exceeds maximum length ({len(cleaned)} > {MAX_UTTERANCE_LENGTH})"
        )
    return cleaned


def parse_script(content: str, ext: str) -> list[str]:
    """Parse script text (.txt, .csv, or .jsonl) into a non-empty list of normalized texts."""
    ext_lower = ext.lower()
    if ext_lower not in _SUPPORTED_EXTENSIONS:
        raise ValidationError(f"Unsupported script extension: {ext}")

    body = content.lstrip("\ufeff")
    if ext_lower == ".txt":
        texts = _parse_txt(body)
    elif ext_lower == ".csv":
        texts = _parse_csv(body)
    else:
        texts = _parse_jsonl(body)

    if not texts:
        raise ValidationError("Script contains zero utterances")
    return texts


def _parse_txt(content: str) -> list[str]:
    texts: list[str] = []
    for raw_line in split_lines(content):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        texts.append(normalize_utterance_text(stripped))
    return texts


def _parse_csv(content: str) -> list[str]:
    lines = split_lines(content)
    if lines and lines[-1] == "":
        lines = lines[:-1]
    reader = csv.DictReader([line + "\n" for line in lines])
    try:
        fieldnames = reader.fieldnames or []
    except csv.Error as exc:
        raise ValidationError(f"Invalid CSV header at line 1: {exc}") from exc

    if "text" in fieldnames:
        column = "text"
    elif "transcription" in fieldnames:
        column = "transcription"
    else:
        raise ValidationError("CSV script must contain a 'text' or 'transcription' column")

    texts: list[str] = []
    row_index = 2
    while True:
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValidationError(f"Invalid CSV at line {row_index}: {exc}") from exc
        value = row.get(column)
        if value is None:
            raise ValidationError(f"Missing '{column}' value at CSV line {row_index}")
        texts.append(normalize_utterance_text(value))
        row_index += 1
    return texts


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(f"Non-standard JSON constant is not allowed: {token}")


def _parse_jsonl(content: str) -> list[str]:
    texts: list[str] = []
    for line_no, raw_line in enumerate(split_lines(content), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError) as exc:
            raise ValidationError(f"Invalid JSONL at line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValidationError(f"JSONL line {line_no} must be a JSON object")

        if "text" in obj and obj["text"] is not None:
            raw_text = obj["text"]
        elif "transcription" in obj and obj["transcription"] is not None:
            raw_text = obj["transcription"]
        else:
            raise ValidationError(
                f"JSONL line {line_no} must contain a 'text' or 'transcription' string"
            )

        if not isinstance(raw_text, str):
            raise ValidationError(f"JSONL line {line_no} utterance field must be a string")
        texts.append(normalize_utterance_text(raw_text))
    return texts


def assign_utterance_ids(texts: list[str]) -> list[Utterance]:
    """Assign zero-padded sequential IDs (at least 3 digits) to utterance texts."""
    if not texts:
        raise ValidationError("Cannot assign IDs to empty utterance list")

    width = max(3, len(str(len(texts))))
    return [Utterance(id=f"{idx:0{width}d}", text=text) for idx, text in enumerate(texts, start=1)]


def create_project(
    texts: list[str],
    project_name: str,
    language: str,
    clock: Clock,
) -> Project:
    """Create a new Project entity from parsed utterance texts."""
    clean_name = validate_project_name(project_name)
    clean_lang = validate_language(language)

    now = clock.now_iso()
    utterances = assign_utterance_ids(texts)
    return Project(
        version=PROJECT_SCHEMA_VERSION,
        project_name=clean_name,
        language=clean_lang,
        created_at=now,
        updated_at=now,
        audio_spec=AudioSpec(),
        utterances=utterances,
    )


def summarize_project(project: Project) -> ProjectStatusSummary:
    """Compute progress counts and total recorded audio duration for a Project."""
    recorded = 0
    pending = 0
    skipped = 0
    total_duration = 0.0

    for utterance in project.utterances:
        if utterance.status == UtteranceStatus.RECORDED:
            recorded += 1
            if utterance.duration_sec is not None:
                total_duration += utterance.duration_sec
        elif utterance.status == UtteranceStatus.PENDING:
            pending += 1
        elif utterance.status == UtteranceStatus.SKIPPED:
            skipped += 1

    return ProjectStatusSummary(
        total=len(project.utterances),
        recorded=recorded,
        pending=pending,
        skipped=skipped,
        total_duration_sec=round(total_duration, 6),
    )


def project_to_dict(project: Project) -> dict[str, Any]:
    """Serialize a Project entity to a JSON-compatible dictionary."""
    return {
        "version": project.version,
        "project_name": project.project_name,
        "language": project.language,
        "created_at": project.created_at,
        "updated_at": project.updated_at,
        "audio_spec": {
            "sample_rate": project.audio_spec.sample_rate,
            "channels": project.audio_spec.channels,
            "sample_width_bytes": project.audio_spec.sample_width_bytes,
        },
        "utterances": [_utterance_to_dict(u) for u in project.utterances],
    }


def _utterance_to_dict(utterance: Utterance) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": utterance.id,
        "text": utterance.text,
        "status": utterance.status.value,
        "audio_relpath": utterance.audio_relpath,
        "duration_sec": utterance.duration_sec,
        "recorded_at": utterance.recorded_at,
        "retake_count": utterance.retake_count,
    }
    if utterance.source_id is not None:
        item["source_id"] = utterance.source_id
    return item


def _require_non_empty_str(obj: dict[str, Any], key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"Missing or invalid string field: '{key}'")
    return value


def _require_positive_int(obj: dict[str, Any], key: str) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"Field '{key}' must be a positive integer")
    return value


def project_from_dict(data: dict[str, Any]) -> Project:
    """Validate and deserialize a dictionary into a Project entity."""
    if not isinstance(data, dict):
        raise ValidationError("Project manifest must be a JSON object")

    version = data.get("version")
    if isinstance(version, bool) or version != PROJECT_SCHEMA_VERSION:
        raise ValidationError(
            f"Unsupported project manifest version: {version!r} (expected {PROJECT_SCHEMA_VERSION})"
        )

    project_name = validate_project_name(_require_non_empty_str(data, "project_name"))
    language = validate_language(_require_non_empty_str(data, "language"))
    created_at = _require_non_empty_str(data, "created_at")
    updated_at = _require_non_empty_str(data, "updated_at")

    raw_audio_spec = data.get("audio_spec")
    if not isinstance(raw_audio_spec, dict):
        raise ValidationError("Missing or invalid 'audio_spec' object")
    audio_spec = AudioSpec(
        sample_rate=_require_positive_int(raw_audio_spec, "sample_rate"),
        channels=_require_positive_int(raw_audio_spec, "channels"),
        sample_width_bytes=_require_positive_int(raw_audio_spec, "sample_width_bytes"),
    )
    expected_spec = AudioSpec()
    if audio_spec != expected_spec:
        raise ValidationError(
            "Unsupported audio_spec "
            f"(expected {expected_spec.sample_rate}Hz/"
            f"{expected_spec.channels}ch/{expected_spec.sample_width_bytes}B, "
            f"got {audio_spec.sample_rate}Hz/"
            f"{audio_spec.channels}ch/{audio_spec.sample_width_bytes}B)"
        )

    raw_utterances = data.get("utterances")
    if not isinstance(raw_utterances, list):
        raise ValidationError("Field 'utterances' must be a list")

    utterances: list[Utterance] = []
    seen_ids: set[str] = set()
    seen_source_ids: set[str] = set()
    for idx, item in enumerate(raw_utterances):
        if not isinstance(item, dict):
            raise ValidationError(f"Utterance entry at index {idx} must be an object")

        utterance_id = validate_utterance_id(_require_non_empty_str(item, "id"))
        if utterance_id in seen_ids:
            raise ValidationError(f"Duplicate utterance ID: '{utterance_id}'")
        seen_ids.add(utterance_id)

        raw_text = item.get("text")
        if not isinstance(raw_text, str):
            raise ValidationError(f"Utterance '{utterance_id}' text must be a string")
        text = normalize_utterance_text(raw_text)

        raw_status = item.get("status")
        if not isinstance(raw_status, str):
            raise ValidationError(f"Utterance '{utterance_id}' status must be a string")
        try:
            status = UtteranceStatus(raw_status)
        except ValueError as exc:
            raise ValidationError(
                f"Utterance '{utterance_id}' has invalid status: {raw_status!r}"
            ) from exc

        audio_relpath = item.get("audio_relpath")
        if audio_relpath is not None and (not isinstance(audio_relpath, str) or not audio_relpath):
            raise ValidationError(
                f"Utterance '{utterance_id}' audio_relpath must be null or a non-empty string"
            )

        duration_sec = item.get("duration_sec")
        if duration_sec is not None:
            if (
                isinstance(duration_sec, bool)
                or not isinstance(duration_sec, int | float)
                or not math.isfinite(duration_sec)
                or duration_sec < 0
            ):
                raise ValidationError(
                    f"Utterance '{utterance_id}' duration_sec must be null or "
                    "non-negative finite number"
                )
            duration_sec = float(duration_sec)

        recorded_at = item.get("recorded_at")
        if recorded_at is not None and (
            not isinstance(recorded_at, str) or not recorded_at.strip()
        ):
            raise ValidationError(
                f"Utterance '{utterance_id}' recorded_at must be null or a non-empty string"
            )

        retake_count = item.get("retake_count", 0)
        if isinstance(retake_count, bool) or not isinstance(retake_count, int) or retake_count < 0:
            raise ValidationError(
                f"Utterance '{utterance_id}' retake_count must be a non-negative integer"
            )

        if status == UtteranceStatus.RECORDED and (
            audio_relpath is None or duration_sec is None or recorded_at is None
        ):
            raise ValidationError(
                f"Utterance '{utterance_id}' with status 'recorded' must specify "
                "audio_relpath, duration_sec, and recorded_at"
            )
        if status == UtteranceStatus.PENDING and (
            audio_relpath is not None or duration_sec is not None or recorded_at is not None
        ):
            raise ValidationError(
                f"Utterance '{utterance_id}' with status 'pending' must have null "
                "audio_relpath, duration_sec, and recorded_at"
            )

        source_id: str | None = None
        if "source_id" in item:
            try:
                source_id = validate_source_id(item["source_id"])
            except ValidationError as exc:
                raise ValidationError(f"Utterance '{utterance_id}': {exc}") from exc
            if source_id in seen_source_ids:
                raise ValidationError(f"Duplicate source_id: {source_id!r}")
            seen_source_ids.add(source_id)

        utterances.append(
            Utterance(
                id=utterance_id,
                text=text,
                status=status,
                audio_relpath=audio_relpath,
                duration_sec=duration_sec,
                recorded_at=recorded_at,
                retake_count=retake_count,
                source_id=source_id,
            )
        )

    return Project(
        version=PROJECT_SCHEMA_VERSION,
        project_name=project_name,
        language=language,
        created_at=created_at,
        updated_at=updated_at,
        audio_spec=audio_spec,
        utterances=utterances,
    )
