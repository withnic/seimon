"""Domain models for script ingestion and project manifest management."""

from dataclasses import dataclass
from enum import StrEnum

PROJECT_SCHEMA_VERSION = 1
MIN_UTTERANCE_LENGTH = 1
MAX_UTTERANCE_LENGTH = 500
MAX_PROJECT_NAME_LENGTH = 100
MAX_LANGUAGE_LENGTH = 16


class UtteranceStatus(StrEnum):
    """Recording lifecycle state of an utterance."""

    PENDING = "pending"
    RECORDED = "recorded"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class AudioSpec:
    """Standard Whisper WAV specification."""

    sample_rate: int = 16000
    channels: int = 1
    sample_width_bytes: int = 2


@dataclass
class Utterance:
    """Single scripted utterance and its recording metadata."""

    id: str
    text: str
    status: UtteranceStatus = UtteranceStatus.PENDING
    audio_relpath: str | None = None
    duration_sec: float | None = None
    recorded_at: str | None = None
    retake_count: int = 0
    source_id: str | None = None


@dataclass
class Project:
    """Root project manifest entity."""

    version: int
    project_name: str
    language: str
    created_at: str
    updated_at: str
    audio_spec: AudioSpec
    utterances: list[Utterance]


@dataclass(frozen=True)
class ProjectStatusSummary:
    """Aggregated progress counts and total recorded duration for a project."""

    total: int
    recorded: int
    pending: int
    skipped: int
    total_duration_sec: float
