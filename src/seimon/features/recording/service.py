"""Pure Core logic for WAV validation, recording state transitions, and session ordering."""

import math

from seimon.features.recording.model import (
    MAX_RECORDING_DURATION_SEC,
    MIN_RECORDING_DURATION_SEC,
    AudioBuffer,
    RecordingOutcome,
    SessionAction,
    WavMetadata,
)
from seimon.features.script.model import AudioSpec, Project, Utterance, UtteranceStatus
from seimon.features.script.service import validate_utterance_id
from seimon.shared.clock import Clock
from seimon.shared.errors import ValidationError


def expected_audio_relpath(utterance_id: str) -> str:
    """Return the canonical POSIX relative WAV path for a validated utterance ID."""
    clean_id = validate_utterance_id(utterance_id)
    return f"audio/{clean_id}.wav"


def find_utterance(project: Project, utterance_id: str) -> Utterance:
    """Find an utterance by validated ID or raise ValidationError."""
    clean_id = validate_utterance_id(utterance_id)
    for utterance in project.utterances:
        if utterance.id == clean_id:
            return utterance
    raise ValidationError(f"Utterance ID '{clean_id}' does not exist in project")


def _validate_audio_spec_fields(
    sample_rate: int,
    channels: int,
    sample_width_bytes: int,
    spec: AudioSpec,
) -> None:
    if (
        isinstance(sample_rate, bool)
        or isinstance(channels, bool)
        or isinstance(sample_width_bytes, bool)
        or sample_rate != spec.sample_rate
        or channels != spec.channels
        or sample_width_bytes != spec.sample_width_bytes
    ):
        raise ValidationError(
            "Invalid WAV audio spec "
            f"(expected {spec.sample_rate}Hz/{spec.channels}ch/{spec.sample_width_bytes}B, "
            f"got {sample_rate}Hz/{channels}ch/{sample_width_bytes}B)"
        )


def validate_wav_metadata(
    metadata: WavMetadata,
    expected_spec: AudioSpec | None = None,
) -> WavMetadata:
    """Validate WAV format and duration bounds (0.2s <= duration <= 30.0s)."""
    spec = expected_spec if expected_spec is not None else AudioSpec()
    _validate_audio_spec_fields(
        metadata.sample_rate,
        metadata.channels,
        metadata.sample_width_bytes,
        spec,
    )

    if isinstance(metadata.frame_count, bool) or not isinstance(metadata.frame_count, int):
        raise ValidationError("WAV frame_count must be an integer")
    if metadata.frame_count <= 0:
        raise ValidationError("WAV frame_count must be positive")

    if (
        isinstance(metadata.duration_sec, bool)
        or not isinstance(metadata.duration_sec, int | float)
        or not math.isfinite(metadata.duration_sec)
    ):
        raise ValidationError("WAV duration_sec must be a finite number")

    duration = float(metadata.duration_sec)
    computed_duration = metadata.frame_count / metadata.sample_rate
    for label, value in (("duration_sec", duration), ("computed duration", computed_duration)):
        if value < MIN_RECORDING_DURATION_SEC or value > MAX_RECORDING_DURATION_SEC:
            raise ValidationError(
                f"WAV {label} {value:.3f}s is outside allowed range "
                f"[{MIN_RECORDING_DURATION_SEC}, {MAX_RECORDING_DURATION_SEC}] seconds"
            )

    return metadata


def validate_audio_buffer(
    buffer: AudioBuffer,
    expected_spec: AudioSpec | None = None,
) -> WavMetadata:
    """Validate an in-memory PCM AudioBuffer and derive its WavMetadata."""
    if not isinstance(buffer.pcm_bytes, bytes):
        raise ValidationError("AudioBuffer pcm_bytes must be bytes")

    spec = expected_spec if expected_spec is not None else AudioSpec()
    _validate_audio_spec_fields(
        buffer.sample_rate,
        buffer.channels,
        buffer.sample_width_bytes,
        spec,
    )

    frame_size = buffer.channels * buffer.sample_width_bytes
    byte_len = len(buffer.pcm_bytes)
    if byte_len == 0 or byte_len % frame_size != 0:
        raise ValidationError(
            f"PCM byte length ({byte_len}) must be a positive multiple of frame size ({frame_size})"
        )

    frame_count = byte_len // frame_size
    duration_sec = round(frame_count / buffer.sample_rate, 6)
    metadata = WavMetadata(
        sample_rate=buffer.sample_rate,
        channels=buffer.channels,
        sample_width_bytes=buffer.sample_width_bytes,
        frame_count=frame_count,
        duration_sec=duration_sec,
    )
    return validate_wav_metadata(metadata, expected_spec=spec)


def commit_recording(
    project: Project,
    utterance_id: str,
    metadata: WavMetadata,
    clock: Clock,
) -> RecordingOutcome:
    """Record or retake an utterance after WAV validation and update project metadata."""
    validate_wav_metadata(metadata, expected_spec=project.audio_spec)
    utterance = find_utterance(project, utterance_id)

    is_retake = utterance.status == UtteranceStatus.RECORDED
    if is_retake:
        utterance.retake_count += 1

    now = clock.now_iso()
    relpath = expected_audio_relpath(utterance.id)
    utterance.status = UtteranceStatus.RECORDED
    utterance.audio_relpath = relpath
    utterance.duration_sec = round(float(metadata.duration_sec), 6)
    utterance.recorded_at = now
    project.updated_at = now

    return RecordingOutcome(
        utterance_id=utterance.id,
        action=SessionAction.RETAKE if is_retake else SessionAction.CONFIRM,
        audio_relpath=relpath,
        duration_sec=utterance.duration_sec,
        retake_count=utterance.retake_count,
    )


def mark_skipped(project: Project, utterance_id: str, clock: Clock) -> RecordingOutcome:
    """Mark an utterance as skipped while preserving any existing audio metadata."""
    utterance = find_utterance(project, utterance_id)
    utterance.status = UtteranceStatus.SKIPPED
    project.updated_at = clock.now_iso()
    return RecordingOutcome(
        utterance_id=utterance.id,
        action=SessionAction.SKIP,
        audio_relpath=utterance.audio_relpath,
        duration_sec=utterance.duration_sec,
        retake_count=utterance.retake_count,
    )


def discard_recording(project: Project, utterance_id: str, clock: Clock) -> RecordingOutcome:
    """Reset an utterance back to pending and clear its recorded audio fields."""
    utterance = find_utterance(project, utterance_id)
    utterance.status = UtteranceStatus.PENDING
    utterance.audio_relpath = None
    utterance.duration_sec = None
    utterance.recorded_at = None
    project.updated_at = clock.now_iso()
    return RecordingOutcome(
        utterance_id=utterance.id,
        action=SessionAction.DISCARD,
        audio_relpath=None,
        duration_sec=None,
        retake_count=utterance.retake_count,
    )


def resolve_session_utterances(
    project: Project,
    *,
    target_id: str | None = None,
    from_id: str | None = None,
) -> list[Utterance]:
    """Select the ordered list of utterances for a recording session."""
    if target_id is not None and from_id is not None:
        raise ValidationError("Cannot specify both '--id' and '--from' at the same time")

    if target_id is not None:
        return [find_utterance(project, target_id)]

    if from_id is not None:
        clean_from_id = validate_utterance_id(from_id)
        for idx, utterance in enumerate(project.utterances):
            if utterance.id == clean_from_id:
                return list(project.utterances[idx:])
        raise ValidationError(f"Utterance ID '{clean_from_id}' does not exist in project")

    for idx, utterance in enumerate(project.utterances):
        if utterance.status == UtteranceStatus.PENDING:
            return list(project.utterances[idx:])

    return []
