"""Unit tests for seimon.features.recording Core service and models."""

import pytest

from seimon.features.recording.model import AudioBuffer, SessionAction, WavMetadata
from seimon.features.recording.service import (
    commit_recording,
    discard_recording,
    expected_audio_relpath,
    mark_skipped,
    resolve_session_utterances,
    validate_audio_buffer,
    validate_wav_metadata,
)
from seimon.features.script.model import UtteranceStatus
from seimon.features.script.service import create_project
from seimon.shared.errors import ValidationError


class FakeClock:
    """Deterministic fake clock returning sequential timestamps."""

    def __init__(self, timestamps: list[str] | None = None) -> None:
        self._timestamps = timestamps or ["2026-12-06T18:00:00+09:00"]
        self._index = 0

    def now_iso(self) -> str:
        ts = self._timestamps[min(self._index, len(self._timestamps) - 1)]
        self._index += 1
        return ts


def _make_pcm_bytes(duration_sec: float, sample_rate: int = 16000) -> bytes:
    frame_count = int(round(duration_sec * sample_rate))
    return b"\x01\x00" * frame_count


def test_validate_audio_buffer_accepts_valid_boundaries() -> None:
    min_meta = validate_audio_buffer(AudioBuffer(pcm_bytes=_make_pcm_bytes(0.2)))
    assert min_meta.sample_rate == 16000
    assert min_meta.channels == 1
    assert min_meta.sample_width_bytes == 2
    assert min_meta.frame_count == 3200
    assert min_meta.duration_sec == 0.2

    max_meta = validate_audio_buffer(AudioBuffer(pcm_bytes=_make_pcm_bytes(30.0)))
    assert max_meta.frame_count == 480000
    assert max_meta.duration_sec == 30.0


@pytest.mark.parametrize(
    "bad_buffer",
    [
        AudioBuffer(pcm_bytes=b""),
        AudioBuffer(pcm_bytes=_make_pcm_bytes(0.19)),
        AudioBuffer(pcm_bytes=_make_pcm_bytes(30.01)),
        AudioBuffer(pcm_bytes=b"\x01\x00\x01" * 1600),  # odd byte alignment
        AudioBuffer(pcm_bytes=_make_pcm_bytes(1.0, sample_rate=8000), sample_rate=8000),
        AudioBuffer(pcm_bytes=b"\x01\x00" * 16000 * 2, channels=2),
        AudioBuffer(pcm_bytes=b"\x01" * 16000, sample_width_bytes=1),
    ],
)
def test_validate_audio_buffer_rejects_invalid_spec_or_duration(bad_buffer: AudioBuffer) -> None:
    with pytest.raises(ValidationError):
        validate_audio_buffer(bad_buffer)


@pytest.mark.parametrize(
    "bad_meta",
    [
        WavMetadata(16000, 1, 2, 0, 0.5),
        WavMetadata(16000, 1, 2, 1600, 0.5),  # frame_count implies 0.1s (< 0.2s)
        WavMetadata(16000, 1, 2, 480001, 30.0),  # frame_count exceeds 30.0s
        WavMetadata(16000, 1, 2, 16000, float("nan")),
        WavMetadata(16000, 1, 2, 16000, float("inf")),
    ],
)
def test_validate_wav_metadata_rejects_invalid_headers(bad_meta: WavMetadata) -> None:
    with pytest.raises(ValidationError):
        validate_wav_metadata(bad_meta)


def test_commit_recording_first_vs_retake_and_skip_and_discard() -> None:
    clock = FakeClock(
        [
            "2026-12-06T18:00:00+09:00",
            "2026-12-06T18:01:00+09:00",
            "2026-12-06T18:02:00+09:00",
            "2026-12-06T18:03:00+09:00",
            "2026-12-06T18:04:00+09:00",
            "2026-12-06T18:05:00+09:00",
        ]
    )
    project = create_project(["一", "二", "三"], "demo", "ja", clock)
    meta1 = WavMetadata(16000, 1, 2, 16000, 1.0)
    meta2 = WavMetadata(16000, 1, 2, 24000, 1.5)

    # First recording: retake_count remains 0
    out1 = commit_recording(project, "001", meta1, clock)
    assert out1.action == SessionAction.CONFIRM
    assert out1.retake_count == 0
    assert out1.audio_relpath == expected_audio_relpath("001")
    u1 = project.utterances[0]
    assert u1.status == UtteranceStatus.RECORDED
    assert u1.duration_sec == 1.0
    assert u1.recorded_at == "2026-12-06T18:01:00+09:00"
    assert u1.retake_count == 0

    # Retake already recorded utterance: retake_count increments
    out_retake = commit_recording(project, "001", meta2, clock)
    assert out_retake.action == SessionAction.RETAKE
    assert out_retake.retake_count == 1
    assert u1.retake_count == 1
    assert u1.duration_sec == 1.5
    assert u1.recorded_at == "2026-12-06T18:02:00+09:00"

    # Skip pending utterance -> then record it later
    skip_out = mark_skipped(project, "002", clock)
    assert skip_out.action == SessionAction.SKIP
    assert project.utterances[1].status == UtteranceStatus.SKIPPED

    recover_out = commit_recording(project, "002", meta1, clock)
    assert recover_out.action == SessionAction.CONFIRM
    assert project.utterances[1].status == UtteranceStatus.RECORDED
    assert project.utterances[1].retake_count == 0

    # Discard resets status and clears audio metadata
    disc_out = discard_recording(project, "001", clock)
    assert disc_out.action == SessionAction.DISCARD
    assert u1.status == UtteranceStatus.PENDING
    assert u1.audio_relpath is None
    assert u1.duration_sec is None
    assert u1.recorded_at is None


def test_resolve_session_utterances_handles_id_from_and_resume() -> None:
    clock = FakeClock(["2026-12-06T18:00:00+09:00", "2026-12-06T18:01:00+09:00"])
    project = create_project(["一", "二", "三", "四"], "demo", "ja", clock)
    meta = WavMetadata(16000, 1, 2, 16000, 1.0)
    commit_recording(project, "001", meta, clock)
    mark_skipped(project, "002", clock)

    # Default resume starts from first pending ('003')
    resumed = resolve_session_utterances(project)
    assert [u.id for u in resumed] == ["003", "004"]

    # --id selects single utterance regardless of status
    single = resolve_session_utterances(project, target_id="001")
    assert [u.id for u in single] == ["001"]

    # --from starts from specified ID onward
    from_two = resolve_session_utterances(project, from_id="002")
    assert [u.id for u in from_two] == ["002", "003", "004"]

    # When no utterances are pending, default returns empty list
    commit_recording(project, "003", meta, clock)
    commit_recording(project, "004", meta, clock)
    assert resolve_session_utterances(project) == []

    # Conflicting or unknown IDs raise ValidationError
    with pytest.raises(ValidationError):
        resolve_session_utterances(project, target_id="001", from_id="002")
    with pytest.raises(ValidationError):
        resolve_session_utterances(project, target_id="999")
    with pytest.raises(ValidationError):
        resolve_session_utterances(project, from_id="bad")


def test_resolve_session_utterances_default_resume_skips_non_pending_in_middle() -> None:
    clock = FakeClock(["2026-12-06T18:00:00+09:00", "2026-12-06T18:01:00+09:00"])
    project = create_project(["一", "二", "三", "四"], "demo", "ja", clock)
    meta = WavMetadata(16000, 1, 2, 16000, 1.0)
    commit_recording(project, "002", meta, clock)
    mark_skipped(project, "003", clock)

    resumed = resolve_session_utterances(project)
    assert [u.id for u in resumed] == ["001", "004"]


def test_source_id_is_preserved_by_retake_skip_and_discard() -> None:
    clock = FakeClock()
    project = create_project(["imported"], "demo", "ja", clock)
    utterance = project.utterances[0]
    utterance.source_id = "ju:rec-1"
    meta = validate_audio_buffer(AudioBuffer(pcm_bytes=_make_pcm_bytes(1.0)))

    commit_recording(project, utterance.id, meta, clock)
    commit_recording(project, utterance.id, meta, clock)
    assert utterance.retake_count == 1
    assert utterance.source_id == "ju:rec-1"

    mark_skipped(project, utterance.id, clock)
    assert utterance.source_id == "ju:rec-1"

    discard_recording(project, utterance.id, clock)
    assert utterance.status == UtteranceStatus.PENDING
    assert utterance.source_id == "ju:rec-1"
