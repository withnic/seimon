"""Pure domain models for WAV audio recording, metadata, and session actions."""

from dataclasses import dataclass
from enum import StrEnum

MIN_RECORDING_DURATION_SEC = 0.2
MAX_RECORDING_DURATION_SEC = 30.0


class SessionAction(StrEnum):
    """Actions taken during an interactive recording session."""

    RECORD = "record"
    PLAY = "play"
    CONFIRM = "confirm"
    RETAKE = "retake"
    SKIP = "skip"
    DISCARD = "discard"
    QUIT = "quit"


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Metadata describing an audio input or output hardware device."""

    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float


@dataclass(frozen=True)
class AudioBuffer:
    """In-memory PCM audio buffer independent of audio hardware or file I/O."""

    pcm_bytes: bytes
    sample_rate: int = 16000
    channels: int = 1
    sample_width_bytes: int = 2


@dataclass(frozen=True)
class WavMetadata:
    """Validated WAV format metadata."""

    sample_rate: int
    channels: int
    sample_width_bytes: int
    frame_count: int
    duration_sec: float


@dataclass(frozen=True)
class RecordingOutcome:
    """Result summary of a recording state transition on an utterance."""

    utterance_id: str
    action: SessionAction
    audio_relpath: str | None = None
    duration_sec: float | None = None
    retake_count: int = 0
