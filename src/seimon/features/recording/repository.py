"""Infra layer for sounddevice capture/playback and atomic PCM WAV storage."""

import os
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Protocol

from seimon.features.recording.model import AudioBuffer, AudioDeviceInfo, WavMetadata
from seimon.features.recording.service import validate_audio_buffer, validate_wav_metadata
from seimon.features.script.model import AudioSpec
from seimon.shared.errors import (
    AudioDeviceError,
    SecurityBoundaryError,
    SeimonError,
    ValidationError,
)
from seimon.shared.path_guard import reject_nul_bytes, resolve_within_root


class AudioDevice(Protocol):
    """Protocol abstracting audio recording and playback hardware."""

    def check_device(self) -> None:
        """Verify that audio input/output devices are accessible."""
        ...

    def start_recording(self, audio_spec: AudioSpec) -> None:
        """Start capturing audio matching audio_spec."""
        ...

    def stop_recording(self) -> AudioBuffer:
        """Stop capturing and return the recorded PCM AudioBuffer."""
        ...

    def play(self, buffer: AudioBuffer) -> None:
        """Play the given PCM AudioBuffer synchronously."""
        ...


def _import_audio_libs() -> tuple[Any, Any]:
    """Lazily import sounddevice and numpy so missing PortAudio does not crash at import time."""
    try:
        import numpy as np
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise AudioDeviceError(f"Audio backend unavailable: {exc}") from exc
    return sd, np


def _validate_device_index(device_index: int | None) -> int | None:
    if device_index is None:
        return None
    if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
        raise ValidationError(
            f"Audio device index must be a non-negative integer or None, got {device_index!r}"
        )
    return device_index


class SoundDeviceAudioDevice:
    """Real audio device implementation backed by sounddevice and numpy."""

    def __init__(
        self,
        *,
        input_device: int | None = None,
        output_device: int | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._stream: Any | None = None
        self._chunks: list[bytes] = []
        self._active_spec: AudioSpec | None = None
        self._input_device: int | None = _validate_device_index(input_device)
        self._output_device: int | None = _validate_device_index(output_device)

    @property
    def input_device(self) -> int | None:
        """Configured input device index, or None for system default."""
        with self._lock:
            return self._input_device

    @property
    def output_device(self) -> int | None:
        """Configured output device index, or None for system default."""
        with self._lock:
            return self._output_device

    def set_input_device(self, device_index: int | None) -> None:
        """Select input device index (or None for system default) when not recording."""
        validated = _validate_device_index(device_index)
        with self._lock:
            if self._stream is not None:
                raise AudioDeviceError("Cannot change input device while recording is in progress")
            self._input_device = validated

    def set_output_device(self, device_index: int | None) -> None:
        """Select output device index (or None for system default)."""
        validated = _validate_device_index(device_index)
        with self._lock:
            self._output_device = validated

    def list_devices(self) -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
        """Query available audio input and output devices via sounddevice."""
        sd, _ = _import_audio_libs()
        try:
            raw_devices = sd.query_devices()
            raw_hostapis = sd.query_hostapis()
        except Exception as exc:
            raise AudioDeviceError(f"Failed to query audio devices: {exc}") from exc

        hostapi_names: dict[int, str] = {}
        for idx, api in enumerate(raw_hostapis or []):
            if isinstance(api, dict):
                hostapi_names[idx] = str(api.get("name", f"API {idx}"))

        inputs: list[AudioDeviceInfo] = []
        outputs: list[AudioDeviceInfo] = []
        for idx, dev in enumerate(raw_devices or []):
            if not isinstance(dev, dict):
                continue
            dev_index = int(dev.get("index", idx))
            hostapi_idx = int(dev.get("hostapi", -1))
            max_in = int(dev.get("max_input_channels", 0) or 0)
            max_out = int(dev.get("max_output_channels", 0) or 0)
            info = AudioDeviceInfo(
                index=dev_index,
                name=str(dev.get("name", f"Device {dev_index}")),
                hostapi=hostapi_names.get(hostapi_idx, ""),
                max_input_channels=max_in,
                max_output_channels=max_out,
                default_samplerate=float(dev.get("default_samplerate", 0.0) or 0.0),
            )
            if max_in > 0:
                inputs.append(info)
            if max_out > 0:
                outputs.append(info)
        return inputs, outputs

    def check_device(self) -> None:
        """Check that PortAudio is available and at least one device is present."""
        sd, _ = _import_audio_libs()
        try:
            devices = sd.query_devices()
        except Exception as exc:
            raise AudioDeviceError(f"Failed to query audio devices: {exc}") from exc
        if not devices:
            raise AudioDeviceError("No audio devices detected")

    def start_recording(self, audio_spec: AudioSpec) -> None:
        """Open and start a sounddevice InputStream for int16 PCM capture."""
        sd, _ = _import_audio_libs()
        with self._lock:
            if self._stream is not None:
                raise AudioDeviceError("Recording is already in progress")
            self._chunks = []
            self._active_spec = audio_spec
            input_device = self._input_device

            def _callback(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
                self._chunks.append(bytes(indata))

            stream_kwargs: dict[str, Any] = {
                "samplerate": audio_spec.sample_rate,
                "channels": audio_spec.channels,
                "dtype": "int16",
                "callback": _callback,
            }
            if input_device is not None:
                stream_kwargs["device"] = input_device

            try:
                stream = sd.InputStream(**stream_kwargs)
                stream.start()
            except Exception as exc:
                self._stream = None
                self._chunks = []
                self._active_spec = None
                raise AudioDeviceError(f"Failed to start audio recording: {exc}") from exc

            self._stream = stream

    def stop_recording(self) -> AudioBuffer:
        """Stop the active InputStream and return captured PCM bytes."""
        with self._lock:
            stream = self._stream
            spec = self._active_spec
            if stream is None or spec is None:
                raise AudioDeviceError("No active recording to stop")

            try:
                stream.stop()
                stream.close()
            except Exception as exc:
                raise AudioDeviceError(f"Failed to stop audio recording: {exc}") from exc
            finally:
                pcm_bytes = b"".join(self._chunks)
                self._stream = None
                self._chunks = []
                self._active_spec = None

        return AudioBuffer(
            pcm_bytes=pcm_bytes,
            sample_rate=spec.sample_rate,
            channels=spec.channels,
            sample_width_bytes=spec.sample_width_bytes,
        )

    def play(self, buffer: AudioBuffer) -> None:
        """Play a validated 16-bit PCM AudioBuffer through the configured output device."""
        sd, np = _import_audio_libs()
        with self._lock:
            output_device = self._output_device
        try:
            samples = np.frombuffer(buffer.pcm_bytes, dtype="<i2")
            if buffer.channels > 1:
                samples = samples.reshape(-1, buffer.channels)
            if output_device is not None:
                sd.play(samples, samplerate=buffer.sample_rate, device=output_device)
            else:
                sd.play(samples, samplerate=buffer.sample_rate)
            sd.wait()
        except Exception as exc:
            raise AudioDeviceError(f"Failed to play audio: {exc}") from exc


def _cleanup_tmp(tmp_path: Path | None) -> None:
    if tmp_path is not None:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or directory junction (Python 3.11 compatible)."""
    if path.is_symlink():
        return True
    is_junction_fn = getattr(path, "is_junction", None)
    if callable(is_junction_fn) and is_junction_fn():
        return True
    if path.exists():
        resolved = os.path.normcase(str(path.resolve()))
        expected = os.path.normcase(str(path.parent.resolve() / path.name))
        if resolved != expected:
            return True
    return False


class WavRepository:
    """Handles path-guarded atomic WAV file persistence and validation."""

    def resolve_audio_path(self, project_dir: Path, audio_relpath: str) -> Path:
        reject_nul_bytes(project_dir)
        reject_nul_bytes(audio_relpath)

        try:
            project_root = project_dir.resolve()
            audio_root = resolve_within_root(project_dir, "audio")
            resolved_target = resolve_within_root(project_dir, audio_relpath)
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot access audio path '{audio_relpath}' in '{project_dir}': {exc}"
            ) from exc

        if not resolved_target.is_relative_to(audio_root) or resolved_target == audio_root:
            raise SecurityBoundaryError(
                f"Audio file path must reside under 'audio/': {audio_relpath}"
            )

        raw_target = project_root / Path(audio_relpath)
        try:
            current = raw_target
            while current != project_root:
                if _is_link_or_junction(current):
                    raise SecurityBoundaryError(
                        f"Symlink or junction is not allowed in audio path: {audio_relpath}"
                    )
                if current.parent == current:
                    break
                current = current.parent
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot inspect audio path '{audio_relpath}' in '{project_dir}': {exc}"
            ) from exc

        return raw_target

    def write_wav_atomic(
        self,
        project_dir: Path,
        audio_relpath: str,
        buffer: AudioBuffer,
        expected_spec: AudioSpec | None = None,
    ) -> WavMetadata:
        """Validate PCM buffer and atomically write a WAV file inside project_dir/audio/."""
        metadata = validate_audio_buffer(buffer, expected_spec=expected_spec)
        target = self.resolve_audio_path(project_dir, audio_relpath)

        tmp_path: Path | None = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                with wave.open(tmp_file, "wb") as wf:
                    wf.setnchannels(buffer.channels)
                    wf.setsampwidth(buffer.sample_width_bytes)
                    wf.setframerate(buffer.sample_rate)
                    wf.writeframes(buffer.pcm_bytes)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, target)
        except SeimonError:
            _cleanup_tmp(tmp_path)
            raise
        except (OSError, wave.Error) as exc:
            _cleanup_tmp(tmp_path)
            raise ValidationError(f"Failed to write WAV file '{target}': {exc}") from exc
        except BaseException:
            _cleanup_tmp(tmp_path)
            raise

        return metadata

    def read_wav_metadata(
        self,
        project_dir: Path,
        audio_relpath: str,
        expected_spec: AudioSpec | None = None,
    ) -> WavMetadata:
        """Read and validate WAV header metadata without loading full PCM frames."""
        target = self.resolve_audio_path(project_dir, audio_relpath)
        try:
            exists_as_file = target.exists() and target.is_file()
        except OSError as exc:
            raise ValidationError(f"Cannot inspect WAV file '{target}': {exc}") from exc

        if not exists_as_file:
            raise ValidationError(f"WAV file does not exist: {target}")

        try:
            with wave.open(str(target), "rb") as wf:
                if wf.getcomptype() != "NONE":
                    raise ValidationError(
                        f"Unsupported compressed WAV format '{wf.getcomptype()}' in '{target}'"
                    )
                sample_rate = wf.getframerate()
                channels = wf.getnchannels()
                sample_width_bytes = wf.getsampwidth()
                frame_count = wf.getnframes()
        except SeimonError:
            raise
        except (OSError, wave.Error, EOFError) as exc:
            raise ValidationError(f"Invalid WAV file '{target}': {exc}") from exc

        duration_sec = round(frame_count / sample_rate, 6) if sample_rate > 0 else 0.0
        metadata = WavMetadata(
            sample_rate=sample_rate,
            channels=channels,
            sample_width_bytes=sample_width_bytes,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
        return validate_wav_metadata(metadata, expected_spec=expected_spec)

    def read_wav(
        self,
        project_dir: Path,
        audio_relpath: str,
        expected_spec: AudioSpec | None = None,
    ) -> tuple[AudioBuffer, WavMetadata]:
        """Validate WAV header first, then load PCM frames and re-validate buffer."""
        metadata = self.read_wav_metadata(
            project_dir,
            audio_relpath,
            expected_spec=expected_spec,
        )
        target = self.resolve_audio_path(project_dir, audio_relpath)

        try:
            with wave.open(str(target), "rb") as wf:
                pcm_bytes = wf.readframes(metadata.frame_count)
        except (OSError, wave.Error, EOFError) as exc:
            raise ValidationError(f"Failed to read PCM frames from '{target}': {exc}") from exc

        buffer = AudioBuffer(
            pcm_bytes=pcm_bytes,
            sample_rate=metadata.sample_rate,
            channels=metadata.channels,
            sample_width_bytes=metadata.sample_width_bytes,
        )
        validated_meta = validate_audio_buffer(buffer, expected_spec=expected_spec)
        return buffer, validated_meta

    def delete_wav(self, project_dir: Path, audio_relpath: str) -> bool:
        """Delete a WAV file inside project_dir/audio/ if it exists."""
        target = self.resolve_audio_path(project_dir, audio_relpath)
        try:
            if target.exists():
                if not target.is_file():
                    raise ValidationError(f"Audio path is not a file: {target}")
                target.unlink()
                return True
            return False
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(f"Failed to delete WAV file '{target}': {exc}") from exc
