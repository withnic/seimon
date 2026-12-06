"""Infra layer for converting HF Whisper models into GGUF (.gguf) and GGML (.bin) formats."""

import json
import math
import os
import struct
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import numpy as np

from seimon.features.conversion.model import (
    DEFAULT_CONVERSION_FORMAT,
    DEFAULT_GGML_MODEL_RELPATH,
    DEFAULT_GGUF_MODEL_RELPATH,
    GGML_FILE_MAGIC,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    WHISPER_N_FFT,
    WHISPER_SAMPLE_RATE,
    ConversionPlan,
    ConversionResult,
)
from seimon.features.conversion.service import (
    build_conversion_plan,
    compute_size_label,
    decode_vocab_tokens,
    extract_gguf_tokenizer_data,
    map_hf_tensor_name,
    map_hf_tensor_name_to_gguf,
    parse_gguf_whisper_metadata,
    parse_whisper_config_to_hparams,
    should_convert_gguf_tensor_to_f16,
    should_convert_tensor_to_f16,
    validate_conversion_format,
)
from seimon.shared.errors import (
    SecurityBoundaryError,
    SeimonError,
    TrainingRuntimeError,
    ValidationError,
)
from seimon.shared.path_guard import (
    is_link_or_junction,
    reject_nul_bytes,
    resolve_guarded_child,
)

ProgressCallback = Callable[[str], None]

_MAX_JSON_BYTES = 64 * 1024 * 1024  # 64 MiB (covers large tokenizer.json)
_MAX_MERGES_BYTES = 32 * 1024 * 1024  # 32 MiB
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB
_COPY_CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[str, int]] = {
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
    "F64": ("<f8", 8),
    "I32": ("<i4", 4),
    "I64": ("<i8", 8),
}

_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1

_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_BULK_KV_KEYS = (
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.chat_template",
)


class ConverterBackend(Protocol):
    """Protocol abstracting HF Whisper -> GGUF / GGML model conversion."""

    def check_available(self) -> None:
        """Verify that conversion runtime dependencies are available."""
        ...

    def convert(
        self,
        plan: ConversionPlan,
        progress_cb: ProgressCallback | None = None,
    ) -> ConversionResult:
        """Convert an HF Whisper directory into a GGUF or GGML file."""
        ...


def _cleanup_tmp(tmp_path: Path | None) -> None:
    if tmp_path is not None:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(f"Non-standard JSON constant is not allowed: {token}")


def _read_bounded_utf8(path: Path, label: str, max_bytes: int) -> str:
    try:
        exists = path.exists() and path.is_file()
    except OSError as exc:
        raise ValidationError(f"Cannot access {label} '{path}': {exc}") from exc

    if not exists:
        raise ValidationError(f"{label} does not exist: {path}")

    try:
        with path.open("rb") as f:
            raw_bytes = f.read(max_bytes + 1)
    except OSError as exc:
        raise ValidationError(f"Failed to read {label} '{path}': {exc}") from exc

    if len(raw_bytes) > max_bytes:
        raise ValidationError(f"{label} '{path}' exceeds maximum allowed size ({max_bytes} bytes)")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{label} '{path}' is not valid UTF-8: {exc}") from exc

    if text.startswith("\ufeff"):
        text = text[1:]
    return text


def _read_json_dict(path: Path, label: str, max_bytes: int = _MAX_JSON_BYTES) -> dict[str, Any]:
    text = _read_bounded_utf8(path, label, max_bytes)
    try:
        data = json.loads(text, parse_constant=_reject_json_constant)
    except SeimonError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ValidationError(f"Invalid JSON in {label} '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValidationError(f"JSON root in {label} '{path}' must be an object")
    return data


def _read_optional_json_dict(model_dir: Path, filename: str) -> dict[str, Any] | None:
    path = resolve_guarded_child(model_dir, filename)
    if path.is_file():
        return _read_json_dict(path, filename)
    return None


def compute_slaney_mel_filters(
    n_mels: int,
    n_fft: int = WHISPER_N_FFT,
    sr: int = WHISPER_SAMPLE_RATE,
) -> np.ndarray:
    """Compute Slaney-normalized Whisper mel filterbank matrix of shape (n_mels, 1 + n_fft // 2)."""
    if n_mels <= 0 or n_fft <= 0 or sr <= 0:
        raise ValidationError("n_mels, n_fft, and sr must be positive integers")

    num_freq_bins = 1 + n_fft // 2
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0

    def _hz_to_mel(freq: float) -> float:
        if freq >= min_log_hz:
            return float(min_log_mel + np.log(freq / min_log_hz) / logstep)
        return (freq - f_min) / f_sp

    def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
        return np.where(
            mels >= min_log_mel,
            min_log_hz * np.exp(logstep * (mels - min_log_mel)),
            f_min + f_sp * mels,
        )

    fft_freqs = np.linspace(0.0, sr / 2.0, num_freq_bins, dtype=np.float64)
    mel_min = _hz_to_mel(0.0)
    mel_max = _hz_to_mel(sr / 2.0)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    filter_freqs = _mel_to_hz(mel_pts)
    filter_diff = np.diff(filter_freqs)

    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    fb *= enorm[np.newaxis, :]
    return np.ascontiguousarray(fb.T, dtype=np.float32)


def _iter_safetensors_file(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Stream tensors from a .safetensors file using only standard library + numpy."""
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        raise ValidationError(f"Cannot access safetensors file '{path}': {exc}") from exc

    if file_size < 8:
        raise ValidationError(f"Invalid safetensors file '{path}': too small")

    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValidationError(f"Invalid safetensors header length ({header_len}) in '{path}'")
        if 8 + header_len > file_size:
            raise ValidationError(f"Truncated safetensors header in '{path}'")

        raw_header = f.read(header_len)
        try:
            header_text = raw_header.decode("utf-8")
            header = json.loads(header_text, parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise ValidationError(f"Invalid safetensors JSON header in '{path}': {exc}") from exc

        if not isinstance(header, dict):
            raise ValidationError(f"Safetensors header in '{path}' must be a JSON object")

        data_start = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise ValidationError(f"Invalid tensor metadata for '{name}' in '{path}'")

            dtype_str = meta.get("dtype")
            shape_raw = meta.get("shape")
            offsets = meta.get("data_offsets")
            if dtype_str not in _SAFETENSORS_DTYPE_MAP:
                raise ValidationError(
                    f"Unsupported safetensors dtype {dtype_str!r} for '{name}' in '{path}'"
                )
            if not isinstance(shape_raw, list) or not all(
                isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape_raw
            ):
                raise ValidationError(f"Invalid tensor shape {shape_raw!r} for '{name}'")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
            ):
                raise ValidationError(f"Invalid data_offsets {offsets!r} for '{name}'")

            start_off, end_off = offsets
            if start_off < 0 or end_off < start_off or data_start + end_off > file_size:
                raise ValidationError(f"Out-of-bounds data_offsets for '{name}' in '{path}'")

            np_dtype, elem_size = _SAFETENSORS_DTYPE_MAP[dtype_str]
            shape = tuple(shape_raw)
            expected_bytes = math.prod(shape) * elem_size
            actual_bytes = end_off - start_off
            if actual_bytes != expected_bytes:
                raise ValidationError(
                    f"Tensor '{name}' byte size mismatch: expected {expected_bytes}, "
                    f"got {actual_bytes}"
                )

            f.seek(data_start + start_off)
            raw_tensor = f.read(actual_bytes)
            if len(raw_tensor) != actual_bytes:
                raise ValidationError(f"Unexpected EOF while reading tensor '{name}' in '{path}'")

            arr = np.frombuffer(raw_tensor, dtype=np_dtype).reshape(shape)
            if dtype_str == "BF16":
                arr = (arr.astype(np.uint32) << 16).view(np.float32)
            elif dtype_str not in ("F32", "F16"):
                arr = arr.astype(np.float32)
            yield name, arr


def _iter_pytorch_bin_files(bin_paths: list[Path]) -> Iterator[tuple[str, np.ndarray]]:
    """Fallback reader for legacy pytorch_model.bin weights using lazy torch import."""
    try:
        import torch
    except ImportError as exc:
        raise TrainingRuntimeError(
            "Loading legacy pytorch_model.bin weights requires 'torch'. "
            "Install ML dependencies with 'uv sync --extra train' or use safetensors. "
            f"({exc})"
        ) from exc

    for bin_path in bin_paths:
        try:
            state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValidationError(
                f"Failed to load PyTorch weights from '{bin_path}': {exc}"
            ) from exc

        if not isinstance(state_dict, dict):
            raise ValidationError(f"PyTorch checkpoint '{bin_path}' must be a state_dict mapping")

        for name, tensor in state_dict.items():
            if not isinstance(name, str):
                raise ValidationError(f"Non-string tensor key {name!r} in '{bin_path}'")
            if hasattr(tensor, "detach"):
                tensor_cpu = tensor.detach().cpu()
                if str(tensor_cpu.dtype) == "torch.bfloat16":
                    tensor_cpu = tensor_cpu.float()
                arr = tensor_cpu.numpy()
            else:
                arr = np.asarray(tensor)
            yield name, arr


def _collect_shard_paths(model_dir: Path, index_path: Path, label: str) -> list[Path]:
    index_data = _read_json_dict(index_path, label)
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValidationError(f"{label} '{index_path}' is missing a valid 'weight_map'")

    shard_names: list[str] = []
    seen: set[str] = set()
    for shard_name in weight_map.values():
        if not isinstance(shard_name, str) or not shard_name.strip():
            raise ValidationError(f"Invalid shard filename {shard_name!r} in '{index_path}'")
        if shard_name not in seen:
            seen.add(shard_name)
            shard_names.append(shard_name)

    shard_paths: list[Path] = []
    for shard_name in shard_names:
        shard_path = resolve_guarded_child(model_dir, shard_name)
        if not shard_path.is_file():
            raise ValidationError(f"Model shard file does not exist: {shard_path}")
        shard_paths.append(shard_path)
    return shard_paths


def _iter_hf_weights(model_dir: Path) -> Iterator[tuple[str, np.ndarray]]:
    single_st = resolve_guarded_child(model_dir, "model.safetensors")
    if single_st.is_file():
        yield from _iter_safetensors_file(single_st)
        return

    index_st = resolve_guarded_child(model_dir, "model.safetensors.index.json")
    if index_st.is_file():
        for shard_path in _collect_shard_paths(model_dir, index_st, "model.safetensors.index.json"):
            yield from _iter_safetensors_file(shard_path)
        return

    single_pt = resolve_guarded_child(model_dir, "pytorch_model.bin")
    if single_pt.is_file():
        yield from _iter_pytorch_bin_files([single_pt])
        return

    index_pt = resolve_guarded_child(model_dir, "pytorch_model.bin.index.json")
    if index_pt.is_file():
        shard_paths = _collect_shard_paths(model_dir, index_pt, "pytorch_model.bin.index.json")
        yield from _iter_pytorch_bin_files(shard_paths)
        return

    raise ValidationError(
        f"No Whisper weight files (model.safetensors or pytorch_model.bin) found in '{model_dir}'"
    )


def _load_vocab_dict(model_dir: Path) -> dict[str, int]:
    vocab_path = resolve_guarded_child(model_dir, "vocab.json")
    if vocab_path.is_file():
        return _read_json_dict(vocab_path, "vocab.json")

    tokenizer_path = resolve_guarded_child(model_dir, "tokenizer.json")
    if tokenizer_path.is_file():
        tok_data = _read_json_dict(tokenizer_path, "tokenizer.json")
        model_section = tok_data.get("model")
        if isinstance(model_section, dict) and isinstance(model_section.get("vocab"), dict):
            return model_section["vocab"]
        raise ValidationError(f"tokenizer.json in '{model_dir}' is missing 'model.vocab'")

    raise ValidationError(f"Neither vocab.json nor tokenizer.json was found in '{model_dir}'")


def _load_tokenizer_json_or_synthesize(model_dir: Path) -> dict[str, Any]:
    tokenizer_path = resolve_guarded_child(model_dir, "tokenizer.json")
    if tokenizer_path.is_file():
        return _read_json_dict(tokenizer_path, "tokenizer.json")

    vocab_path = resolve_guarded_child(model_dir, "vocab.json")
    if not vocab_path.is_file():
        raise ValidationError(f"Neither tokenizer.json nor vocab.json was found in '{model_dir}'")
    vocab = _read_json_dict(vocab_path, "vocab.json")

    merges: list[str] = []
    merges_path = resolve_guarded_child(model_dir, "merges.txt")
    if merges_path.is_file():
        raw_merges = _read_bounded_utf8(merges_path, "merges.txt", _MAX_MERGES_BYTES)
        for line in raw_merges.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            merges.append(stripped)

    added_tokens: list[dict[str, Any]] = []
    added_dict = _read_optional_json_dict(model_dir, "added_tokens.json")
    if added_dict is not None:
        for content, tid in added_dict.items():
            if isinstance(content, str) and isinstance(tid, int) and not isinstance(tid, bool):
                added_tokens.append({"id": tid, "content": content, "special": True})

    return {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": added_tokens,
    }


def _pack_gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


class _GgufKvStore:
    """In-memory GGUF v3 KV metadata builder with bulk-last ordering."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[int, Any]] = {}

    def add_uint32(self, key: str, value: int) -> None:
        self._entries[key] = (_GGUF_TYPE_UINT32, int(value))

    def add_int32(self, key: str, value: int) -> None:
        self._entries[key] = (_GGUF_TYPE_INT32, int(value))

    def add_float32(self, key: str, value: float) -> None:
        self._entries[key] = (_GGUF_TYPE_FLOAT32, float(value))

    def add_bool(self, key: str, value: bool) -> None:
        self._entries[key] = (_GGUF_TYPE_BOOL, bool(value))

    def add_string(self, key: str, value: str) -> None:
        self._entries[key] = (_GGUF_TYPE_STRING, str(value))

    def add_array_str(self, key: str, values: list[str] | tuple[str, ...]) -> None:
        self._entries[key] = (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, [str(v) for v in values]))

    def add_array_int32(self, key: str, values: list[int] | tuple[int, ...]) -> None:
        self._entries[key] = (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_INT32, [int(v) for v in values]))

    def ordered_items(self) -> list[tuple[str, int, Any]]:
        bulk_set = set(_BULK_KV_KEYS)
        items: list[tuple[str, int, Any]] = []
        for k, (vtype, val) in self._entries.items():
            if k not in bulk_set:
                items.append((k, vtype, val))
        for k in _BULK_KV_KEYS:
            if k in self._entries:
                vtype, val = self._entries[k]
                items.append((k, vtype, val))
        return items

    @staticmethod
    def encode_kv(key: str, vtype: int, value: Any) -> bytes:
        parts = [_pack_gguf_string(key), struct.pack("<I", vtype)]
        if vtype == _GGUF_TYPE_UINT32:
            parts.append(struct.pack("<I", value))
        elif vtype == _GGUF_TYPE_INT32:
            parts.append(struct.pack("<i", value))
        elif vtype == _GGUF_TYPE_FLOAT32:
            parts.append(struct.pack("<f", value))
        elif vtype == _GGUF_TYPE_BOOL:
            parts.append(struct.pack("<?", bool(value)))
        elif vtype == _GGUF_TYPE_STRING:
            parts.append(_pack_gguf_string(value))
        elif vtype == _GGUF_TYPE_ARRAY:
            elem_type, elems = value
            parts.append(struct.pack("<IQ", elem_type, len(elems)))
            if elem_type == _GGUF_TYPE_STRING:
                for item in elems:
                    parts.append(_pack_gguf_string(item))
            elif elem_type == _GGUF_TYPE_INT32:
                if elems:
                    parts.append(np.asarray(elems, dtype="<i4").tobytes())
            elif elem_type == _GGUF_TYPE_UINT32:
                if elems:
                    parts.append(np.asarray(elems, dtype="<u4").tobytes())
            else:
                raise ValidationError(f"Unsupported GGUF array element type: {elem_type}")
        else:
            raise ValidationError(f"Unsupported GGUF KV type: {vtype}")
        return b"".join(parts)


def _pad_bytes(length: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    return (alignment - (length % alignment)) % alignment


def _write_gguf_tensor(
    tensor_fout: BinaryIO,
    tensor_infos: list[tuple[str, tuple[int, ...], int, int]],
    name: str,
    arr: np.ndarray,
    ggml_type: int,
    current_offset: int,
) -> int:
    np_dtype = "<f2" if ggml_type == _GGML_TYPE_F16 else "<f4"
    data_out = np.ascontiguousarray(arr, dtype=np_dtype)
    raw_bytes = data_out.tobytes()
    tensor_fout.write(raw_bytes)
    pad = _pad_bytes(len(raw_bytes))
    if pad:
        tensor_fout.write(b"\x00" * pad)
    tensor_infos.append((name, data_out.shape, ggml_type, current_offset))
    return current_offset + len(raw_bytes) + pad


def _validate_directory_input(path: Path, label: str) -> Path:
    reject_nul_bytes(path)
    if ".." in path.parts:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed in {label}: {path}")
    try:
        resolved = path.resolve()
        is_dir = resolved.exists() and resolved.is_dir()
    except OSError as exc:
        raise ValidationError(f"Cannot inspect {label} '{path}': {exc}") from exc

    if not is_dir:
        raise ValidationError(f"{label} does not exist or is not a directory: {path}")
    return resolved


def _validate_output_file_target(path: Path) -> Path:
    reject_nul_bytes(path)
    if ".." in path.parts:
        raise SecurityBoundaryError(
            f"Parent traversal ('..') is not allowed in output path: {path}"
        )
    if is_link_or_junction(path):
        raise SecurityBoundaryError(f"Symlink or junction is not allowed at output path: {path}")
    if path.exists() and path.is_dir():
        raise ValidationError(f"Output path exists and is a directory: {path}")
    return path


def resolve_conversion_paths(
    project_dir: Path | None,
    model_dir: Path | None,
    output_path: Path | None,
    *,
    output_format: str = DEFAULT_CONVERSION_FORMAT,
) -> tuple[Path, Path]:
    """Resolve (model_dir, output_path) for project-scoped or standalone conversion."""
    fmt = validate_conversion_format(output_format)
    default_relpath = DEFAULT_GGUF_MODEL_RELPATH if fmt == "gguf" else DEFAULT_GGML_MODEL_RELPATH
    default_filename = "model.gguf" if fmt == "gguf" else "ggml-model.bin"

    if project_dir is not None:
        reject_nul_bytes(project_dir)
        if ".." in project_dir.parts:
            raise SecurityBoundaryError(
                f"Parent traversal ('..') is not allowed in project_dir: {project_dir}"
            )
        if model_dir is not None:
            resolved_model = model_dir
        else:
            resolved_model = resolve_guarded_child(project_dir, "outputs/merged_model")

        if output_path is not None:
            resolved_out = output_path
        else:
            resolve_guarded_child(project_dir, "outputs")
            resolved_out = resolve_guarded_child(project_dir, default_relpath)
        return resolved_model, resolved_out

    if model_dir is None:
        raise ValidationError("Either project_dir or --model directory must be provided")

    reject_nul_bytes(model_dir)
    if ".." in model_dir.parts:
        raise SecurityBoundaryError(
            f"Parent traversal ('..') is not allowed in model_dir: {model_dir}"
        )

    if output_path is not None:
        resolved_out = output_path
    else:
        resolved_out = model_dir.resolve().parent / default_filename
    return model_dir, resolved_out


class GgmlWhisperConverter:
    """ConverterBackend writing GGUF (.gguf) or whisper.cpp GGML (.bin) files."""

    def check_available(self) -> None:
        """No optional runtime dependencies are required for safetensors conversion."""

    def convert(
        self,
        plan: ConversionPlan,
        progress_cb: ProgressCallback | None = None,
    ) -> ConversionResult:
        """Convert an HF Whisper directory into GGUF or GGML atomically."""

        def _notify(message: str) -> None:
            if progress_cb is not None:
                progress_cb(message)

        validated = build_conversion_plan(
            plan.model_dir,
            plan.output_path,
            dtype=plan.dtype,
            output_format=plan.output_format,
        )
        model_dir = _validate_directory_input(Path(validated.model_dir), "model_dir")
        output_path = _validate_output_file_target(Path(validated.output_path))

        if validated.output_format == "gguf":
            return self._convert_gguf(
                model_dir,
                output_path,
                dtype=validated.dtype,
                notify=_notify,
            )
        return self._convert_ggml(
            model_dir,
            output_path,
            dtype=validated.dtype,
            notify=_notify,
        )

    def _convert_ggml(
        self,
        model_dir: Path,
        output_path: Path,
        *,
        dtype: str,
        notify: Callable[[str], None],
    ) -> ConversionResult:
        notify(f"Reading Whisper config and vocabulary from {model_dir}...")
        config_path = resolve_guarded_child(model_dir, "config.json")
        config_dict = _read_json_dict(config_path, "config.json")
        hparams = parse_whisper_config_to_hparams(config_dict, dtype=dtype)

        vocab_dict = _load_vocab_dict(model_dir)
        tokens = decode_vocab_tokens(vocab_dict)
        mel_filters = compute_slaney_mel_filters(hparams.n_mels)

        use_f16 = dtype == "f16"
        notify(
            f"Converting tensors to GGML ({dtype}, n_mels={hparams.n_mels}, "
            f"vocab={hparams.n_vocab})..."
        )

        tmp_path: Path | None = None
        tensor_count = 0
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fout:
                tmp_path = Path(fout.name)

                fout.write(struct.pack("<i", GGML_FILE_MAGIC))
                fout.write(
                    struct.pack(
                        "<11i",
                        hparams.n_vocab,
                        hparams.n_audio_ctx,
                        hparams.n_audio_state,
                        hparams.n_audio_head,
                        hparams.n_audio_layer,
                        hparams.n_text_ctx,
                        hparams.n_text_state,
                        hparams.n_text_head,
                        hparams.n_text_layer,
                        hparams.n_mels,
                        hparams.ftype,
                    )
                )

                n_mel_rows, n_mel_cols = mel_filters.shape
                fout.write(struct.pack("<ii", n_mel_rows, n_mel_cols))
                fout.write(np.ascontiguousarray(mel_filters, dtype="<f4").tobytes())

                fout.write(struct.pack("<i", len(tokens)))
                for tok_bytes in tokens:
                    fout.write(struct.pack("<i", len(tok_bytes)))
                    fout.write(tok_bytes)

                for hf_name, arr in _iter_hf_weights(model_dir):
                    ggml_name = map_hf_tensor_name(hf_name)
                    if ggml_name is None:
                        continue

                    data = np.asarray(arr)
                    if ggml_name in ("encoder.conv1.bias", "encoder.conv2.bias") and data.ndim == 1:
                        data = data.reshape(data.shape[0], 1)

                    n_dims = data.ndim
                    if n_dims < 1:
                        raise ValidationError(
                            f"Tensor '{hf_name}' has invalid dimension count {n_dims}"
                        )

                    to_f16 = should_convert_tensor_to_f16(ggml_name, n_dims, use_f16=use_f16)
                    ftype_cur = 1 if to_f16 else 0
                    data_out = np.ascontiguousarray(data, dtype="<f2" if to_f16 else "<f4")

                    name_bytes = ggml_name.encode("utf-8")
                    fout.write(struct.pack("<iii", n_dims, len(name_bytes), ftype_cur))
                    for i in range(n_dims):
                        fout.write(struct.pack("<i", data_out.shape[n_dims - 1 - i]))
                    fout.write(name_bytes)
                    fout.write(data_out.tobytes())
                    tensor_count += 1

                if tensor_count == 0:
                    raise ValidationError(f"No convertible Whisper tensors found in '{model_dir}'")

                fout.flush()
                os.fsync(fout.fileno())

            os.replace(tmp_path, output_path)
            tmp_path = None
        except SeimonError:
            _cleanup_tmp(tmp_path)
            raise
        except OSError as exc:
            _cleanup_tmp(tmp_path)
            raise ValidationError(f"Failed to write GGML file '{output_path}': {exc}") from exc
        except BaseException:
            _cleanup_tmp(tmp_path)
            raise

        output_size = output_path.stat().st_size
        notify(
            f"GGML conversion complete: {output_path} "
            f"({tensor_count} tensors, {output_size / (1024 * 1024):.1f} MiB)"
        )
        return ConversionResult(
            model_dir=str(model_dir),
            output_path=str(output_path),
            dtype=dtype,
            tensor_count=tensor_count,
            vocab_size=hparams.n_vocab,
            n_mels=hparams.n_mels,
            output_size_bytes=output_size,
            output_format="ggml",
        )

    def _convert_gguf(
        self,
        model_dir: Path,
        output_path: Path,
        *,
        dtype: str,
        notify: Callable[[str], None],
    ) -> ConversionResult:
        notify(f"Reading Whisper metadata and tokenizer from {model_dir}...")
        config_dict = _read_json_dict(
            resolve_guarded_child(model_dir, "config.json"), "config.json"
        )
        gen_config = _read_optional_json_dict(model_dir, "generation_config.json")
        preproc = _read_optional_json_dict(model_dir, "preprocessor_config.json")
        if preproc is None:
            preproc = _read_optional_json_dict(model_dir, "processor_config.json")

        meta = parse_gguf_whisper_metadata(config_dict, gen_config, preproc)
        tokenizer_json = _load_tokenizer_json_or_synthesize(model_dir)
        tok = extract_gguf_tokenizer_data(tokenizer_json, meta.vocab_size)

        if isinstance(preproc, dict) and "mel_filters" in preproc:
            mel_fb = np.asarray(preproc["mel_filters"], dtype=np.float32)
            expected_mel_shape = (meta.fe_num_mels, meta.fe_n_fft // 2 + 1)
            if mel_fb.shape != expected_mel_shape:
                raise ValidationError(
                    f"mel_filters shape {mel_fb.shape} does not match {expected_mel_shape}"
                )
        else:
            mel_fb = compute_slaney_mel_filters(
                meta.fe_num_mels,
                n_fft=meta.fe_n_fft,
                sr=meta.fe_sample_rate,
            )

        win_len = meta.fe_win_length
        hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len) / win_len)).astype(np.float32)

        use_f16 = dtype == "f16"
        notify(
            f"Converting tensors to GGUF v{GGUF_VERSION} ({dtype}, variant={meta.variant}, "
            f"n_mels={meta.num_mel_bins}, vocab={meta.vocab_size})..."
        )

        tensor_tmp_path: Path | None = None
        out_tmp_path: Path | None = None
        tensor_infos: list[tuple[str, tuple[int, ...], int, int]] = []
        total_params = 0
        weight_tensor_count = 0

        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=output_path.parent,
                prefix=f".{output_path.name}.tensors.",
                suffix=".tmp",
                delete=False,
            ) as tensor_fout:
                tensor_tmp_path = Path(tensor_fout.name)
                offset = 0
                offset = _write_gguf_tensor(
                    tensor_fout,
                    tensor_infos,
                    "frontend.mel_filterbank",
                    mel_fb,
                    _GGML_TYPE_F32,
                    offset,
                )
                offset = _write_gguf_tensor(
                    tensor_fout,
                    tensor_infos,
                    "frontend.window",
                    hann,
                    _GGML_TYPE_F32,
                    offset,
                )

                for hf_name, arr in _iter_hf_weights(model_dir):
                    gguf_name = map_hf_tensor_name_to_gguf(hf_name)
                    if gguf_name is None:
                        continue
                    np_arr = np.asarray(arr)
                    if np_arr.ndim < 1:
                        raise ValidationError(
                            f"Tensor '{hf_name}' has invalid dimension count {np_arr.ndim}"
                        )
                    total_params += int(np_arr.size)
                    weight_tensor_count += 1
                    to_f16 = should_convert_gguf_tensor_to_f16(gguf_name, use_f16=use_f16)
                    ggml_type = _GGML_TYPE_F16 if to_f16 else _GGML_TYPE_F32
                    offset = _write_gguf_tensor(
                        tensor_fout,
                        tensor_infos,
                        gguf_name,
                        np_arr,
                        ggml_type,
                        offset,
                    )

                if weight_tensor_count == 0:
                    raise ValidationError(f"No convertible Whisper tensors found in '{model_dir}'")
                tensor_fout.flush()

            kv = _GgufKvStore()
            kv.add_string("general.architecture", "whisper")
            kv.add_string("general.name", meta.display_name)
            kv.add_string("general.basename", "whisper")
            kv.add_string("general.size_label", compute_size_label(total_params))
            kv.add_string("general.author", "seimon")
            kv.add_uint32("general.file_type", 1 if use_f16 else 0)
            kv.add_array_str("general.languages", meta.languages)

            kv.add_string("stt.variant", meta.variant)
            is_multilingual = len(meta.languages) > 1
            kv.add_bool("stt.capability.lang_detect", is_multilingual)
            kv.add_bool("stt.capability.translate", is_multilingual)
            kv.add_bool("stt.capability.timestamps", True)
            kv.add_bool("stt.capability.streaming", False)
            kv.add_bool("stt.capability.speaker_diarization", False)
            if is_multilingual:
                kv.add_array_str("stt.translation.target_languages", ["en"])

            kv.add_string("tokenizer.ggml.model", "gpt2")
            kv.add_string("tokenizer.ggml.pre", "gpt2")
            kv.add_array_str("tokenizer.ggml.tokens", tok["tokens"])
            kv.add_array_int32("tokenizer.ggml.token_type", tok["types"])
            kv.add_array_str("tokenizer.ggml.merges", tok["merges"])
            if tok["bos_id"] is not None:
                kv.add_uint32("tokenizer.ggml.bos_token_id", tok["bos_id"])
            if tok["eos_id"] is not None:
                kv.add_uint32("tokenizer.ggml.eos_token_id", tok["eos_id"])
            if tok["pad_id"] is not None:
                kv.add_uint32("tokenizer.ggml.padding_token_id", tok["pad_id"])
            kv.add_bool("tokenizer.ggml.add_bos_token", False)

            kv.add_uint32("stt.whisper.encoder.n_layers", meta.enc_n_layers)
            kv.add_uint32("stt.whisper.encoder.d_model", meta.d_model)
            kv.add_uint32("stt.whisper.encoder.n_heads", meta.enc_n_heads)
            kv.add_uint32("stt.whisper.encoder.ffn_dim", meta.enc_ffn_dim)
            kv.add_uint32("stt.whisper.encoder.num_mel_bins", meta.num_mel_bins)
            kv.add_uint32("stt.whisper.encoder.max_source_positions", meta.max_source_positions)
            kv.add_string("stt.whisper.encoder.activation", meta.activation)

            kv.add_uint32("stt.whisper.decoder.n_layers", meta.dec_n_layers)
            kv.add_uint32("stt.whisper.decoder.d_model", meta.d_model)
            kv.add_uint32("stt.whisper.decoder.n_heads", meta.dec_n_heads)
            kv.add_uint32("stt.whisper.decoder.ffn_dim", meta.dec_ffn_dim)
            kv.add_uint32("stt.whisper.decoder.max_target_positions", meta.max_target_positions)
            kv.add_uint32("stt.whisper.decoder.vocab_size", meta.vocab_size)
            kv.add_string("stt.whisper.decoder.activation", meta.activation)
            kv.add_bool("stt.whisper.decoder.tie_word_embeddings", True)
            kv.add_bool("stt.whisper.decoder.scale_embedding", meta.scale_embedding)

            kv.add_uint32("stt.whisper.decoder_start_token_id", meta.decoder_start_token_id)
            kv.add_uint32("stt.whisper.no_timestamps_token_id", meta.no_timestamps_token_id)
            if tok["sot_id"] is not None:
                kv.add_uint32("stt.whisper.sot_token_id", tok["sot_id"])
            if tok["transcribe_id"] is not None:
                kv.add_uint32("stt.whisper.transcribe_token_id", tok["transcribe_id"])
            if tok["translate_id"] is not None:
                kv.add_uint32("stt.whisper.translate_token_id", tok["translate_id"])
            if tok["prev_sot_id"] is not None:
                kv.add_uint32("stt.whisper.prev_sot_token_id", tok["prev_sot_id"])
            if meta.suppress_tokens:
                kv.add_array_int32("stt.whisper.suppress_tokens", meta.suppress_tokens)
            if meta.begin_suppress_tokens:
                kv.add_array_int32("stt.whisper.begin_suppress_tokens", meta.begin_suppress_tokens)

            kv.add_string("stt.frontend.type", "mel")
            kv.add_uint32("stt.frontend.num_mels", meta.fe_num_mels)
            kv.add_uint32("stt.frontend.sample_rate", meta.fe_sample_rate)
            kv.add_uint32("stt.frontend.n_fft", meta.fe_n_fft)
            kv.add_uint32("stt.frontend.win_length", meta.fe_win_length)
            kv.add_uint32("stt.frontend.hop_length", meta.fe_hop_length)
            kv.add_string("stt.frontend.window", "hann_periodic")
            kv.add_string("stt.frontend.normalize", "whisper_logmel")
            kv.add_float32("stt.frontend.dither", 0.0)
            kv.add_float32("stt.frontend.pre_emphasis", 0.0)
            kv.add_float32("stt.frontend.f_min", 0.0)
            kv.add_float32("stt.frontend.f_max", float(meta.fe_sample_rate) / 2.0)
            kv.add_string("stt.frontend.pad_mode", "reflect")
            kv.add_bool("stt.frontend.center", True)
            kv.add_string("stt.frontend.mel_norm", "slaney")
            kv.add_uint32("stt.frontend.chunk_length", meta.fe_chunk_length)
            kv.add_uint32("stt.frontend.n_samples", meta.fe_n_samples)
            kv.add_uint32("stt.frontend.nb_max_frames", meta.fe_nb_max_frames)

            ordered_kvs = kv.ordered_items()

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as out_fout:
                out_tmp_path = Path(out_fout.name)
                out_fout.write(GGUF_MAGIC)
                out_fout.write(
                    struct.pack("<IQQ", GGUF_VERSION, len(tensor_infos), len(ordered_kvs))
                )

                for key, vtype, val in ordered_kvs:
                    out_fout.write(_GgufKvStore.encode_kv(key, vtype, val))

                for t_name, t_shape, t_type, t_offset in tensor_infos:
                    out_fout.write(_pack_gguf_string(t_name))
                    out_fout.write(struct.pack("<I", len(t_shape)))
                    for dim in reversed(t_shape):
                        out_fout.write(struct.pack("<Q", dim))
                    out_fout.write(struct.pack("<IQ", t_type, t_offset))

                header_pad = _pad_bytes(out_fout.tell())
                if header_pad:
                    out_fout.write(b"\x00" * header_pad)

                with tensor_tmp_path.open("rb") as tensor_fin:
                    while True:
                        chunk = tensor_fin.read(_COPY_CHUNK_BYTES)
                        if not chunk:
                            break
                        out_fout.write(chunk)

                out_fout.flush()
                os.fsync(out_fout.fileno())

            _cleanup_tmp(tensor_tmp_path)
            tensor_tmp_path = None
            os.replace(out_tmp_path, output_path)
            out_tmp_path = None
        except SeimonError:
            _cleanup_tmp(tensor_tmp_path)
            _cleanup_tmp(out_tmp_path)
            raise
        except OSError as exc:
            _cleanup_tmp(tensor_tmp_path)
            _cleanup_tmp(out_tmp_path)
            raise ValidationError(f"Failed to write GGUF file '{output_path}': {exc}") from exc
        except BaseException:
            _cleanup_tmp(tensor_tmp_path)
            _cleanup_tmp(out_tmp_path)
            raise

        output_size = output_path.stat().st_size
        total_tensors = len(tensor_infos)
        notify(
            f"GGUF conversion complete: {output_path} "
            f"({total_tensors} tensors, {output_size / (1024 * 1024):.1f} MiB)"
        )
        return ConversionResult(
            model_dir=str(model_dir),
            output_path=str(output_path),
            dtype=dtype,
            tensor_count=total_tensors,
            vocab_size=meta.vocab_size,
            n_mels=meta.num_mel_bins,
            output_size_bytes=output_size,
            output_format="gguf",
        )
