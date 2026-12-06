"""Integration tests for pure-Python safetensors -> whisper.cpp GGML (.bin) conversion."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from seimon.features.conversion.model import (
    GGML_FILE_MAGIC,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    ConversionPlan,
)
from seimon.features.conversion.repository import (
    GgmlWhisperConverter,
    compute_slaney_mel_filters,
    resolve_conversion_paths,
)
from seimon.features.conversion.service import build_gpt2_byte_decoder
from seimon.shared.errors import SecurityBoundaryError, ValidationError


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write a valid .safetensors binary file from {name: (dtype_tag, array)}."""
    header: dict[str, object] = {}
    body_parts: list[bytes] = []
    offset = 0
    for name, (dtype_tag, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        body_parts.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for part in body_parts:
            f.write(part)


def _tiny_whisper_tensors() -> dict[str, tuple[str, np.ndarray]]:
    rng = np.random.default_rng(7)
    d = 8
    mels = 80
    vocab = 6
    ctx = 4
    # Include BF16, F16, and F32 weights plus proj_out.weight (which should be skipped)
    f32_w = rng.normal(0, 0.1, size=(d, mels, 3)).astype(np.float32)
    f32_to_bf16 = (f32_w.view(np.uint32) >> 16).astype("<u2")
    return {
        "model.encoder.conv1.weight": ("BF16", f32_to_bf16),
        "model.encoder.conv1.bias": ("F32", np.zeros((d,), dtype="<f4")),
        "model.encoder.embed_positions.weight": ("F32", rng.normal(0, 0.1, (ctx, d)).astype("<f4")),
        "model.encoder.layers.0.self_attn.q_proj.weight": (
            "F16",
            rng.normal(0, 0.1, (d, d)).astype("<f2"),
        ),
        "model.encoder.layers.0.self_attn.q_proj.bias": ("F32", np.ones((d,), dtype="<f4")),
        "model.decoder.embed_tokens.weight": ("F32", rng.normal(0, 0.1, (vocab, d)).astype("<f4")),
        "model.decoder.embed_positions.weight": ("F32", rng.normal(0, 0.1, (ctx, d)).astype("<f4")),
        "model.decoder.layers.0.encoder_attn.k_proj.weight": (
            "F32",
            rng.normal(0, 0.1, (d, d)).astype("<f4"),
        ),
        "proj_out.weight": ("F32", rng.normal(0, 0.1, (vocab, d)).astype("<f4")),
    }


def _write_tiny_hf_model(model_dir: Path, *, sharded: bool = False) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "whisper",
        "vocab_size": 6,
        "max_source_positions": 4,
        "d_model": 8,
        "encoder_attention_heads": 2,
        "encoder_layers": 1,
        "max_target_positions": 4,
        "decoder_attention_heads": 2,
        "decoder_layers": 1,
        "num_mel_bins": 80,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    byte_enc = {b: c for c, b in build_gpt2_byte_decoder().items()}
    vocab = {
        "a": 0,
        f"{byte_enc[0x20]}b": 1,
        "c": 2,
        "d": 3,
    }
    (model_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    tensors = _tiny_whisper_tensors()
    (model_dir / "generation_config.json").write_text(
        json.dumps(
            {
                "decoder_start_token_id": 4,
                "no_timestamps_token_id": 5,
                "lang_to_id": {"<|en|>": 4, "<|ja|>": 5},
                "suppress_tokens": [1],
                "begin_suppress_tokens": [2],
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "feature_extractor": {
                    "sampling_rate": 16000,
                    "n_fft": 400,
                    "hop_length": 160,
                    "feature_size": 80,
                    "chunk_length": 30,
                }
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, f"{byte_enc[0x20]}b": 1, "c": 2, "<|endoftext|>": 3},
                    "merges": [["a", "c"]],
                },
                "added_tokens": [
                    {"id": 4, "content": "<|startoftranscript|>", "special": True},
                    {"id": 5, "content": "<|transcribe|>", "special": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    if not sharded:
        _write_safetensors(model_dir / "model.safetensors", tensors)
    else:
        keys = list(tensors.keys())
        mid = len(keys) // 2
        part1 = {k: tensors[k] for k in keys[:mid]}
        part2 = {k: tensors[k] for k in keys[mid:]}
        _write_safetensors(model_dir / "model-00001-of-00002.safetensors", part1)
        _write_safetensors(model_dir / "model-00002-of-00002.safetensors", part2)
        weight_map = {k: "model-00001-of-00002.safetensors" for k in part1}
        weight_map.update({k: "model-00002-of-00002.safetensors" for k in part2})
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}),
            encoding="utf-8",
        )


def _parse_ggml_bin(
    path: Path,
) -> tuple[
    tuple[int, ...],
    tuple[int, int],
    list[bytes],
    dict[str, tuple[int, tuple[int, ...], np.ndarray]],
]:
    with path.open("rb") as f:
        (magic,) = struct.unpack("<i", f.read(4))
        assert magic == GGML_FILE_MAGIC
        hparams = struct.unpack("<11i", f.read(44))
        n_mel, n_fft = struct.unpack("<ii", f.read(8))
        _mel_bytes = f.read(n_mel * n_fft * 4)
        assert len(_mel_bytes) == n_mel * n_fft * 4

        (n_tok,) = struct.unpack("<i", f.read(4))
        tokens: list[bytes] = []
        for _ in range(n_tok):
            (tlen,) = struct.unpack("<i", f.read(4))
            tokens.append(f.read(tlen))

        parsed_tensors: dict[str, tuple[int, tuple[int, ...], np.ndarray]] = {}
        while True:
            hdr = f.read(12)
            if not hdr:
                break
            n_dims, name_len, ftype = struct.unpack("<iii", hdr)
            dims_rev = struct.unpack(f"<{n_dims}i", f.read(4 * n_dims))
            shape = tuple(reversed(dims_rev))
            name = f.read(name_len).decode("utf-8")
            elem_dtype = "<f2" if ftype == 1 else "<f4"
            elem_size = 2 if ftype == 1 else 4
            count = 1
            for dim in shape:
                count *= dim
            arr = np.frombuffer(f.read(count * elem_size), dtype=elem_dtype).reshape(shape)
            parsed_tensors[name] = (ftype, shape, arr)

    return hparams, (n_mel, n_fft), tokens, parsed_tensors


def test_compute_slaney_mel_filters_shapes_and_normalization() -> None:
    f80 = compute_slaney_mel_filters(80)
    f128 = compute_slaney_mel_filters(128)
    assert f80.shape == (80, 201)
    assert f80.dtype == np.float32
    assert f128.shape == (128, 201)
    assert np.all(f128 >= 0.0)


@pytest.mark.parametrize("sharded", [False, True])
def test_ggml_converter_writes_valid_binary_f16(tmp_path: Path, sharded: bool) -> None:
    model_dir = tmp_path / "hf_model"
    _write_tiny_hf_model(model_dir, sharded=sharded)
    out_bin = tmp_path / "out" / "ggml-model.bin"

    logs: list[str] = []
    result = GgmlWhisperConverter().convert(
        ConversionPlan(
            model_dir=str(model_dir),
            output_path=str(out_bin),
            dtype="f16",
            output_format="ggml",
        ),
        progress_cb=logs.append,
    )

    assert out_bin.is_file()
    assert result.dtype == "f16"
    assert result.tensor_count == 8  # 9 input minus skipped proj_out.weight
    assert result.vocab_size == 6
    assert result.n_mels == 80
    assert result.output_size_bytes == out_bin.stat().st_size
    assert any("GGML conversion complete" in msg for msg in logs)

    hparams, mel_shape, tokens, tensors = _parse_ggml_bin(out_bin)
    assert hparams == (6, 4, 8, 2, 1, 4, 8, 2, 1, 80, 1)
    assert mel_shape == (80, 201)
    assert tokens == [b"a", b" b", b"c", b"d"]
    assert "proj_out.weight" not in tensors

    # Verify conv1.bias reshaped to (8, 1) and kept as F32 (ftype=0)
    conv1_ftype, conv1_shape, _ = tensors["encoder.conv1.bias"]
    assert conv1_ftype == 0
    assert conv1_shape == (8, 1)

    # Verify positional embeddings kept as F32 (ftype=0) even in f16 mode
    assert tensors["encoder.positional_embedding"][0] == 0
    assert tensors["decoder.positional_embedding"][0] == 0

    # Verify 2D/3D weights converted to F16 (ftype=1)
    assert tensors["encoder.conv1.weight"][0] == 1
    assert tensors["encoder.blocks.0.attn.query.weight"][0] == 1
    assert tensors["decoder.blocks.0.cross_attn.key.weight"][0] == 1

    # Verify 1D non-conv bias kept as F32 (ftype=0)
    assert tensors["encoder.blocks.0.attn.query.bias"][0] == 0


def test_ggml_converter_rejects_traversal_and_missing_files(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    model_dir.mkdir()
    with pytest.raises(SecurityBoundaryError):
        GgmlWhisperConverter().convert(
            ConversionPlan(model_dir=str(model_dir / ".."), output_path=str(tmp_path / "a.bin"))
        )
    with pytest.raises(ValidationError):
        GgmlWhisperConverter().convert(
            ConversionPlan(model_dir=str(model_dir), output_path=str(tmp_path / "a.bin"))
        )


def _read_gguf_string(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_gguf_value(f, vtype: int):
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:
        return _read_gguf_string(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type == 8:
            return [_read_gguf_string(f) for _ in range(count)]
        if elem_type == 5:
            return list(struct.unpack(f"<{count}i", f.read(4 * count)))
        if elem_type == 4:
            return list(struct.unpack(f"<{count}I", f.read(4 * count)))
    raise AssertionError(f"Unexpected GGUF value type: {vtype}")


def test_gguf_converter_writes_valid_gguf_v3(tmp_path: Path) -> None:
    model_dir = tmp_path / "hf_model"
    _write_tiny_hf_model(model_dir, sharded=False)
    out_gguf = tmp_path / "out" / "model.gguf"

    logs: list[str] = []
    result = GgmlWhisperConverter().convert(
        ConversionPlan(
            model_dir=str(model_dir),
            output_path=str(out_gguf),
            dtype="f16",
            output_format="gguf",
        ),
        progress_cb=logs.append,
    )

    assert out_gguf.is_file()
    assert result.output_format == "gguf"
    assert result.tensor_count == 10  # 8 model tensors + frontend.mel_filterbank + frontend.window
    assert any("GGUF conversion complete" in m for m in logs)

    with out_gguf.open("rb") as f:
        assert f.read(4) == GGUF_MAGIC
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert version == GGUF_VERSION
        assert n_tensors == 10

        kvs: list[tuple[str, object]] = []
        for _ in range(n_kv):
            k = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            kvs.append((k, _read_gguf_value(f, vtype)))

        kv_dict = dict(kvs)
        assert kv_dict["general.architecture"] == "whisper"
        assert kv_dict["general.basename"] == "whisper"
        assert kv_dict["general.file_type"] == 1
        assert kv_dict["general.languages"] == ["en", "ja"]
        assert kv_dict["stt.capability.lang_detect"] is True
        assert kv_dict["stt.capability.streaming"] is False
        assert kv_dict["stt.whisper.encoder.num_mel_bins"] == 80
        assert kv_dict["stt.whisper.decoder.vocab_size"] == 6
        assert kv_dict["stt.frontend.mel_norm"] == "slaney"
        assert kv_dict["tokenizer.ggml.model"] == "gpt2"
        assert len(kv_dict["tokenizer.ggml.tokens"]) == 6
        # Bulk tokenizer KVs should be relocated at the tail
        keys_order = [k for k, _ in kvs]
        assert keys_order[-3:] == [
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.merges",
        ]

        tensors_meta: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            t_name = _read_gguf_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims_rev = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            t_type, t_offset = struct.unpack("<IQ", f.read(12))
            assert t_offset % GGUF_DEFAULT_ALIGNMENT == 0
            tensors_meta[t_name] = (tuple(reversed(dims_rev)), t_type, t_offset)

        data_start = f.tell()
        pad = (
            GGUF_DEFAULT_ALIGNMENT - (data_start % GGUF_DEFAULT_ALIGNMENT)
        ) % GGUF_DEFAULT_ALIGNMENT
        data_start += pad
        assert data_start % GGUF_DEFAULT_ALIGNMENT == 0

        assert tensors_meta["frontend.mel_filterbank"][:2] == ((80, 201), 0)
        assert tensors_meta["frontend.window"][:2] == ((400,), 0)
        # 1D bias stays 1D and F32 in GGUF
        assert tensors_meta["enc.conv.0.bias"][:2] == ((8,), 0)
        # 2D/3D weights are F16 in f16 mode
        assert tensors_meta["enc.conv.0.weight"][1] == 1
        assert tensors_meta["enc.blocks.0.attn.q.weight"][1] == 1
        assert tensors_meta["dec.blocks.0.cross_attn.k.weight"][1] == 1
        # Positional embeddings stay F32
        assert tensors_meta["enc.pos_emb.weight"][1] == 0
        assert tensors_meta["dec.pos_emb.weight"][1] == 0


def test_resolve_conversion_paths_defaults(tmp_path: Path) -> None:
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    model_dir, out_path = resolve_conversion_paths(project_dir, None, None)
    assert model_dir == project_dir.resolve() / "outputs" / "merged_model"
    assert out_path == project_dir.resolve() / "outputs" / "model.gguf"

    model_dir_bin, out_path_bin = resolve_conversion_paths(
        project_dir, None, None, output_format="ggml"
    )
    assert model_dir_bin == project_dir.resolve() / "outputs" / "merged_model"
    assert out_path_bin == project_dir.resolve() / "outputs" / "ggml-model.bin"

    standalone_model = tmp_path / "my_model"
    standalone_model.mkdir()
    s_model, s_out = resolve_conversion_paths(None, standalone_model, None)
    assert s_model == standalone_model
    assert s_out == tmp_path.resolve() / "model.gguf"
