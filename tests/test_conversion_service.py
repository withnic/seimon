"""Unit tests for pure Core conversion logic."""

import pytest

from seimon.features.conversion.service import (
    build_conversion_plan,
    build_gpt2_byte_decoder,
    compute_size_label,
    decode_vocab_tokens,
    extract_gguf_tokenizer_data,
    infer_whisper_variant,
    map_hf_tensor_name,
    map_hf_tensor_name_to_gguf,
    parse_gguf_whisper_metadata,
    parse_whisper_config_to_hparams,
    should_convert_gguf_tensor_to_f16,
    should_convert_tensor_to_f16,
    validate_conversion_format,
    validate_ggml_dtype,
)
from seimon.shared.errors import SecurityBoundaryError, ValidationError


def test_validate_ggml_dtype() -> None:
    assert validate_ggml_dtype("f16") == "f16"
    assert validate_ggml_dtype(" F32 ") == "f32"
    with pytest.raises(ValidationError):
        validate_ggml_dtype("q5_0")


def test_parse_whisper_config_to_hparams_large_v3_turbo() -> None:
    cfg = {
        "model_type": "whisper",
        "vocab_size": 51866,
        "max_source_positions": 1500,
        "d_model": 1280,
        "encoder_attention_heads": 20,
        "encoder_layers": 32,
        "max_target_positions": 448,
        "decoder_attention_heads": 20,
        "decoder_layers": 4,
        "num_mel_bins": 128,
    }
    hp = parse_whisper_config_to_hparams(cfg, dtype="f16")
    assert hp.n_vocab == 51866
    assert hp.n_audio_ctx == 1500
    assert hp.n_audio_state == 1280
    assert hp.n_audio_head == 20
    assert hp.n_audio_layer == 32
    assert hp.n_text_ctx == 448
    assert hp.n_text_state == 1280
    assert hp.n_text_head == 20
    assert hp.n_text_layer == 4
    assert hp.n_mels == 128
    assert hp.ftype == 1

    hp_f32 = parse_whisper_config_to_hparams(cfg, dtype="f32")
    assert hp_f32.ftype == 0


def test_parse_whisper_config_rejects_invalid() -> None:
    with pytest.raises(ValidationError):
        parse_whisper_config_to_hparams({"model_type": "llama"})
    with pytest.raises(ValidationError):
        parse_whisper_config_to_hparams({"model_type": "whisper", "vocab_size": -1})
    with pytest.raises(ValidationError):
        parse_whisper_config_to_hparams({"model_type": "whisper", "vocab_size": True})


@pytest.mark.parametrize(
    ("hf_name", "expected"),
    [
        ("proj_out.weight", None),
        ("model.encoder.conv1.weight", "encoder.conv1.weight"),
        ("model.encoder.conv2.bias", "encoder.conv2.bias"),
        ("model.encoder.embed_positions.weight", "encoder.positional_embedding"),
        ("model.encoder.layer_norm.weight", "encoder.ln_post.weight"),
        ("model.encoder.layers.0.self_attn.q_proj.weight", "encoder.blocks.0.attn.query.weight"),
        ("model.encoder.layers.0.self_attn.k_proj.weight", "encoder.blocks.0.attn.key.weight"),
        ("model.encoder.layers.0.self_attn.v_proj.bias", "encoder.blocks.0.attn.value.bias"),
        ("model.encoder.layers.0.self_attn.out_proj.weight", "encoder.blocks.0.attn.out.weight"),
        ("model.encoder.layers.0.self_attn_layer_norm.weight", "encoder.blocks.0.attn_ln.weight"),
        ("model.encoder.layers.0.fc1.weight", "encoder.blocks.0.mlp.0.weight"),
        ("model.encoder.layers.0.fc2.bias", "encoder.blocks.0.mlp.2.bias"),
        ("model.encoder.layers.0.final_layer_norm.weight", "encoder.blocks.0.mlp_ln.weight"),
        ("model.decoder.embed_tokens.weight", "decoder.token_embedding.weight"),
        ("model.decoder.embed_positions.weight", "decoder.positional_embedding"),
        ("model.decoder.layer_norm.bias", "decoder.ln.bias"),
        (
            "model.decoder.layers.3.encoder_attn.q_proj.weight",
            "decoder.blocks.3.cross_attn.query.weight",
        ),
        (
            "model.decoder.layers.3.encoder_attn.k_proj.weight",
            "decoder.blocks.3.cross_attn.key.weight",
        ),
        (
            "model.decoder.layers.3.encoder_attn.v_proj.bias",
            "decoder.blocks.3.cross_attn.value.bias",
        ),
        (
            "model.decoder.layers.3.encoder_attn.out_proj.weight",
            "decoder.blocks.3.cross_attn.out.weight",
        ),
        (
            "model.decoder.layers.3.encoder_attn_layer_norm.bias",
            "decoder.blocks.3.cross_attn_ln.bias",
        ),
    ],
)
def test_map_hf_tensor_name_valid(hf_name: str, expected: str | None) -> None:
    assert map_hf_tensor_name(hf_name) == expected


def test_map_hf_tensor_name_rejects_unknown() -> None:
    with pytest.raises(ValidationError):
        map_hf_tensor_name("model.encoder.unknown_layer.weight")


def test_should_convert_tensor_to_f16() -> None:
    assert not should_convert_tensor_to_f16("encoder.blocks.0.attn.query.weight", 2, use_f16=False)
    assert not should_convert_tensor_to_f16("encoder.blocks.0.attn.query.bias", 1, use_f16=True)
    assert not should_convert_tensor_to_f16("encoder.conv1.bias", 2, use_f16=True)
    assert not should_convert_tensor_to_f16("encoder.conv2.bias", 2, use_f16=True)
    assert not should_convert_tensor_to_f16("encoder.positional_embedding", 2, use_f16=True)
    assert not should_convert_tensor_to_f16("decoder.positional_embedding", 2, use_f16=True)
    assert should_convert_tensor_to_f16("encoder.conv1.weight", 3, use_f16=True)
    assert should_convert_tensor_to_f16("encoder.blocks.0.attn.query.weight", 2, use_f16=True)


def test_decode_vocab_tokens_roundtrip() -> None:
    byte_decoder = build_gpt2_byte_decoder()
    space_char = next(ch for ch, b in byte_decoder.items() if b == 0x20)
    newline_char = next(ch for ch, b in byte_decoder.items() if b == 0x0A)
    vocab = {
        f"{space_char}hi": 1,
        "!": 0,
        newline_char: 2,
    }
    tokens = decode_vocab_tokens(vocab)
    assert tokens == (b"!", b" hi", b"\n")


def test_build_conversion_plan_rejects_nul_and_empty() -> None:
    with pytest.raises(SecurityBoundaryError):
        build_conversion_plan("a\x00b", "out.bin")
    with pytest.raises(ValidationError):
        build_conversion_plan("", "out.bin")
    assert validate_conversion_format(" GGUF ") == "gguf"
    assert validate_conversion_format("ggml") == "ggml"
    with pytest.raises(ValidationError):
        validate_conversion_format("onnx")


@pytest.mark.parametrize(
    ("hf_name", "expected"),
    [
        ("proj_out.weight", None),
        ("model.encoder.conv1.weight", "enc.conv.0.weight"),
        ("model.encoder.conv2.bias", "enc.conv.1.bias"),
        ("model.encoder.embed_positions.weight", "enc.pos_emb.weight"),
        ("model.encoder.layer_norm.weight", "enc.final_norm.weight"),
        ("model.encoder.layers.0.self_attn.q_proj.weight", "enc.blocks.0.attn.q.weight"),
        ("model.encoder.layers.0.self_attn.k_proj.weight", "enc.blocks.0.attn.k.weight"),
        ("model.encoder.layers.0.self_attn_layer_norm.bias", "enc.blocks.0.norm_attn.bias"),
        ("model.encoder.layers.0.fc1.weight", "enc.blocks.0.ffn.fc1.weight"),
        ("model.encoder.layers.0.final_layer_norm.weight", "enc.blocks.0.norm_ffn.weight"),
        ("model.decoder.embed_tokens.weight", "dec.token_embd.weight"),
        ("model.decoder.embed_positions.weight", "dec.pos_emb.weight"),
        ("model.decoder.layer_norm.bias", "dec.final_norm.bias"),
        ("model.decoder.layers.2.self_attn.v_proj.bias", "dec.blocks.2.self_attn.v.bias"),
        (
            "model.decoder.layers.2.encoder_attn.out_proj.weight",
            "dec.blocks.2.cross_attn.out.weight",
        ),
        ("model.decoder.layers.2.encoder_attn_layer_norm.weight", "dec.blocks.2.norm_cross.weight"),
    ],
)
def test_map_hf_tensor_name_to_gguf(hf_name: str, expected: str | None) -> None:
    assert map_hf_tensor_name_to_gguf(hf_name) == expected


def test_should_convert_gguf_tensor_to_f16() -> None:
    assert not should_convert_gguf_tensor_to_f16("enc.blocks.0.attn.q.weight", use_f16=False)
    assert not should_convert_gguf_tensor_to_f16("enc.conv.0.bias", use_f16=True)
    assert not should_convert_gguf_tensor_to_f16("enc.blocks.0.norm_attn.weight", use_f16=True)
    assert not should_convert_gguf_tensor_to_f16("dec.final_norm.weight", use_f16=True)
    assert not should_convert_gguf_tensor_to_f16("enc.pos_emb.weight", use_f16=True)
    assert not should_convert_gguf_tensor_to_f16("frontend.mel_filterbank", use_f16=True)
    assert should_convert_gguf_tensor_to_f16("enc.conv.0.weight", use_f16=True)
    assert should_convert_gguf_tensor_to_f16("dec.token_embd.weight", use_f16=True)


def test_compute_size_label_and_infer_variant() -> None:
    assert compute_size_label(809_000_000) == "809M"
    assert compute_size_label(1_550_000_000) == "1.6B"
    assert infer_whisper_variant(32, 4, 1280, 128, True) == (
        "whisper-large-v3-turbo",
        "Whisper Large v3 Turbo",
    )
    assert infer_whisper_variant(6, 6, 512, 80, False) == (
        "whisper-base.en",
        "Whisper Base (English)",
    )


def test_parse_gguf_whisper_metadata_processor_and_preprocessor() -> None:
    cfg = {
        "model_type": "whisper",
        "d_model": 1280,
        "encoder_layers": 32,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "decoder_layers": 4,
        "decoder_attention_heads": 20,
        "decoder_ffn_dim": 5120,
        "num_mel_bins": 128,
        "max_source_positions": 1500,
        "max_target_positions": 448,
        "vocab_size": 51866,
        "activation_function": "gelu",
    }
    gen_cfg = {
        "decoder_start_token_id": 50258,
        "no_timestamps_token_id": 50363,
        "lang_to_id": {"<|en|>": 50259, "<|ja|>": 50266},
        "suppress_tokens": [1, 2],
        "begin_suppress_tokens": [220, 50257],
    }
    proc_cfg = {
        "feature_extractor": {
            "sampling_rate": 16000,
            "n_fft": 400,
            "hop_length": 160,
            "feature_size": 128,
            "chunk_length": 30,
        }
    }
    meta = parse_gguf_whisper_metadata(cfg, gen_cfg, proc_cfg)
    assert meta.variant == "whisper-large-v3-turbo"
    assert meta.languages == ("en", "ja")
    assert meta.fe_num_mels == 128
    assert meta.fe_nb_max_frames == 3000

    flat_preproc = {"sampling_rate": 16000, "n_fft": 400, "hop_length": 160, "feature_size": 80}
    meta2 = parse_gguf_whisper_metadata(cfg, None, flat_preproc)
    assert meta2.fe_num_mels == 80
    assert meta2.languages == ("en",)


def test_extract_gguf_tokenizer_data() -> None:
    tj = {
        "model": {
            "type": "BPE",
            "vocab": {"!": 0, "a": 1, "<|endoftext|>": 2},
            "merges": [["!", "a"]],
        },
        "added_tokens": [
            {"id": 2, "content": "<|endoftext|>", "special": True},
            {"id": 3, "content": "<|startoftranscript|>", "special": True},
            {"id": 4, "content": "<|transcribe|>", "special": True},
        ],
    }
    tok = extract_gguf_tokenizer_data(tj, vocab_size=6)
    assert tok["tokens"] == [
        "!",
        "a",
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|transcribe|>",
        "<|unused_5|>",
    ]
    assert tok["types"] == [1, 1, 3, 3, 3, 1]
    assert tok["merges"] == ["! a"]
    assert tok["bos_id"] == 2
    assert tok["sot_id"] == 3
    assert tok["transcribe_id"] == 4
