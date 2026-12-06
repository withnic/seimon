"""Pure Core logic for mapping HF Whisper config/tensors/vocab into GGML and GGUF."""

import re
import unicodedata
from typing import Any

from seimon.features.conversion.model import (
    DEFAULT_CONVERSION_FORMAT,
    DEFAULT_GGML_DTYPE,
    GGUF_TOKEN_TYPE_CONTROL,
    GGUF_TOKEN_TYPE_NORMAL,
    SUPPORTED_CONVERSION_FORMATS,
    SUPPORTED_GGML_DTYPES,
    WHISPER_N_FFT,
    WHISPER_SAMPLE_RATE,
    ConversionPlan,
    GgmlHParams,
    GgufWhisperMetadata,
)
from seimon.shared.errors import SecurityBoundaryError, ValidationError

_DISALLOWED_TEXT_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})

_EXACT_TENSOR_MAP: dict[str, str] = {
    "encoder.embed_positions.weight": "encoder.positional_embedding",
    "decoder.embed_tokens.weight": "decoder.token_embedding.weight",
    "decoder.embed_positions.weight": "decoder.positional_embedding",
}

_SEGMENT_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("encoder.layer_norm.", "encoder.ln_post."),
    ("decoder.layer_norm.", "decoder.ln."),
    (".layers.", ".blocks."),
    (".self_attn.q_proj.", ".attn.query."),
    (".self_attn.k_proj.", ".attn.key."),
    (".self_attn.v_proj.", ".attn.value."),
    (".self_attn.out_proj.", ".attn.out."),
    (".self_attn_layer_norm.", ".attn_ln."),
    (".encoder_attn.q_proj.", ".cross_attn.query."),
    (".encoder_attn.k_proj.", ".cross_attn.key."),
    (".encoder_attn.v_proj.", ".cross_attn.value."),
    (".encoder_attn.out_proj.", ".cross_attn.out."),
    (".encoder_attn_layer_norm.", ".cross_attn_ln."),
    (".fc1.", ".mlp.0."),
    (".fc2.", ".mlp.2."),
    (".final_layer_norm.", ".mlp_ln."),
)

_VALID_GGML_TENSOR_RE = re.compile(
    r"^(?:"
    r"encoder\.conv[12]\.(?:weight|bias)"
    r"|encoder\.positional_embedding"
    r"|encoder\.ln_post\.(?:weight|bias)"
    r"|decoder\.token_embedding\.weight"
    r"|decoder\.positional_embedding"
    r"|decoder\.ln\.(?:weight|bias)"
    r"|encoder\.blocks\.\d+\.(?:attn\.(?:query|key|value|out)\.(?:weight|bias)"
    r"|attn_ln\.(?:weight|bias)|mlp\.(?:0|2)\.(?:weight|bias)|mlp_ln\.(?:weight|bias))"
    r"|decoder\.blocks\.\d+\.(?:(?:attn|cross_attn)\.(?:query|key|value|out)\.(?:weight|bias)"
    r"|(?:attn_ln|cross_attn_ln)\.(?:weight|bias)|mlp\.(?:0|2)\.(?:weight|bias)|mlp_ln\.(?:weight|bias))"
    r")$"
)

_F32_ONLY_TENSOR_NAMES = frozenset(
    {
        "encoder.conv1.bias",
        "encoder.conv2.bias",
        "encoder.positional_embedding",
        "decoder.positional_embedding",
    }
)

_GGUF_EXACT_TENSOR_MAP: dict[str, str] = {
    "encoder.conv1.weight": "enc.conv.0.weight",
    "encoder.conv1.bias": "enc.conv.0.bias",
    "encoder.conv2.weight": "enc.conv.1.weight",
    "encoder.conv2.bias": "enc.conv.1.bias",
    "encoder.embed_positions.weight": "enc.pos_emb.weight",
    "encoder.layer_norm.weight": "enc.final_norm.weight",
    "encoder.layer_norm.bias": "enc.final_norm.bias",
    "decoder.embed_tokens.weight": "dec.token_embd.weight",
    "decoder.embed_positions.weight": "dec.pos_emb.weight",
    "decoder.layer_norm.weight": "dec.final_norm.weight",
    "decoder.layer_norm.bias": "dec.final_norm.bias",
}

_GGUF_ENCODER_BLOCK_RE = re.compile(r"^encoder\.layers\.(\d+)\.(.+)$")
_GGUF_DECODER_BLOCK_RE = re.compile(r"^decoder\.layers\.(\d+)\.(.+)$")

_GGUF_ENCODER_BLOCK_SUFFIXES: dict[str, str] = {
    "self_attn_layer_norm.weight": "norm_attn.weight",
    "self_attn_layer_norm.bias": "norm_attn.bias",
    "self_attn.q_proj.weight": "attn.q.weight",
    "self_attn.q_proj.bias": "attn.q.bias",
    "self_attn.k_proj.weight": "attn.k.weight",
    "self_attn.v_proj.weight": "attn.v.weight",
    "self_attn.v_proj.bias": "attn.v.bias",
    "self_attn.out_proj.weight": "attn.out.weight",
    "self_attn.out_proj.bias": "attn.out.bias",
    "final_layer_norm.weight": "norm_ffn.weight",
    "final_layer_norm.bias": "norm_ffn.bias",
    "fc1.weight": "ffn.fc1.weight",
    "fc1.bias": "ffn.fc1.bias",
    "fc2.weight": "ffn.fc2.weight",
    "fc2.bias": "ffn.fc2.bias",
}

_GGUF_DECODER_BLOCK_SUFFIXES: dict[str, str] = {
    "self_attn_layer_norm.weight": "norm_self.weight",
    "self_attn_layer_norm.bias": "norm_self.bias",
    "self_attn.q_proj.weight": "self_attn.q.weight",
    "self_attn.q_proj.bias": "self_attn.q.bias",
    "self_attn.k_proj.weight": "self_attn.k.weight",
    "self_attn.v_proj.weight": "self_attn.v.weight",
    "self_attn.v_proj.bias": "self_attn.v.bias",
    "self_attn.out_proj.weight": "self_attn.out.weight",
    "self_attn.out_proj.bias": "self_attn.out.bias",
    "encoder_attn_layer_norm.weight": "norm_cross.weight",
    "encoder_attn_layer_norm.bias": "norm_cross.bias",
    "encoder_attn.q_proj.weight": "cross_attn.q.weight",
    "encoder_attn.q_proj.bias": "cross_attn.q.bias",
    "encoder_attn.k_proj.weight": "cross_attn.k.weight",
    "encoder_attn.v_proj.weight": "cross_attn.v.weight",
    "encoder_attn.v_proj.bias": "cross_attn.v.bias",
    "encoder_attn.out_proj.weight": "cross_attn.out.weight",
    "encoder_attn.out_proj.bias": "cross_attn.out.bias",
    "final_layer_norm.weight": "norm_ffn.weight",
    "final_layer_norm.bias": "norm_ffn.bias",
    "fc1.weight": "ffn.fc1.weight",
    "fc1.bias": "ffn.fc1.bias",
    "fc2.weight": "ffn.fc2.weight",
    "fc2.bias": "ffn.fc2.bias",
}


def _reject_control_chars(value: str, label: str) -> None:
    for ch in value:
        if ch == "\ufeff" or unicodedata.category(ch) in _DISALLOWED_TEXT_CATEGORIES:
            raise ValidationError(f"{label} must not contain control characters")


def _require_positive_int(config: dict[str, Any], key: str) -> int:
    if key not in config:
        raise ValidationError(f"Whisper config.json is missing required field '{key}'")
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(
            f"Whisper config field '{key}' must be a positive integer, got {value!r}"
        )
    return value


def _optional_positive_int(mapping: dict[str, Any], key: str, default: int) -> int:
    if key not in mapping or mapping[key] is None:
        return default
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValidationError(f"Field '{key}' must be a positive integer, got {value!r}")
    return value


def _optional_nonneg_int(mapping: dict[str, Any], key: str, default: int) -> int:
    if key not in mapping or mapping[key] is None:
        return default
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValidationError(f"Field '{key}' must be a non-negative integer, got {value!r}")
    return value


def validate_ggml_dtype(dtype: str) -> str:
    """Normalize and validate weight precision ('f16' or 'f32')."""
    if not isinstance(dtype, str):
        raise ValidationError(f"dtype must be a string, got {dtype!r}")
    _reject_control_chars(dtype, "dtype")
    normalized = dtype.strip().lower()
    if normalized not in SUPPORTED_GGML_DTYPES:
        raise ValidationError(
            f"Unsupported precision dtype {dtype!r}; expected one of {SUPPORTED_GGML_DTYPES}"
        )
    return normalized


def validate_conversion_format(fmt: str) -> str:
    """Normalize and validate target container format ('gguf' or 'ggml')."""
    if not isinstance(fmt, str):
        raise ValidationError(f"format must be a string, got {fmt!r}")
    _reject_control_chars(fmt, "format")
    normalized = fmt.strip().lower()
    if normalized not in SUPPORTED_CONVERSION_FORMATS:
        raise ValidationError(
            f"Unsupported conversion format {fmt!r}; expected one of {SUPPORTED_CONVERSION_FORMATS}"
        )
    return normalized


def parse_whisper_config_to_hparams(
    config: dict[str, Any],
    *,
    dtype: str = DEFAULT_GGML_DTYPE,
) -> GgmlHParams:
    """Validate Hugging Face Whisper config.json dictionary and build GgmlHParams."""
    if not isinstance(config, dict):
        raise ValidationError("Whisper config.json root must be a JSON object")

    model_type = config.get("model_type")
    if model_type is not None and model_type != "whisper":
        raise ValidationError(f"Unsupported model_type {model_type!r}; expected 'whisper'")

    validated_dtype = validate_ggml_dtype(dtype)
    d_model = _require_positive_int(config, "d_model")

    return GgmlHParams(
        n_vocab=_require_positive_int(config, "vocab_size"),
        n_audio_ctx=_require_positive_int(config, "max_source_positions"),
        n_audio_state=d_model,
        n_audio_head=_require_positive_int(config, "encoder_attention_heads"),
        n_audio_layer=_require_positive_int(config, "encoder_layers"),
        n_text_ctx=_require_positive_int(config, "max_target_positions"),
        n_text_state=d_model,
        n_text_head=_require_positive_int(config, "decoder_attention_heads"),
        n_text_layer=_require_positive_int(config, "decoder_layers"),
        n_mels=_require_positive_int(config, "num_mel_bins"),
        ftype=1 if validated_dtype == "f16" else 0,
    )


def map_hf_tensor_name(hf_name: str) -> str | None:
    """Map a Hugging Face Whisper tensor name to whisper.cpp GGML name, or None to skip."""
    if not isinstance(hf_name, str) or not hf_name:
        raise ValidationError(f"Invalid tensor name: {hf_name!r}")

    if hf_name == "proj_out.weight":
        return None

    name = hf_name[6:] if hf_name.startswith("model.") else hf_name

    if name in _EXACT_TENSOR_MAP:
        mapped = _EXACT_TENSOR_MAP[name]
    else:
        mapped = name
        for src, dst in _SEGMENT_REPLACEMENTS:
            mapped = mapped.replace(src, dst)

    if _VALID_GGML_TENSOR_RE.fullmatch(mapped) is None:
        raise ValidationError(
            f"Unexpected or unsupported Whisper tensor name '{hf_name}' (mapped to '{mapped}')"
        )
    return mapped


def map_hf_tensor_name_to_gguf(hf_name: str) -> str | None:
    """Map a Hugging Face Whisper tensor name to transcribe.cpp GGUF name, or None to skip."""
    if not isinstance(hf_name, str) or not hf_name:
        raise ValidationError(f"Invalid tensor name: {hf_name!r}")

    if hf_name == "proj_out.weight":
        return None

    name = hf_name[6:] if hf_name.startswith("model.") else hf_name
    if name in _GGUF_EXACT_TENSOR_MAP:
        return _GGUF_EXACT_TENSOR_MAP[name]

    enc_match = _GGUF_ENCODER_BLOCK_RE.fullmatch(name)
    if enc_match is not None:
        layer_idx, suffix = enc_match.groups()
        mapped_suffix = _GGUF_ENCODER_BLOCK_SUFFIXES.get(suffix)
        if mapped_suffix is not None:
            return f"enc.blocks.{layer_idx}.{mapped_suffix}"

    dec_match = _GGUF_DECODER_BLOCK_RE.fullmatch(name)
    if dec_match is not None:
        layer_idx, suffix = dec_match.groups()
        mapped_suffix = _GGUF_DECODER_BLOCK_SUFFIXES.get(suffix)
        if mapped_suffix is not None:
            return f"dec.blocks.{layer_idx}.{mapped_suffix}"

    raise ValidationError(f"Unexpected or unsupported Whisper tensor name for GGUF: '{hf_name}'")


def should_convert_tensor_to_f16(ggml_name: str, ndim: int, *, use_f16: bool) -> bool:
    """Return True when the GGML tensor should be stored as float16 instead of float32."""
    if not use_f16:
        return False
    if ndim < 2:
        return False
    if ggml_name in _F32_ONLY_TENSOR_NAMES:
        return False
    return True


def should_convert_gguf_tensor_to_f16(gguf_name: str, *, use_f16: bool) -> bool:
    """Return True when a transcribe.cpp GGUF tensor should be stored as F16 instead of F32."""
    if not use_f16:
        return False
    if gguf_name.endswith(".bias"):
        return False
    if "norm_" in gguf_name and gguf_name.endswith(".weight"):
        return False
    if gguf_name.endswith(".final_norm.weight") or gguf_name.endswith(".pos_emb.weight"):
        return False
    if gguf_name in ("frontend.mel_filterbank", "frontend.window"):
        return False
    return True


def compute_size_label(total_params: int) -> str:
    """Format parameter count as a GGUF general.size_label string (e.g. '809M', '1.5B')."""
    if isinstance(total_params, bool) or not isinstance(total_params, int) or total_params < 0:
        raise ValidationError(f"total_params must be a non-negative integer, got {total_params!r}")
    if total_params >= 1_000_000_000:
        return f"{total_params / 1_000_000_000:.1f}B"
    if total_params >= 1_000_000:
        return f"{total_params / 1_000_000:.0f}M"
    return f"{total_params / 1_000:.0f}K"


def infer_whisper_variant(
    enc_layers: int,
    dec_layers: int,
    d_model: int,
    num_mel_bins: int,
    is_multilingual: bool,
) -> tuple[str, str]:
    """Infer canonical (stt.variant, general.name) from Whisper structural dimensions."""
    en_suffix = "" if is_multilingual else ".en"
    en_display = "" if is_multilingual else " (English)"

    if enc_layers == 32 and dec_layers == 4 and d_model == 1280 and num_mel_bins == 128:
        return "whisper-large-v3-turbo", "Whisper Large v3 Turbo"
    if enc_layers == 32 and dec_layers == 32 and d_model == 1280:
        if num_mel_bins == 128:
            return "whisper-large-v3", "Whisper Large v3"
        return "whisper-large-v2", "Whisper Large v2"
    if enc_layers == 24 and dec_layers == 24 and d_model == 1024:
        return f"whisper-medium{en_suffix}", f"Whisper Medium{en_display}"
    if enc_layers == 12 and dec_layers == 12 and d_model == 768:
        return f"whisper-small{en_suffix}", f"Whisper Small{en_display}"
    if enc_layers == 6 and dec_layers == 6 and d_model == 512:
        return f"whisper-base{en_suffix}", f"Whisper Base{en_display}"
    if enc_layers == 4 and dec_layers == 4 and d_model == 384:
        return f"whisper-tiny{en_suffix}", f"Whisper Tiny{en_display}"
    return "whisper-custom", "Whisper Custom"


def parse_gguf_whisper_metadata(
    config: dict[str, Any],
    gen_config: dict[str, Any] | None = None,
    preproc: dict[str, Any] | None = None,
) -> GgufWhisperMetadata:
    """Validate HF config, generation_config, and processor config into GgufWhisperMetadata."""
    if not isinstance(config, dict):
        raise ValidationError("Whisper config.json root must be a JSON object")

    model_type = config.get("model_type")
    if model_type is not None and model_type != "whisper":
        raise ValidationError(f"Unsupported model_type {model_type!r}; expected 'whisper'")

    d_model = _require_positive_int(config, "d_model")
    enc_layers = _require_positive_int(config, "encoder_layers")
    enc_heads = _require_positive_int(config, "encoder_attention_heads")
    enc_ffn = _optional_positive_int(config, "encoder_ffn_dim", d_model * 4)
    dec_layers = _require_positive_int(config, "decoder_layers")
    dec_heads = _require_positive_int(config, "decoder_attention_heads")
    dec_ffn = _optional_positive_int(config, "decoder_ffn_dim", d_model * 4)
    num_mel_bins = _require_positive_int(config, "num_mel_bins")
    max_source = _require_positive_int(config, "max_source_positions")
    max_target = _require_positive_int(config, "max_target_positions")
    vocab_size = _require_positive_int(config, "vocab_size")
    activation = str(config.get("activation_function", "gelu")).lower()
    scale_embedding = bool(config.get("scale_embedding", False))

    gc = gen_config if isinstance(gen_config, dict) else {}
    decoder_start_id = _optional_nonneg_int(
        gc,
        "decoder_start_token_id",
        _optional_nonneg_int(config, "decoder_start_token_id", 50258),
    )
    no_ts_id = _optional_nonneg_int(gc, "no_timestamps_token_id", 50363)
    prev_sot_id = _optional_nonneg_int(gc, "prev_sot_token_id", 0)
    suppress_raw = gc.get("suppress_tokens") or config.get("suppress_tokens") or []
    begin_suppress_raw = (
        gc.get("begin_suppress_tokens") or config.get("begin_suppress_tokens") or []
    )
    if not isinstance(suppress_raw, list) or not isinstance(begin_suppress_raw, list):
        raise ValidationError("suppress_tokens and begin_suppress_tokens must be lists of ints")
    suppress_tokens = tuple(int(x) for x in suppress_raw)
    begin_suppress_tokens = tuple(int(x) for x in begin_suppress_raw)

    lang_to_id = gc.get("lang_to_id") or {}
    if isinstance(lang_to_id, dict) and lang_to_id:
        languages = tuple(
            tok[2:-2] if tok.startswith("<|") and tok.endswith("|>") else tok for tok in lang_to_id
        )
    else:
        languages = ("en",)

    fe_raw = preproc if isinstance(preproc, dict) else {}
    if isinstance(fe_raw.get("feature_extractor"), dict):
        fe_raw = fe_raw["feature_extractor"]

    sample_rate = _optional_positive_int(fe_raw, "sampling_rate", WHISPER_SAMPLE_RATE)
    n_fft = _optional_positive_int(fe_raw, "n_fft", WHISPER_N_FFT)
    hop_length = _optional_positive_int(fe_raw, "hop_length", 160)
    feature_size = _optional_positive_int(fe_raw, "feature_size", num_mel_bins)
    chunk_length = _optional_positive_int(fe_raw, "chunk_length", 30)
    n_samples = _optional_positive_int(fe_raw, "n_samples", chunk_length * sample_rate)
    nb_max_frames = _optional_positive_int(fe_raw, "nb_max_frames", n_samples // hop_length)

    variant, display_name = infer_whisper_variant(
        enc_layers,
        dec_layers,
        d_model,
        num_mel_bins,
        is_multilingual=len(languages) > 1,
    )

    return GgufWhisperMetadata(
        d_model=d_model,
        enc_n_layers=enc_layers,
        enc_n_heads=enc_heads,
        enc_ffn_dim=enc_ffn,
        dec_n_layers=dec_layers,
        dec_n_heads=dec_heads,
        dec_ffn_dim=dec_ffn,
        num_mel_bins=num_mel_bins,
        max_source_positions=max_source,
        max_target_positions=max_target,
        vocab_size=vocab_size,
        activation=activation,
        scale_embedding=scale_embedding,
        decoder_start_token_id=decoder_start_id,
        no_timestamps_token_id=no_ts_id,
        prev_sot_token_id=prev_sot_id,
        suppress_tokens=suppress_tokens,
        begin_suppress_tokens=begin_suppress_tokens,
        fe_sample_rate=sample_rate,
        fe_num_mels=feature_size,
        fe_n_fft=n_fft,
        fe_win_length=n_fft,
        fe_hop_length=hop_length,
        fe_chunk_length=chunk_length,
        fe_n_samples=n_samples,
        fe_nb_max_frames=nb_max_frames,
        languages=languages,
        variant=variant,
        display_name=display_name,
    )


def extract_gguf_tokenizer_data(tokenizer_json: dict[str, Any], vocab_size: int) -> dict[str, Any]:
    """Extract GGUF GPT-2 BPE tokens, token_type, merges, and special IDs from tokenizer.json."""
    if not isinstance(tokenizer_json, dict):
        raise ValidationError("tokenizer.json root must be a JSON object")
    model_section = tokenizer_json.get("model")
    if not isinstance(model_section, dict):
        raise ValidationError("tokenizer.json is missing 'model' object")
    model_type = model_section.get("type")
    if model_type is not None and model_type != "BPE":
        raise ValidationError(f"Expected tokenizer.json model.type='BPE', got {model_type!r}")

    base_vocab = model_section.get("vocab")
    if not isinstance(base_vocab, dict) or not base_vocab:
        raise ValidationError("tokenizer.json is missing non-empty 'model.vocab'")

    merges_raw = model_section.get("merges") or []
    if not isinstance(merges_raw, list):
        raise ValidationError("tokenizer.json 'model.merges' must be a list")
    if merges_raw and isinstance(merges_raw[0], list):
        merges = [f"{a} {b}" for a, b in merges_raw]
    else:
        merges = [str(m) for m in merges_raw]

    added_tokens = tokenizer_json.get("added_tokens") or []
    if not isinstance(added_tokens, list):
        raise ValidationError("tokenizer.json 'added_tokens' must be a list")

    tok_by_id: dict[int, tuple[str, bool]] = {}
    content_to_id: dict[str, int] = {}
    for tok, tid_raw in base_vocab.items():
        if not isinstance(tok, str) or isinstance(tid_raw, bool) or not isinstance(tid_raw, int):
            raise ValidationError("Invalid entry in tokenizer.json 'model.vocab'")
        tok_by_id[tid_raw] = (tok, False)
        content_to_id[tok] = tid_raw

    for entry in added_tokens:
        if not isinstance(entry, dict):
            raise ValidationError("Invalid entry in tokenizer.json 'added_tokens'")
        tid_raw = entry.get("id")
        content = entry.get("content")
        if (
            not isinstance(content, str)
            or isinstance(tid_raw, bool)
            or not isinstance(tid_raw, int)
        ):
            raise ValidationError("Invalid entry in tokenizer.json 'added_tokens'")
        tok_by_id[tid_raw] = (content, bool(entry.get("special", False)))
        content_to_id[content] = tid_raw

    if not tok_by_id:
        raise ValidationError("Tokenizer vocabulary is empty")
    max_id = max(tok_by_id.keys())
    if max_id < 0 or max_id + 1 > vocab_size:
        raise ValidationError(
            f"Tokenizer max token ID {max_id} exceeds config vocab_size={vocab_size}"
        )

    tokens: list[str] = []
    types: list[int] = []
    for idx in range(vocab_size):
        if idx not in tok_by_id:
            tokens.append(f"<|unused_{idx}|>")
            types.append(GGUF_TOKEN_TYPE_NORMAL)
        else:
            tok_str, is_special = tok_by_id[idx]
            tokens.append(tok_str)
            types.append(GGUF_TOKEN_TYPE_CONTROL if is_special else GGUF_TOKEN_TYPE_NORMAL)

    return {
        "tokens": tokens,
        "types": types,
        "merges": merges,
        "bos_id": content_to_id.get("<|endoftext|>"),
        "eos_id": content_to_id.get("<|endoftext|>"),
        "pad_id": content_to_id.get("<|endoftext|>"),
        "sot_id": content_to_id.get("<|startoftranscript|>"),
        "transcribe_id": content_to_id.get("<|transcribe|>"),
        "translate_id": content_to_id.get("<|translate|>"),
        "no_timestamps_id": content_to_id.get("<|notimestamps|>"),
        "prev_sot_id": content_to_id.get("<|startofprev|>"),
    }


def build_gpt2_byte_decoder() -> dict[str, int]:
    """Return the inverse mapping of OpenAI GPT-2/Whisper bytes_to_unicode()."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


def decode_vocab_tokens(vocab: dict[str, int]) -> tuple[bytes, ...]:
    """Sort tokenizer vocabulary by ID and decode each token into raw UTF-8/byte bytes."""
    if not isinstance(vocab, dict) or not vocab:
        raise ValidationError("Tokenizer vocab must be a non-empty JSON object")

    ordered: list[str | None] = [None] * len(vocab)
    for token_str, token_id in vocab.items():
        if not isinstance(token_str, str):
            raise ValidationError("Tokenizer vocab keys must be strings")
        if (
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or token_id < 0
            or token_id >= len(vocab)
        ):
            raise ValidationError(
                f"Tokenizer vocab ID {token_id!r} for token {token_str!r} is out of range"
            )
        if ordered[token_id] is not None:
            raise ValidationError(f"Duplicate tokenizer vocab ID: {token_id}")
        ordered[token_id] = token_str

    byte_decoder = build_gpt2_byte_decoder()
    decoded: list[bytes] = []
    for token_str in ordered:
        if token_str is None:
            raise ValidationError("Tokenizer vocab IDs must be contiguous starting at 0")
        if all(ch in byte_decoder for ch in token_str):
            decoded.append(bytes(byte_decoder[ch] for ch in token_str))
        else:
            decoded.append(token_str.encode("utf-8"))
    return tuple(decoded)


def _validate_path_string(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{label} must be a string")
    if "\x00" in value:
        raise SecurityBoundaryError(f"{label} contains NUL byte")
    _reject_control_chars(value, label)
    cleaned = value.strip()
    if not cleaned:
        raise ValidationError(f"{label} must not be empty")
    return cleaned


def build_conversion_plan(
    model_dir: str,
    output_path: str,
    *,
    dtype: str = DEFAULT_GGML_DTYPE,
    output_format: str = DEFAULT_CONVERSION_FORMAT,
) -> ConversionPlan:
    """Validate conversion inputs and return an immutable ConversionPlan."""
    clean_model_dir = _validate_path_string(model_dir, "model_dir")
    clean_output_path = _validate_path_string(output_path, "output_path")
    clean_dtype = validate_ggml_dtype(dtype)
    clean_format = validate_conversion_format(output_format)
    return ConversionPlan(
        model_dir=clean_model_dir,
        output_path=clean_output_path,
        dtype=clean_dtype,
        output_format=clean_format,
    )
