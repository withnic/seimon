"""Domain models and constants for HF Whisper to GGUF / GGML conversion."""

from dataclasses import dataclass

GGML_FILE_MAGIC = 0x67676D6C
DEFAULT_GGML_MODEL_RELPATH = "outputs/ggml-model.bin"
DEFAULT_GGML_DTYPE = "f16"
SUPPORTED_GGML_DTYPES: tuple[str, ...] = ("f16", "f32")
WHISPER_N_FFT = 400
WHISPER_SAMPLE_RATE = 16000

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
DEFAULT_CONVERSION_FORMAT = "gguf"
SUPPORTED_CONVERSION_FORMATS: tuple[str, ...] = ("gguf", "ggml")
DEFAULT_GGUF_MODEL_RELPATH = "outputs/model.gguf"
GGUF_TOKEN_TYPE_NORMAL = 1
GGUF_TOKEN_TYPE_CONTROL = 3


@dataclass(frozen=True)
class GgmlHParams:
    """Whisper model structural hyperparameters serialized into GGML header."""

    n_vocab: int
    n_audio_ctx: int
    n_audio_state: int
    n_audio_head: int
    n_audio_layer: int
    n_text_ctx: int
    n_text_state: int
    n_text_head: int
    n_text_layer: int
    n_mels: int
    ftype: int


@dataclass(frozen=True)
class GgufWhisperMetadata:
    """Validated Whisper architecture, decoder prompt, and frontend metadata for GGUF."""

    d_model: int
    enc_n_layers: int
    enc_n_heads: int
    enc_ffn_dim: int
    dec_n_layers: int
    dec_n_heads: int
    dec_ffn_dim: int
    num_mel_bins: int
    max_source_positions: int
    max_target_positions: int
    vocab_size: int
    activation: str
    scale_embedding: bool
    decoder_start_token_id: int
    no_timestamps_token_id: int
    prev_sot_token_id: int
    suppress_tokens: tuple[int, ...]
    begin_suppress_tokens: tuple[int, ...]
    fe_sample_rate: int
    fe_num_mels: int
    fe_n_fft: int
    fe_win_length: int
    fe_hop_length: int
    fe_chunk_length: int
    fe_n_samples: int
    fe_nb_max_frames: int
    languages: tuple[str, ...]
    variant: str
    display_name: str


@dataclass(frozen=True)
class ConversionPlan:
    """Validated plan for converting an HF Whisper directory to GGUF or GGML."""

    model_dir: str
    output_path: str
    dtype: str = DEFAULT_GGML_DTYPE
    output_format: str = DEFAULT_CONVERSION_FORMAT


@dataclass(frozen=True)
class ConversionResult:
    """Summary of a completed HF Whisper to GGUF or GGML conversion."""

    model_dir: str
    output_path: str
    dtype: str
    tensor_count: int
    vocab_size: int
    n_mels: int
    output_size_bytes: int
    output_format: str = DEFAULT_CONVERSION_FORMAT
