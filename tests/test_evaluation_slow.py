"""Slow smoke test for HuggingFaceWhisperTranscriber on a tiny synthetic Whisper model."""

from pathlib import Path

import pytest

from seimon.features.evaluation.repository import HuggingFaceWhisperTranscriber
from seimon.features.recording.model import AudioBuffer
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import AudioSpec


@pytest.mark.slow
def test_huggingface_whisper_transcriber_smoke_cpu(tmp_path: Path) -> None:
    """Transcribe a short synthetic WAV using a tiny local Whisper model on CPU."""
    from transformers import (
        WhisperConfig,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    model_dir = tmp_path / "tiny_whisper"
    model_dir.mkdir(parents=True)

    base_processor = WhisperProcessor.from_pretrained(
        "openai/whisper-tiny",
        language="ja",
        task="transcribe",
    )
    sot_token_id = base_processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    tiny_config = WhisperConfig(
        vocab_size=len(base_processor.tokenizer),
        num_mel_bins=80,
        d_model=32,
        encoder_layers=1,
        encoder_attention_heads=2,
        decoder_layers=1,
        decoder_attention_heads=2,
        decoder_ffn_dim=64,
        encoder_ffn_dim=64,
        max_source_positions=1500,
        max_target_positions=16,
        decoder_start_token_id=sot_token_id,
        bos_token_id=base_processor.tokenizer.bos_token_id,
        eos_token_id=base_processor.tokenizer.eos_token_id,
        pad_token_id=base_processor.tokenizer.pad_token_id,
    )
    tiny_model = WhisperForConditionalGeneration(tiny_config)
    tiny_model.save_pretrained(str(model_dir))
    base_processor.save_pretrained(str(model_dir))

    spec = AudioSpec()
    wav_path = WavRepository().write_wav_atomic(
        tmp_path,
        "audio/001.wav",
        AudioBuffer(
            pcm_bytes=b"\x01\x00" * int(0.5 * spec.sample_rate), sample_rate=16000, channels=1
        ),
        expected_spec=spec,
    )

    results = HuggingFaceWhisperTranscriber().transcribe_batch(
        str(model_dir),
        [wav_path],
        "ja",
    )
    assert len(results) == 1
    assert isinstance(results[0], str)
