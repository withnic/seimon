"""Slow smoke test for local Whisper LoRA training using tiny synthetic model."""

from pathlib import Path

import pytest

from seimon.features.recording.model import AudioBuffer
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import AudioSpec
from seimon.features.training.model import (
    DatasetRowSummary,
    LoraSettings,
    TrainConfig,
    TrainingHyperparams,
)
from seimon.features.training.repository import HuggingFaceWhisperLoRATrainer
from seimon.features.training.service import build_training_plan


@pytest.mark.slow
def test_huggingface_whisper_lora_trainer_smoke_cpu(tmp_path: Path) -> None:
    """Run a 1-step CPU LoRA training and merge smoke test on a tiny local Whisper model."""
    from transformers import (
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizer,
    )

    project_dir = tmp_path / "proj"
    dataset_dir = project_dir / "outputs" / "dataset"
    model_dir = tmp_path / "tiny_whisper"
    model_dir.mkdir(parents=True)

    # Download tiny tokenizer/feature extractor and build a minimal random-weight Whisper model
    base_processor = WhisperProcessor.from_pretrained(
        "openai/whisper-tiny",
        language="ja",
        task="transcribe",
    )
    assert isinstance(base_processor.feature_extractor, WhisperFeatureExtractor)
    assert isinstance(base_processor.tokenizer, WhisperTokenizer)
    sot_token_id = base_processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    assert isinstance(sot_token_id, int)
    assert sot_token_id != base_processor.tokenizer.bos_token_id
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
        max_target_positions=32,
        decoder_start_token_id=sot_token_id,
        bos_token_id=base_processor.tokenizer.bos_token_id,
        eos_token_id=base_processor.tokenizer.eos_token_id,
        pad_token_id=base_processor.tokenizer.pad_token_id,
    )
    tiny_model = WhisperForConditionalGeneration(tiny_config)
    tiny_model.save_pretrained(str(model_dir))
    base_processor.save_pretrained(str(model_dir))

    wav_repo = WavRepository()
    spec = AudioSpec()
    frames = int(0.5 * spec.sample_rate)
    wav_repo.write_wav_atomic(
        dataset_dir,
        "audio/001.wav",
        AudioBuffer(pcm_bytes=b"\x01\x00" * frames, sample_rate=16000, channels=1),
        expected_spec=spec,
    )
    wav_repo.write_wav_atomic(
        dataset_dir,
        "audio/002.wav",
        AudioBuffer(pcm_bytes=b"\x02\x00" * frames, sample_rate=16000, channels=1),
        expected_spec=spec,
    )
    (dataset_dir / "metadata.csv").write_text(
        "file_name,transcription,split\n"
        "audio/001.wav,おはようございます,train\n"
        "audio/002.wav,こんにちは,validation\n",
        encoding="utf-8",
        newline="\n",
    )

    config = TrainConfig(
        base_model=model_dir.as_posix(),
        language="ja",
        lora=LoraSettings(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=("q_proj", "v_proj")),
        training=TrainingHyperparams(
            learning_rate=1e-4,
            num_train_epochs=1,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1,
            warmup_steps=0,
            fp16=False,
            bf16=False,
            gradient_checkpointing=True,
            eval_ratio=0.25,
            seed=42,
        ),
    )
    rows = (
        DatasetRowSummary("audio/001.wav", "おはようございます", "train"),
        DatasetRowSummary("audio/002.wav", "こんにちは", "validation"),
    )
    plan = build_training_plan(
        config=config,
        project_dir=str(project_dir),
        dataset_dir=str(dataset_dir),
        dataset_rows=rows,
    )

    adapter_stale = project_dir / "outputs" / "lora_adapter" / "stale.bin"
    merged_stale = project_dir / "outputs" / "merged_model" / "stale.bin"
    adapter_stale.parent.mkdir(parents=True, exist_ok=True)
    merged_stale.parent.mkdir(parents=True, exist_ok=True)
    adapter_stale.write_bytes(b"stale")
    merged_stale.write_bytes(b"stale")

    result = HuggingFaceWhisperLoRATrainer().run(plan)
    assert result.global_step >= 1
    assert (project_dir / "outputs" / "lora_adapter").is_dir()
    assert (project_dir / "outputs" / "merged_model" / "config.json").is_file()
    assert not adapter_stale.exists()
    assert not merged_stale.exists()
