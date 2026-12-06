"""CLI and GuiController tests for GGML conversion integration."""

import io
import json
import struct
import wave
from pathlib import Path

import numpy as np

from seimon.cli.app import run_cli
from seimon.features.conversion.model import ConversionPlan, ConversionResult
from seimon.features.conversion.repository import GgmlWhisperConverter
from seimon.features.training.model import TrainingPlan, TrainingResult
from seimon.gui.controller import GuiController


class _FixedClock:
    def now_iso(self) -> str:
        return "2026-12-07T00:00:00+09:00"


def _write_minimal_hf_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "whisper",
        "vocab_size": 4,
        "max_source_positions": 4,
        "d_model": 4,
        "encoder_attention_heads": 2,
        "encoder_layers": 1,
        "max_target_positions": 4,
        "decoder_attention_heads": 2,
        "decoder_layers": 1,
        "num_mel_bins": 80,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model_dir / "vocab.json").write_text(
        json.dumps({"a": 0, "b": 1, "c": 2, "d": 3}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "c": 2, "d": 3},
                    "merges": [],
                },
                "added_tokens": [],
            }
        ),
        encoding="utf-8",
    )

    arr_w = np.ones((4, 4), dtype="<f4")
    raw = arr_w.tobytes()
    header = {
        "model.encoder.layers.0.self_attn.q_proj.weight": {
            "dtype": "F32",
            "shape": [4, 4],
            "data_offsets": [0, len(raw)],
        }
    }
    header_bytes = json.dumps(header).encode("utf-8")
    with (model_dir / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(raw)


class _FakeTrainerWithModel:
    def __init__(self, model_dir: Path) -> None:
        self._model_dir = model_dir

    def check_available(self) -> None:
        return None

    def run(self, plan: TrainingPlan, progress_cb=None) -> TrainingResult:
        _write_minimal_hf_model(self._model_dir)
        if progress_cb is not None:
            progress_cb("fake training done")
        return TrainingResult(
            train_loss=0.1,
            global_step=2,
            lora_adapter_dir=str(Path(plan.project_dir) / plan.lora_adapter_relpath),
            merged_model_dir=str(self._model_dir),
            used_bf16=False,
            used_fp16=False,
        )


def _init_recorded_project(tmp_path: Path) -> Path:
    script = tmp_path / "script.txt"
    script.write_text("こんにちは\nさようなら\n", encoding="utf-8")
    proj_dir = tmp_path / "proj"
    assert (
        run_cli(
            ["init", str(proj_dir), "--script", str(script)],
            clock=_FixedClock(),
            out=io.StringIO(),
            err=io.StringIO(),
        )
        == 0
    )

    wav_dir = proj_dir / "audio"
    wav_dir.mkdir(exist_ok=True)
    for uid in ("001", "002"):
        with wave.open(str(wav_dir / f"{uid}.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 8000)

    manifest_path = proj_dir / "project.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for idx, item in enumerate(data["utterances"], start=1):
        item["status"] = "recorded"
        item["audio_relpath"] = f"audio/00{idx}.wav"
        item["duration_sec"] = 0.5
        item["recorded_at"] = "2026-12-07T00:00:00+09:00"
    manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return proj_dir


def test_cli_convert_standalone_and_project(tmp_path: Path) -> None:
    standalone_model = tmp_path / "existing_hf"
    _write_minimal_hf_model(standalone_model)
    standalone_out = tmp_path / "converted.gguf"

    out = io.StringIO()
    err = io.StringIO()
    code = run_cli(
        [
            "convert",
            "--model",
            str(standalone_model),
            "--out",
            str(standalone_out),
            "--dtype",
            "f32",
        ],
        out=out,
        err=err,
    )
    assert code == 0, err.getvalue()
    assert standalone_out.is_file()
    assert standalone_out.read_bytes()[:4] == b"GGUF"
    assert "GGUF conversion finished:" in out.getvalue()

    proj_dir = _init_recorded_project(tmp_path)
    _write_minimal_hf_model(proj_dir / "outputs" / "merged_model")
    proj_out = io.StringIO()
    proj_err = io.StringIO()
    code2 = run_cli(
        ["convert", str(proj_dir)],
        out=proj_out,
        err=proj_err,
    )
    assert code2 == 0, proj_err.getvalue()
    assert (proj_dir / "outputs" / "model.gguf").is_file()

    code3 = run_cli(
        ["convert", str(proj_dir), "--format", "ggml"],
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code3 == 0
    assert (proj_dir / "outputs" / "ggml-model.bin").is_file()


def test_cli_train_with_export_gguf_and_ggml(tmp_path: Path) -> None:
    proj_dir = _init_recorded_project(tmp_path)
    merged_dir = proj_dir / "outputs" / "merged_model"
    out = io.StringIO()
    err = io.StringIO()
    code = run_cli(
        ["train", str(proj_dir), "--export-gguf", "--export-ggml"],
        trainer_backend=_FakeTrainerWithModel(merged_dir),
        converter_backend=GgmlWhisperConverter(),
        out=out,
        err=err,
    )
    assert code == 0, err.getvalue()
    assert (proj_dir / "outputs" / "model.gguf").is_file()
    assert (proj_dir / "outputs" / "ggml-model.bin").is_file()
    assert "GGUF model:" in out.getvalue()
    assert "GGML model:" in out.getvalue()


def test_gui_controller_standalone_conversion_and_train_export_gguf(tmp_path: Path) -> None:
    standalone_model = tmp_path / "standalone_hf"
    _write_minimal_hf_model(standalone_model)
    standalone_out = tmp_path / "standalone.gguf"

    ctrl = GuiController(
        clock=_FixedClock(),
        converter_backend=GgmlWhisperConverter(),
    )
    res = ctrl.run_conversion(model_dir=standalone_model, out_path=standalone_out)
    assert isinstance(res, ConversionResult)
    assert standalone_out.is_file()
    assert standalone_out.read_bytes()[:4] == b"GGUF"

    proj_dir = _init_recorded_project(tmp_path)
    merged_dir = proj_dir / "outputs" / "merged_model"
    ctrl2 = GuiController(
        clock=_FixedClock(),
        trainer_backend=_FakeTrainerWithModel(merged_dir),
        converter_backend=GgmlWhisperConverter(),
    )
    ctrl2.open_project(proj_dir)
    train_res = ctrl2.run_training(export_gguf=True)
    assert isinstance(train_res, TrainingResult)
    assert train_res.gguf_model_path is not None
    assert Path(train_res.gguf_model_path).is_file()


def test_cli_convert_uses_injected_converter_backend(tmp_path: Path) -> None:
    seen_plans: list[ConversionPlan] = []

    class _FakeConverter:
        def check_available(self) -> None:
            return None

        def convert(self, plan: ConversionPlan, progress_cb=None) -> ConversionResult:
            seen_plans.append(plan)
            return ConversionResult(
                model_dir=plan.model_dir,
                output_path=plan.output_path,
                dtype=plan.dtype,
                tensor_count=1,
                vocab_size=4,
                n_mels=80,
                output_size_bytes=128,
            )

    code = run_cli(
        ["convert", "--model", str(tmp_path / "m"), "--out", str(tmp_path / "o.bin")],
        converter_backend=_FakeConverter(),
        out=io.StringIO(),
        err=io.StringIO(),
    )
    assert code == 0
    assert len(seen_plans) == 1
