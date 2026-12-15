"""Argparse CLI definition and command dispatch for seimon."""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from seimon.features.conversion.model import (
    DEFAULT_CONVERSION_FORMAT,
    DEFAULT_GGML_DTYPE,
    SUPPORTED_CONVERSION_FORMATS,
    SUPPORTED_GGML_DTYPES,
)
from seimon.features.conversion.repository import (
    ConverterBackend,
    GgmlWhisperConverter,
    resolve_conversion_paths,
)
from seimon.features.conversion.service import build_conversion_plan
from seimon.features.evaluation.repository import (
    HuggingFaceWhisperTranscriber,
    TranscriberBackend,
    evaluate_project,
)
from seimon.features.export.model import (
    DEFAULT_BASE_MODEL,
    DEFAULT_DRIVE_ROOT,
    DEFAULT_EVAL_RATIO,
    DEFAULT_SEED,
    ExportOptions,
)
from seimon.features.export.repository import ExportRepository
from seimon.features.export.service import build_export_plan
from seimon.features.ju_import.model import ImportPlan
from seimon.features.ju_import.repository import JuImportRepository
from seimon.features.ju_import.service import new_empty_project
from seimon.features.recording.repository import (
    AudioDevice,
    SoundDeviceAudioDevice,
    WavRepository,
)
from seimon.features.recording.service import (
    commit_recording,
    discard_recording,
    expected_audio_relpath,
    mark_skipped,
    resolve_session_utterances,
    validate_audio_buffer,
)
from seimon.features.script.repository import ScriptRepository
from seimon.features.script.service import create_project, parse_script, summarize_project
from seimon.features.training.repository import (
    HuggingFaceWhisperLoRATrainer,
    TrainerBackend,
    prepare_training_plan,
)
from seimon.shared.clock import Clock, SystemClock
from seimon.shared.errors import SeimonError, ValidationError

GuiLauncher = Callable[[Path | None], int]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse CLI parser."""
    parser = argparse.ArgumentParser(
        prog="seimon",
        description="Whisper LoRA voice dataset recorder and trainer",
    )
    subparsers = parser.add_subparsers(dest="command")

    gui_parser = subparsers.add_parser(
        "gui",
        help="Launch the tkinter desktop GUI",
    )
    gui_parser.add_argument(
        "project_dir",
        nargs="?",
        default=None,
        help="Optional existing project directory to open on startup",
    )

    init_parser = subparsers.add_parser(
        "init",
        help="Initialize a new project from a script file",
    )
    init_parser.add_argument("project_dir", help="Target project directory")
    init_parser.add_argument(
        "--script",
        required=True,
        help="Input script path (.txt, .csv, or .jsonl)",
    )
    init_parser.add_argument(
        "--name",
        default=None,
        help="Project name (defaults to sanitized script filename)",
    )
    init_parser.add_argument(
        "--language",
        default="ja",
        help="Target Whisper language code (default: ja)",
    )

    status_parser = subparsers.add_parser(
        "status",
        help="Show recording progress for an existing project",
    )
    status_parser.add_argument("project_dir", help="Existing project directory")

    record_parser = subparsers.add_parser(
        "record",
        help="Interactively record, play back, or retake utterances",
    )
    record_parser.add_argument("project_dir", help="Existing project directory")
    record_parser.add_argument(
        "--id",
        dest="target_id",
        default=None,
        help="Record or retake only the specified utterance ID",
    )
    record_parser.add_argument(
        "--from",
        dest="from_id",
        default=None,
        help="Start or resume the recording session from the specified utterance ID",
    )

    export_parser = subparsers.add_parser(
        "export",
        help="Export recorded dataset and Google Colab notebook to whisper_lora/",
    )
    export_parser.add_argument("project_dir", help="Existing project directory")
    export_parser.add_argument(
        "--out",
        required=True,
        help="Destination parent directory where whisper_lora/ will be created",
    )
    export_parser.add_argument(
        "--eval-ratio",
        type=float,
        default=DEFAULT_EVAL_RATIO,
        help=f"Validation split ratio (0.0 < eval_ratio < 0.5, default: {DEFAULT_EVAL_RATIO})",
    )
    export_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for deterministic train/validation split (default: {DEFAULT_SEED})",
    )
    export_parser.add_argument(
        "--base-model",
        default=DEFAULT_BASE_MODEL,
        help=f"Base Whisper model ID (default: {DEFAULT_BASE_MODEL})",
    )
    export_parser.add_argument(
        "--drive-root",
        default=DEFAULT_DRIVE_ROOT,
        help=f"Google Drive root path in Colab notebook (default: {DEFAULT_DRIVE_ROOT})",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Run local Whisper LoRA fine-tuning and save merged Hugging Face model",
    )
    train_parser.add_argument("project_dir", help="Existing project directory")
    train_parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Existing audiofolder dataset directory (defaults to <project_dir>/outputs/dataset)",
    )
    train_parser.add_argument(
        "--config",
        default=None,
        help="Path to train_config.json inside the project directory",
    )
    train_parser.add_argument(
        "--base-model",
        default=None,
        help="Override base Whisper model ID",
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    train_parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )
    train_parser.add_argument(
        "--export-gguf",
        action="store_true",
        help="Convert merged HF model to GGUF (.gguf, Hex/transcribe.cpp) after training",
    )
    train_parser.add_argument(
        "--export-ggml",
        action="store_true",
        help="Convert merged HF model to whisper.cpp GGML (.bin) after training",
    )
    train_parser.add_argument(
        "--ggml-dtype",
        choices=SUPPORTED_GGML_DTYPES,
        default=DEFAULT_GGML_DTYPE,
        help=f"Weight precision for GGUF/GGML export (default: {DEFAULT_GGML_DTYPE})",
    )

    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert a Hugging Face Whisper model directory to GGUF (.gguf) or GGML (.bin)",
    )
    convert_parser.add_argument(
        "project_dir",
        nargs="?",
        default=None,
        help=(
            "Optional existing project directory "
            "(defaults to outputs/merged_model -> outputs/model.gguf or outputs/ggml-model.bin)"
        ),
    )
    convert_parser.add_argument(
        "--model",
        default=None,
        help="Path to Hugging Face Whisper model directory",
    )
    convert_parser.add_argument(
        "--out",
        default=None,
        help="Output .gguf or .bin file path",
    )
    convert_parser.add_argument(
        "--format",
        choices=SUPPORTED_CONVERSION_FORMATS,
        default=DEFAULT_CONVERSION_FORMAT,
        help=f"Target container format (default: {DEFAULT_CONVERSION_FORMAT})",
    )
    convert_parser.add_argument(
        "--dtype",
        choices=SUPPORTED_GGML_DTYPES,
        default=DEFAULT_GGML_DTYPE,
        help=f"Weight precision for GGUF/GGML output (default: {DEFAULT_GGML_DTYPE})",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run Whisper transcription and CER evaluation on validation split",
    )
    eval_parser.add_argument("project_dir", help="Existing project directory")
    eval_parser.add_argument(
        "--model",
        required=True,
        help="Merged model directory or Hugging Face model ID to evaluate",
    )
    eval_parser.add_argument(
        "--compare-base",
        default=None,
        help="Optional base Whisper model ID or path to compare against",
    )
    eval_parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Optional dataset directory containing metadata.csv",
    )
    eval_parser.add_argument(
        "--out",
        default=None,
        help="Optional output path for eval_report.json (default: outputs/eval_report.json)",
    )

    import_ju_parser = subparsers.add_parser(
        "import-ju",
        help="Import utterances from a ju dataset export folder (dry run unless --apply)",
    )
    import_ju_parser.add_argument("project_dir", help="Project directory to import into")
    import_ju_parser.add_argument(
        "ju_dataset_dir",
        help="ju export folder containing ju_manifest.jsonl and audio/",
    )
    import_ju_parser.add_argument(
        "--apply",
        action="store_true",
        help="Write the import (default: only show the plan)",
    )
    import_ju_parser.add_argument(
        "--new",
        action="store_true",
        help="Create a new project in an empty or missing directory",
    )
    import_ju_parser.add_argument(
        "--name",
        default=None,
        help="Project name for --new (required with --new)",
    )
    import_ju_parser.add_argument(
        "--language",
        default=None,
        help="Language code for --new (default: ja)",
    )

    return parser


def _check_import_ju_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.new and args.name is None:
        parser.error("import-ju: --new requires --name")
    if not args.new and (args.name is not None or args.language is not None):
        parser.error("import-ju: --name and --language can only be used with --new")


_MAX_SHOWN_REJECTS = 20


def _write_import_plan(plan: ImportPlan, out: TextIO) -> None:
    out.write(
        f"Plan: add={len(plan.add)}, update={len(plan.update)}, "
        f"skip={len(plan.skip)}, reject={len(plan.reject)}\n"
    )
    for line_no, reason in plan.reject[:_MAX_SHOWN_REJECTS]:
        out.write(f"  rejected line {line_no}: {reason}\n")
    remaining = len(plan.reject) - _MAX_SHOWN_REJECTS
    if remaining > 0:
        out.write(f"  ... and {remaining} more rejected lines\n")


def _handle_import_ju(args: argparse.Namespace, clock: Clock, out: TextIO) -> int:
    project_dir = Path(args.project_dir)
    dataset_dir = Path(args.ju_dataset_dir)
    repo = JuImportRepository()

    if args.new:
        repo.check_new_project_dir(project_dir)
        language = args.language if args.language is not None else "ja"
        base = new_empty_project(args.name, language, clock.now_iso())
    else:
        base = ScriptRepository().load_project(project_dir)

    prepared = repo.prepare(base, dataset_dir)
    _write_import_plan(prepared.plan, out)

    if not args.apply:
        out.write("Dry run: nothing was written. Re-run with --apply to import.\n")
        return 0

    if args.new:
        result = repo.create(project_dir, base, prepared, clock.now_iso())
        out.write(
            f"Created project '{result.project_name}' with "
            f"{len(result.utterances)} imported utterances at {project_dir}\n"
        )
        return 0

    if not prepared.plan.has_changes:
        out.write("Nothing to import; the project was not changed.\n")
        return 0

    repo.apply(project_dir, base, prepared, clock.now_iso())
    out.write(
        f"Imported: added {len(prepared.plan.add)}, updated {len(prepared.plan.update)}.\n"
        "If this project is open in the GUI, reopen it before saving anything there.\n"
    )
    return 0


def _handle_init(args: argparse.Namespace, clock: Clock, out: TextIO) -> int:
    repo = ScriptRepository()
    script_path = Path(args.script)
    project_dir = Path(args.project_dir)

    content, ext = repo.read_script_file(script_path)
    texts = parse_script(content, ext)
    project_name = args.name if args.name is not None else repo.derive_project_name(script_path)

    project = create_project(
        texts=texts,
        project_name=project_name,
        language=args.language,
        clock=clock,
    )
    manifest_path = repo.save_new_project(project_dir, project)
    out.write(
        f"Initialized project '{project.project_name}' "
        f"({len(project.utterances)} utterances) at {manifest_path}\n"
    )
    return 0


def _handle_status(args: argparse.Namespace, out: TextIO) -> int:
    repo = ScriptRepository()
    project = repo.load_project(Path(args.project_dir))
    summary = summarize_project(project)
    out.write(
        f"Project: {project.project_name} ({project.language})\n"
        f"Total: {summary.total}\n"
        f"Recorded: {summary.recorded}\n"
        f"Pending: {summary.pending}\n"
        f"Skipped: {summary.skipped}\n"
        f"Total Duration (sec): {summary.total_duration_sec:.2f}\n"
    )
    return 0


def _prompt_line(inp: TextIO, out: TextIO, prompt: str) -> str | None:
    out.write(prompt)
    out.flush()
    line = inp.readline()
    if line == "":
        return None
    return line.rstrip("\r\n").strip().lower()


def _handle_record(
    args: argparse.Namespace,
    clock: Clock,
    audio_device: AudioDevice,
    inp: TextIO,
    out: TextIO,
) -> int:
    project_dir = Path(args.project_dir)
    script_repo = ScriptRepository()
    wav_repo = WavRepository()

    project = script_repo.load_project(project_dir)
    targets = resolve_session_utterances(
        project,
        target_id=args.target_id,
        from_id=args.from_id,
    )
    if not targets:
        out.write("No utterances to record.\n")
        return 0

    for utterance in targets:
        while True:
            out.write(
                f"[{utterance.id}] ({utterance.status.value}, "
                f"retakes={utterance.retake_count}) {utterance.text}\n"
            )
            choice = _prompt_line(
                inp,
                out,
                "Action [Enter/r=record, p=play existing, s=skip, d=discard, q=quit]: ",
            )
            if choice is None or choice == "q":
                out.write("Recording session paused.\n")
                return 0
            if choice == "p":
                if utterance.audio_relpath is None:
                    out.write(f"No existing recording for [{utterance.id}].\n")
                    continue
                existing_buf, _ = wav_repo.read_wav(
                    project_dir,
                    utterance.audio_relpath,
                    expected_spec=project.audio_spec,
                )
                audio_device.play(existing_buf)
                continue
            if choice == "s":
                mark_skipped(project, utterance.id, clock)
                script_repo.save_project(project_dir, project)
                out.write(f"Skipped [{utterance.id}].\n")
                break
            if choice == "d":
                old_relpath = utterance.audio_relpath
                discard_recording(project, utterance.id, clock)
                script_repo.save_project(project_dir, project)
                if old_relpath is not None:
                    wav_repo.delete_wav(project_dir, old_relpath)
                out.write(f"Discarded recording for [{utterance.id}].\n")
                continue
            if choice not in {"", "r"}:
                out.write(f"Unknown command: {choice!r}\n")
                continue

            audio_device.start_recording(project.audio_spec)
            try:
                stop_line = _prompt_line(inp, out, "Recording... Press Enter to stop: ")
            except BaseException:
                try:
                    audio_device.stop_recording()
                except SeimonError:
                    pass
                raise
            buffer = audio_device.stop_recording()
            if stop_line is None:
                out.write("Recording session paused.\n")
                return 0

            try:
                metadata = validate_audio_buffer(buffer, expected_spec=project.audio_spec)
            except ValidationError as exc:
                out.write(f"Recording rejected: {exc}\n")
                continue
            out.write(f"Captured {metadata.duration_sec:.2f}s for [{utterance.id}].\n")

            saved_or_skipped = False
            while True:
                review = _prompt_line(
                    inp,
                    out,
                    "Review [Enter/n=save & next, p=play, r=retake, s=skip, q=quit]: ",
                )
                if review is None or review == "q":
                    out.write("Recording session paused.\n")
                    return 0
                if review == "p":
                    audio_device.play(buffer)
                    continue
                if review in {"", "n"}:
                    relpath = expected_audio_relpath(utterance.id)
                    wav_repo.write_wav_atomic(
                        project_dir,
                        relpath,
                        buffer,
                        expected_spec=project.audio_spec,
                    )
                    outcome = commit_recording(project, utterance.id, metadata, clock)
                    script_repo.save_project(project_dir, project)
                    out.write(
                        f"Saved [{utterance.id}] -> {outcome.audio_relpath} "
                        f"(retakes={outcome.retake_count}).\n"
                    )
                    saved_or_skipped = True
                    break
                if review == "r":
                    break
                if review == "s":
                    mark_skipped(project, utterance.id, clock)
                    script_repo.save_project(project_dir, project)
                    out.write(f"Skipped [{utterance.id}].\n")
                    saved_or_skipped = True
                    break
                out.write(f"Unknown command: {review!r}\n")

            if saved_or_skipped:
                break

    out.write("Recording session complete.\n")
    return 0


def _handle_export(args: argparse.Namespace, out: TextIO) -> int:
    project_dir = Path(args.project_dir)
    out_dir = Path(args.out)

    project = ScriptRepository().load_project(project_dir)
    options = ExportOptions(
        base_model=args.base_model,
        language=project.language,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        drive_root=args.drive_root,
    )
    plan = build_export_plan(project, options)
    result = ExportRepository().export_bundle(
        project_dir,
        out_dir,
        plan,
        expected_spec=project.audio_spec,
    )
    out.write(
        f"Exported whisper_lora bundle to {result.bundle_root} "
        f"(total={result.total_count}, train={result.train_count}, "
        f"validation={result.validation_count})\n"
    )
    return 0


def _handle_train(
    args: argparse.Namespace,
    trainer_backend: TrainerBackend,
    converter_backend: ConverterBackend,
    out: TextIO,
) -> int:
    project_dir = Path(args.project_dir)
    project = ScriptRepository().load_project(project_dir)

    plan = prepare_training_plan(
        project_dir,
        project,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir is not None else None,
        config_path=Path(args.config) if args.config is not None else None,
        base_model=args.base_model,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        pre_prepare_check=trainer_backend.check_available,
    )
    result = trainer_backend.run(plan, progress_cb=lambda msg: out.write(f"{msg}\n"))
    out.write(
        f"Training finished (steps={result.global_step}, train_loss={result.train_loss:.4f})\n"
        f"LoRA adapter: {result.lora_adapter_dir}\n"
        f"Merged model: {result.merged_model_dir}\n"
    )
    if getattr(args, "export_gguf", False):
        _, default_gguf_out = resolve_conversion_paths(
            project_dir,
            Path(result.merged_model_dir),
            None,
            output_format="gguf",
        )
        conv_plan = build_conversion_plan(
            result.merged_model_dir,
            str(default_gguf_out),
            dtype=args.ggml_dtype,
            output_format="gguf",
        )
        conv_result = converter_backend.convert(
            conv_plan,
            progress_cb=lambda msg: out.write(f"{msg}\n"),
        )
        out.write(
            f"GGUF model: {conv_result.output_path} "
            f"({conv_result.dtype}, {conv_result.tensor_count} tensors)\n"
        )
    if args.export_ggml:
        _, default_ggml_out = resolve_conversion_paths(
            project_dir,
            Path(result.merged_model_dir),
            None,
            output_format="ggml",
        )
        conv_plan = build_conversion_plan(
            result.merged_model_dir,
            str(default_ggml_out),
            dtype=args.ggml_dtype,
            output_format="ggml",
        )
        conv_result = converter_backend.convert(
            conv_plan,
            progress_cb=lambda msg: out.write(f"{msg}\n"),
        )
        out.write(
            f"GGML model: {conv_result.output_path} "
            f"({conv_result.dtype}, {conv_result.tensor_count} tensors)\n"
        )
    return 0


def _handle_convert(
    args: argparse.Namespace,
    converter_backend: ConverterBackend,
    out: TextIO,
) -> int:
    project_dir = Path(args.project_dir) if args.project_dir is not None else None
    model_arg = Path(args.model) if args.model is not None else None
    out_arg = Path(args.out) if args.out is not None else None

    if project_dir is not None:
        ScriptRepository().load_project(project_dir)

    model_dir, output_path = resolve_conversion_paths(
        project_dir,
        model_arg,
        out_arg,
        output_format=args.format,
    )
    plan = build_conversion_plan(
        str(model_dir),
        str(output_path),
        dtype=args.dtype,
        output_format=args.format,
    )
    converter_backend.check_available()
    result = converter_backend.convert(plan, progress_cb=lambda msg: out.write(f"{msg}\n"))
    out.write(
        f"{result.output_format.upper()} conversion finished:\n"
        f"  Source: {result.model_dir}\n"
        f"  Output: {result.output_path} ({result.dtype}, {result.output_size_bytes} bytes)\n"
        f"  Tensors: {result.tensor_count} (vocab={result.vocab_size}, n_mels={result.n_mels})\n"
    )
    return 0


def _handle_eval(
    args: argparse.Namespace,
    clock: Clock,
    transcriber_backend: TranscriberBackend,
    out: TextIO,
) -> int:
    project_dir = Path(args.project_dir)
    project = ScriptRepository().load_project(project_dir)

    result = evaluate_project(
        project_dir,
        project,
        model_path_or_id=args.model,
        transcriber=transcriber_backend,
        clock=clock,
        compare_base=args.compare_base,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir is not None else None,
        out_path=Path(args.out) if args.out is not None else None,
        progress_cb=lambda msg: out.write(f"{msg}\n"),
    )
    report = result.report
    target = report.target_summary
    out.write(
        f"Evaluation Summary (language={report.language}, samples={target.sample_count}):\n"
        f"  Target [{target.model_id}]: "
        f"corpus_cer={target.corpus_cer:.4f}, mean_cer={target.mean_cer:.4f}\n"
    )
    if report.base_summary is not None and report.cer_delta is not None:
        base = report.base_summary
        out.write(
            f"  Base   [{base.model_id}]: "
            f"corpus_cer={base.corpus_cer:.4f}, mean_cer={base.mean_cer:.4f}\n"
            f"  CER Delta (target - base): {report.cer_delta:+.4f}\n"
        )
    out.write("Representative samples:\n")
    for sample in report.samples[:5]:
        out.write(
            f"  [{sample.utterance_id}] cer={sample.cer:.4f} "
            f"ref={sample.reference!r} hyp={sample.hypothesis!r}"
        )
        if sample.base_cer is not None and sample.base_hypothesis is not None:
            out.write(f" (base_cer={sample.base_cer:.4f} base_hyp={sample.base_hypothesis!r})")
        out.write("\n")
    out.write(f"Report saved: {result.report_path}\n")
    return 0


def _default_gui_launcher(project_dir: Path | None) -> int:
    from seimon.gui.app import launch_gui

    return launch_gui(project_dir)


def run_cli(
    argv: list[str] | None = None,
    *,
    clock: Clock | None = None,
    audio_device: AudioDevice | None = None,
    trainer_backend: TrainerBackend | None = None,
    transcriber_backend: TranscriberBackend | None = None,
    converter_backend: ConverterBackend | None = None,
    inp: TextIO | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
    gui_launcher: GuiLauncher | None = None,
) -> int:
    """Parse CLI arguments, execute the selected command, and return an exit code."""
    stdin = inp if inp is not None else sys.stdin
    stdout = out if out is not None else sys.stdout
    stderr = err if err is not None else sys.stderr
    active_clock = clock if clock is not None else SystemClock()
    active_audio = audio_device if audio_device is not None else SoundDeviceAudioDevice()
    active_trainer = (
        trainer_backend if trainer_backend is not None else HuggingFaceWhisperLoRATrainer()
    )
    active_transcriber = (
        transcriber_backend if transcriber_backend is not None else HuggingFaceWhisperTranscriber()
    )
    active_converter = (
        converter_backend if converter_backend is not None else GgmlWhisperConverter()
    )
    launcher = gui_launcher if gui_launcher is not None else _default_gui_launcher

    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command is None:
            return launcher(None)
        if args.command == "gui":
            target_dir = Path(args.project_dir) if args.project_dir is not None else None
            return launcher(target_dir)
        if args.command == "init":
            return _handle_init(args, active_clock, stdout)
        if args.command == "status":
            return _handle_status(args, stdout)
        if args.command == "record":
            return _handle_record(args, active_clock, active_audio, stdin, stdout)
        if args.command == "export":
            return _handle_export(args, stdout)
        if args.command == "train":
            return _handle_train(args, active_trainer, active_converter, stdout)
        if args.command == "convert":
            return _handle_convert(args, active_converter, stdout)
        if args.command == "eval":
            return _handle_eval(args, active_clock, active_transcriber, stdout)
        if args.command == "import-ju":
            _check_import_ju_args(parser, args)
            return _handle_import_ju(args, active_clock, stdout)
        parser.print_help(file=stdout)
        return 0
    except SeimonError as exc:
        stderr.write(f"Error: {exc}\n")
        return exc.exit_code
