"""Infra layer for evaluation target resolution, Whisper inference, and report persistence."""

import os
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Protocol

from seimon.features.evaluation.model import (
    DEFAULT_EVAL_MODEL_RELPATH,
    DEFAULT_EVAL_REPORT_RELPATH,
    EvalExecutionResult,
    EvalItem,
    EvalReport,
)
from seimon.features.evaluation.service import (
    build_eval_report,
    select_validation_items_from_dataset,
    select_validation_items_from_project,
    validate_model_id,
)
from seimon.features.export.model import DEFAULT_EVAL_RATIO, DEFAULT_SEED
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import Project
from seimon.features.training.model import DEFAULT_DATASET_RELPATH
from seimon.features.training.repository import load_dataset_rows
from seimon.features.training.service import normalize_whisper_language
from seimon.shared.clock import Clock
from seimon.shared.errors import (
    SecurityBoundaryError,
    SeimonError,
    TrainingRuntimeError,
    ValidationError,
)
from seimon.shared.manifest_io import write_json_atomic
from seimon.shared.path_guard import (
    is_link_or_junction,
    reject_links_under,
    reject_nul_bytes,
    resolve_guarded_child,
)

ProgressCallback = Callable[[str], None]


class TranscriberBackend(Protocol):
    """Protocol abstracting batch speech-to-text inference for evaluation."""

    def transcribe_batch(
        self,
        model_path_or_id: str,
        audio_paths: Sequence[Path],
        language: str,
    ) -> list[str]:
        """Transcribe each audio file in order and return hypothesis strings."""
        ...


def _import_eval_ml_dependencies() -> tuple[Any, Any, Any]:
    """Lazily import torch, transformers, and soundfile for Whisper inference."""
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    try:
        import soundfile
        import torch
        import transformers
    except ImportError as exc:
        raise TrainingRuntimeError(
            "Whisper evaluation requires ML dependencies "
            "(torch, transformers, soundfile). "
            f"Install them with 'uv sync --extra train'. ({exc})"
        ) from exc
    return torch, transformers, soundfile


class HuggingFaceWhisperTranscriber:
    """TranscriberBackend implementation using Hugging Face WhisperForConditionalGeneration."""

    def check_available(self) -> None:
        """Verify that evaluation ML dependencies are importable."""
        _import_eval_ml_dependencies()

    def transcribe_batch(
        self,
        model_path_or_id: str,
        audio_paths: Sequence[Path],
        language: str,
    ) -> list[str]:
        """Load a Whisper model/processor and transcribe WAV files on GPU or CPU."""
        torch, transformers, soundfile = _import_eval_ml_dependencies()

        if not audio_paths:
            return []

        normalized_language = normalize_whisper_language(language)
        WhisperForConditionalGeneration = transformers.WhisperForConditionalGeneration
        WhisperProcessor = transformers.WhisperProcessor

        use_cuda = bool(torch.cuda.is_available())
        device = "cuda" if use_cuda else "cpu"
        if use_cuda and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif use_cuda:
            dtype = torch.float16
        else:
            dtype = torch.float32

        try:
            processor = WhisperProcessor.from_pretrained(
                model_path_or_id,
                language=normalized_language,
                task="transcribe",
            )
            model = WhisperForConditionalGeneration.from_pretrained(model_path_or_id)
            model.to(device=device, dtype=dtype)
            model.eval()
        except Exception as exc:
            raise TrainingRuntimeError(
                f"Failed to load Whisper model '{model_path_or_id}': {exc}"
            ) from exc

        gen_kwargs: dict[str, Any] = {}
        gen_config = getattr(model, "generation_config", None)
        if gen_config is not None and getattr(gen_config, "lang_to_id", None):
            gen_kwargs["language"] = normalized_language
            gen_kwargs["task"] = "transcribe"
        else:
            try:
                forced_ids = processor.get_decoder_prompt_ids(
                    language=normalized_language,
                    task="transcribe",
                )
                if forced_ids:
                    gen_kwargs["forced_decoder_ids"] = forced_ids
            except Exception:
                pass

        hypotheses: list[str] = []
        for audio_path in audio_paths:
            try:
                audio_array, sample_rate = soundfile.read(str(audio_path), dtype="float32")
                if getattr(audio_array, "ndim", 1) > 1:
                    audio_array = audio_array[:, 0]
                inputs = processor.feature_extractor(
                    audio_array,
                    sampling_rate=int(sample_rate),
                    return_tensors="pt",
                )
                input_features = inputs.input_features.to(device=device, dtype=dtype)
                with torch.no_grad():
                    predicted_ids = model.generate(input_features, **gen_kwargs)
                text = processor.tokenizer.batch_decode(
                    predicted_ids,
                    skip_special_tokens=True,
                )[0]
                hypotheses.append(text.strip())
            except SeimonError:
                raise
            except Exception as exc:
                raise TrainingRuntimeError(
                    f"Failed to transcribe '{audio_path}' with '{model_path_or_id}': {exc}"
                ) from exc

        return hypotheses


def _looks_like_local_model_path(cleaned: str) -> bool:
    """Return True when the model argument clearly denotes a local filesystem path."""
    if (
        Path(cleaned).is_absolute()
        or PurePosixPath(cleaned).is_absolute()
        or PureWindowsPath(cleaned).is_absolute()
        or PureWindowsPath(cleaned).drive != ""
    ):
        return True
    if "\\" in cleaned:
        return True
    if cleaned in {".", "~"} or cleaned.startswith(("./", ".\\", "~/", "~\\", "/")):
        return True
    if cleaned.rstrip("/") == DEFAULT_EVAL_MODEL_RELPATH or cleaned.startswith("outputs/"):
        return True
    return cleaned.count("/") >= 2


def _resolve_model_argument(
    project_dir: Path,
    model_path_or_id: str,
    label: str,
) -> tuple[str, str]:
    """Validate model path/ID, guard local links, and reject missing local model paths."""
    cleaned = validate_model_id(model_path_or_id, label)

    if ".." in Path(cleaned).parts or ".." in cleaned:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed in {label}: {cleaned}")

    candidate_path = Path(cleaned)
    try:
        is_drive_or_posix_abs = (
            PurePosixPath(cleaned).is_absolute()
            or PureWindowsPath(cleaned).is_absolute()
            or PureWindowsPath(cleaned).drive != ""
        )
        if not candidate_path.is_absolute() and not is_drive_or_posix_abs:
            guarded = resolve_guarded_child(project_dir, candidate_path.as_posix())
            project_candidate = project_dir / candidate_path
            if project_candidate.exists() or project_candidate.is_symlink():
                return str(guarded), candidate_path.as_posix()

            if candidate_path.exists() or candidate_path.is_symlink():
                cwd_resolved = Path.cwd().resolve()
                reject_links_under(cwd_resolved, cwd_resolved / candidate_path, cleaned)
                if is_link_or_junction(candidate_path):
                    raise SecurityBoundaryError(
                        f"Symlink or junction is not allowed in {label}: {cleaned}"
                    )
                return str(candidate_path.resolve()), cleaned

            if _looks_like_local_model_path(cleaned):
                raise ValidationError(
                    f"Local {label} path does not exist: '{cleaned}'. "
                    "Run 'seimon train' first or check the path."
                )
            return cleaned, cleaned

        if is_link_or_junction(candidate_path):
            raise SecurityBoundaryError(f"Symlink or junction is not allowed in {label}: {cleaned}")

        root_resolved = project_dir.resolve()
        if candidate_path.is_relative_to(project_dir):
            reject_links_under(
                root_resolved,
                root_resolved / candidate_path.relative_to(project_dir),
                cleaned,
            )
        elif candidate_path.is_relative_to(root_resolved):
            reject_links_under(root_resolved, candidate_path, cleaned)

        if candidate_path.exists():
            return str(candidate_path.resolve()), cleaned

        raise ValidationError(
            f"Local {label} path does not exist: '{cleaned}'. "
            "Run 'seimon train' first or check the path."
        )
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(f"Cannot inspect {label} '{cleaned}': {exc}") from exc


def resolve_eval_targets(
    project_dir: Path,
    project: Project,
    *,
    dataset_dir: Path | None = None,
    eval_ratio: float = DEFAULT_EVAL_RATIO,
    seed: int = DEFAULT_SEED,
) -> tuple[tuple[EvalItem, ...], tuple[Path, ...]]:
    """Resolve validation EvalItems and verified WAV paths for evaluation."""
    reject_nul_bytes(project_dir)
    if ".." in project_dir.parts:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed: {project_dir}")

    if dataset_dir is not None:
        reject_nul_bytes(dataset_dir)
        if ".." in dataset_dir.parts:
            raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed: {dataset_dir}")
        rows = load_dataset_rows(dataset_dir, expected_spec=project.audio_spec)
        items = select_validation_items_from_dataset(rows)
        audio_paths = tuple(
            resolve_guarded_child(dataset_dir, item.audio_relpath) for item in items
        )
        return items, audio_paths

    try:
        default_dataset_dir = resolve_guarded_child(project_dir, DEFAULT_DATASET_RELPATH)
        default_metadata_path = resolve_guarded_child(
            project_dir, f"{DEFAULT_DATASET_RELPATH}/metadata.csv"
        )
        has_default_metadata = default_metadata_path.exists()
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(
            f"Cannot inspect default dataset under '{project_dir}': {exc}"
        ) from exc

    if has_default_metadata:
        rows = load_dataset_rows(default_dataset_dir, expected_spec=project.audio_spec)
        items = select_validation_items_from_dataset(rows)
        audio_paths = tuple(
            resolve_guarded_child(default_dataset_dir, item.audio_relpath) for item in items
        )
        return items, audio_paths

    items = select_validation_items_from_project(project, eval_ratio=eval_ratio, seed=seed)
    wav_repo = WavRepository()
    resolved_paths: list[Path] = []
    for item in items:
        wav_repo.read_wav_metadata(
            project_dir,
            item.audio_relpath,
            expected_spec=project.audio_spec,
        )
        resolved_paths.append(wav_repo.resolve_audio_path(project_dir, item.audio_relpath))
    return items, tuple(resolved_paths)


def save_eval_report(
    project_dir: Path,
    report: EvalReport,
    *,
    out_path: Path | None = None,
) -> Path:
    """Atomically write EvalReport JSON (UTF-8 no BOM, LF) to eval_report.json or out_path."""
    reject_nul_bytes(project_dir)
    if ".." in project_dir.parts:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed: {project_dir}")

    try:
        if out_path is None:
            resolve_guarded_child(project_dir, "outputs")
            target = resolve_guarded_child(project_dir, DEFAULT_EVAL_REPORT_RELPATH)
        else:
            reject_nul_bytes(out_path)
            if ".." in out_path.parts:
                raise SecurityBoundaryError(
                    f"Parent traversal ('..') is not allowed in output path: {out_path}"
                )
            cwd_resolved = Path.cwd().resolve()
            raw_abs_target = out_path if out_path.is_absolute() else (Path.cwd() / out_path)
            root_resolved = project_dir.resolve()
            proj_abs = project_dir if project_dir.is_absolute() else (Path.cwd() / project_dir)

            if raw_abs_target.is_relative_to(proj_abs):
                reject_links_under(
                    root_resolved,
                    root_resolved / raw_abs_target.relative_to(proj_abs),
                    str(out_path),
                )
            elif raw_abs_target.is_relative_to(root_resolved):
                reject_links_under(root_resolved, raw_abs_target, str(out_path))
            elif not out_path.is_absolute() and (cwd_resolved / out_path).is_relative_to(
                root_resolved
            ):
                reject_links_under(root_resolved, cwd_resolved / out_path, str(out_path))

            if is_link_or_junction(raw_abs_target) or (
                raw_abs_target.parent.exists() and is_link_or_junction(raw_abs_target.parent)
            ):
                raise SecurityBoundaryError(
                    f"Symlink or junction is not allowed in output path: {out_path}"
                )
            target = raw_abs_target

        if target.exists() and target.is_dir():
            raise ValidationError(f"Output path exists and is a directory: {target}")
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(f"Cannot resolve evaluation report output path: {exc}") from exc

    write_json_atomic(target, report.to_dict(), overwrite=True)
    return target


def evaluate_project(
    project_dir: Path,
    project: Project,
    *,
    model_path_or_id: str,
    transcriber: TranscriberBackend,
    clock: Clock,
    compare_base: str | None = None,
    dataset_dir: Path | None = None,
    out_path: Path | None = None,
    remove_punctuation: bool = False,
    remove_whitespace: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> EvalExecutionResult:
    """Resolve validation audio, run Whisper transcription, compute CER, and save report."""

    def _notify(message: str) -> None:
        if progress_cb is not None:
            progress_cb(message)

    if out_path is not None:
        reject_nul_bytes(out_path)
        if ".." in out_path.parts:
            raise SecurityBoundaryError(
                f"Parent traversal ('..') is not allowed in output path: {out_path}"
            )

    target_arg, target_display_id = _resolve_model_argument(project_dir, model_path_or_id, "model")
    base_arg: str | None = None
    base_display_id: str | None = None
    if compare_base is not None:
        base_arg, base_display_id = _resolve_model_argument(
            project_dir, compare_base, "compare_base"
        )

    items, audio_paths = resolve_eval_targets(
        project_dir,
        project,
        dataset_dir=dataset_dir,
    )
    eval_language = normalize_whisper_language(project.language)

    _notify(f"Evaluating target model '{target_display_id}' on {len(items)} sample(s)...")
    target_hypotheses = transcriber.transcribe_batch(target_arg, audio_paths, eval_language)

    base_hypotheses: list[str] | None = None
    if base_arg is not None and base_display_id is not None:
        _notify(f"Evaluating base model '{base_display_id}' on {len(items)} sample(s)...")
        base_hypotheses = transcriber.transcribe_batch(base_arg, audio_paths, eval_language)

    report = build_eval_report(
        items,
        target_hypotheses,
        model_id=target_display_id,
        language=eval_language,
        clock=clock,
        base_hypotheses=base_hypotheses,
        base_model_id=base_display_id,
        remove_punctuation=remove_punctuation,
        remove_whitespace=remove_whitespace,
    )
    saved_path = save_eval_report(project_dir, report, out_path=out_path)
    return EvalExecutionResult(report=report, report_path=str(saved_path))
