"""Pure Core logic for Japanese text normalization, Levenshtein CER, and report assembly."""

import re
import unicodedata
from collections.abc import Sequence

from seimon.features.evaluation.model import (
    EVAL_REPORT_SCHEMA_VERSION,
    EvalItem,
    EvalReport,
    EvalSample,
    ModelEvalSummary,
)
from seimon.features.export.model import DEFAULT_EVAL_RATIO, DEFAULT_SEED, ExportOptions, SplitName
from seimon.features.export.service import build_export_plan
from seimon.features.script.model import Project
from seimon.features.training.model import DatasetRowSummary
from seimon.features.training.service import normalize_whisper_language
from seimon.shared.clock import Clock
from seimon.shared.errors import SecurityBoundaryError, ValidationError

_DISALLOWED_TEXT_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})
_DATASET_FILE_NAME_RE = re.compile(r"audio/([0-9]{3,})\.wav")
_MAX_MODEL_ID_LENGTH = 300


def validate_model_id(model_id: str, label: str = "model_id") -> str:
    if not isinstance(model_id, str):
        raise ValidationError(f"{label} must be a string")
    if "\x00" in model_id:
        raise SecurityBoundaryError(f"{label} contains NUL byte")
    for ch in model_id:
        if ch == "\ufeff" or unicodedata.category(ch) in _DISALLOWED_TEXT_CATEGORIES:
            raise ValidationError(f"{label} must not contain control characters")
    cleaned = model_id.strip()
    if not cleaned:
        raise ValidationError(f"{label} must not be empty")
    if len(cleaned) > _MAX_MODEL_ID_LENGTH:
        raise ValidationError(
            f"{label} exceeds maximum length ({len(cleaned)} > {_MAX_MODEL_ID_LENGTH})"
        )
    return cleaned


def normalize_japanese_text(
    text: str,
    *,
    remove_punctuation: bool = False,
    remove_whitespace: bool = False,
) -> str:
    """Normalize Japanese text via NFKC, strip surrounding whitespace, and optional filters."""
    if not isinstance(text, str):
        raise ValidationError("text must be a string")

    normalized = unicodedata.normalize("NFKC", text)

    if remove_punctuation:
        normalized = "".join(
            ch for ch in normalized if not unicodedata.category(ch).startswith("P")
        )
    if remove_whitespace:
        normalized = "".join(ch for ch in normalized if not ch.isspace())

    return normalized.strip()


def levenshtein_distance(reference: str, hypothesis: str) -> int:
    """Compute character-level Levenshtein edit distance in pure Python."""
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)

    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    prev_row = list(range(len(hypothesis) + 1))
    for i, ref_ch in enumerate(reference, start=1):
        curr_row = [i]
        for j, hyp_ch in enumerate(hypothesis, start=1):
            insert_cost = curr_row[j - 1] + 1
            delete_cost = prev_row[j] + 1
            sub_cost = prev_row[j - 1] + (0 if ref_ch == hyp_ch else 1)
            curr_row.append(min(insert_cost, delete_cost, sub_cost))
        prev_row = curr_row
    return prev_row[-1]


def compute_cer(
    reference: str,
    hypothesis: str,
    *,
    remove_punctuation: bool = False,
    remove_whitespace: bool = False,
) -> tuple[float, int, int]:
    """Return (cer, edit_distance, normalized_ref_len) without zero-division errors."""
    norm_ref = normalize_japanese_text(
        reference,
        remove_punctuation=remove_punctuation,
        remove_whitespace=remove_whitespace,
    )
    norm_hyp = normalize_japanese_text(
        hypothesis,
        remove_punctuation=remove_punctuation,
        remove_whitespace=remove_whitespace,
    )
    distance = levenshtein_distance(norm_ref, norm_hyp)
    ref_len = len(norm_ref)
    if ref_len == 0:
        cer = 0.0 if len(norm_hyp) == 0 else 1.0
        return cer, distance, 0
    return distance / ref_len, distance, ref_len


def calculate_cer(
    reference: str,
    hypothesis: str,
    *,
    remove_punctuation: bool = False,
    remove_whitespace: bool = False,
) -> float:
    """Compute character error rate (CER) for a single reference/hypothesis pair."""
    cer, _, _ = compute_cer(
        reference,
        hypothesis,
        remove_punctuation=remove_punctuation,
        remove_whitespace=remove_whitespace,
    )
    return cer


def select_validation_items_from_dataset(
    rows: Sequence[DatasetRowSummary],
) -> tuple[EvalItem, ...]:
    """Extract validation EvalItems from validated dataset metadata rows."""
    items: list[EvalItem] = []
    seen_files: set[str] = set()

    for row in rows:
        if not isinstance(row, DatasetRowSummary):
            raise ValidationError("Dataset rows must be DatasetRowSummary instances")
        if "\x00" in row.file_name:
            raise SecurityBoundaryError("Dataset file_name contains NUL byte")
        match = _DATASET_FILE_NAME_RE.fullmatch(row.file_name)
        if match is None:
            raise ValidationError(
                f"Invalid dataset file_name {row.file_name!r}; expected 'audio/<id>.wav'"
            )
        if row.file_name in seen_files:
            raise ValidationError(f"Duplicate dataset file_name: {row.file_name!r}")
        seen_files.add(row.file_name)

        if row.split != SplitName.VALIDATION.value:
            continue
        items.append(
            EvalItem(
                utterance_id=match.group(1),
                audio_relpath=row.file_name,
                reference=row.transcription,
            )
        )

    if not items:
        raise ValidationError("No validation samples found for evaluation")

    return tuple(items)


def select_validation_items_from_project(
    project: Project,
    *,
    eval_ratio: float = DEFAULT_EVAL_RATIO,
    seed: int = DEFAULT_SEED,
) -> tuple[EvalItem, ...]:
    """Deterministically split recorded utterances and return validation EvalItems."""
    plan = build_export_plan(
        project,
        ExportOptions(
            language=project.language,
            eval_ratio=eval_ratio,
            seed=seed,
        ),
    )
    items = [
        EvalItem(
            utterance_id=entry.utterance_id,
            audio_relpath=entry.src_relpath,
            reference=entry.transcription,
        )
        for entry in plan.entries
        if entry.split == SplitName.VALIDATION
    ]
    if not items:
        raise ValidationError("No validation samples found for evaluation")
    return tuple(items)


def build_eval_report(
    items: Sequence[EvalItem],
    hypotheses: Sequence[str],
    *,
    model_id: str,
    language: str,
    clock: Clock,
    base_hypotheses: Sequence[str] | None = None,
    base_model_id: str | None = None,
    remove_punctuation: bool = False,
    remove_whitespace: bool = False,
) -> EvalReport:
    """Compute per-sample and corpus CER summaries and assemble an EvalReport."""
    if not items:
        raise ValidationError("Cannot evaluate 0 samples")

    clean_model_id = validate_model_id(model_id, "model_id")
    normalized_language = normalize_whisper_language(language)

    if len(hypotheses) != len(items):
        raise ValidationError(
            f"Hypothesis count ({len(hypotheses)}) does not match sample count ({len(items)})"
        )

    if (base_hypotheses is None) != (base_model_id is None):
        raise ValidationError(
            "base_hypotheses and base_model_id must both be provided for base comparison"
        )

    clean_base_model_id: str | None = None
    if base_hypotheses is not None and base_model_id is not None:
        clean_base_model_id = validate_model_id(base_model_id, "base_model_id")
        if len(base_hypotheses) != len(items):
            raise ValidationError(
                f"Base hypothesis count ({len(base_hypotheses)}) "
                f"does not match sample count ({len(items)})"
            )

    samples: list[EvalSample] = []
    target_cers: list[float] = []
    target_total_dist = 0
    total_ref_len = 0

    base_cers: list[float] = []
    base_total_dist = 0

    for idx, (item, hyp) in enumerate(zip(items, hypotheses, strict=True)):
        if not isinstance(hyp, str):
            raise ValidationError(f"Hypothesis for utterance '{item.utterance_id}' must be str")

        cer, dist, ref_len = compute_cer(
            item.reference,
            hyp,
            remove_punctuation=remove_punctuation,
            remove_whitespace=remove_whitespace,
        )
        target_cers.append(cer)
        target_total_dist += dist
        total_ref_len += ref_len

        base_hyp: str | None = None
        base_cer: float | None = None
        if base_hypotheses is not None:
            raw_base_hyp = base_hypotheses[idx]
            if not isinstance(raw_base_hyp, str):
                raise ValidationError(
                    f"Base hypothesis for utterance '{item.utterance_id}' must be str"
                )
            base_hyp = raw_base_hyp
            base_cer, base_dist, _ = compute_cer(
                item.reference,
                base_hyp,
                remove_punctuation=remove_punctuation,
                remove_whitespace=remove_whitespace,
            )
            base_cers.append(base_cer)
            base_total_dist += base_dist

        samples.append(
            EvalSample(
                utterance_id=item.utterance_id,
                audio_relpath=item.audio_relpath,
                reference=item.reference,
                hypothesis=hyp,
                cer=cer,
                base_hypothesis=base_hyp,
                base_cer=base_cer,
            )
        )

    sample_count = len(samples)
    target_mean_cer = sum(target_cers) / sample_count
    target_corpus_cer = (
        target_total_dist / total_ref_len
        if total_ref_len > 0
        else (0.0 if target_total_dist == 0 else 1.0)
    )
    target_summary = ModelEvalSummary(
        model_id=clean_model_id,
        sample_count=sample_count,
        mean_cer=target_mean_cer,
        corpus_cer=target_corpus_cer,
    )

    base_summary: ModelEvalSummary | None = None
    cer_delta: float | None = None
    if clean_base_model_id is not None:
        base_mean_cer = sum(base_cers) / sample_count
        base_corpus_cer = (
            base_total_dist / total_ref_len
            if total_ref_len > 0
            else (0.0 if base_total_dist == 0 else 1.0)
        )
        base_summary = ModelEvalSummary(
            model_id=clean_base_model_id,
            sample_count=sample_count,
            mean_cer=base_mean_cer,
            corpus_cer=base_corpus_cer,
        )
        cer_delta = target_summary.corpus_cer - base_summary.corpus_cer

    return EvalReport(
        version=EVAL_REPORT_SCHEMA_VERSION,
        created_at=clock.now_iso(),
        language=normalized_language,
        target_summary=target_summary,
        base_summary=base_summary,
        cer_delta=cer_delta,
        samples=tuple(samples),
    )
