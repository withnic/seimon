"""Domain models and constants for Whisper transcription and CER evaluation."""

from dataclasses import dataclass
from typing import Any

EVAL_REPORT_SCHEMA_VERSION = 1
DEFAULT_EVAL_REPORT_RELPATH = "outputs/eval_report.json"
DEFAULT_EVAL_MODEL_RELPATH = "outputs/merged_model"


@dataclass(frozen=True)
class EvalItem:
    """Single validation utterance resolved for transcription evaluation."""

    utterance_id: str
    audio_relpath: str
    reference: str


@dataclass(frozen=True)
class EvalSample:
    """Per-utterance transcription output and CER metric."""

    utterance_id: str
    audio_relpath: str
    reference: str
    hypothesis: str
    cer: float
    base_hypothesis: str | None = None
    base_cer: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize EvalSample into the eval_report.json sample schema."""
        return {
            "utterance_id": self.utterance_id,
            "audio_relpath": self.audio_relpath,
            "reference": self.reference,
            "hypothesis": self.hypothesis,
            "cer": self.cer,
            "base_hypothesis": self.base_hypothesis,
            "base_cer": self.base_cer,
        }


@dataclass(frozen=True)
class ModelEvalSummary:
    """Aggregate CER metrics for one evaluated model."""

    model_id: str
    sample_count: int
    mean_cer: float
    corpus_cer: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize ModelEvalSummary into the eval_report.json summary schema."""
        return {
            "model_id": self.model_id,
            "sample_count": self.sample_count,
            "mean_cer": self.mean_cer,
            "corpus_cer": self.corpus_cer,
        }


@dataclass(frozen=True)
class EvalReport:
    """Complete evaluation report conforming to 02_data_modeling.md §2.4."""

    created_at: str
    language: str
    target_summary: ModelEvalSummary
    samples: tuple[EvalSample, ...]
    base_summary: ModelEvalSummary | None = None
    cer_delta: float | None = None
    version: int = EVAL_REPORT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize EvalReport into the eval_report.json version 1 dictionary."""
        return {
            "version": self.version,
            "created_at": self.created_at,
            "language": self.language,
            "target_summary": self.target_summary.to_dict(),
            "base_summary": self.base_summary.to_dict() if self.base_summary is not None else None,
            "cer_delta": self.cer_delta,
            "samples": [sample.to_dict() for sample in self.samples],
        }


@dataclass(frozen=True)
class EvalExecutionResult:
    """Outcome of a completed evaluation run including saved report path."""

    report: EvalReport
    report_path: str
