"""Domain models for importing ju dataset exports into a project."""

from dataclasses import dataclass, field

JU_MANIFEST_FILENAME = "ju_manifest.jsonl"
JU_SOURCE_NAME = "ju"


@dataclass(frozen=True)
class JuUtterance:
    """One validated line of ju_manifest.jsonl."""

    line_no: int
    ju_id: str
    transcription: str
    recorded_at: str
    audio_relpath: str


@dataclass
class ImportPlan:
    """Merge plan: utterances to add, texts to update, unchanged ones, and rejected lines."""

    add: list[JuUtterance] = field(default_factory=list)
    update: list[tuple[str, str]] = field(default_factory=list)
    skip: list[JuUtterance] = field(default_factory=list)
    reject: list[tuple[int, str]] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        """Return True if applying the plan would change the project."""
        return bool(self.add or self.update)
