"""Infra for reading ju dataset exports and merging them into a project on disk."""

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from seimon.features.ju_import.model import JU_MANIFEST_FILENAME, ImportPlan, JuUtterance
from seimon.features.ju_import.service import (
    apply_plan,
    next_utterance_ids,
    parse_manifest_lines,
    plan_import,
)
from seimon.features.recording.repository import WavRepository
from seimon.features.recording.service import expected_audio_relpath
from seimon.features.script.model import AudioSpec, Project
from seimon.features.script.repository import ScriptRepository
from seimon.shared.errors import SeimonError, ValidationError
from seimon.shared.path_guard import is_link_or_junction, reject_nul_bytes, resolve_guarded_child

MAX_MANIFEST_BYTES = 50 * 1024 * 1024
_NOT_JU_EXPORT = "ju の書き出しフォルダではありません"
_PROJECT_CHANGED = "プロジェクトが変更されました。もう一度取り込んでください"


@dataclass
class PreparedImport:
    """A merge plan together with the input folder and the audio durations it relies on."""

    dataset_dir: Path
    plan: ImportPlan
    durations: dict[str, float] = field(default_factory=dict)


class JuImportRepository:
    """Reads ju exports with boundary checks and writes imported audio and project.json."""

    def __init__(
        self,
        *,
        wav_repo: WavRepository | None = None,
        script_repo: ScriptRepository | None = None,
        max_manifest_bytes: int = MAX_MANIFEST_BYTES,
    ) -> None:
        self._wav_repo: WavRepository = wav_repo if wav_repo is not None else WavRepository()
        self._script_repo: ScriptRepository = (
            script_repo if script_repo is not None else ScriptRepository()
        )
        self._max_manifest_bytes: int = max_manifest_bytes

    # ---- reading -----------------------------------------------------------------------

    def read_manifest_text(self, dataset_dir: Path) -> str:
        """Read ju_manifest.jsonl under dataset_dir (no links, size-limited, UTF-8)."""
        reject_nul_bytes(dataset_dir)
        try:
            is_dir = dataset_dir.is_dir()
        except OSError as exc:
            raise ValidationError(f"Cannot access '{dataset_dir}': {exc}") from exc
        if not is_dir:
            raise ValidationError(f"{_NOT_JU_EXPORT}: {dataset_dir}")

        manifest_path = resolve_guarded_child(dataset_dir, JU_MANIFEST_FILENAME)
        try:
            if not manifest_path.is_file():
                raise ValidationError(
                    f"{_NOT_JU_EXPORT} ({JU_MANIFEST_FILENAME} がありません): {dataset_dir}"
                )
            with manifest_path.open("rb") as fh:
                raw = fh.read(self._max_manifest_bytes + 1)
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(f"Cannot read '{manifest_path}': {exc}") from exc

        if len(raw) > self._max_manifest_bytes:
            raise ValidationError(
                f"{JU_MANIFEST_FILENAME} exceeds the size limit "
                f"(> {self._max_manifest_bytes} bytes): {manifest_path}"
            )
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValidationError(
                f"{JU_MANIFEST_FILENAME} must be valid UTF-8 '{manifest_path}': {exc}"
            ) from exc

    def prepare(self, project: Project, dataset_dir: Path) -> PreparedImport:
        """Read and validate the ju export (manifest and every WAV) and plan the merge."""
        text = self.read_manifest_text(dataset_dir)
        candidates, rejects = parse_manifest_lines(text)

        accepted: list[JuUtterance] = []
        durations: dict[str, float] = {}
        for ju in candidates:
            try:
                _, metadata = self._wav_repo.read_wav(dataset_dir, ju.audio_relpath, AudioSpec())
            except SeimonError as exc:
                rejects.append((ju.line_no, f"invalid audio {ju.audio_relpath!r}: {exc}"))
                continue
            accepted.append(ju)
            durations[ju.ju_id] = metadata.duration_sec

        plan = plan_import(project, accepted, rejects)
        return PreparedImport(dataset_dir=dataset_dir, plan=plan, durations=durations)

    # ---- writing -----------------------------------------------------------------------

    def apply(
        self,
        project_dir: Path,
        planned_from: Project,
        prepared: PreparedImport,
        now_iso: str,
    ) -> Project:
        """Merge the prepared plan into an existing project; return the resulting Project."""
        current = self._script_repo.load_project(project_dir)
        if current != planned_from:
            raise ValidationError(_PROJECT_CHANGED)
        if not prepared.plan.has_changes:
            return current

        new_project = apply_plan(planned_from, prepared.plan, prepared.durations, now_iso)
        additions = self._additions(planned_from, prepared)
        self._ensure_targets_absent(project_dir, additions)
        self._write_audio_then(
            project_dir,
            prepared,
            additions,
            lambda: self._script_repo.save_project(project_dir, new_project),
        )
        return new_project

    def check_new_project_dir(self, project_dir: Path) -> None:
        """Ensure project_dir is absent (with an existing parent) or an empty, non-link dir."""
        reject_nul_bytes(project_dir)
        try:
            if is_link_or_junction(project_dir):
                raise ValidationError(
                    f"Project directory must not be a symlink or junction: {project_dir}"
                )
            if project_dir.exists():
                if not project_dir.is_dir():
                    raise ValidationError(
                        f"Project path exists and is not a directory: {project_dir}"
                    )
                if any(project_dir.iterdir()):
                    raise ValidationError(f"Project directory is not empty: {project_dir}")
            elif not project_dir.parent.is_dir():
                raise ValidationError(f"Parent directory does not exist: {project_dir.parent}")
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(f"Cannot inspect '{project_dir}': {exc}") from exc

    def create(
        self,
        project_dir: Path,
        base: Project,
        prepared: PreparedImport,
        now_iso: str,
    ) -> Project:
        """Create a new project containing only the imported utterances."""
        if base.utterances:
            raise ValidationError("A new project must start with zero utterances")
        if not prepared.plan.add:
            raise ValidationError("No utterances to import; the project was not created")
        self.check_new_project_dir(project_dir)

        new_project = apply_plan(base, prepared.plan, prepared.durations, now_iso)
        additions = self._additions(base, prepared)

        created_dirs: list[Path] = []
        try:
            for directory in (project_dir, project_dir / "audio"):
                if not directory.exists():
                    directory.mkdir()
                    created_dirs.append(directory)
        except OSError as exc:
            self._remove_empty_dirs(created_dirs)
            raise ValidationError(
                f"Cannot create project directory '{project_dir}': {exc}"
            ) from exc

        try:
            self._ensure_targets_absent(project_dir, additions)
            self._write_audio_then(
                project_dir,
                prepared,
                additions,
                lambda: self._script_repo.save_new_project(project_dir, new_project),
            )
        except BaseException:
            self._remove_empty_dirs(created_dirs)
            raise
        return new_project

    # ---- helpers -----------------------------------------------------------------------

    def _additions(self, base: Project, prepared: PreparedImport) -> list[tuple[str, JuUtterance]]:
        new_ids = next_utterance_ids(base, len(prepared.plan.add))
        return [
            (expected_audio_relpath(new_id), ju)
            for new_id, ju in zip(new_ids, prepared.plan.add, strict=True)
        ]

    def _ensure_targets_absent(
        self, project_dir: Path, additions: list[tuple[str, JuUtterance]]
    ) -> None:
        existing: list[str] = []
        for relpath, _ in additions:
            target = self._wav_repo.resolve_audio_path(project_dir, relpath)
            try:
                if os.path.lexists(target):
                    existing.append(relpath)
            except OSError as exc:
                raise ValidationError(f"Cannot inspect '{target}': {exc}") from exc
        if existing:
            raise ValidationError(
                "Audio files already exist in the project; remove them and retry: "
                + ", ".join(existing)
            )

    def _write_audio_then(
        self,
        project_dir: Path,
        prepared: PreparedImport,
        additions: list[tuple[str, JuUtterance]],
        write_manifest: Callable[[], object],
    ) -> None:
        written: list[str] = []
        try:
            for relpath, ju in additions:
                buffer, metadata = self._wav_repo.read_wav(
                    prepared.dataset_dir, ju.audio_relpath, AudioSpec()
                )
                if metadata.duration_sec != prepared.durations.get(ju.ju_id):
                    raise ValidationError(
                        f"Audio changed after planning: {ju.audio_relpath!r}; import again"
                    )
                written.append(relpath)
                self._wav_repo.write_wav_atomic(project_dir, relpath, buffer, AudioSpec())
            write_manifest()
        except BaseException as exc:
            leftovers = self._delete_written(project_dir, written)
            if leftovers and isinstance(exc, SeimonError):
                raise ValidationError(
                    f"{exc} (could not remove imported audio: {', '.join(leftovers)})"
                ) from exc
            raise

    def _delete_written(self, project_dir: Path, written: list[str]) -> list[str]:
        leftovers: list[str] = []
        for relpath in written:
            try:
                self._wav_repo.delete_wav(project_dir, relpath)
            except (SeimonError, OSError):
                leftovers.append(str(project_dir / relpath))
        return leftovers

    @staticmethod
    def _remove_empty_dirs(created_dirs: list[Path]) -> None:
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
