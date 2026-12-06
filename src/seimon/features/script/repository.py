"""Infra repository for reading script sources and reading/writing project.json."""

from pathlib import Path

from seimon.features.script.model import Project
from seimon.features.script.service import project_from_dict, project_to_dict
from seimon.shared.errors import SeimonError, ValidationError
from seimon.shared.manifest_io import read_json_file, write_json_atomic
from seimon.shared.path_guard import reject_nul_bytes, resolve_within_root, sanitize_filename

MAX_SCRIPT_BYTES = 10 * 1024 * 1024
SUPPORTED_SCRIPT_EXTENSIONS = frozenset({".txt", ".csv", ".jsonl"})


class ScriptRepository:
    """Handles script file loading and atomic project manifest persistence."""

    def read_script_file(self, script_path: Path) -> tuple[str, str]:
        """Read a UTF-8 script file up to 10MB and return (decoded_text, extension)."""
        reject_nul_bytes(script_path)

        try:
            exists_as_file = script_path.exists() and script_path.is_file()
        except OSError as exc:
            raise ValidationError(f"Cannot inspect script file '{script_path}': {exc}") from exc

        if not exists_as_file:
            raise ValidationError(f"Script file does not exist: {script_path}")

        ext = script_path.suffix.lower()
        if ext not in SUPPORTED_SCRIPT_EXTENSIONS:
            raise ValidationError(f"Unsupported script extension '{ext}': {script_path}")

        try:
            with script_path.open("rb") as fh:
                raw_bytes = fh.read(MAX_SCRIPT_BYTES + 1)
        except OSError as exc:
            raise ValidationError(f"Cannot read script file '{script_path}': {exc}") from exc

        if len(raw_bytes) > MAX_SCRIPT_BYTES:
            raise ValidationError(f"Script file exceeds 10MB limit (> {MAX_SCRIPT_BYTES} bytes)")

        try:
            decoded = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValidationError(
                f"Script file must be valid UTF-8 '{script_path}': {exc}"
            ) from exc

        return decoded, ext

    def derive_project_name(self, script_path: Path) -> str:
        """Derive a safe default project name from the script file stem."""
        reject_nul_bytes(script_path)
        return sanitize_filename(script_path.stem, fallback="seimon_project")

    def save_new_project(self, project_dir: Path, project: Project) -> Path:
        """Initialize a new project directory and write project.json without overwriting."""
        reject_nul_bytes(project_dir)

        try:
            if project_dir.exists() and not project_dir.is_dir():
                raise ValidationError(f"Project path exists and is not a directory: {project_dir}")

            project_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = resolve_within_root(project_dir, "project.json")
            if manifest_path.exists():
                raise ValidationError(
                    f"Project manifest already exists and cannot be overwritten: {manifest_path}"
                )

            audio_dir = resolve_within_root(project_dir, "audio")
            audio_dir.mkdir(parents=True, exist_ok=True)
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot initialize project directory '{project_dir}': {exc}"
            ) from exc

        write_json_atomic(manifest_path, project_to_dict(project), overwrite=False)
        return manifest_path

    def save_project(self, project_dir: Path, project: Project) -> Path:
        """Atomically update an existing project.json inside project_dir."""
        reject_nul_bytes(project_dir)
        try:
            manifest_path = resolve_within_root(project_dir, "project.json")
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot access project directory '{project_dir}': {exc}"
            ) from exc
        write_json_atomic(manifest_path, project_to_dict(project))
        return manifest_path

    def load_project(self, project_dir: Path) -> Project:
        """Load and validate project.json including boundary checks on audio_relpath."""
        reject_nul_bytes(project_dir)

        try:
            manifest_path = resolve_within_root(project_dir, "project.json")
            raw_data = read_json_file(manifest_path)
            project = project_from_dict(raw_data)

            for utterance in project.utterances:
                if utterance.audio_relpath is not None:
                    resolve_within_root(project_dir, utterance.audio_relpath)
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot access project directory '{project_dir}': {exc}"
            ) from exc

        return project
