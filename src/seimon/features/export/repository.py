"""Infra layer for validating source WAVs and writing the whisper_lora export bundle."""

import os
import tempfile
from pathlib import Path

from seimon.features.export.model import (
    EXPORT_BUNDLE_DIRNAME,
    ExportPlan,
    ExportResult,
)
from seimon.features.recording.repository import WavRepository
from seimon.features.script.model import AudioSpec
from seimon.shared.errors import SecurityBoundaryError, SeimonError, ValidationError
from seimon.shared.manifest_io import write_json_atomic
from seimon.shared.path_guard import reject_nul_bytes, resolve_within_root


def _cleanup_tmp(tmp_path: Path | None) -> None:
    if tmp_path is not None:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or directory junction (Python 3.11 compatible)."""
    if path.is_symlink():
        return True
    is_junction_fn = getattr(path, "is_junction", None)
    if callable(is_junction_fn) and is_junction_fn():
        return True
    if path.exists():
        resolved = os.path.normcase(str(path.resolve()))
        expected = os.path.normcase(str(path.parent.resolve() / path.name))
        if resolved != expected:
            return True
    return False


def _reject_links_under(root_resolved: Path, raw_target: Path, label: str) -> None:
    current = raw_target
    while current != root_resolved:
        if _is_link_or_junction(current):
            raise SecurityBoundaryError(f"Symlink or junction is not allowed in path: {label}")
        if current.parent == current:
            break
        current = current.parent


def _resolve_guarded_child(root_dir: Path, relpath: str) -> Path:
    root_resolved = root_dir.resolve()
    resolve_within_root(root_dir, relpath)
    raw_target = root_resolved / Path(relpath)
    _reject_links_under(root_resolved, raw_target, relpath)
    return raw_target


def _write_bytes_atomic(target: Path, payload: bytes) -> None:
    tmp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except SeimonError:
        _cleanup_tmp(tmp_path)
        raise
    except OSError as exc:
        _cleanup_tmp(tmp_path)
        raise ValidationError(f"Failed to write file '{target}': {exc}") from exc
    except BaseException:
        _cleanup_tmp(tmp_path)
        raise


def _write_text_atomic(target: Path, text: str) -> None:
    tmp_path: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except SeimonError:
        _cleanup_tmp(tmp_path)
        raise
    except OSError as exc:
        _cleanup_tmp(tmp_path)
        raise ValidationError(f"Failed to write text file '{target}': {exc}") from exc
    except BaseException:
        _cleanup_tmp(tmp_path)
        raise


class ExportRepository:
    """Validates source project WAVs and persists the whisper_lora export bundle."""

    def export_bundle(
        self,
        project_dir: Path,
        out_dir: Path,
        plan: ExportPlan,
        *,
        expected_spec: AudioSpec | None = None,
    ) -> ExportResult:
        """Validate source WAVs and atomically write whisper_lora/ under out_dir."""
        reject_nul_bytes(project_dir)
        reject_nul_bytes(out_dir)

        wav_repo = WavRepository()
        validated_wav_bytes: list[tuple[str, bytes]] = []
        for entry in plan.entries:
            wav_repo.read_wav(project_dir, entry.src_relpath, expected_spec=expected_spec)
            try:
                src_path = _resolve_guarded_child(project_dir, entry.src_relpath)
                raw_bytes = src_path.read_bytes()
            except SeimonError:
                raise
            except OSError as exc:
                raise ValidationError(
                    f"Failed to read validated WAV '{entry.src_relpath}': {exc}"
                ) from exc
            validated_wav_bytes.append((entry.utterance_id, raw_bytes))

        try:
            if out_dir.exists() and not out_dir.is_dir():
                raise ValidationError(
                    f"Export output path exists and is not a directory: {out_dir}"
                )
            out_dir.mkdir(parents=True, exist_ok=True)

            bundle_dir = _resolve_guarded_child(out_dir, EXPORT_BUNDLE_DIRNAME)
            _resolve_guarded_child(out_dir, f"{EXPORT_BUNDLE_DIRNAME}/dataset")
            audio_out_dir = _resolve_guarded_child(
                out_dir, f"{EXPORT_BUNDLE_DIRNAME}/dataset/audio"
            )
            audio_out_dir.mkdir(parents=True, exist_ok=True)
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot prepare export directory under '{out_dir}': {exc}"
            ) from exc

        generated_files: list[str] = []
        expected_wav_names = {f"{utterance_id}.wav" for utterance_id, _ in validated_wav_bytes}

        for utterance_id, raw_bytes in validated_wav_bytes:
            rel_wav = f"{EXPORT_BUNDLE_DIRNAME}/dataset/audio/{utterance_id}.wav"
            try:
                target_wav = _resolve_guarded_child(out_dir, rel_wav)
            except SeimonError:
                raise
            except OSError as exc:
                raise ValidationError(f"Cannot inspect export WAV path '{rel_wav}': {exc}") from exc
            _write_bytes_atomic(target_wav, raw_bytes)
            generated_files.append(f"dataset/audio/{utterance_id}.wav")

        removed_stale: list[str] = []
        try:
            for item in sorted(audio_out_dir.iterdir(), key=lambda p: p.name):
                if _is_link_or_junction(item):
                    raise SecurityBoundaryError(
                        f"Symlink or junction is not allowed in export audio directory: {item.name}"
                    )
                resolve_within_root(audio_out_dir, item.name)
                if (
                    item.is_file()
                    and item.suffix.lower() == ".wav"
                    and item.name not in expected_wav_names
                ):
                    item.unlink()
                    removed_stale.append(f"dataset/audio/{item.name}")
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Failed to clean stale WAV files in '{audio_out_dir}': {exc}"
            ) from exc

        try:
            metadata_path = _resolve_guarded_child(
                out_dir, f"{EXPORT_BUNDLE_DIRNAME}/dataset/metadata.csv"
            )
            config_path = _resolve_guarded_child(
                out_dir, f"{EXPORT_BUNDLE_DIRNAME}/train_config.json"
            )
            notebook_path = _resolve_guarded_child(
                out_dir, f"{EXPORT_BUNDLE_DIRNAME}/train_colab.ipynb"
            )
        except SeimonError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"Cannot inspect export output paths under '{bundle_dir}': {exc}"
            ) from exc

        _write_text_atomic(metadata_path, plan.metadata_csv)
        write_json_atomic(config_path, plan.train_config, overwrite=True)
        write_json_atomic(notebook_path, plan.notebook, overwrite=True)

        ordered_files = (
            "train_colab.ipynb",
            "train_config.json",
            "dataset/metadata.csv",
            *generated_files,
        )
        return ExportResult(
            bundle_root=str(bundle_dir),
            total_count=len(plan.entries),
            train_count=plan.train_count,
            validation_count=plan.validation_count,
            generated_files=ordered_files,
            removed_stale_wavs=tuple(removed_stale),
        )
