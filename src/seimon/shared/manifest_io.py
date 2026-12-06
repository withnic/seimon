"""Atomic UTF-8 (no BOM) / LF JSON manifest I/O helpers for Infra layer."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from seimon.shared.errors import SeimonError, ValidationError
from seimon.shared.path_guard import reject_nul_bytes


def _reject_json_constant(token: str) -> Any:
    raise ValidationError(f"Non-standard JSON constant is not allowed: {token}")


def read_json_file(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk, raising ValidationError on invalid input."""
    reject_nul_bytes(path)

    try:
        exists_as_file = path.exists() and path.is_file()
    except OSError as exc:
        raise ValidationError(f"Cannot access JSON file '{path}': {exc}") from exc

    if not exists_as_file:
        raise ValidationError(f"JSON file does not exist: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"Failed to read UTF-8 JSON file '{path}': {exc}") from exc

    try:
        data = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as exc:
        raise ValidationError(f"Invalid JSON in '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValidationError(f"JSON root in '{path}' must be an object")

    return data


def _commit_new_file(tmp_path: Path, target_path: Path) -> None:
    """Atomically create target_path from tmp_path without overwriting an existing file."""
    try:
        os.link(tmp_path, target_path)
    except FileExistsError as exc:
        raise ValidationError(
            f"File already exists and cannot be overwritten: {target_path}"
        ) from exc
    except (AttributeError, OSError):
        pass
    else:
        _cleanup_tmp(tmp_path)
        return

    created_placeholder = False
    try:
        with open(target_path, "x", encoding="utf-8"):
            created_placeholder = True
        os.replace(tmp_path, target_path)
    except FileExistsError as exc:
        raise ValidationError(
            f"File already exists and cannot be overwritten: {target_path}"
        ) from exc
    except OSError as exc:
        if created_placeholder:
            try:
                target_path.unlink()
            except OSError:
                pass
        raise ValidationError(f"Failed to create '{target_path}': {exc}") from exc


def _cleanup_tmp(tmp_path: Path | None) -> None:
    if tmp_path is not None:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def write_json_atomic(path: Path, data: dict[str, Any], *, overwrite: bool = True) -> None:
    """Atomically write a JSON object using UTF-8 (no BOM) and LF line endings."""
    reject_nul_bytes(path)

    try:
        payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Failed to serialize JSON for '{path}': {exc}") from exc

    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        if overwrite:
            os.replace(tmp_path, path)
        else:
            _commit_new_file(tmp_path, path)
    except SeimonError:
        _cleanup_tmp(tmp_path)
        raise
    except OSError as exc:
        _cleanup_tmp(tmp_path)
        raise ValidationError(f"Failed to write JSON file '{path}': {exc}") from exc
    except BaseException:
        _cleanup_tmp(tmp_path)
        raise
