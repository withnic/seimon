"""Atomic UTF-8 (no BOM) / LF JSON manifest I/O helpers for Infra layer."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from seimon.shared.errors import ValidationError
from seimon.shared.path_guard import reject_nul_bytes


def read_json_file(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON object from disk, raising ValidationError on invalid input."""
    reject_nul_bytes(path)

    if not path.exists() or not path.is_file():
        raise ValidationError(f"JSON file does not exist: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValidationError(f"Failed to read UTF-8 JSON file '{path}': {exc}") from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Invalid JSON in '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ValidationError(f"JSON root in '{path}' must be an object")

    return data


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Atomically write a JSON object using UTF-8 (no BOM) and LF line endings."""
    reject_nul_bytes(path)

    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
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
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
