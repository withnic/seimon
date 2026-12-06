"""Path boundary validation and filename sanitization for Infra layer."""

import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath

from seimon.shared.errors import SecurityBoundaryError, SeimonError, ValidationError

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\s]+')
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def reject_nul_bytes(value: str | Path) -> None:
    """Raise SecurityBoundaryError if the path or string contains a NUL byte."""
    if "\x00" in str(value):
        raise SecurityBoundaryError("Path contains NUL byte")


def resolve_within_root(root: Path, relative_path: str | Path) -> Path:
    """Resolve a relative path under root and ensure it does not escape root."""
    reject_nul_bytes(root)
    reject_nul_bytes(relative_path)

    rel_str = str(relative_path)
    if not rel_str or not rel_str.strip():
        raise SecurityBoundaryError("Relative path must not be empty")

    if (
        rel_str.startswith(("/", "\\"))
        or Path(rel_str).is_absolute()
        or PurePosixPath(rel_str).is_absolute()
        or PureWindowsPath(rel_str).is_absolute()
        or PureWindowsPath(rel_str).drive != ""
    ):
        raise SecurityBoundaryError(f"Absolute path is not allowed: {rel_str}")

    segments = rel_str.replace("\\", "/").split("/")
    if ".." in segments:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed: {rel_str}")

    root_resolved = root.resolve()
    candidate = (root_resolved / Path(rel_str)).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise SecurityBoundaryError(f"Path escapes root boundary: {rel_str}")

    return candidate


def ensure_within_root(root: Path, path: Path) -> Path:
    """Ensure a given Path has no '..' or NUL bytes and resolves within root."""
    reject_nul_bytes(root)
    reject_nul_bytes(path)

    if ".." in path.parts:
        raise SecurityBoundaryError(f"Parent traversal ('..') is not allowed: {path}")

    root_resolved = root.resolve()
    path_resolved = path.resolve()
    if not path_resolved.is_relative_to(root_resolved):
        raise SecurityBoundaryError(f"Path escapes root boundary: {path}")

    return path_resolved


def is_link_or_junction(path: Path) -> bool:
    """Return True if path is a symlink or Windows directory junction."""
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


def reject_links_under(root_resolved: Path, raw_target: Path, label: str) -> None:
    """Raise SecurityBoundaryError if any path component under root_resolved is a link/junction."""
    current = raw_target
    while current != root_resolved:
        if is_link_or_junction(current):
            raise SecurityBoundaryError(f"Symlink or junction is not allowed in path: {label}")
        if current.parent == current:
            break
        current = current.parent


def resolve_guarded_child(root_dir: Path, relpath: str) -> Path:
    """Resolve a relative path within root_dir and reject any symlink/junction along the path."""
    try:
        root_resolved = root_dir.resolve()
        resolve_within_root(root_dir, relpath)
        raw_target = root_resolved / Path(relpath)
        reject_links_under(root_resolved, raw_target, relpath)
        return raw_target
    except SeimonError:
        raise
    except OSError as exc:
        raise ValidationError(f"Cannot resolve path '{relpath}' under '{root_dir}': {exc}") from exc


def sanitize_filename(name: str, fallback: str = "seimon_project") -> str:
    """Sanitize a string into a safe cross-platform filename/project name."""
    reject_nul_bytes(name)

    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", name)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("._-")

    if not cleaned or cleaned in {".", ".."}:
        return fallback

    stem = cleaned.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        return fallback

    return cleaned
