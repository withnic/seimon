"""AST-based architecture dependency direction tests (04_architecture_rules.md §5 D)."""

import ast
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
PACKAGE_ROOT = SRC_ROOT / "seimon"

CORE_FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "pathlib",
        "shutil",
        "io",
        "socket",
        "http",
        "urllib",
        "sqlite3",
        "requests",
        "httpx",
        "argparse",
        "click",
        "typer",
        "importlib",
        "tkinter",
        "sounddevice",
        "numpy",
        "wave",
        "torch",
        "transformers",
        "peft",
        "datasets",
        "accelerate",
        "cli",
        "gui",
    }
)

CORE_FORBIDDEN_INTERNAL_PREFIXES = (
    "seimon.cli",
    "seimon.gui",
    "seimon.shared.path_guard",
    "seimon.shared.manifest_io",
)

CORE_FORBIDDEN_REPOSITORY_RE = re.compile(r"^seimon\.features\.[^.]+\.repository(\.|$)")
CORE_FORBIDDEN_BUILTINS = frozenset({"print", "open", "__import__"})

PRESENTATION_FORBIDDEN_MODULES = frozenset(
    {
        "sqlite3",
        "subprocess",
        "torch",
        "transformers",
        "peft",
        "datasets",
        "accelerate",
        "sounddevice",
    }
)


def _module_name_for_file(file_path: Path, src_root: Path = SRC_ROOT) -> str:
    rel = file_path.relative_to(src_root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _package_parts_for_file(file_path: Path, src_root: Path = SRC_ROOT) -> list[str]:
    rel = file_path.relative_to(src_root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        return parts[:-1]
    return parts[:-1]


def _resolve_import_from(
    node: ast.ImportFrom,
    pkg_parts: list[str],
) -> list[str]:
    if node.level > 0:
        up = node.level - 1
        if up > len(pkg_parts):
            base_parts: list[str] = []
        else:
            base_parts = pkg_parts[: len(pkg_parts) - up]
        if node.module:
            base_module = ".".join([*base_parts, node.module])
        else:
            base_module = ".".join(base_parts)
    else:
        base_module = node.module or ""

    targets: list[str] = []
    if base_module:
        targets.append(base_module)
    for alias in node.names:
        if alias.name == "*":
            continue
        if base_module:
            targets.append(f"{base_module}.{alias.name}")
        else:
            targets.append(alias.name)
    return targets


def _matches_prefix(target: str, prefixes: frozenset[str] | tuple[str, ...]) -> str | None:
    for prefix in prefixes:
        if target == prefix or target.startswith(f"{prefix}."):
            return prefix
    return None


def _check_core_forbidden_target(target: str) -> str | None:
    matched = _matches_prefix(target, CORE_FORBIDDEN_MODULES)
    if matched is not None:
        return matched
    matched_internal = _matches_prefix(target, CORE_FORBIDDEN_INTERNAL_PREFIXES)
    if matched_internal is not None:
        return matched_internal
    if CORE_FORBIDDEN_REPOSITORY_RE.match(target):
        return target
    return None


def _check_presentation_forbidden_target(target: str) -> str | None:
    return _matches_prefix(target, PRESENTATION_FORBIDDEN_MODULES)


def inspect_source_for_violations(
    source: str,
    *,
    layer: str,
    rel_path: str,
    module_file: Path,
    src_root: Path = SRC_ROOT,
) -> list[str]:
    """Inspect a Python source string using AST for layer dependency violations."""
    tree = ast.parse(source, filename=rel_path)
    pkg_parts = _package_parts_for_file(module_file, src_root=src_root)
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                forbidden = (
                    _check_core_forbidden_target(alias.name)
                    if layer == "core"
                    else _check_presentation_forbidden_target(alias.name)
                )
                if forbidden is not None:
                    violations.append(f"{rel_path}:{node.lineno}: forbidden import '{forbidden}'")
        elif isinstance(node, ast.ImportFrom):
            targets = _resolve_import_from(node, pkg_parts)
            reported_lines: set[tuple[int, str]] = set()
            for target in targets:
                forbidden = (
                    _check_core_forbidden_target(target)
                    if layer == "core"
                    else _check_presentation_forbidden_target(target)
                )
                if forbidden is not None:
                    key = (node.lineno, forbidden)
                    if key not in reported_lines:
                        reported_lines.add(key)
                        violations.append(
                            f"{rel_path}:{node.lineno}: forbidden import '{forbidden}'"
                        )
        elif (
            layer == "core"
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in CORE_FORBIDDEN_BUILTINS
        ):
            violations.append(
                f"{rel_path}:{node.lineno}: forbidden builtin call '{node.func.id}()'"
            )

    return violations


def collect_target_files(package_root: Path = PACKAGE_ROOT) -> tuple[list[Path], list[Path]]:
    """Collect Core and Presentation Python files under package_root."""
    core_files: list[Path] = []
    features_dir = package_root / "features"
    if features_dir.is_dir():
        core_files.extend(sorted(features_dir.glob("*/service.py")))
        core_files.extend(sorted(features_dir.glob("*/model.py")))
    core_dir = package_root / "core"
    if core_dir.is_dir():
        core_files.extend(sorted(core_dir.rglob("*.py")))

    presentation_files: list[Path] = []
    for sub in ("cli", "gui"):
        sub_dir = package_root / sub
        if sub_dir.is_dir():
            presentation_files.extend(sorted(sub_dir.rglob("*.py")))

    return core_files, presentation_files


def test_architecture_dependency_rules() -> None:
    """Enforce 3-layer dependency direction across Core and Presentation files."""
    assert PACKAGE_ROOT.is_dir(), f"Package root not found: {PACKAGE_ROOT}"

    core_files, presentation_files = collect_target_files(PACKAGE_ROOT)
    assert len(core_files) > 0, "Expected at least 1 Core module to inspect"
    assert len(core_files) + len(presentation_files) > 0, "No target files found"

    violations: list[str] = []
    for file_path in core_files:
        rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
        source = file_path.read_text(encoding="utf-8")
        violations.extend(
            inspect_source_for_violations(
                source,
                layer="core",
                rel_path=rel_path,
                module_file=file_path,
            )
        )

    for file_path in presentation_files:
        rel_path = file_path.relative_to(PROJECT_ROOT).as_posix()
        source = file_path.read_text(encoding="utf-8")
        violations.extend(
            inspect_source_for_violations(
                source,
                layer="presentation",
                rel_path=rel_path,
                module_file=file_path,
            )
        )

    assert not violations, "Architecture violations found:\n" + "\n".join(violations)


def test_architecture_checker_detects_core_and_presentation_violations() -> None:
    """Self-test ensuring alias, relative import, and builtin violations are caught."""
    fake_core_file = PACKAGE_ROOT / "features" / "script" / "service.py"
    bad_core_source = "\n".join(
        [
            "import os as operating_system",
            "from . import repository as repo",
            "from ..other.repository import load",
            "from seimon.shared import path_guard",
            "from seimon.shared.manifest_io import read_json_file",
            "def f():",
            "    print('x')",
            "    open('y')",
            "    __import__('sys')",
        ]
    )
    core_violations = inspect_source_for_violations(
        bad_core_source,
        layer="core",
        rel_path="src/seimon/features/script/service.py",
        module_file=fake_core_file,
    )
    assert len(core_violations) >= 8

    fake_cli_file = PACKAGE_ROOT / "cli" / "app.py"
    bad_cli_source = "\n".join(
        [
            "import subprocess as sp",
            "from torch import nn",
        ]
    )
    cli_violations = inspect_source_for_violations(
        bad_cli_source,
        layer="presentation",
        rel_path="src/seimon/cli/app.py",
        module_file=fake_cli_file,
    )
    assert len(cli_violations) == 2
