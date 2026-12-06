"""Tests for CLI vs GUI entrypoint dispatch and headless GUI module import."""

import io
from pathlib import Path

import pytest

from seimon.__main__ import main
from seimon.cli.app import run_cli
from seimon.gui import GuiController, launch_gui
from seimon.gui.app import SeimonApp
from seimon.shared.errors import ValidationError


def test_headless_gui_imports_without_display() -> None:
    assert GuiController is not None
    assert SeimonApp is not None
    assert launch_gui is not None


def test_no_args_dispatches_to_gui_launcher() -> None:
    calls: list[Path | None] = []

    def fake_launcher(project_dir: Path | None) -> int:
        calls.append(project_dir)
        return 0

    assert run_cli([], gui_launcher=fake_launcher) == 0
    assert main([], gui_launcher=fake_launcher) == 0
    assert calls == [None, None]


def test_gui_subcommand_parses_optional_project_dir(tmp_path: Path) -> None:
    calls: list[Path | None] = []

    def fake_launcher(project_dir: Path | None) -> int:
        calls.append(project_dir)
        return 0

    assert run_cli(["gui"], gui_launcher=fake_launcher) == 0
    target = tmp_path / "my_project"
    assert run_cli(["gui", str(target)], gui_launcher=fake_launcher) == 0
    assert calls == [None, target]


def test_cli_subcommands_and_help_do_not_invoke_gui_launcher(tmp_path: Path) -> None:
    calls: list[Path | None] = []

    def fake_launcher(project_dir: Path | None) -> int:
        calls.append(project_dir)
        return 0

    with pytest.raises(SystemExit) as exc_info:
        run_cli(["--help"], gui_launcher=fake_launcher)
    assert exc_info.value.code == 0
    assert calls == []

    script_file = tmp_path / "script.txt"
    script_file.write_text("こんにちは\n", encoding="utf-8")
    project_dir = tmp_path / "proj"

    assert (
        run_cli(
            ["init", str(project_dir), "--script", str(script_file)],
            out=io.StringIO(),
            err=io.StringIO(),
            gui_launcher=fake_launcher,
        )
        == 0
    )
    status_out = io.StringIO()
    assert (
        run_cli(
            ["status", str(project_dir)],
            out=status_out,
            err=io.StringIO(),
            gui_launcher=fake_launcher,
        )
        == 0
    )
    assert "Total: 1" in status_out.getvalue()
    assert calls == []


def test_gui_launcher_seimon_error_returns_exit_code() -> None:
    def failing_launcher(_project_dir: Path | None) -> int:
        raise ValidationError("GUI display unavailable")

    err = io.StringIO()
    code = run_cli(["gui"], out=io.StringIO(), err=err, gui_launcher=failing_launcher)
    assert code == 1
    assert "Error: GUI display unavailable" in err.getvalue()
