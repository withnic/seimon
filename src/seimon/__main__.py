"""Package entrypoint for `python -m seimon`."""

from seimon.cli.app import GuiLauncher, run_cli


def main(
    argv: list[str] | None = None,
    *,
    gui_launcher: GuiLauncher | None = None,
) -> int:
    """Run the seimon CLI/GUI application."""
    return run_cli(argv, gui_launcher=gui_launcher)


if __name__ == "__main__":
    raise SystemExit(main())
