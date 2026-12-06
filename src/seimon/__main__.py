"""Package entrypoint for `python -m seimon`."""

from seimon.cli.app import run_cli


def main(argv: list[str] | None = None) -> int:
    """Run the seimon CLI application."""
    return run_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
