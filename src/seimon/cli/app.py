"""Argparse CLI definition and command dispatch for seimon."""

import argparse
import sys
from pathlib import Path
from typing import TextIO

from seimon.features.script.repository import ScriptRepository
from seimon.features.script.service import create_project, parse_script, summarize_project
from seimon.shared.clock import Clock, SystemClock
from seimon.shared.errors import SeimonError


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argparse CLI parser."""
    parser = argparse.ArgumentParser(
        prog="seimon",
        description="Whisper LoRA voice dataset recorder and trainer",
    )
    subparsers = parser.add_subparsers(dest="command")

    init_parser = subparsers.add_parser(
        "init",
        help="Initialize a new project from a script file",
    )
    init_parser.add_argument("project_dir", help="Target project directory")
    init_parser.add_argument(
        "--script",
        required=True,
        help="Input script path (.txt, .csv, or .jsonl)",
    )
    init_parser.add_argument(
        "--name",
        default=None,
        help="Project name (defaults to sanitized script filename)",
    )
    init_parser.add_argument(
        "--language",
        default="ja",
        help="Target Whisper language code (default: ja)",
    )

    status_parser = subparsers.add_parser(
        "status",
        help="Show recording progress for an existing project",
    )
    status_parser.add_argument("project_dir", help="Existing project directory")

    return parser


def _handle_init(args: argparse.Namespace, clock: Clock, out: TextIO) -> int:
    repo = ScriptRepository()
    script_path = Path(args.script)
    project_dir = Path(args.project_dir)

    content, ext = repo.read_script_file(script_path)
    texts = parse_script(content, ext)
    project_name = args.name if args.name is not None else repo.derive_project_name(script_path)

    project = create_project(
        texts=texts,
        project_name=project_name,
        language=args.language,
        clock=clock,
    )
    manifest_path = repo.save_new_project(project_dir, project)
    out.write(
        f"Initialized project '{project.project_name}' "
        f"({len(project.utterances)} utterances) at {manifest_path}\n"
    )
    return 0


def _handle_status(args: argparse.Namespace, out: TextIO) -> int:
    repo = ScriptRepository()
    project = repo.load_project(Path(args.project_dir))
    summary = summarize_project(project)
    out.write(
        f"Project: {project.project_name} ({project.language})\n"
        f"Total: {summary.total}\n"
        f"Recorded: {summary.recorded}\n"
        f"Pending: {summary.pending}\n"
        f"Skipped: {summary.skipped}\n"
        f"Total Duration (sec): {summary.total_duration_sec:.2f}\n"
    )
    return 0


def run_cli(
    argv: list[str] | None = None,
    *,
    clock: Clock | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Parse CLI arguments, execute the selected command, and return an exit code."""
    stdout = out if out is not None else sys.stdout
    stderr = err if err is not None else sys.stderr
    active_clock = clock if clock is not None else SystemClock()

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help(file=stdout)
        return 0

    try:
        if args.command == "init":
            return _handle_init(args, active_clock, stdout)
        if args.command == "status":
            return _handle_status(args, stdout)
        parser.print_help(file=stdout)
        return 0
    except SeimonError as exc:
        stderr.write(f"Error: {exc}\n")
        return exc.exit_code
