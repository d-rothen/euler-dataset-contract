"""``euler-suite``: check and describe the Euler suite in this environment.

``euler-suite doctor``
    Readable findings: mismatched package versions, broken or conflicting
    extensions, packages that cannot describe themselves. Exit status 1 when
    there is an error, so it can gate a job script (``euler-suite doctor || exit 1``).

``euler-suite report [--indent N] [--no-capabilities] [--only NAME ...]``
    The full JSON report (``euler_suite_report`` 1.0). euler-view runs this
    (as ``python -m euler_dataset_contract suite``) in each cluster environment.

``euler-suite extensions``
    The documented extension points and what is installed for each.

``euler-suite init NAME [--task depth|rgb|generic] [--force]``
    Start a model project in which you only write the model
    (:mod:`euler_dataset_contract.scaffold`).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .extensions import GROUPS, extensions_report
from .scaffold import DEFAULT_TASK, main_init, tasks
from .suite import render_doctor, suite_report


def add_suite_commands(commands: argparse._SubParsersAction, *, report_name: str) -> None:
    report = commands.add_parser(
        report_name, help="Print the suite report (packages, extensions, findings) as JSON."
    )
    report.add_argument("--indent", type=int, default=None, help="Indent the JSON output.")
    report.add_argument(
        "--no-capabilities",
        action="store_true",
        help="Skip asking each package for its capability report (faster).",
    )
    report.add_argument(
        "--only",
        nargs="+",
        metavar="NAME",
        default=None,
        help="Only collect these capability providers (entry point names).",
    )
    doctor = commands.add_parser(
        "doctor", help="Explain problems with the installed suite, with fixes."
    )
    doctor.add_argument(
        "--no-capabilities",
        action="store_true",
        help="Skip asking each package for its capability report (faster).",
    )
    commands.add_parser("extensions", help="List extension points and installed extensions.")
    known_tasks = tasks()
    init = commands.add_parser(
        "init",
        help="Start a model project in which you only write the model.",
        description=(
            "Write a new project: model.py (the one file you edit), experiment.toml "
            "(data, hyperparameters, evaluation task, output root), generic train.py, "
            "infer.py and evaluate.py, an euler-eval config and euler-view launch "
            "configs. Tasks: "
            + "; ".join(f"{name}: {info['description']}" for name, info in known_tasks.items())
            + "."
        ),
    )
    init.add_argument("name", help="directory to create; its name is the project's name")
    init.add_argument(
        "--task",
        choices=list(known_tasks),
        default=DEFAULT_TASK,
        help=f"what the model does (default: {DEFAULT_TASK})",
    )
    init.add_argument(
        "--force",
        action="store_true",
        help="write into an existing, non-empty directory (replaces the project's files)",
    )


def run_suite_command(args: argparse.Namespace, *, report_name: str) -> int | None:
    if args.command == "init":
        return main_init(
            args.name, task=args.task, force=args.force, out=sys.stdout, err=sys.stderr
        )
    if args.command == report_name:
        payload = suite_report(
            include_capabilities=not args.no_capabilities,
            capabilities=args.only,
        )
        json.dump(payload, sys.stdout, indent=args.indent, sort_keys=False, default=str)
        sys.stdout.write("\n")
        return 0
    if args.command == "doctor":
        payload = suite_report(include_capabilities=not args.no_capabilities)
        sys.stdout.write(render_doctor(payload) + "\n")
        return 0 if payload["summary"]["healthy"] else 1
    if args.command == "extensions":
        report = extensions_report()
        for name, group in report["groups"].items():
            documented = GROUPS.get(name)
            title = f"{name}" + (f"  — read by {documented.owner}" if documented else "")
            sys.stdout.write(title + "\n")
            if documented:
                sys.stdout.write(f"    {documented.description}\n")
            if not group["extensions"]:
                sys.stdout.write("    (nothing installed)\n")
            for ext in group["extensions"]:
                sys.stdout.write(
                    f"    - {ext['name']} = {ext['target']}  "
                    f"[{ext.get('distribution') or '?'} {ext.get('version') or ''}]\n"
                )
        return 0
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="euler-suite",
        description="Check and describe the Euler suite installed in this environment.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_suite_commands(commands, report_name="report")
    args = parser.parse_args(argv)
    result = run_suite_command(args, report_name="report")
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
