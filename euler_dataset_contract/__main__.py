"""Command line: ``python -m euler_dataset_contract <command>``.

``inventory``
    Print :func:`euler_dataset_contract.report.modality_report` as JSON: the
    modality inventory, the registered ``modality.meta`` schema, and the
    installed version. euler-view's cluster compatibility check runs this in a
    cluster environment.

``resolve KEY [KEY ...]``
    Print how each persisted modality key resolves (canonical id, status,
    diagnostics).

``suite``
    Print the suite report (:func:`euler_dataset_contract.suite.suite_report`):
    installed suite packages and whether their requirements on each other are
    met, installed ``euler.*`` extensions, every package's capability report,
    and findings with fixes. euler-view runs this per cluster environment.

``doctor`` / ``extensions``
    The same as ``euler-suite doctor`` / ``euler-suite extensions``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .modalities import resolve_modality
from .report import modality_report
from .suite_cli import add_suite_commands, run_suite_command


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m euler_dataset_contract",
        description="Inspect the Euler dataset contract installed here.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inventory = commands.add_parser(
        "inventory", help="Print the modality vocabulary report as JSON."
    )
    inventory.add_argument(
        "--no-meta-schema",
        action="store_true",
        help="Leave out the registered modality.meta schema.",
    )
    inventory.add_argument(
        "--indent", type=int, default=None, help="Indent the JSON output."
    )

    resolve = commands.add_parser(
        "resolve", help="Resolve persisted modality keys to canonical ids."
    )
    resolve.add_argument("keys", nargs="+", metavar="KEY")
    add_suite_commands(commands, report_name="suite")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "inventory":
        payload = modality_report(include_meta_schema=not args.no_meta_schema)
        json.dump(payload, sys.stdout, indent=args.indent, sort_keys=False)
        sys.stdout.write("\n")
        return 0
    suite_result = run_suite_command(args, report_name="suite")
    if suite_result is not None:
        return suite_result

    results = {}
    for key in args.keys:
        resolution = resolve_modality(key)
        results[key] = {
            "modality_id": resolution.modality_id,
            "candidate_id": resolution.candidate_id,
            "status": resolution.status,
            "diagnostics": list(resolution.diagnostics),
        }
    json.dump(results, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
