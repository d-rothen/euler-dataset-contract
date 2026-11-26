"""``euler-suite init``: a model project in which you only write the model.

``euler-suite init my-depth-model --task depth`` writes a small project whose
files, apart from ``model.py``, work unchanged: ``experiment.toml`` says where
the data is and how to train, and generic scripts turn it into what the suite
packages take.

* ``train.py`` builds euler-loading datasets, trains ``model.Model`` and logs
  the run with euler-train (checkpoints, validation each epoch);
* ``infer.py`` runs euler-inference with ``inference_model.Model``, the
  adapter to its in-process model contract, and writes a predictions dataset
  with ``pipeline_outputs.json``;
* ``evaluate.py`` fills ``eval.json`` (an euler-eval config) from
  ``experiment.toml`` and the predictions, and runs euler-eval;
* ``launch/`` holds the euler-view launch configs (``run.sh`` with euler-view
  placeholders) for training, inference and evaluation.

The templates are package data (``data/scaffold``), listed in
``data/scaffold/manifest.json``; this module only copies and fills them, so the
package stays free of dependencies. Template markers are ``@@NAME@@``, which
collide with neither euler-view's ``{{...}}`` placeholders nor shell
variables.
"""

from __future__ import annotations

import json
import re
import stat
from dataclasses import dataclass
from importlib import metadata, resources
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCAFFOLD_MANIFEST_KIND = "euler_scaffold_manifest"
SCAFFOLD_MANIFEST_VERSION = "1.0"
DEFAULT_TASK = "depth"

_MARKER = re.compile(r"@@([A-Z][A-Z0-9_]*)@@")
_PROJECT_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9._-]*$")


class ScaffoldError(ValueError):
    """The project cannot be written as asked (bad name, unknown task, non-empty dir)."""


@dataclass(frozen=True)
class ScaffoldFile:
    """One rendered file of a new project."""

    path: str
    content: str
    executable: bool = False


def _scaffold_root() -> Any:
    root = resources.files("euler_dataset_contract")
    for part in ("data", "scaffold"):
        root = root / part
    return root


def _template(relative: str) -> str:
    node = _scaffold_root()
    for part in relative.split("/"):
        node = node / part
    return node.read_text(encoding="utf-8")


def scaffold_manifest() -> dict[str, Any]:
    """The shipped manifest: tasks and the files every project receives."""
    manifest = json.loads(_template("manifest.json"))
    contract = manifest.get("contract") or {}
    if contract.get("kind") != SCAFFOLD_MANIFEST_KIND or not str(
        contract.get("version", "")
    ).startswith("1."):
        raise ScaffoldError(f"unsupported scaffold manifest contract: {contract!r}")
    return manifest


def tasks() -> dict[str, dict[str, Any]]:
    """Task name -> description and euler-eval task id, in manifest order."""
    return dict(scaffold_manifest()["tasks"])


def template_paths(task: str | None = None) -> list[str]:
    """Template files (relative to ``data/scaffold``) a task uses; all tasks if None."""
    manifest = scaffold_manifest()
    names = [task] if task is not None else list(manifest["tasks"])
    paths: list[str] = []
    for name in names:
        for entry in manifest["files"].values():
            path = entry["template"].format(task=name)
            if path not in paths:
                paths.append(path)
    return paths


def _contract_version() -> str:
    try:
        return metadata.version("euler-dataset-contract")
    except metadata.PackageNotFoundError:  # pragma: no cover - source checkout
        return "unknown"


def _distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _render(text: str, values: Mapping[str, str], *, source: str) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise ScaffoldError(f"template {source} uses unknown marker @@{key}@@")
        return values[key]

    return _MARKER.sub(replace, text)


def check_project_name(name: str) -> str:
    """The project name (the target directory's name), or :class:`ScaffoldError`."""
    if not _PROJECT_NAME.match(name):
        raise ScaffoldError(
            f"{name!r} cannot name a project: start with a letter and use only "
            "letters, digits, '.', '_' and '-' (e.g. my-depth-model)."
        )
    return name


def render_project(name: str, task: str = DEFAULT_TASK) -> list[ScaffoldFile]:
    """Every file of a new project called *name* for *task*, rendered in memory."""
    manifest = scaffold_manifest()
    if task not in manifest["tasks"]:
        known = ", ".join(manifest["tasks"])
        raise ScaffoldError(f"unknown task {task!r}; choose one of: {known}")
    check_project_name(name)
    task_info = manifest["tasks"][task]
    values = {
        "PROJECT_NAME": name,
        "DIST_NAME": _distribution_name(name),
        "TASK": task,
        "TASK_DESCRIPTION": task_info["description"],
        "EVAL_TASK": task_info.get("eval_task") or "",
        "CONTRACT_VERSION": _contract_version(),
    }
    files = []
    for path, entry in manifest["files"].items():
        source = entry["template"].format(task=task)
        files.append(
            ScaffoldFile(
                path=path,
                content=_render(_template(source), values, source=source),
                executable=bool(entry.get("executable")),
            )
        )
    return files


def _existing_entries(target: Path) -> list[str]:
    return sorted(child.name for child in target.iterdir())


def init_project(
    target: str | Path,
    *,
    task: str = DEFAULT_TASK,
    force: bool = False,
    name: str | None = None,
) -> list[Path]:
    """Write a new project into *target* and return the written paths.

    *target* must not exist or be an empty directory; with *force* an existing
    directory is written into, replacing the files the scaffold owns and
    leaving every other file alone. The project name defaults to the
    directory's name.
    """
    target = Path(target).expanduser()
    if target.exists() and not target.is_dir():
        raise ScaffoldError(f"{target} exists and is not a directory.")
    if target.is_dir() and not force:
        existing = _existing_entries(target)
        if existing:
            shown = ", ".join(existing[:5]) + (", ..." if len(existing) > 5 else "")
            raise ScaffoldError(
                f"{target} is not empty ({shown}). Choose a new directory, or pass "
                "--force to write the project files into it (files with the same "
                "names are replaced; others are kept)."
            )
    project_name = name or target.resolve().name
    files = render_project(project_name, task)
    written = []
    for item in files:
        path = target / item.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(item.content, encoding="utf-8")
        if item.executable:
            mode = path.stat().st_mode
            path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        written.append(path)
    return written


def render_tree(paths: Iterable[str]) -> str:
    """The paths as an indented tree (directories first, then files)."""
    tree: dict[str, Any] = {}
    for path in paths:
        node = tree
        parts = path.split("/")
        for part in parts[:-1]:
            node = node.setdefault(part + "/", {})
        node[parts[-1]] = None

    lines: list[str] = []

    def walk(node: Mapping[str, Any], prefix: str) -> None:
        entries = sorted(node.items(), key=lambda item: (item[1] is None, item[0]))
        for index, (label, child) in enumerate(entries):
            last = index == len(entries) - 1
            lines.append(f"{prefix}{'└── ' if last else '├── '}{label}")
            if child is not None:
                walk(child, prefix + ("    " if last else "│   "))

    walk(tree, "")
    return "\n".join(lines)


def next_steps(target: str | Path) -> str:
    """What a newcomer runs after ``euler-suite init``."""
    return "\n".join(
        [
            "Next:",
            f"  cd {target}",
            "  euler-suite doctor            # is this environment's suite consistent?",
            "  $EDITOR experiment.toml       # point [data] at your dataset",
            "  python train.py               # train and log the run (euler-train)",
            "  python infer.py               # predictions dataset (euler-inference)",
            "  python evaluate.py            # scores in the predictions' .eval/ (euler-eval)",
            "Then replace the baseline in model.py with your model; nothing else needs editing.",
        ]
    )


def main_init(target: str, *, task: str, force: bool, out: Any, err: Any) -> int:
    """``euler-suite init``: write the project, print its tree and what to run next."""
    try:
        written = init_project(target, task=task, force=force)
    except ScaffoldError as exc:
        err.write(f"error: {exc}\n")
        return 2
    root = Path(target)
    relative: Sequence[str] = [path.relative_to(root).as_posix() for path in written]
    out.write(f"Created {root} ({task} task, {len(written)} files):\n")
    out.write(f"{root.resolve().name}/\n{render_tree(relative)}\n\n")
    out.write(next_steps(target) + "\n")
    return 0


__all__ = [
    "DEFAULT_TASK",
    "SCAFFOLD_MANIFEST_KIND",
    "SCAFFOLD_MANIFEST_VERSION",
    "ScaffoldError",
    "ScaffoldFile",
    "check_project_name",
    "init_project",
    "next_steps",
    "render_project",
    "render_tree",
    "scaffold_manifest",
    "tasks",
    "template_paths",
]
