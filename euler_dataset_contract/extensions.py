"""One extension protocol for the whole Euler suite.

Every Euler package that can be extended reads its extensions through this
module, from installed **entry points** in a group named ``euler.<kind>``.
A researcher's own package becomes part of the suite by declaring, in its
``pyproject.toml``::

    [project.entry-points."euler.modalities"]
    my_lab = "my_lab.euler:MODALITIES"

    [project.entry-points."euler.loaders"]
    my_dataset = "my_lab.loaders.my_dataset"

``pip install my-lab`` is then the whole integration: no pull request to any
Euler package, and every process (CLI, DataLoader worker, SLURM job) sees the
same extensions because they are resolved from the installed environment, not
from process state.

Rules every consumer gets for free (and that euler-view relies on):

* **Deterministic.** Extensions load in ``(name, distribution)`` order.
* **No silent winner.** Two distributions offering the same name in the same
  group is a *conflict*: neither is loaded and the conflict is reported.
  (Before this module, first-import-wins decided which rules applied.)
* **Failures are reported, not hidden.** A broken extension never breaks the
  rest of the suite, but its error is kept and shows up in
  :func:`extensions_report` and ``euler-suite doctor``. Set
  ``EULER_EXTENSIONS_STRICT=1`` (or pass ``strict=True``) to raise instead.
* **Provenance.** Every loaded value knows which distribution and version
  provided it, so reports can say *where* a loader or modality came from.
* **Versioned.** A value may declare ``api_version`` (attribute or mapping
  key). A different *major* version than the group's is rejected with a
  precise message.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

EXTENSION_GROUP_PREFIX = "euler."
EXTENSIONS_REPORT_KIND = "euler_extensions_report"
EXTENSIONS_REPORT_VERSION = "1.0"
STRICT_ENV = "EULER_EXTENSIONS_STRICT"


@dataclass(frozen=True)
class ExtensionGroup:
    """A documented extension point: who reads it and what a value must be."""

    name: str
    owner: str
    description: str
    value: str
    api_version: str = "1.0"


#: The extension points of the suite. Consumers may read groups that are not
#: listed (the prefix is the contract), but listed groups are documented in
#: reports and ``euler-suite extensions``.
GROUPS: dict[str, ExtensionGroup] = {
    group.name: group
    for group in (
        ExtensionGroup(
            "euler.capabilities",
            "euler-dataset-contract (suite report)",
            "What an installed package can do, aggregated by `euler-suite report` "
            "and read by euler-view per cluster environment.",
            "A zero-argument callable returning a JSON-serializable mapping with a "
            '`contract: {kind, version}` envelope.',
        ),
        ExtensionGroup(
            "euler.modalities",
            "euler-dataset-contract",
            "New modalities (canonical ids, persisted-key aliases, value semantics) "
            "merged into the contract's modality inventory.",
            "A mapping (or a zero-argument callable returning one) with "
            "`modalities` and optional `aliases`; see "
            "`euler_dataset_contract.modality_extensions`.",
        ),
        ExtensionGroup(
            "euler.loaders",
            "euler-loading",
            "Dataset loader modules that dataset heads can name in "
            "`addons.euler_loading.loader`, without a pull request to euler-loading.",
            "Entry-point name = the loader token; value = a module (used for gpu and cpu) "
            "or a mapping `{gpu, cpu, api_version}` of modules whose functions carry "
            "`euler_loading.modality_meta`. Built-in names cannot be shadowed.",
        ),
        ExtensionGroup(
            "euler.vocabularies",
            "euler-metric-naming",
            "Metric vocabularies (metric terms, directions, units) usable by name "
            "in evaluation protocols.",
            "Entry-point name = the vocabulary id; value = a vocabulary-1 document as a "
            "mapping, a JSON file path, or a zero-argument callable returning one.",
        ),
        ExtensionGroup(
            "euler.metric_sets",
            "euler-eval",
            "Evaluation domains (`euler-eval --domain <name>`): which metrics a "
            "domain reports, optionally with the vocabulary that defines them.",
            "Entry-point name = the domain; value = a `euler_eval.MetricSet` (or a "
            "zero-argument callable returning one).",
        ),
        ExtensionGroup(
            "euler.transforms",
            "euler-preprocess",
            "Preprocessing transforms (`euler-preprocess run <name>`).",
            "A `euler_preprocess` `Transform` subclass; built-in names cannot be shadowed.",
        ),
        ExtensionGroup(
            "euler.recipes",
            "euler-known-datasets",
            "Dataset preparation recipes (`euler-known-datasets prepare <name>`).",
            "A `Recipe` class or instance whose `name` equals the entry-point name.",
        ),
    )
}


class ExtensionError(RuntimeError):
    """An extension could not be used. Raised only in strict mode."""


@dataclass(frozen=True)
class Extension:
    """One declared extension: an entry point plus its provider."""

    group: str
    name: str
    target: str
    distribution: str | None = None
    version: str | None = None

    def load(self) -> Any:
        module_name, _, attr = self.target.partition(":")
        module = importlib.import_module(module_name.strip())
        value: Any = module
        for part in filter(None, attr.strip().split(".")):
            value = getattr(value, part)
        return value

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "distribution": self.distribution,
            "version": self.version,
        }


@dataclass(frozen=True)
class ExtensionProblem:
    """Why an extension was not loaded, in words a newcomer can act on."""

    group: str
    name: str
    code: str  # "conflict" | "load_failed" | "invalid" | "api_version"
    message: str
    distributions: tuple[str | None, ...] = ()

    def describe(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "name": self.name,
            "code": self.code,
            "message": self.message,
            "distributions": list(self.distributions),
        }


@dataclass(frozen=True)
class LoadedExtension:
    extension: Extension
    value: Any


@dataclass(frozen=True)
class ExtensionGroupResult:
    group: str
    loaded: tuple[LoadedExtension, ...] = ()
    problems: tuple[ExtensionProblem, ...] = field(default_factory=tuple)

    def values(self) -> dict[str, Any]:
        return {item.extension.name: item.value for item in self.loaded}

    def by_name(self) -> dict[str, LoadedExtension]:
        return {item.extension.name: item for item in self.loaded}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def _raw_entry_points(group: str) -> list[Any]:
    """The installed entry points of ``group`` (Python 3.9 compatible).

    Tests replace this function to simulate installed packages.
    """
    eps = importlib.metadata.entry_points()
    if hasattr(eps, "select"):
        return list(eps.select(group=group))
    return list(eps.get(group, ()))  # type: ignore[union-attr]


def _raw_entry_point_groups() -> list[str]:
    eps = importlib.metadata.entry_points()
    if hasattr(eps, "groups"):
        return sorted(eps.groups)
    return sorted(eps.keys())  # type: ignore[union-attr]


def _distribution_index() -> dict[tuple[str, str, str], tuple[str | None, str | None]]:
    """``(group, name, value) -> (distribution, version)`` from installed metadata.

    Python 3.9's ``EntryPoint`` has no ``dist``; provenance then comes from the
    distributions' own entry-point lists. Rebuilt per call (cheap) so packages
    installed at runtime are seen.
    """
    index: dict[tuple[str, str, str], tuple[str | None, str | None]] = {}
    for dist in importlib.metadata.distributions():
        try:
            name = dist.metadata["Name"]
        except Exception:  # pragma: no cover - broken metadata
            continue
        for ep in getattr(dist, "entry_points", ()) or ():
            index.setdefault((ep.group, ep.name, ep.value), (name, dist.version))
    return index


def _entry_point_distribution(
    entry_point: Any,
    group: str,
    index: dict[tuple[str, str, str], tuple[str | None, str | None]] | None = None,
) -> tuple[str | None, str | None]:
    dist = getattr(entry_point, "dist", None)
    if dist is not None:
        try:
            name = dist.metadata["Name"]
        except Exception:  # pragma: no cover - broken metadata
            name = getattr(dist, "name", None)
        return name, getattr(dist, "version", None)
    if index is not None:
        return index.get((group, entry_point.name, entry_point.value), (None, None))
    return None, None


def iter_extensions(group: str) -> list[Extension]:
    """Declared extensions of ``group``, sorted, with duplicate declarations merged.

    The same distribution can appear twice (an editable install next to a
    regular one); identical ``(name, target)`` pairs are reported once.
    """
    seen: dict[tuple[str, str, str | None], Extension] = {}
    raw = _raw_entry_points(group)
    # Only Python 3.9 lacks EntryPoint.dist; build the fallback index only then.
    index = (
        _distribution_index()
        if any(getattr(ep, "dist", None) is None for ep in raw)
        else None
    )
    for entry_point in raw:
        distribution, version = _entry_point_distribution(entry_point, group, index)
        extension = Extension(
            group=group,
            name=entry_point.name,
            target=entry_point.value,
            distribution=distribution,
            version=version,
        )
        key = (extension.name, extension.target, extension.distribution)
        seen.setdefault(key, extension)
    return sorted(
        seen.values(), key=lambda ext: (ext.name, ext.distribution or "", ext.target)
    )


def extension_groups() -> list[str]:
    """Every ``euler.*`` group that has at least one installed entry point."""
    return [
        group
        for group in _raw_entry_point_groups()
        if group.startswith(EXTENSION_GROUP_PREFIX)
    ]


def strict_mode() -> bool:
    return os.environ.get(STRICT_ENV, "").strip().lower() in {"1", "true", "yes"}


def _declared_api_version(value: Any) -> str | None:
    if isinstance(value, Mapping):
        declared = value.get("api_version")
    else:
        declared = getattr(value, "api_version", None)
    return declared if isinstance(declared, str) else None


def _major(version: str) -> str:
    return version.split(".", 1)[0]


def load_extensions(
    group: str,
    *,
    validate: Callable[[Extension, Any], Any] | None = None,
    strict: bool | None = None,
    api_version: str | None = None,
) -> ExtensionGroupResult:
    """Load every extension of ``group``; report, never hide, what failed.

    ``validate(extension, value)`` may return a replacement value (e.g. a
    normalized definition) and raises ``ValueError``/``TypeError`` to reject.
    ``api_version`` defaults to the documented group's version.
    """
    strict = strict_mode() if strict is None else strict
    expected_api = api_version or (GROUPS[group].api_version if group in GROUPS else None)

    declared = iter_extensions(group)
    by_name: dict[str, list[Extension]] = {}
    for extension in declared:
        by_name.setdefault(extension.name, []).append(extension)

    loaded: list[LoadedExtension] = []
    problems: list[ExtensionProblem] = []
    for name in sorted(by_name):
        candidates = by_name[name]
        if len(candidates) > 1:
            providers = tuple(candidate.distribution for candidate in candidates)
            problems.append(
                ExtensionProblem(
                    group,
                    name,
                    "conflict",
                    f"{len(candidates)} installed packages "
                    f"({', '.join(str(p) for p in providers)}) all provide "
                    f"{group!r} extension {name!r}; none was loaded. Uninstall one "
                    "of them or rename the entry point.",
                    providers,
                )
            )
            continue
        extension = candidates[0]
        try:
            value = extension.load()
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            problems.append(
                ExtensionProblem(
                    group,
                    name,
                    "load_failed",
                    f"Could not import {extension.target!r} from "
                    f"{extension.distribution or 'an unknown package'}: "
                    f"{type(exc).__name__}: {exc}",
                    (extension.distribution,),
                )
            )
            continue
        declared_api = _declared_api_version(value)
        if expected_api and declared_api and _major(declared_api) != _major(expected_api):
            problems.append(
                ExtensionProblem(
                    group,
                    name,
                    "api_version",
                    f"{extension.distribution or name} targets {group} API "
                    f"{declared_api}, but this installation speaks {expected_api}. "
                    "Upgrade whichever side is older.",
                    (extension.distribution,),
                )
            )
            continue
        if validate is not None:
            try:
                replacement = validate(extension, value)
            except (ValueError, TypeError, KeyError) as exc:
                problems.append(
                    ExtensionProblem(
                        group,
                        name,
                        "invalid",
                        f"{extension.distribution or name} provides an invalid "
                        f"{group!r} extension {name!r}: {exc}",
                        (extension.distribution,),
                    )
                )
                continue
            if replacement is not None:
                value = replacement
        loaded.append(LoadedExtension(extension, value))

    result = ExtensionGroupResult(group, tuple(loaded), tuple(problems))
    if strict and problems:
        raise ExtensionError("; ".join(problem.message for problem in problems))
    return result


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def describe_groups() -> list[dict[str, Any]]:
    return [
        {
            "group": group.name,
            "owner": group.owner,
            "api_version": group.api_version,
            "description": group.description,
            "value": group.value,
        }
        for group in GROUPS.values()
    ]


def extensions_report(groups: Iterable[str] | None = None) -> dict[str, Any]:
    """Declared extensions per group (without importing them)."""
    names: Sequence[str] = (
        sorted(set(groups)) if groups is not None else sorted(set(GROUPS) | set(extension_groups()))
    )
    return {
        "contract": {"kind": EXTENSIONS_REPORT_KIND, "version": EXTENSIONS_REPORT_VERSION},
        "groups": {
            name: {
                "documented": name in GROUPS,
                "owner": GROUPS[name].owner if name in GROUPS else None,
                "api_version": GROUPS[name].api_version if name in GROUPS else None,
                "extensions": [ext.describe() for ext in iter_extensions(name)],
            }
            for name in names
        },
    }


def warn_problems(result: ExtensionGroupResult, *, stream: Any = None) -> None:
    """Print problems once to stderr (for CLIs that want a visible notice)."""
    out = stream if stream is not None else sys.stderr
    for problem in result.problems:
        print(f"euler extensions: {problem.message}", file=out)


__all__ = [
    "EXTENSION_GROUP_PREFIX",
    "EXTENSIONS_REPORT_KIND",
    "EXTENSIONS_REPORT_VERSION",
    "GROUPS",
    "STRICT_ENV",
    "Extension",
    "ExtensionError",
    "ExtensionGroup",
    "ExtensionGroupResult",
    "ExtensionProblem",
    "LoadedExtension",
    "describe_groups",
    "extension_groups",
    "extensions_report",
    "iter_extensions",
    "load_extensions",
    "strict_mode",
    "warn_problems",
]
