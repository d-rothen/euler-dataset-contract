"""What this Python environment can do, as one report: ``euler-suite report``.

The Euler suite is a set of packages that must agree with each other (contract
versions, modality vocabularies, loaders, metric vocabularies). This module
answers, for the environment it runs in:

* which suite packages are installed, at which versions, and whether each
  one's declared requirements on the others are met;
* which extensions (``euler.*`` entry points) are installed, from which
  distribution, and whether they loaded;
* what each package says it can do: every package registers a callable in the
  ``euler.capabilities`` group that returns its own versioned capability
  report (the modality inventory, the loader report, the metric vocabularies…);
* a list of **findings**: plain-language problems with a hint how to fix each.

euler-view runs ``python -m euler_dataset_contract suite`` in every configured
cluster environment and shows the result (packages, extensions, findings) next
to its own expectations; a researcher runs ``euler-suite doctor`` to get the
same findings as readable text.

This module has no third-party dependencies, like the rest of the package.
"""

from __future__ import annotations

import importlib.metadata
import platform
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping

from .extensions import (
    GROUPS,
    describe_groups,
    extension_groups,
    iter_extensions,
    load_extensions,
)

SUITE_REPORT_KIND = "euler_suite_report"
SUITE_REPORT_VERSION = "1.0"
CAPABILITIES_GROUP = "euler.capabilities"

#: Distribution-name prefixes that make a package part of the suite.
SUITE_PREFIXES = ("euler-", "ds-crawler")

SEVERITIES = ("error", "warning", "info")


def normalize_name(name: str) -> str:
    """PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _is_suite_name(name: str) -> bool:
    normalized = normalize_name(name)
    return any(normalized.startswith(prefix) for prefix in SUITE_PREFIXES)


# ---------------------------------------------------------------------------
# Minimal PEP 440 / PEP 508 evaluation (no dependency on `packaging`)
# ---------------------------------------------------------------------------

_REQUIREMENT = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[(?P<extras>[^\]]*)\])?\s*"
    r"(\((?P<pspec>[^)]*)\)|(?P<spec>[^;]*))?\s*(;\s*(?P<marker>.*))?$"
)
_EXTRA_MARKER = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")
_RELEASE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)")


def parse_requirement(text: str) -> dict[str, Any] | None:
    match = _REQUIREMENT.match(text)
    if match is None:
        return None
    spec = (match.group("pspec") or match.group("spec") or "").strip()
    marker = (match.group("marker") or "").strip() or None
    extra_match = _EXTRA_MARKER.search(marker or "")
    return {
        "name": normalize_name(match.group("name")),
        "specifier": spec,
        "marker": marker,
        "extra": extra_match.group(1) if extra_match else None,
    }


def _release(version: str) -> tuple[int, ...] | None:
    match = _RELEASE.match(version)
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _cmp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    width = max(len(a), len(b))
    a = a + (0,) * (width - len(a))
    b = b + (0,) * (width - len(b))
    return (a > b) - (a < b)


def specifier_satisfied(version: str, specifier: str) -> bool | None:
    """Whether ``version`` meets ``specifier`` (``None``: cannot tell).

    Handles the operators used across the suite (``>=``, ``<=``, ``>``, ``<``,
    ``==`` with ``.*``, ``!=``, ``~=``, ``===``) on release numbers; pre/dev
    suffixes are ignored, which is deliberately lenient.
    """
    have = _release(version)
    if have is None:
        return None
    for clause in filter(None, (part.strip() for part in specifier.split(","))):
        match = re.match(r"^(===|==|!=|~=|>=|<=|>|<)\s*(.+)$", clause)
        if match is None:
            return None
        op, target = match.groups()
        target = target.strip()
        if op == "===":
            if version != target:
                return False
            continue
        wildcard = target.endswith(".*")
        want = _release(target[:-2] if wildcard else target)
        if want is None:
            return None
        if op in {"==", "!="} and wildcard:
            equal = have[: len(want)] == want
            if (op == "==") != equal:
                return False
            continue
        order = _cmp(have, want)
        if op == "==" and order != 0:
            return False
        if op == "!=" and order == 0:
            return False
        if op == ">=" and order < 0:
            return False
        if op == "<=" and order > 0:
            return False
        if op == ">" and order <= 0:
            return False
        if op == "<" and order >= 0:
            return False
        if op == "~=":
            if len(want) < 2 or order < 0 or have[: len(want) - 1] != want[:-1]:
                return False
    return True


# ---------------------------------------------------------------------------
# Inventory of installed packages
# ---------------------------------------------------------------------------


def _distributions() -> list[Any]:
    """Installed distributions. Tests replace this to simulate environments."""
    return list(importlib.metadata.distributions())


def _direct_url(dist: Any) -> dict[str, Any] | None:
    try:
        raw = dist.read_text("direct_url.json")
    except Exception:  # pragma: no cover - unreadable metadata
        return None
    if not raw:
        return None
    try:
        import json

        data = json.loads(raw)
    except ValueError:
        return None
    editable = bool((data.get("dir_info") or {}).get("editable"))
    return {"url": data.get("url"), "editable": editable}


def _installed_version(name: str) -> str | None:
    """The installed version of any distribution (tests replace this)."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def installed_packages() -> dict[str, dict[str, Any]]:
    """Suite packages (plus any package that provides ``euler.*`` extensions)."""
    providers: dict[str, set[str]] = {}
    for group in extension_groups():
        for extension in iter_extensions(group):
            if extension.distribution:
                providers.setdefault(normalize_name(extension.distribution), set()).add(group)

    packages: dict[str, dict[str, Any]] = {}
    for dist in _distributions():
        try:
            name = dist.metadata["Name"]
        except Exception:  # pragma: no cover - broken metadata
            continue
        if not name:
            continue
        normalized = normalize_name(name)
        if not (_is_suite_name(normalized) or normalized in providers):
            continue
        if normalized in packages:
            continue  # first on sys.path wins, as for imports
        requires = []
        external = []
        for text in dist.requires or ():
            parsed = parse_requirement(text)
            if parsed is None:
                continue
            (requires if _is_suite_name(parsed["name"]) else external).append(parsed)
        entry = {
            "name": name,
            "version": dist.version,
            "suite": _is_suite_name(normalized),
            "requires": requires,
            "provides_groups": sorted(providers.get(normalized, ())),
        }
        if _is_suite_name(normalized):
            # Third-party requirements (numpy, torch, scipy…) as installed here,
            # so a missing dependency is named instead of surfacing as an ImportError.
            entry["external_requires"] = [
                {**req, "installed": _installed_version(req["name"])} for req in external
            ]
        source = _direct_url(dist)
        if source is not None:
            entry["source"] = source
        packages[normalized] = entry
    return dict(sorted(packages.items()))


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


def _finding(
    code: str,
    severity: str,
    subject: str,
    message: str,
    hint: str | None = None,
) -> dict[str, Any]:
    finding = {"code": code, "severity": severity, "subject": subject, "message": message}
    if hint:
        finding["hint"] = hint
    return finding


def requirement_findings(packages: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Unmet requirements between installed suite packages."""
    findings: list[dict[str, Any]] = []
    for name, package in packages.items():
        for requirement in package.get("requires", ()):
            if requirement.get("extra"):
                continue  # optional feature; not needed for the package to work
            if requirement.get("marker"):
                continue  # environment marker we do not evaluate
            target = packages.get(requirement["name"])
            spec = requirement.get("specifier") or ""
            label = f"{requirement['name']}{spec}"
            if target is None:
                findings.append(
                    _finding(
                        "requirement.missing",
                        "error",
                        name,
                        f"{package['name']} {package['version']} needs {label}, "
                        "which is not installed in this environment.",
                        f'pip install "{label}"',
                    )
                )
                continue
            if not spec:
                continue
            satisfied = specifier_satisfied(str(target["version"]), spec)
            if satisfied is False:
                findings.append(
                    _finding(
                        "requirement.unsatisfied",
                        "error",
                        name,
                        f"{package['name']} {package['version']} needs {label}, "
                        f"but {target['name']} {target['version']} is installed. "
                        "Mixed versions are the most common cause of confusing "
                        "loading and evaluation errors.",
                        f'pip install -U "{label}"',
                    )
                )
            elif satisfied is None:
                findings.append(
                    _finding(
                        "requirement.unknown",
                        "info",
                        name,
                        f"Could not check {package['name']}'s requirement {label} "
                        f"against installed {target['version']}.",
                    )
                )
    for name, package in packages.items():
        for requirement in package.get("external_requires", ()):
            if requirement.get("extra") or requirement.get("marker"):
                continue
            spec = requirement.get("specifier") or ""
            label = f"{requirement['name']}{spec}"
            installed = requirement.get("installed")
            if installed is None:
                findings.append(
                    _finding(
                        "dependency.missing",
                        "error",
                        name,
                        f"{package['name']} {package['version']} needs {label}, which is "
                        "not installed; parts of it will fail with an ImportError.",
                        f'pip install "{label}"',
                    )
                )
            elif spec and specifier_satisfied(str(installed), spec) is False:
                findings.append(
                    _finding(
                        "dependency.unsatisfied",
                        "warning",
                        name,
                        f"{package['name']} {package['version']} needs {label}, but "
                        f"{requirement['name']} {installed} is installed.",
                        f'pip install "{label}"',
                    )
                )
    return findings


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


def collect_capabilities(
    *, only: Iterable[str] | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Call every ``euler.capabilities`` provider; never let one break the rest."""
    wanted = set(only) if only is not None else None
    result = load_extensions(CAPABILITIES_GROUP, strict=False)
    capabilities: dict[str, Any] = {}
    findings: list[dict[str, Any]] = []
    for problem in result.problems:
        findings.append(
            _finding(
                f"extension.{problem.code}",
                "error" if problem.code in {"conflict", "api_version"} else "warning",
                problem.name,
                problem.message,
            )
        )
    for item in result.loaded:
        ext = item.extension
        if wanted is not None and ext.name not in wanted:
            continue
        started = time.perf_counter()
        entry: dict[str, Any] = {
            "distribution": ext.distribution,
            "version": ext.version,
            "target": ext.target,
        }
        try:
            report = item.value() if callable(item.value) else item.value
        except Exception as exc:  # noqa: BLE001 - reported
            entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            findings.append(
                _finding(
                    "capability.failed",
                    "warning",
                    ext.name,
                    f"{ext.distribution or ext.name} could not describe what it can "
                    f"do: {type(exc).__name__}: {exc}",
                    "Run the package's own CLI to see the full error; often a "
                    "missing optional dependency.",
                )
            )
        else:
            contract = report.get("contract") if isinstance(report, Mapping) else None
            if not (
                isinstance(contract, Mapping)
                and isinstance(contract.get("kind"), str)
                and isinstance(contract.get("version"), str)
            ):
                entry.update(status="invalid", error="report has no contract {kind, version}")
                findings.append(
                    _finding(
                        "capability.invalid",
                        "warning",
                        ext.name,
                        f"{ext.distribution or ext.name}'s capability report has no "
                        "`contract: {kind, version}` envelope, so consumers cannot "
                        "tell how to read it.",
                    )
                )
            else:
                entry.update(status="ok", report=report)
                findings.extend(_reported_problems(ext.name, ext.distribution, report))
        entry["duration_ms"] = round((time.perf_counter() - started) * 1000, 1)
        capabilities[ext.name] = entry
    return capabilities, findings


#: Problem codes that make an environment unhealthy wherever they are reported.
_ERROR_PROBLEM_CODES = {"conflict", "api_version", "shadows_builtin"}


def _reported_problems(
    provider: str, distribution: str | None, report: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Findings from a capability report's own ``problems`` list.

    A package that reads its own extension group (euler-loading's loaders,
    euler-eval's metric sets…) reports what it rejected there; the doctor
    surfaces it next to everything else instead of leaving it inside one
    package's report.
    """
    problems = report.get("problems")
    if not isinstance(problems, list):
        return []
    findings = []
    for problem in problems:
        if not isinstance(problem, Mapping) or not isinstance(problem.get("message"), str):
            continue
        code = str(problem.get("code") or "problem")
        findings.append(
            _finding(
                f"extension.{code}",
                "error" if code in _ERROR_PROBLEM_CODES else "warning",
                str(problem.get("name") or provider),
                problem["message"],
                f"Reported by {distribution or provider}.",
            )
        )
    return findings


def _inventory_findings() -> list[dict[str, Any]]:
    from .modalities import inventory

    findings = []
    for source in inventory().get("extensions", {}).get("sources", []):
        if source.get("status") == "rejected":
            label = source.get("distribution") or source.get("path") or source.get("name")
            findings.append(
                _finding(
                    "modality_extension.rejected",
                    "error",
                    str(source.get("name")),
                    f"Modality definitions from {label} were not added: "
                    f"{source.get('error')}",
                    "Fix the definition; until then datasets using these modality "
                    "keys resolve as 'unknown'.",
                )
            )
    return findings


def _silent_packages(
    packages: Mapping[str, Mapping[str, Any]], capabilities: Mapping[str, Any]
) -> list[dict[str, Any]]:
    described = {
        normalize_name(entry.get("distribution") or "")
        for entry in capabilities.values()
    }
    findings = []
    for name, package in packages.items():
        if package.get("suite") and name not in described:
            findings.append(
                _finding(
                    "package.undescribed",
                    "info",
                    name,
                    f"{package['name']} {package['version']} does not describe its "
                    "capabilities (no `euler.capabilities` entry point), so tools "
                    "can only see its version.",
                    "Upgrade it to a release that registers an euler.capabilities "
                    "entry point.",
                )
            )
    return findings


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


def suite_report(
    *,
    include_capabilities: bool = True,
    capabilities: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Everything this environment knows about the suite, as one versioned document."""
    packages = installed_packages()
    findings = requirement_findings(packages)

    extensions: dict[str, Any] = {}
    for group in sorted(set(GROUPS) | set(extension_groups())):
        declared = iter_extensions(group)
        if declared or group in GROUPS:
            extensions[group] = [ext.describe() for ext in declared]

    capability_entries: dict[str, Any] = {}
    if include_capabilities:
        capability_entries, capability_findings = collect_capabilities(only=capabilities)
        findings.extend(capability_findings)
        findings.extend(_silent_packages(packages, capability_entries))
    findings.extend(_inventory_findings())

    order = {severity: index for index, severity in enumerate(SEVERITIES)}
    findings.sort(key=lambda f: (order.get(f["severity"], 9), f["subject"], f["code"]))
    counts = {severity: 0 for severity in SEVERITIES}
    for finding in findings:
        counts[finding["severity"]] = counts.get(finding["severity"], 0) + 1

    return {
        "contract": {"kind": SUITE_REPORT_KIND, "version": SUITE_REPORT_VERSION},
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "prefix": sys.prefix,
            "virtualenv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
            "platform": platform.platform(),
        },
        "packages": packages,
        "extension_groups": describe_groups(),
        "extensions": extensions,
        "capabilities": capability_entries,
        "findings": findings,
        "summary": {
            "packages": len(packages),
            "extensions": sum(len(items) for items in extensions.values()),
            "findings": counts,
            "healthy": counts.get("error", 0) == 0,
        },
    }


def render_doctor(report: Mapping[str, Any]) -> str:
    """The report's findings as text a newcomer can act on."""
    lines = []
    python = report.get("python", {})
    lines.append(
        f"Euler suite in {python.get('prefix')} (Python {python.get('version')})"
    )
    lines.append("")
    packages = report.get("packages", {})
    if packages:
        width = max(len(p["name"]) for p in packages.values())
        lines.append("Installed packages:")
        for package in packages.values():
            note = ""
            source = package.get("source") or {}
            if source.get("editable"):
                note = "  (editable checkout)"
            lines.append(f"  {package['name']:<{width}}  {package['version']}{note}")
    else:
        lines.append("No Euler packages are installed in this environment.")
    extensions = {g: items for g, items in report.get("extensions", {}).items() if items}
    if extensions:
        lines.append("")
        lines.append("Extensions:")
        for group, items in extensions.items():
            names = ", ".join(
                f"{item['name']} ({item.get('distribution') or '?'})" for item in items
            )
            lines.append(f"  {group}: {names}")
    findings = report.get("findings", [])
    lines.append("")
    if not findings:
        lines.append("No problems found.")
    else:
        lines.append("Findings:")
        for finding in findings:
            lines.append(f"  [{finding['severity']}] {finding['message']}")
            if finding.get("hint"):
                lines.append(f"      fix: {finding['hint']}")
    summary = report.get("summary", {})
    lines.append("")
    lines.append(
        "Healthy." if summary.get("healthy") else "Not healthy: fix the errors above first."
    )
    return "\n".join(lines)


def capability_report() -> dict[str, Any]:
    """euler-dataset-contract's own ``euler.capabilities`` entry."""
    from .report import modality_report

    report = modality_report(include_meta_schema=False)
    report["extension_api"] = {
        "groups": describe_groups(),
        "suite_report": {"kind": SUITE_REPORT_KIND, "version": SUITE_REPORT_VERSION},
    }
    return report


__all__ = [
    "CAPABILITIES_GROUP",
    "SUITE_REPORT_KIND",
    "SUITE_REPORT_VERSION",
    "capability_report",
    "collect_capabilities",
    "installed_packages",
    "normalize_name",
    "parse_requirement",
    "render_doctor",
    "requirement_findings",
    "specifier_satisfied",
    "suite_report",
]
