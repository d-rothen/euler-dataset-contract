"""Modalities contributed by installed packages and local definition files.

The shipped inventory (``data/modality-inventory-1.0.json``) is the built-in
vocabulary. Extensions add to it, through two sources:

1. **Entry points** in the ``euler.modalities`` group (the primary path)::

       [project.entry-points."euler.modalities"]
       my_lab = "my_lab.euler:MODALITIES"

2. **``EULER_MODALITY_PATH``**: ``os.pathsep``-separated JSON files, for
   unpackaged local work or for injecting a definition into one job.

A definition (api 1.0) is plain data::

    MODALITIES = {
        "api_version": "1.0",
        "modalities": {
            "appearance.camera.thermal_intensity": {
                "description": "Long-wave infrared intensity per pixel.",
                "aliases": ["thermal"],
                "semantics": {"value_kind": "scalar_field", "components": 1,
                              "units": "kelvin"},
            },
        },
        # optional: more persisted spellings of known or new ids
        "aliases": {"lwir": {"id": "appearance.camera.thermal_intensity"}},
    }

Rules (each violation rejects the *whole* definition, atomically, and is
reported in ``inventory()["extensions"]``; nothing is half-merged):

* ids follow ``domain.subject.quantity`` with a known domain and subject;
* an extension may not redefine a built-in id, alias or reserved name, and two
  extensions may not claim the same id or alias;
* ``semantics.value_kind`` must be in the inventory's ``value_kind``
  vocabulary; ``status`` must be a known status (default ``provisional``);
* ``storage`` (the modality's default storage format) must pass
  :func:`~euler_dataset_contract.storage.check_storage_format`, and
  ``validity`` must be ``positive``, ``finite`` or ``any``
  (:mod:`euler_dataset_contract.storage`).

Merged entries carry ``provider`` (where they came from), so euler-view and
``euler-suite doctor`` can explain every modality's origin.
"""

from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from .extensions import ExtensionProblem, load_extensions, strict_mode
from .storage import check_storage_format, check_validity

MODALITIES_GROUP = "euler.modalities"
MODALITY_PATH_ENV = "EULER_MODALITY_PATH"
DEFINITION_API_VERSION = "1.0"

_SEGMENT = r"[a-z][a-z0-9_]*"
_ID_PATTERN = re.compile(rf"^({_SEGMENT})\.({_SEGMENT})\.({_SEGMENT})$")
_ALIAS_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MODALITY_FIELDS = {
    "description",
    "status",
    "aliases",
    "representation_fields",
    "semantics",
    "storage",
    "validity",
    "note",
}
_ALIAS_FIELDS = {"id", "status", "note", "representation", "conditions"}


class DefinitionError(ValueError):
    """A modality definition breaks a rule; the message says which and how to fix it."""


def _as_definition(value: Any) -> Mapping[str, Any]:
    if callable(value) and not isinstance(value, Mapping):
        value = value()
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    if not isinstance(value, Mapping):
        raise DefinitionError(
            "a modality definition must be a mapping (or a callable / JSON path "
            f"returning one), got {type(value).__name__}"
        )
    return value


def _check_definition(
    definition: Mapping[str, Any],
    builtin: Mapping[str, Any],
    claimed_ids: Mapping[str, str],
    claimed_aliases: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate one definition against the built-ins and earlier extensions.

    Returns ``(modalities, aliases)`` ready to merge (without provider yet).
    """
    api = definition.get("api_version", DEFINITION_API_VERSION)
    if not isinstance(api, str) or api.split(".", 1)[0] != "1":
        raise DefinitionError(
            f"api_version {api!r} is not supported (this contract reads 1.x)"
        )
    unknown = set(definition) - {"api_version", "modalities", "aliases", "description"}
    if unknown:
        raise DefinitionError(
            f"unknown top-level fields {sorted(unknown)}; expected "
            "'modalities' and optional 'aliases'"
        )
    raw_modalities = definition.get("modalities", {})
    raw_aliases = definition.get("aliases", {})
    if not isinstance(raw_modalities, Mapping) or not isinstance(raw_aliases, Mapping):
        raise DefinitionError("'modalities' and 'aliases' must be mappings")
    if not raw_modalities and not raw_aliases:
        raise DefinitionError("the definition contributes no modalities or aliases")

    statuses = set(builtin["vocabularies"]["status"])
    value_kinds = set(builtin["vocabularies"].get("value_kind", {}))
    reserved = (
        set(builtin["aliases"])
        | set(builtin.get("non_modalities", {}))
        | set(builtin.get("unused_names", {}))
    )

    modalities: dict[str, Any] = {}
    aliases: dict[str, Any] = {}

    def claim_alias(alias: str, target: str, entry: dict[str, Any]) -> None:
        if not isinstance(alias, str) or not _ALIAS_PATTERN.fullmatch(alias):
            raise DefinitionError(
                f"alias {alias!r} must be letters, digits or underscores "
                "(it is a persisted dataset key)"
            )
        if alias in reserved:
            raise DefinitionError(
                f"alias {alias!r} is already defined by the built-in inventory"
            )
        if alias in claimed_aliases:
            raise DefinitionError(
                f"alias {alias!r} is already claimed by {claimed_aliases[alias]}"
            )
        if alias in aliases:
            raise DefinitionError(f"alias {alias!r} is declared twice")
        aliases[alias] = entry

    for identity, raw in raw_modalities.items():
        match = _ID_PATTERN.fullmatch(identity) if isinstance(identity, str) else None
        if match is None:
            raise DefinitionError(
                f"modality id {identity!r} must be 'domain.subject.quantity' "
                "(lowercase segments, e.g. 'appearance.camera.thermal_intensity')"
            )
        domain, subject, quantity = match.groups()
        if domain not in builtin["domains"]:
            raise DefinitionError(
                f"{identity}: unknown domain {domain!r}; known: "
                f"{sorted(builtin['domains'])}"
            )
        if subject not in builtin["subjects"]:
            raise DefinitionError(
                f"{identity}: unknown subject {subject!r}; known: "
                f"{sorted(builtin['subjects'])}"
            )
        if identity in builtin["modalities"]:
            raise DefinitionError(
                f"{identity} is a built-in modality; extensions add aliases to it "
                "through 'aliases', they cannot redefine it"
            )
        if identity in claimed_ids:
            raise DefinitionError(f"{identity} is already defined by {claimed_ids[identity]}")
        if not isinstance(raw, Mapping):
            raise DefinitionError(f"{identity}: the entry must be a mapping")
        extra = set(raw) - _MODALITY_FIELDS
        if extra:
            raise DefinitionError(
                f"{identity}: unknown fields {sorted(extra)}; allowed: "
                f"{sorted(_MODALITY_FIELDS)}"
            )
        description = raw.get("description")
        if not isinstance(description, str) or not description.strip():
            raise DefinitionError(
                f"{identity}: a 'description' is required (one sentence a newcomer "
                "can understand)"
            )
        status = raw.get("status", "provisional")
        if status not in statuses:
            raise DefinitionError(
                f"{identity}: status {status!r} is not one of {sorted(statuses)}"
            )
        semantics = raw.get("semantics")
        if semantics is not None:
            if not isinstance(semantics, Mapping):
                raise DefinitionError(f"{identity}: 'semantics' must be a mapping")
            value_kind = semantics.get("value_kind")
            if value_kind is not None and value_kind not in value_kinds:
                raise DefinitionError(
                    f"{identity}: semantics.value_kind {value_kind!r} is not one of "
                    f"{sorted(value_kinds)}"
                )
            components = semantics.get("components")
            if components is not None and (
                not isinstance(components, int) or isinstance(components, bool) or components < 1
            ):
                raise DefinitionError(
                    f"{identity}: semantics.components must be a positive integer"
                )
        if "storage" in raw:
            problem = check_storage_format(raw["storage"])
            if problem is not None:
                raise DefinitionError(f"{identity}: {problem}")
        if "validity" in raw:
            problem = check_validity(raw["validity"])
            if problem is not None:
                raise DefinitionError(f"{identity}: {problem}")
        alias_list = raw.get("aliases", [])
        if not isinstance(alias_list, list):
            raise DefinitionError(f"{identity}: 'aliases' must be a list of keys")
        entry: dict[str, Any] = {
            "domain": domain,
            "subject": subject,
            "quantity": quantity,
            "status": status,
            "description": description.strip(),
            "aliases": list(alias_list),
        }
        for optional in ("representation_fields", "semantics", "storage", "validity", "note"):
            if optional in raw:
                entry[optional] = deepcopy(raw[optional])
        modalities[identity] = entry
        for alias in alias_list:
            claim_alias(alias, identity, {"id": identity, "status": status})

    known_ids = set(builtin["modalities"]) | set(claimed_ids) | set(modalities)
    for alias, raw in raw_aliases.items():
        if not isinstance(raw, Mapping):
            raise DefinitionError(f"alias {alias!r}: the entry must be a mapping with 'id'")
        extra = set(raw) - _ALIAS_FIELDS
        if extra:
            raise DefinitionError(
                f"alias {alias!r}: unknown fields {sorted(extra)}; allowed: "
                f"{sorted(_ALIAS_FIELDS)}"
            )
        target = raw.get("id")
        if target not in known_ids:
            raise DefinitionError(
                f"alias {alias!r} points to {target!r}, which is neither built in "
                "nor defined by an installed extension"
            )
        status = raw.get("status", "provisional")
        if status not in statuses:
            raise DefinitionError(
                f"alias {alias!r}: status {status!r} is not one of {sorted(statuses)}"
            )
        entry = {"id": target, "status": status}
        for optional in ("note", "representation", "conditions"):
            if optional in raw:
                entry[optional] = deepcopy(raw[optional])
        claim_alias(alias, target, entry)

    return modalities, aliases


def _path_definitions() -> list[tuple[str, Any]]:
    raw = os.environ.get(MODALITY_PATH_ENV, "")
    return [(entry, entry) for entry in raw.split(os.pathsep) if entry.strip()]


def merge_extensions(builtin: Mapping[str, Any]) -> dict[str, Any]:
    """The built-in inventory plus every valid installed/configured extension.

    Never raises for a bad extension (unless ``EULER_EXTENSIONS_STRICT=1``):
    the bad source is skipped and described in ``extensions.sources``.
    """
    merged = deepcopy(dict(builtin))
    claimed_ids: dict[str, str] = {}
    claimed_aliases: dict[str, str] = {}
    sources: list[dict[str, Any]] = []
    problems: list[ExtensionProblem] = []

    def accept(
        label: str,
        provider: dict[str, Any],
        value: Any,
    ) -> None:
        try:
            definition = _as_definition(value)
            modalities, aliases = _check_definition(
                definition, builtin, claimed_ids, claimed_aliases
            )
        except (DefinitionError, OSError, json.JSONDecodeError, TypeError) as exc:
            sources.append({**provider, "status": "rejected", "error": str(exc)})
            problems.append(
                ExtensionProblem(
                    MODALITIES_GROUP,
                    provider.get("name", label),
                    "invalid",
                    f"modality definition from {label} was rejected: {exc}",
                    (provider.get("distribution"),),
                )
            )
            return
        for identity, entry in modalities.items():
            entry["provider"] = dict(provider)
            merged["modalities"][identity] = entry
            claimed_ids[identity] = label
        for alias, entry in aliases.items():
            entry["sources"] = [f"extension:{provider.get('name', label)}"]
            entry["provider"] = dict(provider)
            merged["aliases"][alias] = entry
            claimed_aliases[alias] = label
            target = merged["modalities"].get(entry["id"])
            if target is not None and alias not in target.setdefault("aliases", []):
                target["aliases"].append(alias)
        sources.append(
            {
                **provider,
                "status": "loaded",
                "modalities": sorted(modalities),
                "aliases": sorted(aliases),
            }
        )

    # Entry-point values are validated against the inventory in accept().
    result = load_extensions(MODALITIES_GROUP, strict=False)
    for problem in result.problems:
        problems.append(problem)
        sources.append(
            {
                "kind": "entry_point",
                "name": problem.name,
                "distribution": problem.distributions[0] if problem.distributions else None,
                "status": "rejected",
                "error": problem.message,
            }
        )
    for item in result.loaded:
        ext = item.extension
        accept(
            f"{ext.distribution or 'an unknown package'} (entry point {ext.name!r})",
            {
                "kind": "entry_point",
                "name": ext.name,
                "target": ext.target,
                "distribution": ext.distribution,
                "version": ext.version,
            },
            item.value,
        )
    for label, path in _path_definitions():
        accept(
            f"{MODALITY_PATH_ENV} file {label}",
            {"kind": "path", "name": Path(label).stem, "path": label},
            path,
        )

    merged["extensions"] = {
        "api_version": DEFINITION_API_VERSION,
        "sources": sources,
    }
    if strict_mode() and problems:
        from .extensions import ExtensionError

        raise ExtensionError("; ".join(problem.message for problem in problems))
    return merged


__all__ = [
    "DEFINITION_API_VERSION",
    "DefinitionError",
    "MODALITIES_GROUP",
    "MODALITY_PATH_ENV",
    "merge_extensions",
]
