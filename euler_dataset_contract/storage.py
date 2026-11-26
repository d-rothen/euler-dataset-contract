"""How a modality is stored by default, and which of its values are measurements.

Two facts about a modality key that every package used to keep its own copy
of (euler-inference's writers, euler-view's output types, the scaffold's
``OUTPUT_FORMATS``) live in the modality inventory, next to the modality's
meaning:

``storage``
    The default storage format: the file a writer writes (``file_type``), the
    array it stores (``dtype``), how stored numbers relate to the modality's
    values (``encoding`` and ``scale``) and the range of the stored numbers
    (``range``; ``null`` when it depends on the data, and a writer records the
    range it wrote)::

        >>> storage_format("depth")
        {'key': 'depth', 'modality_id': 'geometry.camera.depth', 'file_type': 'npy',
         'dtype': 'float32', 'encoding': 'linear', 'scale': 1.0, 'range': None}

``validity``
    Which values are measurements: ``positive`` (finite and above 0, as for
    depth), ``finite`` (the rule of a modality that states none) or ``any``.
    :func:`valid_mask` applies it, plus a dataset's declared ``invalid``
    sentinel, to an array or tensor.

Both are data in ``data/modality-inventory-1.0.json`` and in installed
``euler.modalities`` definitions, checked by :func:`check_storage_format`.
This module has no dependencies: :func:`valid_mask` uses only elementwise
comparisons, so it works on numpy arrays and torch tensors alike (on any
device) without importing either.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Optional

from .modalities import inventory, lookup_alias, lookup_modality

#: Files a default storage format can name (what euler-inference writes).
STORAGE_FILE_TYPES = ("npy", "npz", "png", "jpg", "exr")
#: Array dtypes a storage format can name.
STORAGE_DTYPES = (
    "bool",
    "uint8",
    "uint16",
    "int16",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
)
#: How stored numbers relate to the modality's values.
STORAGE_ENCODINGS = ("linear", "label", "mask")
#: Which values of a modality are measurements.
VALIDITY_RULES = ("positive", "finite", "any")
#: The rule of a modality that states none.
DEFAULT_VALIDITY = "finite"

_STORAGE_FIELDS = ("file_type", "dtype", "encoding", "scale", "range")
#: The dtypes each image file can hold; numpy files hold any.
_IMAGE_DTYPES = {
    "png": ("uint8", "uint16"),
    "jpg": ("uint8",),
    "exr": ("float16", "float32"),
}
_INTEGER_DTYPES = ("bool", "uint8", "uint16", "int16", "int32", "int64")
_INTEGER_LIMITS = {
    "bool": (0, 1),
    "uint8": (0, 255),
    "uint16": (0, 65535),
    "int16": (-32768, 32767),
    "int32": (-(2**31), 2**31 - 1),
    "int64": (-(2**63), 2**63 - 1),
}


def _is_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and value == value
        and value not in (float("inf"), float("-inf"))
    )


def check_storage_format(value: Any) -> Optional[str]:
    """Why *value* is not a storage format, or ``None`` when it is one.

    A format is ``{file_type, dtype, encoding, scale, range}``: an image file
    holds only the dtypes it can store (PNG ``uint8``/``uint16``, JPEG
    ``uint8``, EXR ``float16``/``float32``); a ``linear`` encoding has a
    positive ``scale``, ``label`` and ``mask`` have ``scale: null`` and an
    integer dtype; ``range`` is ``[min, max]`` within the dtype, or ``null``.
    """
    if not isinstance(value, Mapping):
        return "storage must be an object {file_type, dtype, encoding, scale, range}"
    missing = [name for name in _STORAGE_FIELDS if name not in value]
    unknown = sorted(set(value) - set(_STORAGE_FIELDS))
    if missing or unknown:
        return (
            f"storage needs exactly the fields {list(_STORAGE_FIELDS)} "
            f"(missing {missing}, unknown {unknown})"
        )
    file_type, dtype, encoding = value["file_type"], value["dtype"], value["encoding"]
    if file_type not in STORAGE_FILE_TYPES:
        return f"storage.file_type {file_type!r} is not one of {list(STORAGE_FILE_TYPES)}"
    if dtype not in STORAGE_DTYPES:
        return f"storage.dtype {dtype!r} is not one of {list(STORAGE_DTYPES)}"
    if encoding not in STORAGE_ENCODINGS:
        return f"storage.encoding {encoding!r} is not one of {list(STORAGE_ENCODINGS)}"
    allowed = _IMAGE_DTYPES.get(file_type)
    if allowed is not None and dtype not in allowed:
        return f"a {file_type} file cannot store {dtype}; it stores {list(allowed)}"
    scale = value["scale"]
    if encoding == "linear":
        if not _is_number(scale) or scale <= 0:
            return "storage.scale of a linear encoding must be a positive number"
    else:
        if scale is not None:
            return f"storage.scale of a {encoding} encoding must be null"
        if dtype not in _INTEGER_DTYPES:
            return f"a {encoding} encoding stores an integer dtype, not {dtype}"
    value_range = value["range"]
    if value_range is not None:
        if (
            not isinstance(value_range, list)
            or len(value_range) != 2
            or not all(_is_number(item) for item in value_range)
            or value_range[0] > value_range[1]
        ):
            return "storage.range must be [min, max] with min <= max, or null"
        limits = _INTEGER_LIMITS.get(dtype)
        if limits is not None and (value_range[0] < limits[0] or value_range[1] > limits[1]):
            return f"storage.range {value_range} does not fit {dtype} {list(limits)}"
    elif dtype in ("bool", "uint8", "uint16"):
        return f"storage.range of a {dtype} format is fixed by its encoding; state it"
    return None


def check_validity(value: Any) -> Optional[str]:
    """Why *value* is not a validity rule, or ``None`` when it is one."""
    if value not in VALIDITY_RULES:
        return f"validity {value!r} is not one of {list(VALIDITY_RULES)}"
    return None


def _resolve(key: str) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """``(modality id, modality record)`` of a modality key or canonical id."""
    alias = lookup_alias(key)
    identity = alias["id"] if alias is not None else key
    record = lookup_modality(identity)
    return (identity, record) if record is not None else (None, None)


def storage_format(key: str) -> Optional[dict[str, Any]]:
    """The default storage format of a modality key (or canonical id), or ``None``.

    ``None`` when the key is unknown, or names a modality without a default
    (records such as ``gnss``). The result is detached and names the key and
    the modality id it resolved to.
    """
    identity, record = _resolve(key)
    if record is None or not isinstance(record.get("storage"), Mapping):
        return None
    return {"key": key, "modality_id": identity, **deepcopy(dict(record["storage"]))}


def storage_formats() -> dict[str, dict[str, Any]]:
    """Every modality key of this environment with its default storage format.

    Keyed by the persisted keys (the inventory's aliases, including those of
    installed extensions), sorted; keys without a default are left out. This
    is the ``storage_formats`` section of the ``modality_vocabulary_report``.
    """
    formats = {}
    for key in sorted(inventory()["aliases"]):
        found = storage_format(key)
        if found is not None:
            del found["key"]
            formats[key] = found
    return formats


def validity_rule(key: str) -> str:
    """Which values of a modality key are measurements: ``positive``, ``finite`` or ``any``.

    A modality that states no rule is ``finite``. An unknown key raises
    :class:`ValueError`: without knowing the modality there is no rule to apply.
    """
    identity, record = _resolve(key)
    if record is None:
        raise ValueError(
            f"{key!r} is not a modality key this environment knows, so it has no "
            "validity rule; use a key of the modality inventory (euler-suite report "
            "lists them) or register the modality (euler.modalities)."
        )
    return str(record.get("validity") or DEFAULT_VALIDITY)


def _finite(values: Any) -> Any:
    # NaN is the only value unequal to itself; works for numpy and torch.
    return (values == values) & (values != float("inf")) & (values != float("-inf"))


def valid_mask(key: str, values: Any, *, invalid: Optional[Mapping[str, Any]] = None) -> Any:
    """Which elements of *values* (a modality *key*'s array or tensor) are measurements.

    Applies the key's :func:`validity_rule` elementwise (``positive``: finite
    and above 0; ``finite``; ``any``), then a dataset's declared ``invalid``
    meta (``{"non_finite": bool, "sentinel": number or null}``): a sentinel
    marks the elements equal to it as missing too. Returns a boolean array or
    tensor of the same shape, of the same library as *values*.
    """
    rule = validity_rule(key)
    if rule == "any":
        mask = (values == values) | (values != values)  # all True, also NaN
    else:
        mask = _finite(values)
        if rule == "positive":
            mask = mask & (values > 0)
    if invalid is not None:
        sentinel = invalid.get("sentinel") if isinstance(invalid, Mapping) else None
        if sentinel is not None:
            mask = mask & (values != sentinel)
    return mask


__all__ = [
    "DEFAULT_VALIDITY",
    "STORAGE_DTYPES",
    "STORAGE_ENCODINGS",
    "STORAGE_FILE_TYPES",
    "VALIDITY_RULES",
    "check_storage_format",
    "check_validity",
    "storage_format",
    "storage_formats",
    "valid_mask",
    "validity_rule",
]
