"""Default storage formats and validity rules of the modality vocabulary."""

from __future__ import annotations

import math

import pytest

from euler_dataset_contract import (
    check_storage_format,
    inventory,
    storage_format,
    storage_formats,
    valid_mask,
    validity_rule,
)
from euler_dataset_contract.modalities import builtin_inventory, reload_inventory
from euler_dataset_contract.storage import check_validity

NAN, INF = float("nan"), float("inf")


class Elementwise:
    """A dependency-free stand-in for an array: elementwise comparisons and logic."""

    def __init__(self, values):
        self.values = list(values)

    def _map(self, other, op):
        others = other.values if isinstance(other, Elementwise) else [other] * len(self.values)
        return Elementwise(op(a, b) for a, b in zip(self.values, others))

    def __eq__(self, other):  # type: ignore[override]
        return self._map(other, lambda a, b: a == b)

    def __ne__(self, other):  # type: ignore[override]
        return self._map(other, lambda a, b: a != b)

    def __gt__(self, other):
        return self._map(other, lambda a, b: a > b)

    def __and__(self, other):
        return self._map(other, lambda a, b: bool(a and b))

    def __or__(self, other):
        return self._map(other, lambda a, b: bool(a or b))


@pytest.fixture(autouse=True)
def fresh_inventory(monkeypatch):
    monkeypatch.delenv("EULER_MODALITY_PATH", raising=False)
    reload_inventory()
    yield
    reload_inventory()


def test_every_shipped_storage_format_and_validity_rule_is_valid():
    shipped = builtin_inventory()
    assert set(shipped["vocabularies"]["storage_encoding"]) == {"linear", "label", "mask"}
    assert set(shipped["vocabularies"]["validity"]) == {"positive", "finite", "any"}
    with_storage = []
    for identity, entry in shipped["modalities"].items():
        if "storage" in entry:
            assert check_storage_format(entry["storage"]) is None, identity
            with_storage.append(identity)
        assert check_validity(entry.get("validity", "finite")) is None, identity
    # Records (a navigation state, acquisition times) are not arrays.
    assert set(shipped["modalities"]) - set(with_storage) == {
        "kinematics.platform.state",
        "timing.platform.acquisition",
    }


def test_storage_format_of_a_key_resolves_its_alias():
    assert storage_format("depth") == {
        "key": "depth",
        "modality_id": "geometry.camera.depth",
        "file_type": "npy",
        "dtype": "float32",
        "encoding": "linear",
        "scale": 1.0,
        "range": None,
    }
    rgb = storage_format("rgb")
    assert (rgb["file_type"], rgb["dtype"], rgb["range"]) == ("png", "uint8", [0, 255])
    assert math.isclose(rgb["scale"] * 255, 1.0)
    # Every alias of a modality shares its format; the canonical id works too.
    assert storage_format("rccb")["modality_id"] == "appearance.camera.color"
    assert storage_format("appearance.camera.color")["file_type"] == "png"
    assert storage_format("sky_mask")["encoding"] == "mask"
    assert storage_format("semantic_segmentation")["encoding"] == "label"
    assert storage_format("semantic_segmentation")["file_type"] == "npy"


def test_storage_format_is_none_without_a_default():
    assert storage_format("gnss") is None  # a record, not an array
    assert storage_format("not_a_modality") is None
    assert storage_format("calibration") is None  # a bundle, not a modality


def test_storage_formats_lists_every_key_with_a_default():
    formats = storage_formats()
    assert list(formats) == sorted(formats)
    assert formats["depth"]["modality_id"] == "geometry.camera.depth"
    assert "key" not in formats["depth"]
    assert "gnss" not in formats
    assert set(formats) <= set(inventory()["aliases"])
    formats["depth"]["dtype"] = "changed"
    assert storage_formats()["depth"]["dtype"] == "float32"  # detached


def _format(key, **changes):
    """The shipped format of *key* (without its key and id), with *changes*."""
    found = {k: v for k, v in storage_format(key).items() if k not in ("key", "modality_id")}
    return {**found, **changes}


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ([], "must be an object"),
        ({"file_type": "npy"}, "missing"),
        (_format("depth", unit="m"), "unknown ['unit']"),
        (_format("depth", file_type="tiff"), "file_type 'tiff'"),
        (_format("depth", dtype="complex64"), "dtype 'complex64'"),
        (_format("depth", encoding="log"), "encoding 'log'"),
        (_format("depth", file_type="png"), "a png file cannot store float32"),
        (_format("depth", file_type="jpg", dtype="uint16"), "cannot store uint16"),
        (_format("depth", scale=0), "positive number"),
        (_format("depth", scale=True), "positive number"),
        (_format("sky_mask", scale=1.0), "must be null"),
        (_format("sky_mask", dtype="float32", file_type="npy"), "integer dtype"),
        (_format("depth", range=[2, 1]), "min <= max"),
        (_format("depth", range=[0, NAN]), "min <= max"),
        (_format("rgb", range=[0, 256]), "does not fit uint8"),
        (_format("rgb", range=None), "fixed by its encoding"),
    ],
)
def test_check_storage_format_names_the_problem(value, problem):
    found = check_storage_format(value)
    assert found is not None and problem in found, found


def test_validity_rules_per_key():
    assert validity_rule("depth") == "positive"
    assert validity_rule("disparity") == "positive"
    assert validity_rule("rgb") == "finite"
    assert validity_rule("segmentation") == "any"
    with pytest.raises(ValueError, match="not a modality key"):
        validity_rule("not_a_modality")


def test_valid_mask_without_numpy():
    values = Elementwise([0.0, 1.5, NAN, INF, -2.0, 7.0])
    assert valid_mask("depth", values).values == [False, True, False, False, False, True]
    assert valid_mask("rgb", values).values == [True, True, False, False, True, True]
    assert valid_mask("segmentation", values).values == [True] * 6
    sentinel = {"non_finite": False, "sentinel": 7.0}
    assert valid_mask("depth", values, invalid=sentinel).values == [
        False, True, False, False, False, False,
    ]
    no_sentinel = {"non_finite": True, "sentinel": None}
    assert valid_mask("rgb", values, invalid=no_sentinel).values == valid_mask("rgb", values).values


def test_valid_mask_on_numpy_and_torch():
    np = pytest.importorskip("numpy")
    array = np.array([[0.0, 1.0], [np.nan, 3.0]], dtype=np.float32)
    mask = valid_mask("depth", array)
    assert mask.dtype == bool and mask.shape == array.shape
    assert mask.tolist() == [[False, True], [False, True]]
    assert valid_mask("depth", np.array([0, 5], dtype=np.uint16)).tolist() == [False, True]
    torch = pytest.importorskip("torch")
    tensor = torch.tensor([[0.0, 1.0], [float("nan"), 3.0]])
    mask = valid_mask("depth", tensor)
    assert mask.dtype == torch.bool and mask.tolist() == [[False, True], [False, True]]
    assert valid_mask("segmentation", torch.tensor([float("nan")])).tolist() == [True]


def test_extension_storage_is_validated(monkeypatch, tmp_path):
    import json

    good = {
        "modalities": {
            "appearance.camera.thermal_raw": {
                "description": "Raw 16-bit thermal counts.",
                "aliases": ["thermal_raw"],
                "storage": {
                    "file_type": "png",
                    "dtype": "uint16",
                    "encoding": "linear",
                    "scale": 0.01,
                    "range": [0, 65535],
                },
                "validity": "positive",
            }
        }
    }
    bad = {
        "modalities": {
            "appearance.camera.thermal_bad": {
                "description": "Broken format.",
                "aliases": ["thermal_bad"],
                "storage": {"file_type": "png", "dtype": "float32", "encoding": "linear", "scale": 1, "range": None},
            }
        }
    }
    bad_validity = {
        "modalities": {
            "appearance.camera.thermal_odd": {
                "description": "Odd rule.",
                "aliases": ["thermal_odd"],
                "validity": "nonzero",
            }
        }
    }
    paths = []
    for name, definition in (("good", good), ("bad", bad), ("odd", bad_validity)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(definition))
        paths.append(str(path))
    import os

    monkeypatch.setenv("EULER_MODALITY_PATH", os.pathsep.join(paths))
    reload_inventory()
    assert storage_format("thermal_raw")["scale"] == 0.01
    assert validity_rule("thermal_raw") == "positive"
    assert storage_formats()["thermal_raw"]["dtype"] == "uint16"
    assert storage_format("thermal_bad") is None
    sources = {source["name"]: source for source in inventory()["extensions"]["sources"]}
    assert sources["bad"]["status"] == "rejected"
    assert "a png file cannot store float32" in sources["bad"]["error"]
    assert sources["odd"]["status"] == "rejected"
    assert "validity 'nonzero'" in sources["odd"]["error"]
