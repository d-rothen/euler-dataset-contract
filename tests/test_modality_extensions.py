"""Modalities contributed by extensions merge into the inventory, atomically."""

from __future__ import annotations

import json
import sys
import types

import pytest
from extension_fakes import FakeDist, FakeEntryPoint, install

from euler_dataset_contract import extensions, modalities
from euler_dataset_contract.extensions import ExtensionError
from euler_dataset_contract.modalities import (
    builtin_inventory,
    inventory,
    lookup_alias,
    lookup_modality,
    reload_inventory,
    resolve_modality,
)

THERMAL = {
    "api_version": "1.0",
    "modalities": {
        "appearance.camera.thermal_intensity": {
            "description": "Long-wave infrared intensity per pixel.",
            "aliases": ["thermal"],
            "semantics": {"value_kind": "scalar_field", "components": 1, "units": "kelvin"},
        }
    },
    "aliases": {"lwir": {"id": "appearance.camera.thermal_intensity"}},
}


@pytest.fixture(autouse=True)
def fresh_inventory(monkeypatch):
    monkeypatch.delenv("EULER_MODALITY_PATH", raising=False)
    monkeypatch.delenv("EULER_EXTENSIONS_STRICT", raising=False)
    reload_inventory()
    yield
    reload_inventory()


def provide(monkeypatch, **definitions):
    module = types.ModuleType("fake_modality_plugin")
    entry_points = []
    for index, (name, definition) in enumerate(definitions.items()):
        setattr(module, name.upper(), definition)
        entry_points.append(
            FakeEntryPoint(
                name,
                f"fake_modality_plugin:{name.upper()}",
                "euler.modalities",
                FakeDist(f"lab-{name}", f"0.{index}.0"),
            )
        )
    monkeypatch.setitem(sys.modules, "fake_modality_plugin", module)
    install(monkeypatch, *entry_points)
    reload_inventory()


def test_without_extensions_the_inventory_is_the_shipped_one(monkeypatch):
    install(monkeypatch)
    reload_inventory()
    merged = inventory()
    assert merged["extensions"] == {"api_version": "1.0", "sources": []}
    merged.pop("extensions")
    assert merged == builtin_inventory()


def test_an_installed_modality_resolves_like_a_builtin(monkeypatch):
    provide(monkeypatch, thermal=THERMAL)
    entry = lookup_modality("appearance.camera.thermal_intensity")
    assert entry["semantics"]["value_kind"] == "scalar_field"
    assert entry["status"] == "provisional"
    assert entry["provider"]["distribution"] == "lab-thermal"
    assert sorted(entry["aliases"]) == ["lwir", "thermal"]

    resolved = resolve_modality("thermal")
    assert resolved.modality_id == "appearance.camera.thermal_intensity"
    assert lookup_alias("lwir")["sources"] == ["extension:thermal"]

    (source,) = inventory()["extensions"]["sources"]
    assert source["status"] == "loaded"
    assert source["modalities"] == ["appearance.camera.thermal_intensity"]
    assert source["aliases"] == ["lwir", "thermal"]


def test_an_extension_can_add_an_alias_to_a_builtin_modality(monkeypatch):
    provide(
        monkeypatch,
        depthlab={"aliases": {"metric_depth_mm": {"id": "geometry.camera.depth", "status": "settled"}}},
    )
    assert resolve_modality("metric_depth_mm").modality_id == "geometry.camera.depth"
    assert "metric_depth_mm" in lookup_modality("geometry.camera.depth")["aliases"]
    # the built-in copy is untouched
    assert "metric_depth_mm" not in builtin_inventory()["modalities"]["geometry.camera.depth"]["aliases"]


@pytest.mark.parametrize(
    "definition, needle",
    [
        ({"modalities": {"appearance.camera.color": {"description": "x"}}}, "built-in modality"),
        ({"aliases": {"rgb": {"id": "appearance.camera.color"}}}, "already defined by the built-in"),
        ({"modalities": {"Thermal": {"description": "x"}}}, "domain.subject.quantity"),
        ({"modalities": {"heat.camera.thermal": {"description": "x"}}}, "unknown domain"),
        ({"modalities": {"appearance.drone.thermal": {"description": "x"}}}, "unknown subject"),
        ({"modalities": {"appearance.camera.thermal": {}}}, "description"),
        (
            {"modalities": {"appearance.camera.thermal": {"description": "x", "semantics": {"value_kind": "heat"}}}},
            "value_kind",
        ),
        ({"modalities": {"appearance.camera.thermal": {"description": "x", "colour": "red"}}}, "unknown fields"),
        ({"aliases": {"x": {"id": "appearance.camera.nothing"}}}, "neither built in"),
        ({"api_version": "2.0", "aliases": {"x": {"id": "appearance.camera.color"}}}, "API 2.0"),
        ({}, "contributes no"),
    ],
)
def test_invalid_definitions_are_rejected_whole_and_explained(monkeypatch, definition, needle):
    bad = dict(definition)
    # a valid modality riding along must not be half-merged
    bad.setdefault("modalities", {})
    good_part = {"appearance.camera.extra_valid": {"description": "Should not appear."}}
    if needle not in {"API 2.0", "contributes no"}:
        bad["modalities"] = {**good_part, **bad["modalities"]}
    else:
        bad = definition
    provide(monkeypatch, broken=bad)
    assert lookup_modality("appearance.camera.extra_valid") is None
    (source,) = inventory()["extensions"]["sources"]
    assert source["status"] == "rejected"
    assert needle in source["error"]


def test_two_extensions_cannot_claim_the_same_alias(monkeypatch):
    other = {
        "modalities": {
            "appearance.camera.thermal_radiance": {
                "description": "Another lab's thermal.",
                "aliases": ["thermal"],
            }
        }
    }
    provide(monkeypatch, alpha=THERMAL, beta=other)
    sources = {s["name"]: s for s in inventory()["extensions"]["sources"]}
    assert sources["alpha"]["status"] == "loaded"
    assert sources["beta"]["status"] == "rejected"
    assert "already claimed" in sources["beta"]["error"]
    assert lookup_modality("appearance.camera.thermal_radiance") is None


def test_definitions_from_the_modality_path(monkeypatch, tmp_path):
    install(monkeypatch)
    path = tmp_path / "thermal.json"
    path.write_text(json.dumps(THERMAL))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    monkeypatch.setenv("EULER_MODALITY_PATH", f"{path}{__import__('os').pathsep}{broken}")
    reload_inventory()
    assert resolve_modality("thermal").modality_id == "appearance.camera.thermal_intensity"
    sources = {s["name"]: s for s in inventory()["extensions"]["sources"]}
    assert sources["thermal"]["kind"] == "path"
    assert sources["thermal"]["status"] == "loaded"
    assert sources["broken"]["status"] == "rejected"


def test_callable_definitions(monkeypatch):
    provide(monkeypatch, lazy=lambda: THERMAL)
    assert resolve_modality("thermal").modality_id == "appearance.camera.thermal_intensity"


def test_a_broken_entry_point_is_reported(monkeypatch):
    install(
        monkeypatch,
        FakeEntryPoint("gone", "not_a_module_xyz:DEFS", "euler.modalities", FakeDist("lab-gone", "1.0")),
    )
    reload_inventory()
    (source,) = inventory()["extensions"]["sources"]
    assert source["status"] == "rejected"
    assert "not_a_module_xyz" in source["error"]
    # lookups keep working
    assert resolve_modality("rgb").modality_id == "appearance.camera.color"


def test_strict_mode_raises_on_rejected_definitions(monkeypatch):
    monkeypatch.setenv("EULER_EXTENSIONS_STRICT", "1")
    provide(monkeypatch, broken={"modalities": {"Bad": {}}})
    with pytest.raises(ExtensionError):
        inventory()


def test_module_level_names_still_exported():
    assert callable(modalities.inventory)
    assert extensions.GROUPS["euler.modalities"].owner == "euler-dataset-contract"
