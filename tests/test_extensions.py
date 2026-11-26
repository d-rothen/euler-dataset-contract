"""The suite-wide extension protocol (euler_dataset_contract.extensions)."""

from __future__ import annotations

import sys
import types

import pytest
from extension_fakes import FakeDist, FakeEntryPoint, install

from euler_dataset_contract import extensions
from euler_dataset_contract.extensions import (
    ExtensionError,
    extensions_report,
    iter_extensions,
    load_extensions,
)


@pytest.fixture
def plugin_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType("fake_euler_plugin")
    module.VALUE = {"api_version": "1.0", "hello": "world"}
    module.NEWER = {"api_version": "2.0"}
    module.nested = types.SimpleNamespace(attr=42)
    monkeypatch.setitem(sys.modules, "fake_euler_plugin", module)
    return module


def ep(name: str, value: str, group: str = "euler.loaders", dist: str = "lab-pkg", version: str = "1.2.3") -> FakeEntryPoint:
    return FakeEntryPoint(name, value, group, FakeDist(dist, version))


def test_loads_values_with_provenance(monkeypatch, plugin_module):
    install(monkeypatch, ep("mine", "fake_euler_plugin:VALUE"))
    result = load_extensions("euler.loaders")
    assert result.problems == ()
    (item,) = result.loaded
    assert item.value["hello"] == "world"
    assert item.extension.distribution == "lab-pkg"
    assert item.extension.version == "1.2.3"
    assert result.values() == {"mine": plugin_module.VALUE}


def test_dotted_attribute_and_module_targets(monkeypatch, plugin_module):
    install(
        monkeypatch,
        ep("attr", "fake_euler_plugin:nested.attr"),
        ep("module", "fake_euler_plugin"),
    )
    values = load_extensions("euler.loaders").values()
    assert values["attr"] == 42
    assert values["module"] is plugin_module


def test_order_is_deterministic(monkeypatch, plugin_module):
    install(
        monkeypatch,
        ep("zeta", "fake_euler_plugin:VALUE"),
        ep("alpha", "fake_euler_plugin:VALUE"),
    )
    assert [e.name for e in iter_extensions("euler.loaders")] == ["alpha", "zeta"]


def test_identical_duplicate_declarations_are_merged(monkeypatch, plugin_module):
    # An editable install next to a regular one declares the same entry point twice.
    install(
        monkeypatch,
        ep("mine", "fake_euler_plugin:VALUE"),
        ep("mine", "fake_euler_plugin:VALUE"),
    )
    assert len(iter_extensions("euler.loaders")) == 1
    assert len(load_extensions("euler.loaders").loaded) == 1


def test_conflicting_providers_load_neither(monkeypatch, plugin_module):
    install(
        monkeypatch,
        ep("shared", "fake_euler_plugin:VALUE", dist="lab-a"),
        ep("shared", "fake_euler_plugin:NEWER", dist="lab-b"),
    )
    result = load_extensions("euler.loaders")
    assert result.loaded == ()
    (problem,) = result.problems
    assert problem.code == "conflict"
    assert set(problem.distributions) == {"lab-a", "lab-b"}
    assert "none was loaded" in problem.message


def test_import_failure_is_reported_not_raised(monkeypatch, plugin_module):
    install(
        monkeypatch,
        ep("broken", "no_such_module_anywhere:THING"),
        ep("fine", "fake_euler_plugin:VALUE"),
    )
    result = load_extensions("euler.loaders")
    assert list(result.values()) == ["fine"]
    (problem,) = result.problems
    assert problem.code == "load_failed"
    assert "no_such_module_anywhere" in problem.message


def test_strict_mode_raises(monkeypatch, plugin_module):
    install(monkeypatch, ep("broken", "no_such_module_anywhere:THING"))
    with pytest.raises(ExtensionError):
        load_extensions("euler.loaders", strict=True)
    monkeypatch.setenv("EULER_EXTENSIONS_STRICT", "1")
    with pytest.raises(ExtensionError):
        load_extensions("euler.loaders")


def test_major_api_version_mismatch_is_rejected(monkeypatch, plugin_module):
    install(monkeypatch, ep("future", "fake_euler_plugin:NEWER"))
    result = load_extensions("euler.loaders")
    assert result.loaded == ()
    assert result.problems[0].code == "api_version"
    assert "2.0" in result.problems[0].message


def test_validate_can_reject_or_replace(monkeypatch, plugin_module):
    install(
        monkeypatch,
        ep("good", "fake_euler_plugin:VALUE"),
        ep("bad", "fake_euler_plugin:nested.attr"),
    )

    def validate(extension, value):
        if not isinstance(value, dict):
            raise TypeError("expected a mapping")
        return {**value, "validated": True}

    result = load_extensions("euler.loaders", validate=validate)
    assert result.values()["good"]["validated"] is True
    assert result.problems[0].code == "invalid"
    assert result.problems[0].name == "bad"


def test_report_lists_documented_and_undocumented_groups(monkeypatch, plugin_module):
    install(
        monkeypatch,
        ep("mine", "fake_euler_plugin:VALUE"),
        ep("other", "fake_euler_plugin:VALUE", group="euler.custom_lab_group"),
        ep("ignored", "fake_euler_plugin:VALUE", group="pytest11"),
    )
    report = extensions_report()
    assert report["contract"] == {"kind": "euler_extensions_report", "version": "1.0"}
    assert report["groups"]["euler.loaders"]["documented"] is True
    assert report["groups"]["euler.loaders"]["extensions"][0]["distribution"] == "lab-pkg"
    assert report["groups"]["euler.custom_lab_group"]["documented"] is False
    assert "pytest11" not in report["groups"]
    # Every documented group appears, installed or not.
    assert set(extensions.GROUPS) <= set(report["groups"])


def test_provenance_without_entry_point_dist(monkeypatch, plugin_module):
    """Python 3.9: EntryPoint has no ``dist``; provenance comes from distribution metadata."""

    class Py39EntryPoint:
        def __init__(self, name, value, group):
            self.name, self.value, self.group = name, value, group

    class Dist:
        version = "4.5.6"
        metadata = {"Name": "lab-py39"}
        entry_points = [Py39EntryPoint("old", "fake_euler_plugin:VALUE", "euler.loaders")]

    install(monkeypatch, Py39EntryPoint("old", "fake_euler_plugin:VALUE", "euler.loaders"))
    monkeypatch.setattr(extensions.importlib.metadata, "distributions", lambda: [Dist()])
    (extension,) = iter_extensions("euler.loaders")
    assert (extension.distribution, extension.version) == ("lab-py39", "4.5.6")
