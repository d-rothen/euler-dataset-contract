"""The suite report: packages, requirements, extensions, capabilities, findings."""

from __future__ import annotations

import json
import sys
import types
from typing import Any

import pytest
from extension_fakes import FakeDist, FakeEntryPoint, install

from euler_dataset_contract import suite
from euler_dataset_contract.__main__ import main as module_main
from euler_dataset_contract.modalities import reload_inventory
from euler_dataset_contract.suite import (
    parse_requirement,
    render_doctor,
    specifier_satisfied,
    suite_report,
)
from euler_dataset_contract.suite_cli import main as suite_main


class Dist:
    def __init__(self, name: str, version: str, requires: list[str] | None = None, direct_url: dict | None = None):
        self.metadata = {"Name": name}
        self.version = version
        self.requires = requires
        self._direct_url = direct_url

    def read_text(self, filename: str) -> str | None:
        if filename == "direct_url.json" and self._direct_url is not None:
            return json.dumps(self._direct_url)
        return None


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("EULER_MODALITY_PATH", raising=False)
    monkeypatch.delenv("EULER_EXTENSIONS_STRICT", raising=False)
    reload_inventory()
    yield
    reload_inventory()


def environment(monkeypatch, dists: list[Dist], entry_points: list[FakeEntryPoint] = ()) -> None:
    monkeypatch.setattr(suite, "_distributions", lambda: dists)
    installed = {d.metadata["Name"]: d.version for d in dists}
    monkeypatch.setattr(suite, "_installed_version", lambda name: installed.get(name))
    install(monkeypatch, *entry_points)
    reload_inventory()


@pytest.mark.parametrize(
    "version, spec, expected",
    [
        ("2.47.0", ">=2.36", True),
        ("2.15.0", ">=2.36", False),
        ("0.22.0", ">=0.21.0,<1", True),
        ("1.0.0", ">=0.21.0,<1", False),
        ("3.3.0", "==3.*", True),
        ("4.0.0", "==3.*", False),
        ("2.2.1", "~=2.2", True),
        ("3.0", "~=2.2", False),
        ("0.1.1", "!=0.1.1", False),
        ("0.1.1.dev3", ">=0.1", True),
        ("abc", ">=1", None),
        ("1.0", "@ git+https://x", None),
    ],
)
def test_specifiers(version, spec, expected):
    assert specifier_satisfied(version, spec) is expected


def test_parse_requirement():
    assert parse_requirement('euler_train>=2.11; extra == "logging"') == {
        "name": "euler-train",
        "specifier": ">=2.11",
        "marker": 'extra == "logging"',
        "extra": "logging",
    }
    assert parse_requirement("ds-crawler[progress] >=2.19.0")["specifier"] == ">=2.19.0"


def test_mismatched_versions_become_explained_errors(monkeypatch):
    environment(
        monkeypatch,
        [
            Dist("euler-eval", "3.3.0", ["euler-loading>=2.36", "euler-connector>=0.1", 'euler-train>=2.11; extra == "logging"', "numpy"]),
            Dist("euler-loading", "2.15.0", ["ds-crawler>=2.14.0"], {"url": "file:///src/euler-loading", "dir_info": {"editable": True}}),
            Dist("ds-crawler", "2.19.0"),
            Dist("numpy", "2.0.0"),
        ],
    )
    report = suite_report(include_capabilities=False)
    assert report["contract"] == {"kind": "euler_suite_report", "version": "1.0"}
    assert set(report["packages"]) == {"euler-eval", "euler-loading", "ds-crawler"}
    assert report["packages"]["euler-loading"]["source"]["editable"] is True
    codes = {(f["code"], f["subject"]) for f in report["findings"]}
    assert ("requirement.unsatisfied", "euler-eval") in codes  # loading too old
    assert ("requirement.missing", "euler-eval") in codes  # connector absent
    # the optional euler-train extra is not demanded
    assert not any("euler-train" in f["message"] for f in report["findings"])
    unsatisfied = next(f for f in report["findings"] if f["code"] == "requirement.unsatisfied")
    assert "2.15.0 is installed" in unsatisfied["message"]
    assert unsatisfied["hint"] == 'pip install -U "euler-loading>=2.36"'
    assert report["summary"]["healthy"] is False
    assert report["summary"]["findings"]["error"] == 2


def test_missing_third_party_dependencies_are_named(monkeypatch):
    environment(
        monkeypatch,
        [Dist("euler-eval", "3.4.0", ["scipy>=1.10", "numpy>=2", 'lpips; extra == "metrics"', 'torch; python_version > "3.8"'])],
    )
    versions = {"numpy": "1.26.4"}
    monkeypatch.setattr(suite, "_installed_version", lambda name: versions.get(name))
    report = suite_report(include_capabilities=False)
    findings = {(f["code"], f["message"].split(" needs ")[1].split(",")[0]): f for f in report["findings"]}
    assert findings[("dependency.missing", "scipy>=1.10")]["severity"] == "error"
    assert findings[("dependency.missing", "scipy>=1.10")]["hint"] == 'pip install "scipy>=1.10"'
    assert findings[("dependency.unsatisfied", "numpy>=2")]["severity"] == "warning"
    # optional extras and environment markers are not demanded
    assert not any("lpips" in f["message"] or "torch" in f["message"] for f in report["findings"])
    external = report["packages"]["euler-eval"]["external_requires"]
    assert {r["name"]: r["installed"] for r in external}["numpy"] == "1.26.4"


def test_capabilities_are_collected_and_failures_isolated(monkeypatch):
    module = types.ModuleType("fake_caps")
    module.good = lambda: {"contract": {"kind": "loader_capability_report", "version": "1.0"}, "loaders": {}}
    module.no_envelope = lambda: {"loaders": {}}

    def boom() -> dict[str, Any]:
        raise ImportError("torch is not installed")

    module.boom = boom
    monkeypatch.setitem(sys.modules, "fake_caps", module)
    environment(
        monkeypatch,
        [Dist("euler-loading", "2.48.0"), Dist("euler-eval", "3.4.0"), Dist("euler-train", "2.17.0"), Dist("euler-preprocess", "3.25.0")],
        [
            FakeEntryPoint("euler-loading", "fake_caps:good", "euler.capabilities", FakeDist("euler-loading", "2.48.0")),
            FakeEntryPoint("euler-eval", "fake_caps:boom", "euler.capabilities", FakeDist("euler-eval", "3.4.0")),
            FakeEntryPoint("euler-train", "fake_caps:no_envelope", "euler.capabilities", FakeDist("euler-train", "2.17.0")),
        ],
    )
    report = suite_report()
    caps = report["capabilities"]
    assert caps["euler-loading"]["status"] == "ok"
    assert caps["euler-loading"]["report"]["contract"]["kind"] == "loader_capability_report"
    assert caps["euler-eval"]["status"] == "error"
    assert "torch is not installed" in caps["euler-eval"]["error"]
    assert caps["euler-train"]["status"] == "invalid"
    codes = {(f["code"], f["subject"]) for f in report["findings"]}
    assert ("capability.failed", "euler-eval") in codes
    assert ("capability.invalid", "euler-train") in codes
    assert ("package.undescribed", "euler-preprocess") in codes
    # warnings and infos do not make the environment unhealthy
    assert report["summary"]["healthy"] is True
    assert report["extensions"]["euler.capabilities"][0]["name"] == "euler-eval"


def test_problems_inside_capability_reports_become_findings(monkeypatch):
    module = types.ModuleType("fake_caps_problems")
    module.loading = lambda: {
        "contract": {"kind": "loader_capability_report", "version": "1.1"},
        "problems": [
            {"group": "euler.loaders", "name": "shift", "code": "shadows_builtin", "message": "lab-x tries to replace the built-in loader 'shift'."},
            {"group": "euler.loaders", "name": "mine", "code": "load_failed", "message": "Could not import my_lab.loaders."},
            "garbage",
        ],
    }
    monkeypatch.setitem(sys.modules, "fake_caps_problems", module)
    environment(
        monkeypatch,
        [Dist("euler-loading", "2.48.0")],
        [FakeEntryPoint("euler-loading", "fake_caps_problems:loading", "euler.capabilities", FakeDist("euler-loading", "2.48.0"))],
    )
    report = suite_report()
    by_code = {f["code"]: f for f in report["findings"]}
    assert by_code["extension.shadows_builtin"]["severity"] == "error"
    assert by_code["extension.shadows_builtin"]["subject"] == "shift"
    assert by_code["extension.load_failed"]["severity"] == "warning"
    assert report["summary"]["healthy"] is False


def test_third_party_providers_are_listed_as_packages(monkeypatch):
    module = types.ModuleType("lab_defs")
    module.DEFS = {"aliases": {"broken_alias": {"id": "nowhere.camera.x"}}}
    monkeypatch.setitem(sys.modules, "lab_defs", module)
    environment(
        monkeypatch,
        [Dist("my-lab-modalities", "0.1.0"), Dist("unrelated", "1.0")],
        [FakeEntryPoint("my_lab", "lab_defs:DEFS", "euler.modalities", FakeDist("my-lab-modalities", "0.1.0"))],
    )
    report = suite_report(include_capabilities=False)
    assert report["packages"]["my-lab-modalities"]["provides_groups"] == ["euler.modalities"]
    assert report["packages"]["my-lab-modalities"]["suite"] is False
    assert "unrelated" not in report["packages"]
    rejected = [f for f in report["findings"] if f["code"] == "modality_extension.rejected"]
    assert rejected and rejected[0]["severity"] == "error"


def test_doctor_text_and_exit_code(monkeypatch, capsys):
    environment(monkeypatch, [Dist("euler-eval", "3.3.0", ["euler-loading>=2.36"])])
    assert suite_main(["doctor", "--no-capabilities"]) == 1
    out = capsys.readouterr().out
    assert "needs euler-loading>=2.36, which is not installed" in out
    assert 'fix: pip install "euler-loading>=2.36"' in out
    assert "Not healthy" in out

    environment(monkeypatch, [Dist("euler-dataset-contract", "0.23.0")])
    assert module_main(["doctor", "--no-capabilities"]) == 0
    assert "No problems found." in capsys.readouterr().out


def test_report_cli_is_json(monkeypatch, capsys):
    environment(monkeypatch, [Dist("euler-dataset-contract", "0.23.0")])
    assert module_main(["suite", "--no-capabilities"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["contract"]["kind"] == "euler_suite_report"
    assert payload["python"]["version"]
    assert {g["group"] for g in payload["extension_groups"]} >= {"euler.modalities", "euler.loaders"}


def test_extensions_cli(monkeypatch, capsys):
    environment(monkeypatch, [], [FakeEntryPoint("thermal", "x:Y", "euler.modalities", FakeDist("lab", "1"))])
    assert suite_main(["extensions"]) == 0
    out = capsys.readouterr().out
    assert "euler.modalities" in out and "thermal = x:Y" in out
    assert "(nothing installed)" in out


def test_contract_capability_report_has_envelope():
    report = suite.capability_report()
    assert report["contract"]["kind"] == "modality_vocabulary_report"
    assert report["extension_api"]["suite_report"]["kind"] == "euler_suite_report"


def test_render_doctor_handles_empty_environment():
    text = render_doctor({"python": {}, "packages": {}, "findings": [], "summary": {"healthy": True}})
    assert "No Euler packages" in text
