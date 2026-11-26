"""Fake installed distributions and entry points for extension tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from euler_dataset_contract import extensions


@dataclass
class FakeDist:
    name: str
    version: str

    @property
    def metadata(self) -> dict[str, str]:
        return {"Name": self.name}


@dataclass
class FakeEntryPoint:
    name: str
    value: str
    group: str
    dist: Any = None


def install(monkeypatch: pytest.MonkeyPatch, *entry_points: FakeEntryPoint) -> None:
    def raw(group: str) -> list[FakeEntryPoint]:
        return [ep for ep in entry_points if ep.group == group]

    monkeypatch.setattr(extensions, "_raw_entry_points", raw)
    monkeypatch.setattr(
        extensions,
        "_raw_entry_point_groups",
        lambda: sorted({ep.group for ep in entry_points}),
    )
