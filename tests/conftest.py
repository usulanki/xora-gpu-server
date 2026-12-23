"""Every test runs in a temporary folder, with stand-ins for the models."""

import pytest
import stand_ins


def pytest_unconfigure() -> None:
    stand_ins.clear_up()


@pytest.fixture(autouse=True)
def without_models(monkeypatch):
    stand_ins.models(monkeypatch.setattr)
    stand_ins.MISSING.clear()
    # The face tools count as missing, unless a test asks for the painted ones.
    stand_ins.MISSING.update({"aura", "swap"})


@pytest.fixture
def painted_faces(monkeypatch):
    stand_ins.painted_faces(monkeypatch.setattr)
    stand_ins.MISSING.clear()
