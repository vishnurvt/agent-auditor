import pytest

from app.runner import load_policies, load_scenarios


@pytest.fixture(scope="session")
def policies():
    return load_policies()


@pytest.fixture(scope="session")
def scenarios():
    return {s["id"]: s for s in load_scenarios()}


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    monkeypatch.setenv("AUDITOR_DB_PATH", str(path))
    return path
