import os
from pathlib import Path
import sys
import tempfile


APP_DIR = Path(__file__).resolve().parents[1]
TEST_LOCAL_APPDATA = Path(tempfile.mkdtemp(prefix="local_assistant-test-localappdata-"))
os.environ["LOCALAPPDATA"] = str(TEST_LOCAL_APPDATA)
# The application intentionally ignores the sandbox's marked LOCALAPPDATA path.
# Point its fallback profile into the same isolated temporary root before import.
os.environ["USERPROFILE"] = str(TEST_LOCAL_APPDATA)
# Seed empty databases at both possible roots so startup never considers the
# project's legacy database for migration, even if one exists locally.
for test_data_root in (TEST_LOCAL_APPDATA, TEST_LOCAL_APPDATA / "AppData" / "Local"):
    test_database = test_data_root / "Local File Assistant" / "local_assistant_chat.db"
    test_database.parent.mkdir(parents=True, exist_ok=True)
    test_database.touch()
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    data_dir = tmp_path / "Local File Assistant"
    data_dir.mkdir()
    monkeypatch.setattr(main, "LOCAL_DATA_DIR", data_dir)
    monkeypatch.setattr(main, "DB_PATH", data_dir / "local_assistant_chat.db")
    monkeypatch.setattr(main, "ATTACHMENTS_DIR", data_dir / "attachments")
    main.init_db()
    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def fake_ollama(monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, content="Local summary of earlier turns."):
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": self.content}}

    def post(url, json=None, **kwargs):
        calls.append({"url": url, "payload": json, "kwargs": kwargs})
        return FakeResponse()

    monkeypatch.setattr(main, "resolve_model", lambda requested=None: "test-local-model")
    monkeypatch.setattr(main.requests, "post", post)
    return calls
