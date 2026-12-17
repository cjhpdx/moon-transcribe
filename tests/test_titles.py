"""Default titles and manual rename."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.store import Store
from test_service import StubEngine, finish, upload
from wavutil import wav_bytes


def test_rename_updates_session_and_stored_transcript(tmp_path: Path):
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post("/api/sessions", json={"title": "Note"}).json()["id"]
        assert upload(client, session_id, 0, 0, wav_bytes(0.2, frequency=440)).status_code == 200
        final = finish(client, session_id, 0)
        assert final["title"] == "Note"
        saved = (tmp_path / "transcripts" / f"{session_id}.txt").read_text()
        assert saved.startswith("Note\n")

        renamed = client.patch(f"/api/sessions/{session_id}", json={"title": "Hiring notes"})
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "Hiring notes"
        updated = (tmp_path / "transcripts" / f"{session_id}.txt").read_text()
        assert updated.startswith("Hiring notes\n")
        assert "session " in updated
        listed = client.get("/api/transcripts").json()["transcripts"]
        assert listed[0]["title"] == "Hiring notes"
        downloaded = client.get(f"/api/transcripts/{session_id}.txt").text
        assert downloaded.startswith("Hiring notes\n")

        empty = client.patch(f"/api/sessions/{session_id}", json={"title": " "})
        assert empty.status_code == 400
        missing = client.patch("/api/sessions/missing", json={"title": "Nope"})
        assert missing.status_code == 404
