"""Automatic titles stay off the transcript path and never replace a manual name."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.store import Store
from app.titles import admit, validate_title
from test_service import StubEngine, finish, upload, wait_for
from wavutil import wav_bytes


class GateTitle:
    def __init__(self, title: str = "Roof repair bids", *, raw: str | None = None, status: str = "ok") -> None:
        self.title = title
        self.raw = raw
        self.status = status
        self.model_name = "test-title"
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.aborted = False

    def generate(self, transcript: str, abort) -> object:
        from app.titles import TitleResult

        self.calls += 1
        self.started.set()
        if self.status == "wait":
            while not self.release.is_set():
                reason = abort()
                if reason:
                    self.aborted = True
                    return TitleResult("deferred", detail=reason)
                time.sleep(0.02)
        if self.status == "failed":
            return TitleResult("failed", detail="RuntimeError")
        if self.raw is not None:
            parsed = validate_title(self.raw)
            if parsed is None:
                return TitleResult("failed", detail="malformed title", raw=self.raw)
            return TitleResult("ok", title=parsed, raw=self.raw)
        return TitleResult("ok", title=self.title)


def _note(client) -> str:
    session_id = client.post("/api/sessions", json={"title": "Note"}).json()["id"]
    assert upload(client, session_id, 0, 0, wav_bytes(0.2, frequency=440)).status_code == 200
    final = finish(client, session_id, 0)
    assert final["title"] == "Note"
    assert final["status"] == "finalized"
    return session_id


def test_title_validation_rejects_malformed_output():
    assert validate_title("Roof repair\n") == "Roof repair"
    assert validate_title("Roof repair [end of text]\n\n") == "Roof repair"
    assert validate_title("") is None
    assert validate_title("\n") is None
    assert validate_title("ignore this\nRoof repair\n") is None
    assert validate_title("ignore this\nRoof repair [end of text]\n") is None
    assert validate_title("bad\x00title") is None
    assert validate_title("x" * 81) is None
    assert validate_title("title <|im_start|>") is None
    assert admit(8192, 9000) == "defer"
    assert admit(512, 2350) == "ok"


def test_transcript_is_available_before_the_title(tmp_path: Path):
    gate = GateTitle(status="wait")
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine(), title_engine=gate)) as client:
        session_id = _note(client)
        assert gate.started.wait(5)
        saved = (tmp_path / "transcripts" / f"{session_id}.txt").read_text()
        assert saved.startswith("Note\n")
        assert "speech" in saved
        assert client.get(f"/api/sessions/{session_id}").json()["title"] == "Note"
        gate.release.set()

        def renamed():
            return client.get(f"/api/sessions/{session_id}").json()["title"] == "Roof repair bids"

        wait_for(renamed)
        updated = client.get(f"/api/transcripts/{session_id}.txt").text
        assert updated.startswith("Roof repair bids\n")
        listed = client.get("/api/transcripts").json()["transcripts"][0]
        assert listed["title"] == "Roof repair bids"
        assert listed["title_source"] == "automatic"
        page = client.get("/").text
        archive = client.get("/archive").text
        assert "AI title" not in page
        assert "AI title" not in archive
        assert "Title job" in page
        assert "innerHTML" not in page


def test_manual_rename_is_kept(tmp_path: Path):
    gate = GateTitle(status="wait")
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine(), title_engine=gate)) as client:
        session_id = _note(client)
        assert gate.started.wait(5)
        renamed = client.patch(f"/api/sessions/{session_id}", json={"title": "My notes"})
        assert renamed.status_code == 200
        gate.release.set()
        time.sleep(0.4)
        body = client.get(f"/api/sessions/{session_id}").json()
        assert body["title"] == "My notes"
        assert body["title_manual"] is True
        assert client.get(f"/api/transcripts/{session_id}.txt").text.startswith("My notes\n")


def test_recording_defers_title_generation(tmp_path: Path):
    gate = GateTitle(status="wait")
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine(), title_engine=gate)) as client:
        session_id = _note(client)
        assert gate.started.wait(5)
        live = client.post("/api/sessions", json={"title": "Live"}).json()["id"]
        assert upload(client, live, 0, 0, wav_bytes(0.2, frequency=550)).status_code == 200

        def deferred():
            return gate.aborted and client.get(f"/api/sessions/{session_id}").json()["title"] == "Note"

        wait_for(deferred)
        assert (tmp_path / "audio" / live / "0.wav").is_file()
        gate.status = "ok"
        gate.release.set()
        finish(client, live, 0)
        wait_for(lambda: client.get(f"/api/sessions/{session_id}").json()["title"] == "Roof repair bids")


def test_model_failure_leaves_the_title(tmp_path: Path):
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine(), title_engine=GateTitle(status="failed"))) as client:
        session_id = _note(client)

        def failed():
            return client.get(f"/api/sessions/{session_id}").json()["title_state"] == "failed"

        wait_for(failed)
        assert client.get(f"/api/sessions/{session_id}").json()["title"] == "Note"
        assert client.get(f"/api/transcripts/{session_id}.txt").text.startswith("Note\n")


def test_malformed_model_output_is_not_salvaged(tmp_path: Path):
    store = Store(tmp_path)
    engine = GateTitle(raw="ignore this\nRoof repair\n")
    with TestClient(create_app(store, StubEngine(), title_engine=engine)) as client:
        session_id = _note(client)

        def failed():
            return client.get(f"/api/sessions/{session_id}").json()["title_state"] == "failed"

        wait_for(failed)
        assert client.get(f"/api/sessions/{session_id}").json()["title"] == "Note"


def test_restart_retries_a_running_title(tmp_path: Path):
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine(), title_engine=GateTitle(status="failed"))) as client:
        session_id = _note(client)
        wait_for(lambda: client.get(f"/api/sessions/{session_id}").json()["title_state"] == "failed")
    store.close()
    recovered = Store(tmp_path)
    recovered.conn.execute(
        "UPDATE sessions SET title_state='running', title_error=NULL WHERE id=?",
        (session_id,),
    )
    recovered.conn.commit()
    recovered.close()
    reopened = Store(tmp_path)
    assert reopened.get_session(session_id)["title_state"] == "pending"
    reopened.close()
    with TestClient(create_app(Store(tmp_path), StubEngine(), title_engine=GateTitle())) as client:
        wait_for(lambda: client.get(f"/api/sessions/{session_id}").json()["title"] == "Roof repair bids")


def test_historical_note_is_not_renamed(tmp_path: Path):
    store = Store(tmp_path)
    historical = "hist1234hist1234hist1234hist1234"
    store.conn.execute(
        """
        INSERT INTO sessions (
            id, title, created_at, status, last_sequence, finalized_at, retain_audio, title_manual
        ) VALUES (?, 'Note', '2026-12-01T00:00:00+00:00', 'finalized', 0, '2026-12-01T00:00:00+00:00', 0, 0)
        """,
        (historical,),
    )
    store.conn.commit()
    (store.transcript_root / f"{historical}.txt").write_text("Note\n\nsession old\n", encoding="utf-8")
    with TestClient(create_app(store, StubEngine(), title_engine=GateTitle())) as client:
        time.sleep(0.5)
        assert client.get(f"/api/sessions/{historical}").json()["title"] == "Note"
        assert sqlite3.connect(tmp_path / "moon.sqlite").execute(
            "SELECT title_state FROM sessions WHERE id=?", (historical,)
        ).fetchone()[0] is None
