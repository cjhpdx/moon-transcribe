"""Optional source-audio retention. The default remains delete-after-finalize."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.store import Store, local_audio_may_be_removed
from test_service import StubEngine, finish, upload, wait_for
from wavutil import wav_bytes


def test_default_still_deletes_audio_after_finalize(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    payload = wav_bytes(0.4, frequency=440)
    with TestClient(create_app(store, engine)) as client:
        created = client.post("/api/sessions", json={"title": "Discard"}).json()
        assert created["retain_audio"] is False
        session_id = created["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200
        final = finish(client, session_id, 0)
        assert final["audio_status"] == "unavailable"
        assert not (tmp_path / "audio" / session_id).exists()
        saved = (tmp_path / "transcripts" / f"{session_id}.txt").read_text(encoding="utf-8")
        assert saved == final["transcript"]
        messages = " ".join(event["message"] for event in client.get("/api/status").json()["events"])
        assert "temporary audio removed" in messages
        assert "audio retained" not in messages


def test_retention_keeps_original_segments_in_order(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    with TestClient(create_app(store, engine)) as client:
        created = client.post(
            "/api/sessions",
            json={"title": "Keep", "retain_audio": True},
        ).json()
        session_id = created["id"]
        assert upload(client, session_id, 1, 15000, second).status_code == 200
        assert upload(client, session_id, 0, 0, first).status_code == 200

        def done() -> bool:
            body = client.get(f"/api/sessions/{session_id}").json()
            return len(body["entries"]) == 2

        wait_for(done)
        final = finish(client, session_id, 1)
        assert final["audio_status"] == "retained"
        assert final["retain_audio"] is True
        assert [item["sequence"] for item in final["segments"]] == [0, 1]
        assert [item["sequence"] for item in final["segments"]] == list(range(final["last_sequence"] + 1))
        assert [item["start_ms"] for item in final["segments"]] == sorted(
            item["start_ms"] for item in final["segments"]
        )
        assert final["segments"][0]["start_ms"] == 0
        assert final["segments"][1]["start_ms"] == 15000
        assert final["segments"][0]["sample_rate"] == 16000
        assert final["segments"][0]["channels"] == 1
        assert final["segments"][0]["sample_width"] == 2
        assert final["audio_duration_ms"] == 650
        kept_first = tmp_path / "audio" / session_id / "0.wav"
        kept_second = tmp_path / "audio" / session_id / "1.wav"
        assert kept_first.read_bytes() == first
        assert kept_second.read_bytes() == second
        assert (kept_first.stat().st_mode & 0o777) == 0o600
        assert (kept_first.parent.stat().st_mode & 0o777) == 0o700
        listed = client.get("/api/transcripts").json()["transcripts"][0]
        assert listed["audio_status"] == "retained"
        assert listed["audio_bytes"] == len(first) + len(second)
        assert listed["audio_duration_ms"] == 650
        assert listed["retain_audio"] is True
        assert client.get(f"/audio/{session_id}/0.wav").status_code == 404
        assert "path" not in listed
        messages = " ".join(event["message"] for event in client.get("/api/status").json()["events"])
        assert "audio retained" in messages
        assert "speech" not in messages
        assert "Keep" not in messages


def test_policy_and_audio_survive_restart(tmp_path: Path):
    payload = wav_bytes(0.3, frequency=220)
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Interrupted", "retain_audio": True},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200
    store.close()

    recovered = Store(tmp_path)
    paused = recovered.get_session(session_id)
    assert paused["status"] == "active"
    assert paused["retain_audio"] is True
    assert paused["audio_status"] == "pending"
    assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == payload
    with TestClient(create_app(recovered, StubEngine())) as client:
        final = finish(client, session_id, 0)
        assert final["audio_status"] == "retained"
    recovered.close()

    restarted = Store(tmp_path)
    assert restarted.get_session(session_id)["audio_status"] == "retained"
    assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == payload
    assert restarted.read_transcript(session_id)


def test_delete_audio_keeps_the_transcript(tmp_path: Path):
    store = Store(tmp_path)
    payload = wav_bytes(0.4, frequency=440)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Archive", "retain_audio": True},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200
        finish(client, session_id, 0)
        transcript = tmp_path / "transcripts" / f"{session_id}.txt"
        before = transcript.read_bytes()
        stamp = transcript.stat().st_mtime_ns
        active = client.post("/api/sessions", json={"title": "Still going", "retain_audio": True}).json()["id"]
        assert upload(client, active, 0, 0, payload).status_code == 200
        refused = client.delete(f"/api/sessions/{active}/audio")
        assert refused.status_code == 409
        assert (tmp_path / "audio" / active / "0.wav").read_bytes() == payload

        removed = client.delete(f"/api/sessions/{session_id}/audio")
        assert removed.status_code == 200, removed.text
        assert removed.json()["audio_status"] == "unavailable"
        assert removed.json()["audio_duration_ms"] == 400
        assert transcript.read_bytes() == before
        assert transcript.stat().st_mtime_ns == stamp
        assert not (tmp_path / "audio" / session_id).exists()
        listed = client.get("/api/transcripts").json()["transcripts"]
        archived = next(item for item in listed if item["id"] == session_id)
        assert archived["audio_status"] == "unavailable"
        assert archived["retain_audio"] is True
        assert archived["audio_duration_ms"] == 400
        assert client.get(f"/api/transcripts/{session_id}.txt").text == before.decode()
        again = client.delete(f"/api/sessions/{session_id}/audio")
        assert again.status_code == 409
        assert transcript.read_bytes() == before
        messages = " ".join(event["message"] for event in client.get("/api/status").json()["events"])
        assert "retained audio deleted" in messages
        assert "speech" not in messages
        assert "Archive" not in messages


def test_partial_deletion_can_be_retried(tmp_path: Path):
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Partial", "retain_audio": True},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, 15000, second).status_code == 200
        finish(client, session_id, 1)
        transcript = (tmp_path / "transcripts" / f"{session_id}.txt").read_bytes()
        (tmp_path / "audio" / session_id / "0.wav").unlink()
        listed = next(
            item for item in client.get("/api/transcripts").json()["transcripts"] if item["id"] == session_id
        )
        assert listed["audio_status"] == "partial"
        assert listed["audio_bytes"] == len(second)
        assert listed["audio_duration_ms"] == 650
        removed = client.delete(f"/api/sessions/{session_id}/audio")
        assert removed.status_code == 200, removed.text
        assert removed.json()["audio_status"] == "unavailable"
        assert (tmp_path / "transcripts" / f"{session_id}.txt").read_bytes() == transcript
        assert not (tmp_path / "audio" / session_id / "1.wav").exists()
        archived = next(
            item for item in client.get("/api/transcripts").json()["transcripts"] if item["id"] == session_id
        )
        assert archived["audio_status"] == "unavailable"
        assert archived["audio_bytes"] == 0
        assert client.delete(f"/api/sessions/{session_id}/audio").status_code == 409


def test_failed_retention_deletes_nothing(tmp_path: Path):
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Broken", "retain_audio": True},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, 15000, second).status_code == 200

        def done() -> bool:
            return len(client.get(f"/api/sessions/{session_id}").json()["entries"]) == 2

        wait_for(done)
        (tmp_path / "audio" / session_id / "1.wav").unlink()
        response = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 1})
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["reason"] == "invalid"
        current = client.get(f"/api/sessions/{session_id}").json()
        assert current["status"] == "active"
        assert current["finalize_error"] is None
        assert not (tmp_path / "transcripts" / f"{session_id}.txt").exists()
        assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == first
        messages = " ".join(event["message"] for event in client.get("/api/status").json()["events"])
        assert "temporary audio removed" not in messages
        assert "speech" not in messages


def test_failed_deletion_leaves_audio_and_transcript(tmp_path: Path):
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Locked", "retain_audio": True},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, 15000, second).status_code == 200
        finish(client, session_id, 1)
        transcript = (tmp_path / "transcripts" / f"{session_id}.txt").read_bytes()
        broken = tmp_path / "audio" / session_id / "1.wav"
        broken.unlink()
        broken.mkdir()
        failed = client.delete(f"/api/sessions/{session_id}/audio")
        assert failed.status_code == 500
        assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == first
        assert (tmp_path / "transcripts" / f"{session_id}.txt").read_bytes() == transcript
        messages = " ".join(event["message"] for event in client.get("/api/status").json()["events"])
        assert "audio deletion failed" in messages
        assert "retained audio deleted" not in messages


def test_previously_recorded_meeting_stays_available(tmp_path: Path):
    session_id = "legacymeeting0001"
    database = sqlite3.connect(tmp_path / "moon.sqlite")
    database.execute(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            last_sequence INTEGER,
            finalized_at TEXT
        )
        """
    )
    database.execute(
        "INSERT INTO sessions (id, title, created_at, status, last_sequence, finalized_at) VALUES (?, ?, ?, 'finalized', 0, ?)",
        (session_id, "Legacy", "2026-12-01T00:00:00+00:00", "2026-12-01T00:10:00+00:00"),
    )
    database.commit()
    database.close()
    text = "Legacy\n\nsession legacymeeting0001\nstarted 2026-12-01T00:00:00+00:00\n\n[00:00.000 --> 00:01.000] hello\n"
    transcript_dir = tmp_path / "transcripts"
    transcript_dir.mkdir()
    transcript = transcript_dir / f"{session_id}.txt"
    transcript.write_text(text, encoding="utf-8")
    store = Store(tmp_path)
    assert store.read_transcript(session_id) == text
    listed = store.list_transcripts()
    assert listed[0]["id"] == session_id
    assert listed[0]["audio_status"] == "unavailable"
    assert listed[0]["retain_audio"] is False
    assert listed[0]["audio_bytes"] == 0
    assert listed[0]["audio_duration_ms"] is None
    assert transcript.read_text(encoding="utf-8") == text
    store.close()


def test_browser_cleanup_waits_for_a_verified_copy():
    assert local_audio_may_be_removed({"status": "active", "retain_audio": True, "audio_status": "pending"}) is False
    assert local_audio_may_be_removed({"status": "finalizing", "retain_audio": True, "audio_status": "pending"}) is False
    assert local_audio_may_be_removed(
        {"status": "finalized", "retain_audio": True, "audio_status": "unavailable"}
    ) is False
    assert local_audio_may_be_removed(
        {"status": "finalized", "retain_audio": True, "audio_status": "retained"}
    ) is True
    assert local_audio_may_be_removed(
        {"status": "finalized", "retain_audio": False, "audio_status": "unavailable"}
    ) is True
    candidates = [
        Path(__file__).resolve().parents[1] / "static" / "index.html",
        Path("/app/static/index.html"),
    ]
    page = next(path for path in candidates if path.is_file())
    source = page.read_text(encoding="utf-8")
    assert "function localAudioMayBeRemoved(session)" in source
    assert 'if (session.retain_audio) return session.audio_status === "retained";' in source
    assert source.count("deleteSessionLocal(") == 3


def test_diagnostics_report_retention_without_audio_or_speech(tmp_path: Path):
    store = Store(tmp_path)
    payload = wav_bytes(0.4, frequency=440)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Measured", "retain_audio": True},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200
        finish(client, session_id, 0)
        status = client.get("/api/status", params={"session": session_id}).json()
        assert status["retained_bytes"] == len(payload)
        assert status["session"]["retain_audio"] is True
        assert status["session"]["audio_bytes"] == len(payload)
        assert status["session"]["retained_bytes"] == len(payload)
        encoded = str(status)
        assert "speech" not in encoded
        assert "Measured" not in encoded
        assert payload.hex() not in encoded
