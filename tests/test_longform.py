"""Native long-form finalization replaces the provisional transcript."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.api import create_app
from app.clean import clean_transcript
from app.reconstruct import ReconstructError, reconstruct_session
from app.runtime import Piece
from app.store import Store
from test_service import StubEngine, finish, upload, wait_for
from wavutil import wav_bytes


class ScriptedLongform(StubEngine):
    def __init__(self, pieces: list[Piece] | None = None, *, fail_once: bool = False) -> None:
        super().__init__()
        self.pieces = pieces
        self.fail_once = fail_once
        self.longform_calls = 0
        self.last_samples: np.ndarray | None = None

    def transcribe_longform(self, samples: np.ndarray) -> list[Piece]:
        self.longform_calls += 1
        self.last_samples = np.array(samples, copy=True)
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("forced long-form failure")
        if self.pieces is not None:
            return list(self.pieces)
        return super().transcribe_longform(samples)


def test_exact_audio_reconstruction(tmp_path: Path):
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    session = store.create_session("Rebuild")
    session_id = session["id"]
    store.accept_segment(session_id, 0, 0, first)
    store.accept_segment(session_id, 1, 15000, second)
    rebuilt = reconstruct_session(store, session_id, 1)
    assert rebuilt["duration_ms"] == 650
    assert rebuilt["audio_bytes"] == len(first) + len(second)
    assert [item["sequence"] for item in rebuilt["segments"]] == [0, 1]
    expected = np.concatenate(
        [
            np.frombuffer(first[44:], dtype="<i2").astype(np.float32) / 32768.0,
            np.frombuffer(second[44:], dtype="<i2").astype(np.float32) / 32768.0,
        ]
    )
    assert rebuilt["samples"].shape == expected.shape
    assert np.allclose(rebuilt["samples"], expected, atol=1e-6)
    (tmp_path / "audio" / session_id / "1.wav").write_bytes(second[:-10])
    try:
        reconstruct_session(store, session_id, 1)
        raise AssertionError("expected ReconstructError")
    except ReconstructError:
        pass
    store.close()


def test_successful_longform_finalization(tmp_path: Path):
    pieces = [
        Piece(0.0, 0.4, "hello there", no_speech_prob=0.01, avg_logprob=-0.2),
        Piece(0.5, 0.65, "don't want to waste his time", no_speech_prob=0.01, avg_logprob=-0.2),
    ]
    engine = ScriptedLongform(pieces)
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Final"}).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, 15000, second).status_code == 200
        final = finish(client, session_id, 1)
        assert final["transcript_kind"] == "longform"
        assert final["status"] == "finalized"
        assert [item["text"] for item in final["entries"]] == [
            "hello there",
            "don't want to waste his time",
        ]
        assert "engine longform" in final["transcript"]
        assert engine.longform_calls == 1
        assert engine.last_samples is not None
        assert engine.last_samples.shape[0] == int(0.65 * 16000)
        words = json.loads((tmp_path / "transcripts" / f"{session_id}.words.json").read_text())
        assert words["session_id"] == session_id
        assert isinstance(words["words"], list)
        assert not (tmp_path / "audio" / session_id).exists()


def test_failed_finalization_preserves_provisional_and_retries(tmp_path: Path):
    pieces = [Piece(0.0, 0.4, "recovered speech", no_speech_prob=0.01, avg_logprob=-0.2)]
    engine = ScriptedLongform(pieces, fail_once=True)
    store = Store(tmp_path)
    payload = wav_bytes(0.4, frequency=440)
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Retry"}).json()["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200

        def provisional() -> bool:
            body = client.get(f"/api/sessions/{session_id}").json()
            return bool(body["entries"])

        wait_for(provisional)
        before = client.get(f"/api/sessions/{session_id}").json()
        provisional_text = before["transcript"]
        response = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 0})
        assert response.status_code == 200

        def failed() -> bool:
            body = client.get(f"/api/sessions/{session_id}").json()
            return body["status"] == "finalizing" and body.get("finalize_error") == "RuntimeError"

        wait_for(failed, timeout=5)
        failed_body = client.get(f"/api/sessions/{session_id}").json()
        assert failed_body["entries"]
        assert failed_body["transcript"] == provisional_text
        assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == payload
        assert not (tmp_path / "transcripts" / f"{session_id}.txt").exists()

        final = finish(client, session_id, 0)
        assert final["status"] == "finalized"
        assert "recovered speech" in final["transcript"]
        assert engine.longform_calls >= 2


def test_restart_recovers_claimed_longform(tmp_path: Path):
    payload = wav_bytes(0.4, frequency=440)
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post("/api/sessions", json={"title": "Restart"}).json()["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200
        assert client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 0}).status_code == 200
    with store.lock:
        store.conn.execute(
            "UPDATE sessions SET finalize_state='claimed', finalize_error=NULL WHERE id=?",
            (session_id,),
        )
        store.conn.commit()
    store.close()

    recovered = Store(tmp_path)
    assert recovered.get_session(session_id)["finalize_state"] is None
    with TestClient(create_app(recovered, StubEngine())) as client:
        final = finish(client, session_id, 0)
        assert final["transcript_kind"] == "longform"
        assert (tmp_path / "audio" / session_id / "0.wav").exists() is False


def test_missing_audio_blocks_final_transcript(tmp_path: Path):
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post("/api/sessions", json={"title": "Missing"}).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, 15000, second).status_code == 200
        (tmp_path / "audio" / session_id / "0.wav").unlink()
        rejected = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 1})
        assert rejected.status_code == 409
        assert rejected.json()["detail"]["reason"] == "invalid"
        current = client.get(f"/api/sessions/{session_id}").json()
        assert current["status"] == "active"
        assert not (tmp_path / "transcripts" / f"{session_id}.txt").exists()
        assert (tmp_path / "audio" / session_id / "1.wav").read_bytes() == second


def test_retention_enabled_and_disabled(tmp_path: Path):
    keep = wav_bytes(0.4, frequency=440)
    drop = wav_bytes(0.3, frequency=520)
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine())) as client:
        kept_id = client.post(
            "/api/sessions",
            json={"title": "Keep audio", "retain_audio": True},
        ).json()["id"]
        assert upload(client, kept_id, 0, 0, keep).status_code == 200
        kept = finish(client, kept_id, 0)
        assert kept["audio_status"] == "retained"
        assert (tmp_path / "audio" / kept_id / "0.wav").read_bytes() == keep
        assert kept["transcript_kind"] == "longform"

        dropped_id = client.post("/api/sessions", json={"title": "Drop audio"}).json()["id"]
        assert upload(client, dropped_id, 0, 0, drop).status_code == 200
        dropped = finish(client, dropped_id, 0)
        assert dropped["audio_status"] == "unavailable"
        assert not (tmp_path / "audio" / dropped_id).exists()
        assert (tmp_path / "transcripts" / f"{dropped_id}.txt").is_file()


def test_historical_archive_compatibility(tmp_path: Path):
    session_id = "legacymeeting0002"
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
    text = (
        "Legacy\n\nsession legacymeeting0002\nstarted 2026-12-01T00:00:00+00:00\n\n"
        "[00:00.000 --> 00:01.000] hello\n"
    )
    transcript = tmp_path / "transcripts"
    transcript.mkdir()
    path = transcript / f"{session_id}.txt"
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    store = Store(tmp_path)
    listed = store.list_transcripts()
    assert listed[0]["id"] == session_id
    assert listed[0]["transcript_kind"] is None
    assert store.read_transcript(session_id) == text
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    store.close()


def test_raw_and_clean_exports_for_longform():
    raw = """Meeting

session aaaaaaaaaaaaaaaa
started 2026-12-04T00:00:00+00:00
engine longform

[00:00.000 --> 00:02.000] I really like
[00:01.900 --> 00:04.000] I really like old school websites.
[00:10.000 --> 00:12.000] Tonight?
[00:14.000 --> 00:16.000] Tonight?
"""
    clean = clean_transcript(raw)
    assert "engine longform" not in clean
    assert "session " not in clean
    assert "-->" not in clean
    # Overlap-style lines must not be collapsed for native long-form results.
    assert "I really like I really like old school websites." in clean
    assert clean.count("Tonight?") == 2


def test_genuine_repetition_preserved_for_longform():
    raw = """Meeting

session aaaaaaaaaaaaaaaa
started 2026-12-04T00:00:00+00:00
engine longform

[00:02.300 --> 00:02.620] Tonight?
[00:04.960 --> 00:05.220] Tonight?
[00:31.380 --> 00:31.860] Okay.
[00:32.200 --> 00:32.440] Okay.
"""
    clean = clean_transcript(raw)
    assert clean.count("Tonight?") == 2
    assert clean.count("Okay.") == 2
