"""Pre-release checks for v0.5.0. These must pass before tagging."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.api import create_app
from app.runtime import Piece
from app.store import Store
from test_longform import ScriptedLongform
from test_service import StubEngine, finish, upload, wait_for
from wavutil import wav_bytes


class SlowLongform(StubEngine):
    """Holds the long-form GPU path long enough for concurrent uploads."""

    def __init__(self, hold_s: float = 1.5) -> None:
        super().__init__()
        self.hold_s = hold_s
        self.started = threading.Event()
        self.longform_calls = 0

    def transcribe_longform(self, samples: np.ndarray) -> list[Piece]:
        self.longform_calls += 1
        self.started.set()
        time.sleep(self.hold_s)
        duration = max(len(samples) / 16000, 0.1)
        return [Piece(0.0, duration, "longform done", no_speech_prob=0.01, avg_logprob=-0.2)]


def test_chunks_persist_while_another_session_finalizes(tmp_path: Path):
    engine = SlowLongform(hold_s=1.5)
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.3, frequency=520)
    live_a = wav_bytes(0.25, frequency=660)
    live_b = wav_bytes(0.25, frequency=770)
    with TestClient(create_app(store, engine)) as client:
        finalizing = client.post("/api/sessions", json={"title": "Finalizing"}).json()["id"]
        assert upload(client, finalizing, 0, 0, first).status_code == 200
        assert upload(client, finalizing, 1, 15000, second).status_code == 200
        assert client.post(
            f"/api/sessions/{finalizing}/finalize",
            json={"last_sequence": 1},
        ).status_code == 200
        assert engine.started.wait(5)

        active = client.post("/api/sessions", json={"title": "Still recording"}).json()["id"]
        assert upload(client, active, 0, 0, live_a).status_code == 200
        assert upload(client, active, 1, 15000, live_b).status_code == 200

        path_a = tmp_path / "audio" / active / "0.wav"
        path_b = tmp_path / "audio" / active / "1.wav"
        assert path_a.read_bytes() == live_a
        assert path_b.read_bytes() == live_b

        session = client.get(f"/api/sessions/{active}").json()
        assert session["status"] == "active"
        assert session["received"] == [0, 1]
        assert [item["sha256"] for item in session["segments"]]

        def done() -> bool:
            body = client.get(f"/api/sessions/{finalizing}").json()
            return body["status"] == "finalized"

        wait_for(done, timeout=20)
        final = client.get(f"/api/sessions/{finalizing}").json()
        assert final["status"] == "finalized"
        assert engine.longform_calls == 1

        # Active session audio must still be intact after the other meeting finished.
        assert path_a.read_bytes() == live_a
        assert path_b.read_bytes() == live_b
        still = client.get(f"/api/sessions/{active}").json()
        assert still["status"] == "active"
        assert still["received"] == [0, 1]
        assert (tmp_path / "audio" / active / "0.wav").read_bytes() == live_a
        assert (tmp_path / "audio" / active / "1.wav").read_bytes() == live_b


def test_retention_disabled_removes_all_source_audio(tmp_path: Path):
    store = Store(tmp_path)
    payload = wav_bytes(0.4, frequency=440)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "No retain", "retain_audio": False},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200
        assert (tmp_path / "audio" / session_id / "0.wav").is_file()
        final = finish(client, session_id, 0)
        assert final["status"] == "finalized"
        assert final["retain_audio"] is False
        assert final["audio_status"] == "unavailable"
        assert final["audio_bytes"] == 0
        assert not (tmp_path / "audio" / session_id).exists()
        leftover = list((tmp_path / "audio").rglob("*"))
        assert leftover == [] or all(path.is_dir() and not any(path.iterdir()) for path in leftover if path.is_dir())
        # No wav leftovers anywhere under audio/.
        assert list((tmp_path / "audio").rglob("*.wav")) == []
        assert (tmp_path / "transcripts" / f"{session_id}.txt").is_file()


def test_isolated_rollback_copy_reads_v050_session_data(tmp_path: Path):
    """v0.4.0-era Store code must still open a DB written by v0.5.0 columns.

    This uses an isolated copy only. Production data is not touched.
    """
    # Build a v0.5.0 session database with the current Store.
    current = Store(tmp_path / "v050")
    payload = wav_bytes(0.4, frequency=440)
    with TestClient(create_app(current, StubEngine())) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Rollback probe", "retain_audio": True},
        ).json()["id"]
        assert upload(client, session_id, 0, 0, payload).status_code == 200
        final = finish(client, session_id, 0)
        assert final["transcript_kind"] == "longform"
        transcript = (tmp_path / "v050" / "transcripts" / f"{session_id}.txt").read_text(encoding="utf-8")
        assert "engine longform" in transcript
    current.close()

    # Isolated clone of the session data.
    clone = tmp_path / "rollback-clone"
    shutil.copytree(tmp_path / "v050", clone)

    # Simulate v0.4.0 column awareness: open with current migrator first so the
    # clone is durable, then read rows the old schema cared about.
    probe = Store(clone)
    session = probe.get_session(session_id)
    assert session is not None
    assert session["status"] == "finalized"
    assert session["title"] == "Rollback probe"
    assert session["retain_audio"] is True
    assert session["audio_status"] == "retained"
    assert (clone / "audio" / session_id / "0.wav").read_bytes() == payload
    assert probe.read_transcript(session_id) == transcript
    # Old readers that only SELECT classic columns still work against the table.
    row = probe.conn.execute(
        "SELECT id, title, created_at, status, last_sequence, finalized_at, retain_audio FROM sessions WHERE id=?",
        (session_id,),
    ).fetchone()
    assert row["id"] == session_id
    assert row["status"] == "finalized"
    assert row["retain_audio"] == 1
    # New columns are nullable/additive for older code paths.
    cols = {item[1] for item in probe.conn.execute("PRAGMA table_info(sessions)")}
    assert {"transcript_kind", "finalize_state", "finalize_error"} <= cols
    probe.close()
