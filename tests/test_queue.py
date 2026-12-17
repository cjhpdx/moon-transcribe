"""Queue depth must match outstanding worker-eligible transcription work."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.store import Store
from app.worker import process_longform
from test_service import StubEngine, wait_for
from wavutil import wav_bytes


def test_finalized_obsolete_provisional_segments_are_excluded(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    session = store.create_session("Stale provisional", retain_audio=True)
    session_id = session["id"]
    store.accept_segment(session_id, 0, 0, wav_bytes(0.25, frequency=440))
    assert store.segment_record(session_id, 0)["state"] == "stored"
    assert store.queue_depth() == 1

    store.request_finalize(session_id, 0)
    assert store.get_session(session_id)["status"] == "finalizing"
    assert store.queue_depth() == 1
    assert store.claim_longform() == session_id
    process_longform(store, engine, session_id)

    session = store.get_session(session_id)
    assert session["status"] == "finalized"
    assert store.segment_record(session_id, 0)["state"] == "stored"
    assert store.queue_depth() == 0
    with TestClient(create_app(store, engine)) as client:
        assert client.get("/api/status").json()["queue_depth"] == 0
    store.close()


def test_active_recording_pending_chunks_are_counted(tmp_path: Path):
    store = Store(tmp_path)
    session = store.create_session("Live pending")
    session_id = session["id"]
    store.accept_segment(session_id, 0, 0, wav_bytes(0.2, frequency=440))
    store.accept_segment(session_id, 1, 15000, wav_bytes(0.2, frequency=550))
    assert store.queue_depth() == 2
    claimed = store.claim_next()
    assert claimed == (session_id, 0)
    assert store.segment_record(session_id, 0)["state"] == "processing"
    assert store.queue_depth() == 2
    store.release(session_id, 0)
    assert store.queue_depth() == 2
    with TestClient(create_app(store, StubEngine())) as client:
        # Worker will drain the queue; depth should reach zero once processed/finalized.
        def drained():
            return client.get("/api/status").json()["queue_depth"] == 0

        wait_for(drained)
        assert client.get("/api/status").json()["queue_depth"] == 0
    store.close()


def test_pending_longform_finalization_is_counted(tmp_path: Path):
    store = Store(tmp_path)
    session = store.create_session("Awaiting long-form")
    session_id = session["id"]
    store.accept_segment(session_id, 0, 0, wav_bytes(0.2, frequency=440))
    assert store.queue_depth() == 1
    store.request_finalize(session_id, 0)
    assert store.get_session(session_id)["status"] == "finalizing"
    # Provisional rows on finalizing meetings are not claimable; long-form is.
    assert store.queue_depth() == 1
    assert store.claim_next() is None
    assert store.claim_longform() == session_id
    assert store.get_session(session_id)["finalize_state"] == "claimed"
    assert store.queue_depth() == 1
    store.close()


def test_failed_longform_remains_visible_in_queue(tmp_path: Path):
    store = Store(tmp_path)
    session = store.create_session("Retry long-form")
    session_id = session["id"]
    store.accept_segment(session_id, 0, 0, wav_bytes(0.2, frequency=440))
    store.request_finalize(session_id, 0)
    assert store.claim_longform() == session_id
    store.fail_longform(session_id, "RuntimeError")
    session = store.get_session(session_id)
    assert session["status"] == "finalizing"
    assert session["finalize_state"] == "failed"
    assert session["finalize_error"] == "RuntimeError"
    assert store.queue_depth() == 1
    assert store.claim_longform() == session_id
    store.close()


def test_recoverable_active_session_pending_work_is_visible(tmp_path: Path):
    store = Store(tmp_path)
    session = store.create_session("Recoverable")
    session_id = session["id"]
    store.accept_segment(session_id, 0, 0, wav_bytes(0.2, frequency=440))
    store.close()

    recovered = Store(tmp_path)
    assert recovered.get_session(session_id)["status"] == "active"
    assert recovered.segment_record(session_id, 0)["state"] in {"stored", "processing"}
    assert recovered.queue_depth() == 1
    listed = recovered.list_sessions()
    assert any(item["id"] == session_id and item["status"] == "active" for item in listed)
    recovered.close()
