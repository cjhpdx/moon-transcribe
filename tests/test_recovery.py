"""The December 8 power-loss finalization defect, reproduced with synthetic audio."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.store import BoundaryError, Store
from app.titles import TitleResult
from test_service import StubEngine, finish, upload, wait_for
from wavutil import wav_bytes


ROOT = Path(__file__).resolve().parents[1]


def duration_ms(payloads: list[bytes]) -> int:
    samples = sum((len(payload) - 44) // 2 for payload in payloads)
    return int(round(samples / 16000 * 1000))


def test_browser_sequence_reconciliation_script():
    script = ROOT / "tests" / "test_sequence.js"
    completed = subprocess.run(
        ["node", str(script)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    assert '<script src="/sequence.js"></script>' in page
    served_name = "sequence.js"
    assert served_name in page
    assert "function recoveryBoundary" in (ROOT / "static" / "sequence.js").read_text(encoding="utf-8")


def test_refused_upload_stays_unacked_in_browser_storage():
    page = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    upload = page.split("async function uploadOne", 1)[1].split("async function uploadPending", 1)[0]
    assert upload.index("if (!response.ok)") < upload.index("row.acked = true")
    assert upload.index("if (!payload.acked)") < upload.index("row.acked = true")
    assert upload.index("row.acked = true") < upload.index("saveChunk(row)")
    stop = page.split("async function stop()", 1)[1].split("document.querySelector", 1)[0]
    reconcile = page.split("async function reconcileOpenSession", 1)[1].split("async function ", 1)[0]
    assert "rows.some((row) => !row.acked)" in stop
    assert "await reconcileOpenSession" in stop
    assert "!boundary.ready" in stop
    assert "recoveryBoundary" in reconcile


def test_page_serves_the_sequence_logic(tmp_path: Path):
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine())) as client:
        page = client.get("/")
        script = client.get("/sequence.js")
    assert page.status_code == 200
    assert script.status_code == 200
    assert script.text == (ROOT / "static" / "sequence.js").read_text(encoding="utf-8")
    assert "recoveryBoundary" in page.text
    store.close()


def test_stale_boundary_keeps_recovered_audio_when_retention_is_off(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    tail = wav_bytes(0.1, frequency=880)
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Discard"}).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, 15000, second).status_code == 200
        assert upload(client, session_id, 2, 30000, tail).status_code == 200
        rejected = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 1})
        assert rejected.status_code == 409
        assert rejected.json()["detail"]["reason"] == "stale"
        assert client.get(f"/api/sessions/{session_id}").json()["status"] == "active"
        assert (tmp_path / "audio" / session_id / "2.wav").read_bytes() == tail
        final = finish(client, session_id, 2)
    assert final["status"] == "finalized"
    assert final["last_sequence"] == 2
    assert final["audio_duration_ms"] == duration_ms([first, second, tail])
    assert final["audio_status"] == "unavailable"
    assert not (tmp_path / "audio" / session_id).exists()
    assert (tmp_path / "transcripts" / f"{session_id}.txt").is_file()
    assert (tmp_path / "transcripts" / f"{session_id}.words.json").stat().st_size > 0
    store.close()


def test_recovered_uploads_finalize_the_complete_duration(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    prefix = [wav_bytes(0.4, frequency=440), wav_bytes(0.25, frequency=660)]
    tail = [wav_bytes(0.1, frequency=880), wav_bytes(0.05, frequency=550)]
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post(
            "/api/sessions",
            json={"title": "Keep", "retain_audio": True},
        ).json()["id"]
        for sequence, payload in enumerate(prefix):
            assert upload(client, session_id, sequence, sequence * 15000, payload).status_code == 200
    with TestClient(create_app(store, engine)) as client:
        assert client.get(f"/api/sessions/{session_id}").json()["next_sequence"] == 2
        assert upload(client, session_id, 1, 15000, prefix[1]).json()["duplicate"] is True
        for offset, payload in enumerate(tail):
            sequence = 2 + offset
            assert upload(client, session_id, sequence, sequence * 15000, payload).status_code == 200
        missing = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 4})
        assert missing.status_code == 409
        assert missing.json()["detail"]["missing"] == [4]
        assert client.get(f"/api/sessions/{session_id}").json()["status"] == "active"
        for sequence, payload in enumerate(prefix + tail):
            assert (tmp_path / "audio" / session_id / f"{sequence}.wav").read_bytes() == payload
        stale = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 1})
        assert stale.status_code == 409
        assert stale.json()["detail"]["reason"] == "stale"
        final = finish(client, session_id, 3)
        late = upload(client, session_id, 4, 60000, wav_bytes(0.05))
        assert late.status_code == 409
        assert not (tmp_path / "audio" / session_id / "4.wav").exists()
    assert final is not None
    assert final["last_sequence"] == 3
    assert final["audio_duration_ms"] == duration_ms(prefix + tail)
    assert final["audio_status"] == "retained"
    for sequence, payload in enumerate(prefix + tail):
        assert (tmp_path / "audio" / session_id / f"{sequence}.wav").read_bytes() == payload
    listed = next(item for item in client_transcripts(store) if item["id"] == session_id)
    assert listed["audio_duration_ms"] == final["audio_duration_ms"]
    store.close()


def client_transcripts(store: Store) -> list[dict]:
    with TestClient(create_app(store, StubEngine())) as client:
        return client.get("/api/transcripts").json()["transcripts"]


def test_missing_intermediate_segment_stays_recoverable(tmp_path: Path):
    store = Store(tmp_path)
    first = wav_bytes(0.4, frequency=440)
    hole = wav_bytes(0.25, frequency=660)
    last = wav_bytes(0.1, frequency=880)
    with TestClient(create_app(store, StubEngine())) as client:
        session_id = client.post("/api/sessions", json={"title": "Gap", "retain_audio": True}).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 2, 30000, last).status_code == 200
        rejected = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 2})
        assert rejected.status_code == 409
        assert rejected.json()["detail"]["missing"] == [1]
        assert client.get(f"/api/sessions/{session_id}").json()["status"] == "active"
        assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == first
        assert (tmp_path / "audio" / session_id / "2.wav").read_bytes() == last
        assert upload(client, session_id, 1, 15000, hole).status_code == 200
        final = finish(client, session_id, 2)
    assert final["last_sequence"] == 2
    assert final["audio_duration_ms"] == duration_ms([first, hole, last])
    assert (tmp_path / "audio" / session_id / "1.wav").read_bytes() == hole
    store.close()


def test_repeated_stop_does_not_shrink_a_claimed_boundary(tmp_path: Path):
    store = Store(tmp_path)
    session_id = store.create_session("Repeat", retain_audio=True)["id"]
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.25, frequency=660)
    store.accept_segment(session_id, 0, 0, first)
    store.accept_segment(session_id, 1, 15000, second)
    started = store.request_finalize(session_id, 1)
    assert started["status"] == "finalizing"
    with store.lock:
        store.conn.execute(
            "UPDATE sessions SET finalize_state='claimed' WHERE id=?",
            (session_id,),
        )
        store.conn.commit()
    again = store.request_finalize(session_id, 1)
    assert again["finalize_state"] == "claimed"
    assert again["last_sequence"] == 1
    try:
        store.request_finalize(session_id, 0)
        raise AssertionError("stale boundary was accepted")
    except BoundaryError as exc:
        assert exc.detail["reason"] == "stale"
        assert exc.detail["highest"] == 1
    current = store.get_session(session_id)
    assert current["status"] == "finalizing"
    assert current["finalize_state"] == "claimed"
    assert current["last_sequence"] == 1
    assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == first
    assert (tmp_path / "audio" / session_id / "1.wav").read_bytes() == second
    try:
        store.accept_segment(session_id, 2, 30000, wav_bytes(0.1))
        raise AssertionError("upload during finalization was stored")
    except PermissionError:
        pass
    assert not (tmp_path / "audio" / session_id / "2.wav").exists()
    store.close()


def test_restart_during_finalization_keeps_audio_and_duration(tmp_path: Path):
    store = Store(tmp_path)
    payload = wav_bytes(0.4, frequency=440)
    tail = wav_bytes(0.1, frequency=880)
    session_id = store.create_session("Restart", retain_audio=True)["id"]
    store.accept_segment(session_id, 0, 0, payload)
    store.accept_segment(session_id, 1, 15000, tail)
    assert store.request_finalize(session_id, 1)["status"] == "finalizing"
    store.close()

    recovered = Store(tmp_path)
    paused = recovered.get_session(session_id)
    assert paused["status"] == "finalizing"
    assert paused["last_sequence"] == 1
    assert (tmp_path / "audio" / session_id / "1.wav").read_bytes() == tail
    with TestClient(create_app(recovered, StubEngine())) as client:
        final = finish(client, session_id, 1)
    assert final["audio_duration_ms"] == duration_ms([payload, tail])
    assert final["audio_status"] == "retained"
    assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == payload
    recovered.close()


class CountingTitle:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, transcript: str, abort) -> TitleResult:
        self.calls += 1
        return TitleResult(status="failed", detail="stopped")


def test_title_waits_for_the_complete_recording(tmp_path: Path):
    store = Store(tmp_path)
    titles = CountingTitle()
    first = wav_bytes(0.4, frequency=440)
    second = wav_bytes(0.1, frequency=880)
    with TestClient(create_app(store, StubEngine(), title_engine=titles)) as client:
        session_id = client.post("/api/sessions", json={"title": "Note"}).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, 15000, second).status_code == 200
        stale = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 0})
        assert stale.status_code == 409
        waiting = client.get(f"/api/sessions/{session_id}").json()
        assert waiting["status"] == "active"
        assert waiting["title"] == "Note"
        assert waiting["title_state"] is None
        assert titles.calls == 0
        assert (tmp_path / "audio" / session_id / "1.wav").read_bytes() == second
        final = finish(client, session_id, 1)
        wait_for(lambda: titles.calls >= 1)
        final = client.get(f"/api/sessions/{session_id}").json()
    assert final["status"] == "finalized"
    assert final["title"] == "Note"
    assert titles.calls >= 1
    assert final["title_state"] == "failed"
    assert final["audio_duration_ms"] == duration_ms([first, second])
    assert not (tmp_path / "audio" / session_id).exists()
    store.close()
