"""API tests with a stub model. GPU inference is covered in test_gpu.py."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.api import create_app
from app.runtime import Piece
from app.store import Store
from wavutil import wav_bytes


class StubEngine:
    def __init__(self) -> None:
        self.ready = True
        self.error = ""
        self.model_name = "stub"
        self.gpu_name = "stub"
        self.calls = 0

    def transcribe_pcm(self, samples: np.ndarray, *, vad: bool) -> list[Piece]:
        self.calls += 1
        duration = len(samples) / 16000
        if float(np.max(np.abs(samples))) < 1e-4:
            return [Piece(0.0, max(duration, 0.1), "hallucinated thanks", no_speech_prob=0.99)]
        return [Piece(0.0, duration, f"speech {self.calls}", no_speech_prob=0.01, avg_logprob=-0.2)]

    def transcribe_longform(self, samples: np.ndarray) -> list[Piece]:
        self.calls += 1
        duration = len(samples) / 16000
        if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-4:
            return []
        return [
            Piece(
                0.0,
                max(duration, 0.1),
                f"speech {self.calls}",
                no_speech_prob=0.01,
                avg_logprob=-0.2,
            )
        ]


def wait_for(predicate, timeout: float = 20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def upload(client: TestClient, session_id: str, sequence: int, start_ms: int, payload: bytes):
    return client.post(
        f"/api/sessions/{session_id}/segments",
        data={"sequence": str(sequence), "start_ms": str(start_ms)},
        files={"file": ("segment.wav", payload, "audio/wav")},
    )


def finish(client: TestClient, session_id: str, last_sequence: int) -> dict:
    response = client.post(
        f"/api/sessions/{session_id}/finalize",
        json={"last_sequence": last_sequence},
    )
    assert response.status_code == 200, response.text
    session = response.json()
    deadline = time.time() + 180
    while session["status"] != "finalized" and time.time() < deadline:
        time.sleep(0.05)
        session = client.get(f"/api/sessions/{session_id}").json()
    assert session["status"] == "finalized", session
    return session


def test_health_and_blocks_session_until_ready(tmp_path: Path):
    engine = StubEngine()
    engine.ready = False
    engine.error = "loading"
    store = Store(tmp_path)
    with TestClient(create_app(store, engine)) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/ready").status_code == 503
        assert client.post("/api/sessions", json={"title": "Standup"}).status_code == 503
        status = client.get("/api/status").json()
        assert status["ready"] is False
        assert status["device"] == "cuda"
        assert status["compute_type"] == "float16"


def test_segments_order_duplicates_and_cleanup(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    tone = wav_bytes(0.4, frequency=440)
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Planning"}).json()["id"]
        later = upload(client, session_id, 1, 15000, tone)
        assert later.status_code == 200
        assert later.json()["acked"] is True
        early = upload(client, session_id, 0, 0, tone)
        assert early.status_code == 200
        again = upload(client, session_id, 0, 0, tone)
        assert again.json()["duplicate"] is True
        different = upload(client, session_id, 0, 0, wav_bytes(0.4, frequency=880))
        assert different.status_code == 409

        def ordered() -> bool:
            body = client.get(f"/api/sessions/{session_id}").json()
            return [item["sequence"] for item in body["entries"]] == [0, 1]

        wait_for(ordered)
        body = client.get(f"/api/sessions/{session_id}").json()
        assert body["entries"][0]["start_ms"] == 0
        assert body["entries"][1]["start_ms"] >= 15000
        assert "hallucinated" not in body["transcript"]

        missing = client.post(
            f"/api/sessions/{session_id}/finalize",
            json={"last_sequence": 2},
        )
        assert missing.status_code == 409
        assert missing.json()["detail"]["missing"] == [2]
        assert (tmp_path / "audio" / session_id).is_dir()

        final = finish(client, session_id, 1)
        assert "speech" in final["transcript"]
        assert not (tmp_path / "audio" / session_id).exists()
        saved = (tmp_path / "transcripts" / f"{session_id}.txt").read_text()
        assert saved == final["transcript"]
        downloaded = client.get(f"/api/transcripts/{session_id}.txt")
        assert downloaded.status_code == 200
        assert downloaded.text == saved
        listed = client.get("/api/transcripts").json()["transcripts"]
        assert listed[0]["id"] == session_id


def test_silence_final_partial_and_restart(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    engine.ready = False
    silent = wav_bytes(0.3, frequency=0)
    partial = wav_bytes(0.2, frequency=660)
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Notes"}).status_code
        assert session_id == 503
    engine.ready = True
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Notes"}).json()["id"]
        assert upload(client, session_id, 1, 4000, partial).status_code == 200
        assert upload(client, session_id, 0, 0, silent).status_code == 200
    store.close()

    recovered = Store(tmp_path)
    assert recovered.segment_record(session_id, 0)["state"] in {"stored", "processing", "done"}
    engine = StubEngine()
    with TestClient(create_app(recovered, engine)) as client:
        final = finish(client, session_id, 1)
        assert "hallucinated" not in final["transcript"]
        assert "speech" in final["transcript"]
        assert final["transcript_kind"] == "longform"
        assert "engine longform" in final["transcript"]
        assert not (tmp_path / "audio" / session_id).exists()
        assert (tmp_path / "transcripts" / f"{session_id}.txt").is_file()
        assert (tmp_path / "transcripts" / f"{session_id}.words.json").is_file()


def test_simulated_hour(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    payload = wav_bytes(0.2, frequency=220)
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Hour"}).json()["id"]
        count = 240
        for sequence in range(count - 1, -1, -1):
            response = upload(client, session_id, sequence, sequence * 15000, payload)
            assert response.status_code == 200, response.text
        final = finish(client, session_id, count - 1)
        assert final["transcript_kind"] == "longform"
        assert final["entries"]
        assert final["entries"][0]["start_ms"] == 0
        assert final["audio_duration_ms"] == count * 200
        assert "speech" in final["transcript"]
        assert not (tmp_path / "audio" / session_id).exists()
        assert (tmp_path / "transcripts" / f"{session_id}.txt").is_file()


def test_status_reports_measured_diagnostics(tmp_path: Path):
    engine = StubEngine()
    store = Store(tmp_path)
    with TestClient(create_app(store, engine)) as client:
        status = client.get("/api/status").json()
        assert status["version"] == "0.6.0"
        assert status["hostname"]
        assert status["uptime_s"] >= 0
        assert "faster-whisper" in status["engine"]
        assert "CTranslate2" in status["engine"]
        assert status["engine"] != "none"
        assert status["disk_free_bytes"] > 0
        assert status["disk_total_bytes"] >= status["disk_free_bytes"]
        assert status["session"] is None
        assert "gpu_temperature_c" in status
        assert "gpu_utilization_pct" in status
        created = client.post("/api/sessions", json={"title": "Standup"}).json()
        response = upload(client, created["id"], 0, 0, wav_bytes(1.0, frequency=440))
        assert response.status_code == 200, response.text

        def processed():
            body = client.get("/api/status", params={"session": created["id"]}).json()
            return body["session"]["processed"] == 1

        wait_for(processed)
        body = client.get("/api/status", params={"session": created["id"], "since": 0}).json()
        assert body["session"]["uploaded"] == 1
        assert body["session"]["duration_ms"] == 1000
        assert body["session"]["audio_bytes"] > 0
        assert body["session"]["last_inference_ms"] >= 0
        assert body["session"]["average_inference_ms"] >= 0
        assert body["session"]["failed"] == 0
        encoded = str(body)
        assert "speech" not in encoded
        assert "Standup" not in encoded
        finish(client, created["id"], 0)
        after = client.get("/api/status", params={"session": created["id"]}).json()
        assert after["session"]["audio_bytes"] == 0
        messages = " ".join(event["message"] for event in after["events"])
        assert "processed in" in messages
        assert "finalized" in messages
        assert "temporary audio removed" in messages
        assert "speech" not in messages


def test_processing_failure_is_counted(tmp_path: Path):
    class Boom:
        def __init__(self) -> None:
            self.ready = True
            self.error = ""
            self.model_name = "stub"
            self.gpu_name = "stub"

        def transcribe_pcm(self, samples, *, vad: bool):
            raise RuntimeError("decode failed")

        def transcribe_longform(self, samples):
            raise RuntimeError("decode failed")

    store = Store(tmp_path)
    with TestClient(create_app(store, Boom())) as client:
        created = client.post("/api/sessions", json={"title": "Boom"}).json()
        assert upload(client, created["id"], 0, 0, wav_bytes(0.2)).status_code == 200

        def failed():
            body = client.get("/api/status", params={"session": created["id"]}).json()
            return body["session"]["failed"] >= 1

        wait_for(failed, timeout=5)
        body = client.get("/api/status", params={"session": created["id"]}).json()
        messages = " ".join(event["message"] for event in body["events"])
        assert "processing failed (RuntimeError)" in messages
        assert "decode failed" not in messages
