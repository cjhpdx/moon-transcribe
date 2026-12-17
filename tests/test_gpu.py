"""Real CUDA inference. Skipped unless MOON_GPU=1."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from app.runtime import WhisperEngine

pytestmark = pytest.mark.skipif(os.environ.get("MOON_GPU") != "1", reason="Set MOON_GPU=1 to run CUDA tests.")


@pytest.fixture(scope="module")
def engine():
    whisper = WhisperEngine(cache_dir=os.environ.get("MOON_MODEL_CACHE", "/models/hub"))
    whisper.load()
    yield whisper


def test_model_is_ready_on_gpu(engine: WhisperEngine):
    assert engine.ready
    assert engine.gpu_name.strip()
    assert engine.model.model.device == "cuda"
    assert str(engine.model.model.compute_type) == "float16"
    assert engine.memory_after_load_mib - engine.memory_before_mib >= 500


def test_offline_sample_transcript(engine: WhisperEngine):
    from faster_whisper.audio import decode_audio

    sample = Path(os.environ.get("MOON_SAMPLE", "/samples/jfk.flac"))
    pieces = engine.transcribe_pcm(decode_audio(str(sample)), vad=False)
    text = " ".join(piece.text for piece in pieces).lower()
    assert "country" in text
    assert "americans" in text


def test_consecutive_segments_and_silence(engine: WhisperEngine):
    from faster_whisper.audio import decode_audio

    sample = decode_audio(str(Path(os.environ.get("MOON_SAMPLE", "/samples/jfk.flac"))))
    midpoint = len(sample) // 2
    first = engine.transcribe_pcm(sample[:midpoint], vad=False)
    second = engine.transcribe_pcm(sample[midpoint:], vad=False)
    assert first and second
    assert first[-1].end <= (midpoint / 16000) + 1
    silence = engine.transcribe_pcm(np.zeros(16000 * 15, dtype=np.float32), vad=True)
    assert silence == []


def test_native_longform_jfk(engine: WhisperEngine):
    from faster_whisper.audio import decode_audio

    sample = decode_audio(str(Path(os.environ.get("MOON_SAMPLE", "/samples/jfk.flac"))))
    pieces = engine.transcribe_longform(sample)
    assert pieces
    assert any(piece.words for piece in pieces)
    text = " ".join(piece.text for piece in pieces).lower()
    assert "country" in text
    assert "americans" in text


def _pcm_wav(samples: np.ndarray) -> bytes:
    import io
    import wave

    frames = np.clip(samples, -1.0, 1.0)
    payload = (frames * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(payload)
    return buffer.getvalue()


def _words(text: str) -> set[str]:
    return {
        "".join(ch for ch in word.casefold() if ch.isalnum())
        for word in text.split()
        if any(ch.isalnum() for ch in word)
    }


def test_recovered_tail_is_in_native_longform(engine: WhisperEngine, tmp_path: Path):
    """A stale Stop must not delete audio, and the later chunk must be transcribed."""
    from fastapi.testclient import TestClient

    from app.api import create_app
    from app.store import Store
    from faster_whisper.audio import decode_audio
    from test_service import finish, upload

    sample = decode_audio(str(Path(os.environ.get("MOON_SAMPLE", "/samples/jfk.flac"))))
    cut = min(5 * 16000, max(1, len(sample) // 2))
    first_pcm = np.ascontiguousarray(sample[:cut], dtype=np.float32)
    tail_pcm = np.ascontiguousarray(sample[cut:], dtype=np.float32)
    assert len(tail_pcm) > 16000
    first_text = " ".join(piece.text for piece in engine.transcribe_longform(first_pcm))
    full_text = " ".join(
        piece.text for piece in engine.transcribe_longform(np.concatenate([first_pcm, tail_pcm]))
    )
    distinctive = [
        word
        for word in _words(full_text) - _words(first_text)
        if len(word) > 3
    ]
    assert distinctive, full_text
    first = _pcm_wav(first_pcm)
    tail = _pcm_wav(tail_pcm)
    store = Store(tmp_path)
    published: list[str] = []
    original_remove = store._remove_audio_dir

    def remove_after_publish(session_id: str) -> None:
        transcript = tmp_path / "transcripts" / f"{session_id}.txt"
        words = tmp_path / "transcripts" / f"{session_id}.words.json"
        assert transcript.is_file() and transcript.stat().st_size > 0
        assert words.is_file() and words.stat().st_size > 0
        published.append(session_id)
        original_remove(session_id)

    store._remove_audio_dir = remove_after_publish
    with TestClient(create_app(store, engine)) as client:
        session_id = client.post("/api/sessions", json={"title": "Recovered tail"}).json()["id"]
        assert upload(client, session_id, 0, 0, first).status_code == 200
        assert upload(client, session_id, 1, int(cut / 16), tail).status_code == 200
        stale = client.post(f"/api/sessions/{session_id}/finalize", json={"last_sequence": 0})
        assert stale.status_code == 409
        assert stale.json()["detail"]["reason"] == "stale"
        assert (tmp_path / "audio" / session_id / "0.wav").read_bytes() == first
        assert (tmp_path / "audio" / session_id / "1.wav").read_bytes() == tail
        final = finish(client, session_id, 1)
    assert published == [session_id]
    assert final["transcript_kind"] == "longform"
    assert final["audio_status"] == "unavailable"
    assert not (tmp_path / "audio" / session_id).exists()
    transcript = (tmp_path / "transcripts" / f"{session_id}.txt").read_text(encoding="utf-8").casefold()
    assert any(word in transcript for word in distinctive)
    expected_ms = int(round((len(first_pcm) + len(tail_pcm)) / 16000 * 1000))
    assert final["audio_duration_ms"] == expected_ms
    store.close()


def test_rc001_negation_preserved_where_practical(engine: WhisperEngine):
    path = Path(
        os.environ.get(
            "MOON_RC001_PCM",
            "/lab-decoded/Interview Feedback and Hiring Strategy_otter_ai.f32.npy",
        )
    )
    if not path.is_file():
        pytest.skip("RC-001 source PCM is not mounted")
    samples = np.load(path)
    # RC-001 window is 390–410 s; pad a little so VAD and Whisper see context.
    start = int(380 * 16000)
    end = int(420 * 16000)
    window = np.ascontiguousarray(samples[start:end], dtype=np.float32)
    pieces = engine.transcribe_longform(window)
    text = " ".join(piece.text for piece in pieces)
    normalized = " ".join(
        "".join(ch if ch.isalnum() or ch in " '" else " " for ch in text.casefold()).split()
    )
    assert any(
        phrase in normalized
        for phrase in (
            "don't want to waste his time",
            "dont want to waste his time",
            "do not want to waste his time",
        )
    )
