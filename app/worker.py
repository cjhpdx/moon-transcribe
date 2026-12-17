"""Single worker. Live chunks and long-form finalization share the GPU lock."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from faster_whisper.audio import decode_audio

from app.pipeline import place_pieces, with_overlap
from app.reconstruct import ReconstructError, reconstruct_session
from app.store import StaleBoundary, Store


def process_one(store: Store, engine, session_id: str, sequence: int) -> None:
    record = store.segment_record(session_id, sequence)
    if record is None:
        return
    current = decode_audio(record["path"])
    previous = None
    if sequence > 0:
        prior = store.segment_record(session_id, sequence - 1)
        if prior is not None and Path(prior["path"]).is_file():
            previous = decode_audio(prior["path"])
    audio, overlap_s = with_overlap(current, previous)
    pieces = engine.transcribe_pcm(audio, vad=True)
    placed = place_pieces(pieces, overlap_s, record["start_ms"] / 1000)
    store.replace_entries(session_id, sequence, placed)


def process_longform(store: Store, engine, session_id: str) -> None:
    session = store.get_session(session_id)
    if session is None or session["status"] != "finalizing":
        return
    last_sequence = session["last_sequence"]
    if last_sequence is None:
        store.fail_longform(session_id, "ValueError")
        raise ValueError("last_sequence is missing")
    rebuilt = reconstruct_session(store, session_id, last_sequence)
    pieces = engine.transcribe_longform(rebuilt["samples"])
    entries: list[tuple[int, int, str]] = []
    words: list[dict] = []
    for piece in pieces:
        text = (piece.text or "").strip()
        if not text:
            continue
        start_ms = int(round(piece.start * 1000))
        end_ms = int(round(piece.end * 1000))
        if end_ms <= start_ms:
            continue
        entries.append((start_ms, end_ms, text))
        for word in piece.words:
            token = (word.word or "").strip()
            if not token:
                continue
            words.append(
                {
                    "start_ms": int(round(word.start * 1000)),
                    "end_ms": int(round(word.end * 1000)),
                    "word": token,
                    "probability": float(word.probability),
                }
            )
    store.complete_longform(
        session_id,
        entries,
        words,
        duration_ms=rebuilt["duration_ms"],
        audio_bytes=rebuilt["audio_bytes"],
    )


def worker_loop(store: Store, engine, stop: threading.Event, diagnostics=None, title_engine=None) -> None:
    while not stop.is_set():
        if not getattr(engine, "ready", False):
            if stop.wait(0.2):
                break
            continue

        longform_id = store.claim_longform()
        if longform_id is not None:
            started = time.perf_counter()
            if diagnostics is not None:
                diagnostics.event(f"session {longform_id} long-form finalization started")
            try:
                process_longform(store, engine, longform_id)
            except StaleBoundary:
                if diagnostics is not None:
                    diagnostics.event(
                        f"session {longform_id} long-form finalization stopped because stored audio continued past the requested sequence"
                    )
                continue
            except ReconstructError as exc:
                store.fail_longform(longform_id, type(exc).__name__)
                if diagnostics is not None:
                    diagnostics.event(f"session {longform_id} long-form finalization failed ({type(exc).__name__})")
                print(f"long-form {longform_id} failed: {exc}", flush=True)
                time.sleep(1)
                continue
            except Exception as exc:
                store.fail_longform(longform_id, type(exc).__name__)
                if diagnostics is not None:
                    diagnostics.event(f"session {longform_id} long-form finalization failed ({type(exc).__name__})")
                print(f"long-form {longform_id} failed: {exc}", flush=True)
                time.sleep(1)
                continue
            if diagnostics is not None:
                elapsed_ms = (time.perf_counter() - started) * 1000
                diagnostics.event(f"session {longform_id} long-form finalization finished in {elapsed_ms:.0f} ms")
                session = store.get_session(longform_id)
                if session is not None and session["status"] == "finalized":
                    diagnostics.note_finalized(
                        longform_id,
                        True,
                        retained=bool(session["retain_audio"]) and session["audio_status"] == "retained",
                    )
            continue

        job = store.claim_next()
        if job is not None:
            session_id, sequence = job
            started = time.perf_counter()
            try:
                process_one(store, engine, session_id, sequence)
            except Exception as exc:
                store.release(session_id, sequence)
                if diagnostics is not None:
                    diagnostics.failed(session_id, sequence, type(exc).__name__)
                print(f"segment {session_id} #{sequence} failed: {exc}", flush=True)
                time.sleep(1)
                continue
            if diagnostics is not None:
                diagnostics.processed(session_id, sequence, (time.perf_counter() - started) * 1000)
            continue

        if title_engine is not None and _process_title(store, engine, title_engine, diagnostics):
            continue
        if stop.wait(0.2):
            break


def _process_title(store: Store, engine, title_engine, diagnostics) -> bool:
    if store.transcription_busy():
        return False
    session_id = store.claim_title()
    if session_id is None:
        return False
    model = getattr(title_engine, "model_name", "")
    if diagnostics is not None:
        diagnostics.note_title("running", session_id, model=model)
    session = store.get_session(session_id)
    transcript = " ".join(entry["text"] for entry in (session or {}).get("entries") or [])

    def abort() -> str | None:
        if store.transcription_busy():
            return "recording or transcription is active"
        return None

    try:
        lock = getattr(engine, "lock", None)
        if lock is None:
            result = title_engine.generate(transcript, abort)
        else:
            with lock:
                result = title_engine.generate(transcript, abort)
    except Exception as exc:
        store.finish_title(session_id, "failed", type(exc).__name__)
        if diagnostics is not None:
            diagnostics.note_title("failed", session_id, type(exc).__name__, model)
        return True
    if result.status == "ok" and store.apply_automatic_title(session_id, result.title):
        if diagnostics is not None:
            diagnostics.note_title("done", session_id, "applied", model)
        return True
    if result.status == "deferred":
        store.release_title(session_id)
        if diagnostics is not None:
            diagnostics.note_title("deferred", session_id, result.detail, model)
        return True
    if result.status == "skip":
        store.finish_title(session_id, "skipped", result.detail or "skipped")
        if diagnostics is not None:
            diagnostics.note_title("skipped", session_id, result.detail, model)
        return True
    if result.status == "failed":
        store.finish_title(session_id, "failed", result.detail or "failed")
        if diagnostics is not None:
            diagnostics.note_title("failed", session_id, result.detail, model)
        return True
    store.abandon_title(session_id)
    if diagnostics is not None:
        diagnostics.note_title("protected", session_id, "manual title kept", model)
    return True
