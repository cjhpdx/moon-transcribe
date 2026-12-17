"""HTTP API and the browser page."""

from __future__ import annotations

import subprocess
import threading
import wave
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from app.diagnostics import Diagnostics
from app.runtime import gpu_status
from app.store import BoundaryError, Store
from app.titles import llama_engine_from_env
from app.worker import worker_loop

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
MAX_UPLOAD_BYTES = 8_000_000


class SessionIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    retain_audio: bool = False


class FinalizeIn(BaseModel):
    last_sequence: int = Field(ge=-1)


class RenameIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)


def create_app(store: Store, engine, *, load_on_start: bool = False, title_engine=None) -> FastAPI:
    stop = threading.Event()
    diagnostics = Diagnostics(store.root)
    if title_engine is None:
        title_engine = llama_engine_from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.load_on_start:
            threading.Thread(
                target=_load,
                args=(engine, diagnostics),
                name="whisper-load",
                daemon=True,
            ).start()
        threading.Thread(
            target=worker_loop,
            args=(store, engine, stop, diagnostics, title_engine),
            name="transcribe-queue",
            daemon=True,
        ).start()
        yield
        stop.set()

    app = FastAPI(title="Moon Transcribe", lifespan=lifespan)
    app.state.store = store
    app.state.engine = engine
    app.state.load_on_start = load_on_start
    app.state.stop = stop
    app.state.diagnostics = diagnostics

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict:
        if not engine.ready:
            raise HTTPException(status_code=503, detail=engine.error or "Model is loading.")
        return {"ready": True, "gpu": engine.gpu_name, "model": engine.model_name}

    @app.get("/api/status")
    def status(session: str | None = None, since: int = 0) -> dict:
        memory = None
        gpu_name = getattr(engine, "gpu_name", "") or None
        temperature = None
        utilization = None
        try:
            gpu = gpu_status()
            memory = {"used_mib": gpu["memory_used_mib"], "total_mib": gpu["memory_total_mib"]}
            gpu_name = gpu["name"]
            temperature = gpu["temperature_c"]
            utilization = gpu["utilization_pct"]
        except (OSError, subprocess.CalledProcessError, ValueError):
            memory = None
        usage = store.session_usage(session) if session else None
        stats = diagnostics.session_stats(session) if session and usage is not None else None
        session_body = None
        if usage is not None and stats is not None:
            session_body = {
                "id": session,
                "uploaded": usage["uploaded"],
                "processed": usage["processed"],
                "failed": stats["failed"],
                "duration_ms": usage["duration_ms"],
                "audio_bytes": usage["audio_bytes"],
                "retain_audio": usage["retain_audio"],
                "retained_bytes": usage["retained_bytes"],
                "last_inference_ms": stats["last_inference_ms"],
                "average_inference_ms": stats["average_inference_ms"],
            }
        body = {
            "ready": bool(engine.ready),
            "error": engine.error,
            "model": engine.model_name,
            "device": "cuda",
            "compute_type": "float16",
            "gpu": gpu_name,
            "gpu_memory": memory,
            "gpu_temperature_c": temperature,
            "gpu_utilization_pct": utilization,
            "queue_depth": store.queue_depth(),
            "retained_bytes": store.retained_storage_bytes(),
            "session": session_body,
            "events": diagnostics.since(since),
        }
        body.update(diagnostics.snapshot())
        return body

    @app.post("/api/sessions")
    def create_session(body: SessionIn) -> dict:
        if not engine.ready:
            raise HTTPException(status_code=503, detail=engine.error or "Model is not ready.")
        return store.create_session(body.title, retain_audio=body.retain_audio)

    @app.get("/api/sessions")
    def list_sessions() -> dict:
        return {"sessions": store.list_sessions()}

    @app.patch("/api/sessions/{session_id}")
    def rename_session(session_id: str, body: RenameIn) -> dict:
        try:
            return store.rename_session(session_id, body.title)
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found.") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict:
        session = store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return session

    @app.post("/api/sessions/{session_id}/segments")
    async def upload_segment(
        session_id: str,
        sequence: int = Form(ge=0),
        start_ms: int = Form(ge=0),
        file: UploadFile = File(...),
    ) -> dict:
        data = await file.read()
        if not data or len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Audio segment is empty or too large.")
        try:
            result = store.accept_segment(session_id, sequence, start_ms, data)
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found.") from None
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, wave.Error) as exc:
            raise HTTPException(status_code=400, detail=f"Audio is not a WAV file: {exc}") from exc
        if result.conflict:
            raise HTTPException(status_code=409, detail="This sequence was already stored with different audio.")
        return {"acked": result.acked, "duplicate": result.duplicate, "sequence": result.sequence}

    @app.post("/api/sessions/{session_id}/finalize")
    def finalize(session_id: str, body: FinalizeIn) -> dict:
        try:
            session = store.request_finalize(session_id, body.last_sequence)
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found.") from None
        except LookupError as exc:
            missing = [int(item) for item in str(exc).split(",") if item != ""]
            raise HTTPException(status_code=409, detail={"missing": missing}) from exc
        except BoundaryError as exc:
            raise HTTPException(status_code=409, detail=exc.detail) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        diagnostics.event(f"session {session_id} finalization requested")
        if session["status"] == "finalized":
            diagnostics.note_finalized(
                session_id,
                True,
                retained=bool(session.get("retain_audio")) and session.get("audio_status") == "retained",
            )
        return session

    @app.delete("/api/sessions/{session_id}/audio")
    def delete_audio(session_id: str) -> dict:
        try:
            session = store.delete_retained_audio(session_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Session not found.") from None
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except OSError:
            diagnostics.note_deletion_failed(session_id)
            raise HTTPException(status_code=500, detail="Retained audio could not be deleted.") from None
        diagnostics.note_audio_deleted(session_id)
        return {
            "id": session["id"],
            "audio_status": session["audio_status"],
            "retain_audio": session["retain_audio"],
            "audio_bytes": session["audio_bytes"],
            "audio_duration_ms": session["audio_duration_ms"],
        }

    @app.get("/api/transcripts")
    def transcripts(q: str | None = None, limit: int | None = None, offset: int = 0) -> dict:
        if offset < 0:
            raise HTTPException(status_code=400, detail="offset must be >= 0.")
        if limit is not None and (limit < 1 or limit > 100):
            raise HTTPException(status_code=400, detail="limit must be between 1 and 100.")
        items = store.list_transcripts(q=q, limit=limit, offset=offset)
        total = store.count_transcripts(q=q)
        return {
            "transcripts": items,
            "total": total,
            "limit": limit,
            "offset": offset,
            "q": (q or "").strip(),
        }

    @app.get("/api/transcripts/{session_id}.txt")
    def download(session_id: str) -> PlainTextResponse:
        text = store.read_transcript(session_id)
        if text is None:
            raise HTTPException(status_code=404, detail="Transcript not found.")
        session = store.get_session(session_id)
        filename = "transcript.txt"
        if session is not None:
            filename = f"{session['title']}.txt".replace("/", "-")
        return PlainTextResponse(
            text,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/sequence.js")
    def sequence_script() -> FileResponse:
        return FileResponse(STATIC_DIR / "sequence.js", media_type="text/javascript")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/archive")
    def archive() -> FileResponse:
        return FileResponse(STATIC_DIR / "archive.html")

    return app


def _load(engine, diagnostics=None) -> None:
    try:
        engine.load()
        print("Whisper is ready on CUDA.", flush=True)
        if diagnostics is not None:
            diagnostics.event("model ready")
    except Exception as exc:
        engine.error = str(exc)
        engine.ready = False
        print(f"Whisper failed to load: {exc}", flush=True)
        if diagnostics is not None:
            diagnostics.event(f"model failed to load ({type(exc).__name__})")
