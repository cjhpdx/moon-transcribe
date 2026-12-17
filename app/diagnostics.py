"""Read-only service measurements and a bounded diagnostic event log.

Events name sessions and segment numbers. They do not include audio,
transcript text, or certificate material.
"""

from __future__ import annotations

import shutil
import socket
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from app import APP_VERSION
from app.store import utc_now

MAX_EVENTS = 200
MAX_SESSIONS = 64


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def engine_label() -> str | None:
    whisper = _package_version("faster-whisper")
    ctranslate = _package_version("ctranslate2")
    parts = []
    if whisper:
        parts.append(f"faster-whisper {whisper}")
    if ctranslate:
        parts.append(f"CTranslate2 {ctranslate}")
    return " / ".join(parts) or None


class Diagnostics:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.started = time.monotonic()
        self.engine = engine_label()
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.seq = 0
        self.sessions: dict[str, dict] = {}
        self.finalized: set[str] = set()
        self.retention_noted: set[str] = set()
        self.title_job = {"state": "idle", "session_id": "", "detail": "", "model": ""}

    def uptime_s(self) -> float:
        return time.monotonic() - self.started

    def disk(self) -> tuple[int | None, int | None]:
        try:
            usage = shutil.disk_usage(self.root)
        except OSError:
            return None, None
        return usage.free, usage.total

    def event(self, message: str) -> None:
        with self.lock:
            self.seq += 1
            self.events.append({"seq": self.seq, "ts": utc_now(), "message": message})
            if len(self.events) > MAX_EVENTS:
                del self.events[: len(self.events) - MAX_EVENTS]

    def since(self, seq: int) -> list[dict]:
        with self.lock:
            return [dict(item) for item in self.events if item["seq"] > seq][:50]

    def _stats(self, session_id: str) -> dict:
        stats = self.sessions.get(session_id)
        if stats is None:
            stats = {"count": 0, "total_ms": 0.0, "last_ms": None, "failed": set()}
            self.sessions[session_id] = stats
            while len(self.sessions) > MAX_SESSIONS:
                oldest = next(iter(self.sessions))
                if oldest == session_id:
                    break
                self.sessions.pop(oldest, None)
        return stats

    def processed(self, session_id: str, sequence: int, elapsed_ms: float) -> None:
        with self.lock:
            stats = self._stats(session_id)
            stats["count"] += 1
            stats["total_ms"] += elapsed_ms
            stats["last_ms"] = elapsed_ms
            stats["failed"].discard(sequence)
        self.event(f"session {session_id} segment {sequence} processed in {elapsed_ms:.0f} ms")

    def failed(self, session_id: str, sequence: int, error_name: str) -> None:
        with self.lock:
            stats = self._stats(session_id)
            stats["failed"].add(sequence)
        self.event(f"session {session_id} segment {sequence} processing failed ({error_name})")

    def note_finalized(self, session_id: str, done: bool, *, retained: bool = False) -> None:
        if not done:
            return
        with self.lock:
            if session_id in self.finalized:
                return
            self.finalized.add(session_id)
            if len(self.finalized) > MAX_SESSIONS:
                self.finalized.pop()
        self.event(f"session {session_id} finalized")
        if retained:
            self.event(f"session {session_id} audio retained")
        else:
            self.event(f"session {session_id} temporary audio removed")

    def note_retention_failed(self, session_id: str) -> None:
        with self.lock:
            if session_id in self.retention_noted:
                return
            self.retention_noted.add(session_id)
            if len(self.retention_noted) > MAX_SESSIONS:
                self.retention_noted.pop()
        self.event(f"session {session_id} audio retention failed")

    def note_audio_deleted(self, session_id: str) -> None:
        self.event(f"session {session_id} retained audio deleted")

    def note_title(self, state: str, session_id: str = "", detail: str = "", model: str = "") -> None:
        with self.lock:
            self.title_job = {
                "state": state,
                "session_id": session_id,
                "detail": detail,
                "model": model,
            }
        suffix = f" ({detail})" if detail else ""
        if session_id:
            self.event(f"session {session_id} title {state}{suffix}")
        else:
            self.event(f"title {state}{suffix}")

    def note_deletion_failed(self, session_id: str) -> None:
        self.event(f"session {session_id} audio deletion failed")

    def session_stats(self, session_id: str) -> dict:
        with self.lock:
            stats = self.sessions.get(session_id)
            if stats is None or stats["count"] == 0:
                failed = 0 if stats is None else len(stats["failed"])
                return {"last_inference_ms": None, "average_inference_ms": None, "failed": failed}
            return {
                "last_inference_ms": stats["last_ms"],
                "average_inference_ms": stats["total_ms"] / stats["count"],
                "failed": len(stats["failed"]),
            }

    def snapshot(self) -> dict:
        free, total = self.disk()
        return {
            "version": APP_VERSION,
            "hostname": socket.gethostname(),
            "uptime_s": round(self.uptime_s(), 1),
            "engine": self.engine,
            "disk_free_bytes": free,
            "disk_total_bytes": total,
            "title_generation": dict(self.title_job),
        }
