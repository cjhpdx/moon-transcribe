"""Durable sessions, audio segments, and transcripts."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import threading
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_ts(ms: int) -> str:
    if ms < 0:
        ms = 0
    seconds, milli = divmod(int(ms), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milli:03d}"
    return f"{minutes:02d}:{seconds:02d}.{milli:03d}"


def wav_facts(data: bytes) -> tuple[int, int, int, int]:
    with wave.open(io.BytesIO(data), "rb") as handle:
        rate = handle.getframerate()
        if rate <= 0:
            raise ValueError("WAV sample rate is zero.")
        duration_ms = int(round(handle.getnframes() / rate * 1000))
        return duration_ms, rate, handle.getnchannels(), handle.getsampwidth()


def wav_duration_ms(data: bytes) -> int:
    return wav_facts(data)[0]


def duration_ms_from_samples(samples: int, rate: int = 16000) -> int:
    if samples <= 0 or rate <= 0:
        return 0
    return int(round(samples / rate * 1000))


class BoundaryError(Exception):
    """The requested final sequence does not match the stored recording."""

    def __init__(self, detail: dict) -> None:
        super().__init__(detail.get("reason", "boundary"))
        self.detail = detail


class StaleBoundary(Exception):
    """Stored audio extends past the sequence already handed to long-form."""


def local_audio_may_be_removed(session: dict) -> bool:
    """Browser copy can go once the server has finished and kept what it promised."""
    if session.get("status") != "finalized":
        return False
    if session.get("retain_audio"):
        return session.get("audio_status") == "retained"
    return True


def render_transcript(
    title: str,
    session_id: str,
    created_at: str,
    entries: list[dict],
    *,
    engine: str | None = None,
) -> str:
    lines = [title, "", f"session {session_id}", f"started {created_at}"]
    if engine:
        lines.append(f"engine {engine}")
    lines.append("")
    for entry in entries:
        lines.append(
            f"[{format_ts(entry['start_ms'])} --> {format_ts(entry['end_ms'])}] {entry['text']}"
        )
    return "\n".join(lines).rstrip() + "\n"


@dataclass
class AcceptResult:
    acked: bool
    duplicate: bool
    sequence: int
    conflict: bool = False


class Store:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.audio_root = self.root / "audio"
        self.transcript_root = self.root / "transcripts"
        self.audio_root.mkdir(parents=True, exist_ok=True)
        self.transcript_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.root / "moon.sqlite", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                last_sequence INTEGER,
                finalized_at TEXT
            );
            CREATE TABLE IF NOT EXISTS segments (
                session_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                start_ms INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                path TEXT NOT NULL,
                state TEXT NOT NULL,
                PRIMARY KEY (session_id, sequence)
            );
            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                sequence INTEGER NOT NULL,
                start_ms INTEGER NOT NULL,
                end_ms INTEGER NOT NULL,
                text TEXT NOT NULL
            );
            """
        )
        self.conn.commit()
        self._migrate()
        self.retention_failures: set[str] = set()
        self.reset_processing()

    def _migrate(self) -> None:
        session_columns = {row[1] for row in self.conn.execute("PRAGMA table_info(sessions)")}
        if "retain_audio" not in session_columns:
            self.conn.execute(
                "ALTER TABLE sessions ADD COLUMN retain_audio INTEGER NOT NULL DEFAULT 0"
            )
        if "audio_duration_ms" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN audio_duration_ms INTEGER")
        if "audio_bytes" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN audio_bytes INTEGER")
        if "transcript_kind" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN transcript_kind TEXT")
        if "finalize_state" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN finalize_state TEXT")
        if "finalize_error" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN finalize_error TEXT")
        if "title_manual" not in session_columns:
            self.conn.execute(
                "ALTER TABLE sessions ADD COLUMN title_manual INTEGER NOT NULL DEFAULT 0"
            )
        if "title_source" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN title_source TEXT")
        if "title_state" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN title_state TEXT")
        if "title_error" not in session_columns:
            self.conn.execute("ALTER TABLE sessions ADD COLUMN title_error TEXT")
        segment_columns = {row[1] for row in self.conn.execute("PRAGMA table_info(segments)")}
        for name in ("sample_rate", "channels", "sample_width"):
            if name not in segment_columns:
                self.conn.execute(f"ALTER TABLE segments ADD COLUMN {name} INTEGER")
        self.conn.commit()
        os.chmod(self.audio_root, 0o700)
        os.chmod(self.transcript_root, 0o700)

    def close(self) -> None:
        self.conn.close()

    def reset_processing(self) -> None:
        with self.lock:
            self.conn.execute("UPDATE segments SET state='stored' WHERE state='processing'")
            self.conn.execute(
                """
                UPDATE sessions SET finalize_state=NULL
                WHERE status='finalizing' AND finalize_state='claimed'
                """
            )
            self.conn.execute(
                "UPDATE sessions SET title_state='pending' WHERE title_state='running'"
            )
            self.conn.commit()

    def create_session(self, title: str, *, retain_audio: bool = False) -> dict:
        session_id = uuid4().hex
        created_at = utc_now()
        cleaned = title.strip()
        manual = 0 if cleaned == "Note" else 1
        with self.lock:
            self.conn.execute(
                """
                INSERT INTO sessions (
                    id, title, created_at, status, last_sequence, finalized_at, retain_audio,
                    title_manual, title_source
                ) VALUES (?, ?, ?, 'active', NULL, NULL, ?, ?, ?)
                """,
                (session_id, cleaned, created_at, 1 if retain_audio else 0, manual, "manual" if manual else None),
            )
            self.conn.commit()
        return self.get_session(session_id)

    def rename_session(self, session_id: str, title: str) -> dict:
        cleaned = title.strip()
        if not cleaned or len(cleaned) > 200 or "\n" in cleaned or "\r" in cleaned:
            raise ValueError("Title must be 1–200 characters on one line.")
        with self.lock:
            row = self.conn.execute("SELECT id FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise KeyError(session_id)
            self.conn.execute(
                """
                UPDATE sessions
                SET title=?, title_manual=1, title_source='manual', title_error=NULL
                WHERE id=?
                """,
                (cleaned, session_id),
            )
            self.conn.commit()
            self._rewrite_transcript_title(session_id, cleaned)
        return self.get_session(session_id)

    def transcription_busy(self) -> bool:
        with self.lock:
            return self._transcription_busy_locked()

    def _transcription_busy_locked(self) -> bool:
        active = self.conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE status IN ('active', 'finalizing')"
        ).fetchone()[0]
        return int(active) > 0

    def claim_title(self) -> str | None:
        with self.lock:
            if self._transcription_busy_locked():
                return None
            row = self.conn.execute(
                """
                SELECT id FROM sessions
                WHERE status='finalized' AND title_state='pending'
                  AND title_manual=0 AND title='Note'
                ORDER BY finalized_at
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                return None
            updated = self.conn.execute(
                """
                UPDATE sessions SET title_state='running'
                WHERE id=? AND title_state='pending' AND title_manual=0 AND title='Note'
                """,
                (row["id"],),
            )
            self.conn.commit()
            if updated.rowcount != 1:
                return None
            return row["id"]

    def apply_automatic_title(self, session_id: str, title: str) -> bool:
        from app.titles import validate_title

        cleaned = validate_title(title if title.endswith("\n") else title + "\n")
        if cleaned is None or cleaned == "Note":
            return False
        with self.lock:
            updated = self.conn.execute(
                """
                UPDATE sessions
                SET title=?, title_source='automatic', title_state='done', title_error=NULL
                WHERE id=? AND title_manual=0 AND title='Note' AND title_state='running'
                """,
                (cleaned, session_id),
            )
            if updated.rowcount != 1:
                self.conn.commit()
                return False
            self._rewrite_transcript_title(session_id, cleaned)
            self.conn.commit()
            return True

    def release_title(self, session_id: str) -> None:
        with self.lock:
            self.conn.execute(
                """
                UPDATE sessions SET title_state='pending'
                WHERE id=? AND title_state='running' AND title_manual=0
                """,
                (session_id,),
            )
            self.conn.commit()

    def abandon_title(self, session_id: str) -> None:
        with self.lock:
            self.conn.execute(
                "UPDATE sessions SET title_state='done' WHERE id=? AND title_state='running'",
                (session_id,),
            )
            self.conn.commit()

    def finish_title(self, session_id: str, state: str, error: str) -> None:
        if state not in {"failed", "skipped"}:
            raise ValueError("title state is invalid")
        with self.lock:
            self.conn.execute(
                """
                UPDATE sessions SET title_state=?, title_error=?
                WHERE id=? AND title_state='running' AND title_manual=0 AND title='Note'
                """,
                (state, error[:200], session_id),
            )
            self.conn.commit()

    def _rewrite_transcript_title(self, session_id: str, title: str) -> None:
        path = self.transcript_root / f"{session_id}.txt"
        if not path.is_file():
            return
        text = path.read_text(encoding="utf-8")
        rest = text.split("\n", 1)[1] if "\n" in text else ""
        temporary = path.with_suffix(".txt.part")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(title + "\n" + rest)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        os.chmod(path, 0o600)

    def get_session(self, session_id: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                return None
            entries = self._entries(session_id)
            sequences = [
                dict(item)
                for item in self.conn.execute(
                    """
                    SELECT sequence, start_ms, duration_ms, state, sha256, sample_rate, channels, sample_width
                    FROM segments WHERE session_id=? ORDER BY sequence
                    """,
                    (session_id,),
                )
            ]
        pending = [item["sequence"] for item in sequences if item["state"] != "done"]
        received = [item["sequence"] for item in sequences]
        next_sequence = (max(received) + 1) if received else 0
        retain = bool(row["retain_audio"])
        if row["status"] == "finalized" and row["audio_duration_ms"] is not None:
            duration_ms = int(row["audio_duration_ms"])
        else:
            duration_ms = sum(item["duration_ms"] for item in sequences) or row["audio_duration_ms"]
        audio_bytes = self._audio_bytes(session_id)
        kind = row["transcript_kind"]
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "status": row["status"],
            "last_sequence": row["last_sequence"],
            "finalized_at": row["finalized_at"],
            "retain_audio": retain,
            "audio_status": self._audio_status(session_id, row["status"], retain, row["last_sequence"]),
            "audio_bytes": audio_bytes,
            "audio_duration_ms": duration_ms,
            "transcript_kind": kind,
            "finalize_state": row["finalize_state"],
            "finalize_error": row["finalize_error"],
            "title_manual": bool(row["title_manual"]),
            "title_source": row["title_source"],
            "title_state": row["title_state"],
            "title_error": row["title_error"],
            "retention_error": "incomplete" if session_id in self.retention_failures else None,
            "entries": entries,
            "segments": sequences,
            "pending": pending,
            "received": received,
            "next_sequence": next_sequence,
            "transcript": render_transcript(
                row["title"],
                row["id"],
                row["created_at"],
                entries,
                engine=kind if kind == "longform" else None,
            ),
        }

    def list_sessions(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute("SELECT id FROM sessions ORDER BY created_at DESC").fetchall()
        return [self.get_session(row["id"]) for row in rows]

    def list_transcripts(
        self,
        *,
        q: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict]:
        query = (q or "").strip()
        clauses = ["status='finalized'"]
        params: list[object] = []
        if query:
            clauses.append("title LIKE ? COLLATE NOCASE")
            params.append(f"%{query}%")
        sql = f"""
            SELECT id, title, created_at, finalized_at, retain_audio, audio_duration_ms,
                   last_sequence, transcript_kind, title_source
            FROM sessions
            WHERE {" AND ".join(clauses)}
            ORDER BY finalized_at DESC
        """
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, max(0, offset)])
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        listed = []
        for row in rows:
            retain = bool(row["retain_audio"])
            status = self._audio_status(row["id"], "finalized", retain, row["last_sequence"])
            listed.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "created_at": row["created_at"],
                    "finalized_at": row["finalized_at"],
                    "retain_audio": retain,
                    "audio_status": status,
                    "audio_bytes": self._audio_bytes(row["id"]) if status in {"retained", "partial"} else 0,
                    "audio_duration_ms": row["audio_duration_ms"],
                    "transcript_kind": row["transcript_kind"],
                    "title_source": row["title_source"],
                }
            )
        return listed

    def count_transcripts(self, *, q: str | None = None) -> int:
        query = (q or "").strip()
        clauses = ["status='finalized'"]
        params: list[object] = []
        if query:
            clauses.append("title LIKE ? COLLATE NOCASE")
            params.append(f"%{query}%")
        sql = f"SELECT COUNT(*) FROM sessions WHERE {' AND '.join(clauses)}"
        with self.lock:
            return int(self.conn.execute(sql, params).fetchone()[0])

    def accept_segment(self, session_id: str, sequence: int, start_ms: int, data: bytes) -> AcceptResult:
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(session_id)
        duration_ms, sample_rate, channels, sample_width = wav_facts(data)
        digest = hashlib.sha256(data).hexdigest()
        with self.lock:
            current = self.conn.execute(
                "SELECT status FROM sessions WHERE id=?",
                (session_id,),
            ).fetchone()
            if current is None:
                raise KeyError(session_id)
            if current["status"] != "active":
                raise PermissionError("Session is not accepting audio.")
            existing = self.conn.execute(
                "SELECT sha256, state FROM segments WHERE session_id=? AND sequence=?",
                (session_id, sequence),
            ).fetchone()
            if existing is not None:
                if existing["sha256"] != digest:
                    return AcceptResult(False, False, sequence, conflict=True)
                return AcceptResult(True, True, sequence, conflict=False)
            path = self.audio_root / session_id / f"{sequence}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".wav.part")
            with temporary.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
            os.chmod(path, 0o600)
            os.chmod(path.parent, 0o700)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            self.conn.execute(
                """
                INSERT INTO segments (
                    session_id, sequence, start_ms, duration_ms, sha256, path, state,
                    sample_rate, channels, sample_width
                ) VALUES (?, ?, ?, ?, ?, ?, 'stored', ?, ?, ?)
                """,
                (
                    session_id,
                    sequence,
                    start_ms,
                    duration_ms,
                    digest,
                    str(path),
                    sample_rate,
                    channels,
                    sample_width,
                ),
            )
            self.conn.commit()
        return AcceptResult(True, False, sequence, conflict=False)

    def claim_next(self) -> tuple[str, int] | None:
        """Claim the next provisional live segment. Finalizing sessions are skipped."""
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT segments.session_id, segments.sequence
                FROM segments
                JOIN sessions ON sessions.id = segments.session_id
                WHERE segments.state='stored' AND sessions.status='active'
                ORDER BY segments.sequence
                """
            ).fetchall()
            for row in rows:
                session_id = row["session_id"]
                sequence = row["sequence"]
                present = self.conn.execute(
                    "SELECT COUNT(*) FROM segments WHERE session_id=? AND sequence<?",
                    (session_id, sequence),
                ).fetchone()[0]
                done = self.conn.execute(
                    "SELECT COUNT(*) FROM segments WHERE session_id=? AND sequence<? AND state='done'",
                    (session_id, sequence),
                ).fetchone()[0]
                if present != sequence or done != sequence:
                    continue
                updated = self.conn.execute(
                    "UPDATE segments SET state='processing' WHERE session_id=? AND sequence=? AND state='stored'",
                    (session_id, sequence),
                )
                self.conn.commit()
                if updated.rowcount == 1:
                    return session_id, sequence
        return None

    def claim_longform(self) -> str | None:
        """Claim one meeting that is ready for native long-form finalization."""
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT id, last_sequence FROM sessions
                WHERE status='finalizing'
                  AND last_sequence IS NOT NULL
                  AND (finalize_state IS NULL OR finalize_state='failed')
                ORDER BY created_at
                """
            ).fetchall()
            for row in rows:
                session_id = row["id"]
                last_sequence = row["last_sequence"]
                if self._highest_sequence(session_id) > last_sequence:
                    self._restore_active(session_id)
                    continue
                if self._missing(session_id, last_sequence):
                    continue
                updated = self.conn.execute(
                    """
                    UPDATE sessions
                    SET finalize_state='claimed', finalize_error=NULL
                    WHERE id=? AND status='finalizing'
                      AND (finalize_state IS NULL OR finalize_state='failed')
                    """,
                    (session_id,),
                )
                self.conn.commit()
                if updated.rowcount == 1:
                    return session_id
        return None

    def segment_record(self, session_id: str, sequence: int) -> dict | None:
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM segments WHERE session_id=? AND sequence=?",
                (session_id, sequence),
            ).fetchone()
        return dict(row) if row else None

    def replace_entries(self, session_id: str, sequence: int, entries: list[tuple[int, int, str]]) -> None:
        with self.lock:
            self.conn.execute(
                "DELETE FROM entries WHERE session_id=? AND sequence=?",
                (session_id, sequence),
            )
            self.conn.executemany(
                "INSERT INTO entries (session_id, sequence, start_ms, end_ms, text) VALUES (?, ?, ?, ?, ?)",
                [(session_id, sequence, start, end, text) for start, end, text in entries],
            )
            self.conn.execute(
                "UPDATE segments SET state='done' WHERE session_id=? AND sequence=?",
                (session_id, sequence),
            )
            self.conn.commit()

    def release(self, session_id: str, sequence: int) -> None:
        with self.lock:
            self.conn.execute(
                "UPDATE segments SET state='stored' WHERE session_id=? AND sequence=? AND state='processing'",
                (session_id, sequence),
            )
            self.conn.commit()

    def session_usage(self, session_id: str) -> dict | None:
        with self.lock:
            row = self.conn.execute("SELECT id FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                return None
            count, duration_ms, processed, retain = self.conn.execute(
                """
                SELECT COUNT(*),
                       COALESCE(SUM(duration_ms), 0),
                       COALESCE(SUM(CASE WHEN state='done' THEN 1 ELSE 0 END), 0),
                       (SELECT retain_audio FROM sessions WHERE id=?)
                FROM segments WHERE session_id=?
                """,
                (session_id, session_id),
            ).fetchone()
        audio_bytes = self._audio_bytes(session_id)
        kept = bool(retain)
        return {
            "uploaded": int(count),
            "processed": int(processed),
            "duration_ms": int(duration_ms),
            "audio_bytes": audio_bytes,
            "retain_audio": kept,
            "retained_bytes": audio_bytes if kept else 0,
        }

    def queue_depth(self) -> int:
        """Outstanding transcription work the worker can still act on.

        Counts provisional chunks only for active meetings (stored/processing),
        plus one unit per meeting awaiting or retrying long-form finalization.
        Obsolete provisional rows left on finalized meetings are excluded.
        """
        with self.lock:
            provisional = self.conn.execute(
                """
                SELECT COUNT(*)
                FROM segments
                JOIN sessions ON sessions.id = segments.session_id
                WHERE segments.state IN ('stored', 'processing')
                  AND sessions.status = 'active'
                """
            ).fetchone()[0]
            longform = self.conn.execute(
                """
                SELECT COUNT(*)
                FROM sessions
                WHERE status = 'finalizing'
                """
            ).fetchone()[0]
            return int(provisional) + int(longform)

    def request_finalize(self, session_id: str, last_sequence: int) -> dict:
        if last_sequence < -1:
            raise ValueError("last_sequence is invalid.")
        with self.lock:
            row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise KeyError(session_id)
            if row["status"] == "finalized":
                pass
            else:
                self._require_boundary(session_id, last_sequence)
                if row["status"] == "finalizing" and row["finalize_state"] == "claimed":
                    if row["last_sequence"] != last_sequence:
                        raise BoundaryError(
                            {
                                "reason": "in_progress",
                                "requested": last_sequence,
                                "expected": row["last_sequence"],
                            }
                        )
                elif row["status"] == "finalizing":
                    if row["last_sequence"] != last_sequence or row["finalize_state"] == "failed":
                        self.conn.execute(
                            """
                            UPDATE sessions
                            SET last_sequence=?, finalize_state=NULL, finalize_error=NULL
                            WHERE id=? AND status='finalizing'
                            """,
                            (last_sequence, session_id),
                        )
                        self.conn.commit()
                else:
                    updated = self.conn.execute(
                        """
                        UPDATE sessions
                        SET status='finalizing', last_sequence=?, finalize_state=NULL, finalize_error=NULL
                        WHERE id=? AND status='active'
                        """,
                        (last_sequence, session_id),
                    )
                    if updated.rowcount != 1:
                        raise BoundaryError({"reason": "conflict", "requested": last_sequence})
                    self.conn.commit()
        return self.get_session(session_id)

    def fail_longform(self, session_id: str, error_name: str) -> dict:
        with self.lock:
            self.conn.execute(
                """
                UPDATE sessions
                SET finalize_state='failed', finalize_error=?
                WHERE id=? AND status='finalizing'
                """,
                (error_name[:120], session_id),
            )
            self.conn.commit()
        return self.get_session(session_id)

    def complete_longform(
        self,
        session_id: str,
        entries: list[tuple[int, int, str]],
        words: list[dict],
        *,
        duration_ms: int,
        audio_bytes: int,
    ) -> dict:
        with self.lock:
            row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise KeyError(session_id)
            if row["status"] != "finalizing" or row["finalize_state"] != "claimed":
                raise PermissionError("Session is not claimed for long-form finalization.")
            last_sequence = row["last_sequence"]
            if last_sequence is None:
                raise ValueError("last_sequence is missing.")
            if self._highest_sequence(session_id) > last_sequence:
                self._restore_active(session_id)
                raise StaleBoundary(session_id)
            verified = self._verify_source(session_id, last_sequence)
            if verified is None:
                self.retention_failures.add(session_id)
                self.conn.execute(
                    """
                    UPDATE sessions
                    SET finalize_state='failed', finalize_error=?
                    WHERE id=?
                    """,
                    ("incomplete", session_id),
                )
                self.conn.commit()
                raise LookupError("incomplete")
            self.retention_failures.discard(session_id)
            checked_bytes, checked_ms = verified
            if checked_ms != duration_ms or checked_bytes != audio_bytes:
                self.conn.execute(
                    """
                    UPDATE sessions
                    SET finalize_state='failed', finalize_error=?
                    WHERE id=?
                    """,
                    ("mismatch", session_id),
                )
                self.conn.commit()
                raise LookupError("mismatch")

            self.conn.execute("DELETE FROM entries WHERE session_id=?", (session_id,))
            self.conn.executemany(
                "INSERT INTO entries (session_id, sequence, start_ms, end_ms, text) VALUES (?, ?, ?, ?, ?)",
                [
                    (session_id, index, start, end, text)
                    for index, (start, end, text) in enumerate(entries)
                ],
            )
            stored_entries = self._entries(session_id)
            text = render_transcript(
                row["title"],
                row["id"],
                row["created_at"],
                stored_entries,
                engine="longform",
            )
            path = self.transcript_root / f"{session_id}.txt"
            temporary = path.with_suffix(".txt.part")
            with temporary.open("w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
            os.chmod(path, 0o600)

            words_path = self.transcript_root / f"{session_id}.words.json"
            words_temporary = words_path.with_suffix(".json.part")
            with words_temporary.open("w", encoding="utf-8") as handle:
                json.dump({"session_id": session_id, "words": words}, handle, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(words_temporary, 0o600)
            os.replace(words_temporary, words_path)
            os.chmod(words_path, 0o600)

            retain = bool(row["retain_audio"])
            retained_bytes = checked_bytes if retain else 0
            if self._highest_sequence(session_id) > last_sequence:
                self.conn.rollback()
                self._restore_active(session_id)
                raise StaleBoundary(session_id)
            if not path.is_file() or path.stat().st_size <= 0 or not words_path.is_file() or words_path.stat().st_size <= 0:
                self.conn.execute(
                    """
                    UPDATE sessions
                    SET finalize_state='failed', finalize_error=?
                    WHERE id=?
                    """,
                    ("unpublished", session_id),
                )
                self.conn.commit()
                raise LookupError("unpublished")
            if retain:
                for sequence in range(last_sequence + 1):
                    audio = self._canonical_wav(session_id, sequence)
                    if audio.is_file():
                        os.chmod(audio, 0o600)
            else:
                self._remove_audio_dir(session_id)
                self.conn.execute("DELETE FROM segments WHERE session_id=?", (session_id,))

            finalized_at = utc_now()
            self.conn.execute(
                """
                UPDATE sessions
                SET status='finalized',
                    finalized_at=?,
                    audio_duration_ms=?,
                    audio_bytes=?,
                    transcript_kind='longform',
                    finalize_state='done',
                    finalize_error=NULL,
                    title_state=CASE
                        WHEN title='Note' AND title_manual=0 THEN 'pending'
                        ELSE title_state
                    END
                WHERE id=?
                """,
                (finalized_at, checked_ms, retained_bytes, session_id),
            )
            self.conn.commit()
        return self.get_session(session_id)

    def maybe_finish(self, session_id: str) -> str:
        """Compatibility no-op. Final transcripts come from complete_longform."""
        session = self.get_session(session_id)
        if session is None:
            return "missing"
        if session["status"] == "finalized":
            return "finalized"
        if session["status"] == "finalizing":
            return "waiting"
        return "waiting"

    def delete_retained_audio(self, session_id: str) -> dict:
        with self.lock:
            row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise KeyError(session_id)
            if row["status"] != "finalized":
                raise PermissionError("Audio for an unfinished meeting is kept for recovery.")
            if not row["retain_audio"] or row["last_sequence"] is None or row["last_sequence"] < 0:
                raise LookupError("No retained audio.")
            last_sequence = row["last_sequence"]
            paths = [self._canonical_wav(session_id, sequence) for sequence in range(last_sequence + 1)]
            if any(path.exists() and not path.is_file() for path in paths):
                raise OSError("Retained audio is incomplete.")
            remaining = [path for path in paths if path.is_file()]
            segment_count = self.conn.execute(
                "SELECT COUNT(*) FROM segments WHERE session_id=?",
                (session_id,),
            ).fetchone()[0]
            if not remaining and segment_count == 0:
                raise LookupError("No retained audio.")
            for path in remaining:
                path.unlink()
            if any(path.exists() for path in paths):
                raise OSError("Retained audio could not be deleted.")
            self._remove_audio_dir(session_id)
            self.conn.execute("DELETE FROM segments WHERE session_id=?", (session_id,))
            self.conn.execute("UPDATE sessions SET audio_bytes=0 WHERE id=?", (session_id,))
            self.conn.commit()
        return self.get_session(session_id)

    def retained_storage_bytes(self) -> int:
        with self.lock:
            rows = self.conn.execute(
                "SELECT id FROM sessions WHERE retain_audio=1"
            ).fetchall()
        total = 0
        for row in rows:
            total += self._audio_bytes(row["id"])
        return total

    def read_transcript(self, session_id: str) -> str | None:
        path = self.transcript_root / f"{session_id}.txt"
        if path.is_file():
            return path.read_text(encoding="utf-8")
        session = self.get_session(session_id)
        if session is None:
            return None
        return session["transcript"]

    def _canonical_wav(self, session_id: str, sequence: int) -> Path:
        return self.audio_root / session_id / f"{sequence}.wav"

    def _audio_bytes(self, session_id: str) -> int:
        audio_dir = self.audio_root / session_id
        if not audio_dir.is_dir():
            return 0
        total = 0
        for path in audio_dir.glob("*.wav"):
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    def _audio_status(self, session_id: str, status: str, retain: bool, last_sequence: int | None) -> str:
        if status != "finalized":
            return "pending"
        if not retain or last_sequence is None:
            return "unavailable"
        if last_sequence < 0:
            return "retained"
        present = sum(
            1 for sequence in range(last_sequence + 1) if self._canonical_wav(session_id, sequence).is_file()
        )
        expected = last_sequence + 1
        if present == expected:
            return "retained"
        if present == 0:
            return "unavailable"
        return "partial"

    def _stored_duration(self, session_id: str, last_sequence: int) -> int:
        if last_sequence < 0:
            return 0
        row = self.conn.execute(
            """
            SELECT COALESCE(SUM(duration_ms), 0) FROM segments
            WHERE session_id=? AND sequence<=?
            """,
            (session_id, last_sequence),
        ).fetchone()
        return int(row[0])

    def _highest_sequence(self, session_id: str) -> int:
        row = self.conn.execute(
            "SELECT MAX(sequence) FROM segments WHERE session_id=?",
            (session_id,),
        ).fetchone()
        if row is None or row[0] is None:
            return -1
        return int(row[0])

    def _restore_active(self, session_id: str) -> None:
        self.conn.execute(
            """
            UPDATE sessions
            SET status='active', last_sequence=NULL, finalize_state=NULL, finalize_error=NULL
            WHERE id=? AND status='finalizing'
            """,
            (session_id,),
        )
        self.conn.commit()

    def _require_boundary(self, session_id: str, last_sequence: int) -> None:
        highest = self._highest_sequence(session_id)
        if last_sequence < highest:
            raise BoundaryError(
                {"reason": "stale", "requested": last_sequence, "highest": highest}
            )
        missing = self._missing(session_id, last_sequence)
        if missing:
            raise LookupError(",".join(str(item) for item in missing))
        if self._verify_source(session_id, last_sequence) is None:
            raise BoundaryError({"reason": "invalid", "requested": last_sequence})

    def _verify_source(self, session_id: str, last_sequence: int) -> tuple[int, int] | None:
        if last_sequence < 0:
            return 0, 0
        total_bytes = 0
        total_samples = 0
        for sequence in range(last_sequence + 1):
            row = self.conn.execute(
                """
                SELECT duration_ms, sha256, sample_rate FROM segments
                WHERE session_id=? AND sequence=?
                """,
                (session_id, sequence),
            ).fetchone()
            path = self._canonical_wav(session_id, sequence)
            if row is None or not path.is_file():
                return None
            data = path.read_bytes()
            if not data or hashlib.sha256(data).hexdigest() != row["sha256"]:
                return None
            try:
                duration_ms, rate, channels, width = wav_facts(data)
                with wave.open(io.BytesIO(data), "rb") as handle:
                    frames = handle.getnframes()
            except (wave.Error, ValueError, EOFError):
                return None
            if frames <= 0 or channels != 1 or width != 2 or rate != 16000:
                return None
            if duration_ms != row["duration_ms"] or duration_ms != duration_ms_from_samples(frames, rate):
                return None
            if row["sample_rate"] is not None and rate != row["sample_rate"]:
                return None
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            total_bytes += len(data)
            total_samples += frames
        return total_bytes, duration_ms_from_samples(total_samples)

    def _remove_audio_dir(self, session_id: str) -> None:
        audio_dir = self.audio_root / session_id
        if not audio_dir.exists():
            return
        for audio in audio_dir.glob("*.wav"):
            audio.unlink()
        for leftover in audio_dir.glob("*"):
            if leftover.is_file():
                leftover.unlink()
        if not any(audio_dir.iterdir()):
            audio_dir.rmdir()

    def _entries(self, session_id: str) -> list[dict]:
        rows = self.conn.execute(
            """
            SELECT sequence, start_ms, end_ms, text FROM entries
            WHERE session_id=?
            ORDER BY start_ms, end_ms, sequence, id
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _missing(self, session_id: str, last_sequence: int) -> list[int]:
        if last_sequence < 0:
            return []
        rows = self.conn.execute(
            "SELECT sequence FROM segments WHERE session_id=? AND sequence<=?",
            (session_id, last_sequence),
        ).fetchall()
        have = {row["sequence"] for row in rows}
        return [index for index in range(last_sequence + 1) if index not in have]
