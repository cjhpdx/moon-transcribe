"""Rebuild continuous meeting audio from the uploaded WAV chunks.

The stored chunks are the original capture. The two-second overlap used for
live provisional transcription is not stored and must not be reintroduced.
"""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path

import numpy as np

from app.pipeline import SAMPLE_RATE
from app.store import wav_facts

# About three hours of float32 mono at 16 kHz. Matches the lab ceiling.
MAX_SAMPLES = SAMPLE_RATE * 60 * 60 * 3


class ReconstructError(ValueError):
    """Audio is missing, corrupted, or cannot be rebuilt safely."""


def pcm_from_wav(path: Path) -> tuple[np.ndarray, dict]:
    data = path.read_bytes()
    if not data:
        raise ReconstructError(f"Empty audio file: {path.name}")
    try:
        duration_ms, rate, channels, width = wav_facts(data)
    except (wave.Error, ValueError, EOFError) as exc:
        raise ReconstructError(f"Invalid WAV: {path.name}") from exc
    if rate != SAMPLE_RATE:
        raise ReconstructError(f"Unexpected sample rate in {path.name}: {rate}")
    if channels != 1 or width != 2:
        raise ReconstructError(f"Unexpected WAV layout in {path.name}")
    with wave.open(path.open("rb"), "rb") as handle:
        frames = handle.readframes(handle.getnframes())
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, {
        "duration_ms": duration_ms,
        "sample_rate": rate,
        "channels": channels,
        "sample_width": width,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "samples": int(samples.shape[0]),
    }


def reconstruct_session(store, session_id: str, last_sequence: int) -> dict:
    if last_sequence < -1:
        raise ReconstructError("last_sequence is invalid.")
    if last_sequence < 0:
        return {
            "samples": np.zeros(0, dtype=np.float32),
            "duration_ms": 0,
            "audio_bytes": 0,
            "segments": [],
        }
    missing = store._missing(session_id, last_sequence)
    if missing:
        raise ReconstructError(f"Missing audio sequences: {','.join(str(item) for item in missing)}")

    parts: list[np.ndarray] = []
    records: list[dict] = []
    total_bytes = 0
    total_samples = 0
    for sequence in range(last_sequence + 1):
        row = store.segment_record(session_id, sequence)
        path = store._canonical_wav(session_id, sequence)
        if row is None or not path.is_file():
            raise ReconstructError(f"Missing audio for sequence {sequence}")
        samples, facts = pcm_from_wav(path)
        if facts["sha256"] != row["sha256"]:
            raise ReconstructError(f"Checksum mismatch for sequence {sequence}")
        if facts["duration_ms"] != row["duration_ms"]:
            raise ReconstructError(f"Duration mismatch for sequence {sequence}")
        if row["sample_rate"] is not None and facts["sample_rate"] != row["sample_rate"]:
            raise ReconstructError(f"Sample-rate mismatch for sequence {sequence}")
        total_samples += facts["samples"]
        if total_samples > MAX_SAMPLES:
            raise ReconstructError("Meeting audio exceeds the safe reconstruction limit.")
        parts.append(samples)
        total_bytes += facts["bytes"]
        records.append(
            {
                "sequence": sequence,
                "start_ms": row["start_ms"],
                "duration_ms": facts["duration_ms"],
                "sha256": facts["sha256"],
                "bytes": facts["bytes"],
                "samples": facts["samples"],
            }
        )
    audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    if int(audio.shape[0]) != total_samples:
        raise ReconstructError("Reconstructed sample count does not match the source files.")
    return {
        "samples": audio,
        "duration_ms": int(round(total_samples / SAMPLE_RATE * 1000)) if total_samples else 0,
        "audio_bytes": total_bytes,
        "segments": records,
    }
