"""Small WAV fixtures for the service tests."""

from __future__ import annotations

import io
import math
import struct
import wave


def wav_bytes(duration_s: float = 0.25, rate: int = 16000, frequency: float = 0.0) -> bytes:
    count = max(1, int(duration_s * rate))
    frames = bytearray()
    for index in range(count):
        if frequency:
            sample = int(0.2 * 32767 * math.sin(2 * math.pi * frequency * index / rate))
        else:
            sample = 0
        frames += struct.pack("<h", sample)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)
    return buffer.getvalue()
