"""Place chunk transcripts on the meeting timeline.

Each upload is an independently decodable WAV. For every chunk after the first,
the last two seconds of the previous chunk are prepended so a word that crosses
the cut is heard whole. Text that ends inside that overlap was already emitted
with the previous chunk and is dropped.
"""

from __future__ import annotations

from app.runtime import Piece

OVERLAP_S = 2.0
SAMPLE_RATE = 16000
NO_SPEECH_THRESHOLD = 0.6
MIN_LOGPROB = -1.0


def place_pieces(
    pieces: list[Piece],
    overlap_s: float,
    chunk_start_s: float,
) -> list[tuple[int, int, str]]:
    placed: list[tuple[int, int, str]] = []
    for piece in pieces:
        text = piece.text.strip()
        if not text:
            continue
        if piece.no_speech_prob >= NO_SPEECH_THRESHOLD:
            continue
        if piece.avg_logprob < MIN_LOGPROB:
            continue
        if piece.end <= overlap_s + 0.02:
            continue
        start = max(piece.start, overlap_s)
        end = piece.end
        if end - start < 0.05:
            continue
        start_s = chunk_start_s + (start - overlap_s)
        end_s = chunk_start_s + (end - overlap_s)
        if end_s <= start_s:
            continue
        placed.append((int(round(start_s * 1000)), int(round(end_s * 1000)), text))
    return placed


def with_overlap(
    current: "np.ndarray",
    previous: "np.ndarray | None",
) -> tuple["np.ndarray", float]:
    import numpy as np

    if previous is None or len(previous) == 0:
        return current, 0.0
    tail_n = min(len(previous), int(OVERLAP_S * SAMPLE_RATE))
    overlap_s = tail_n / SAMPLE_RATE
    return np.concatenate([previous[-tail_n:], current]), overlap_s
