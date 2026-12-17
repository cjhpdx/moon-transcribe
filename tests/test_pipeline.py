from app.pipeline import place_pieces
from app.runtime import Piece


def test_silence_and_overlap_are_dropped():
    pieces = [
        Piece(0.0, 1.0, "already heard", no_speech_prob=0.1),
        Piece(0.0, 1.5, "quiet room", no_speech_prob=0.95),
        Piece(1.2, 3.4, "kept phrase", no_speech_prob=0.05, avg_logprob=-0.2),
    ]
    placed = place_pieces(pieces, overlap_s=2.0, chunk_start_s=15.0)
    assert placed == [(15000, 16400, "kept phrase")]


def test_timestamps_stay_monotonic_across_chunks():
    first = place_pieces(
        [Piece(0.0, 15.0, "opening", no_speech_prob=0.0)],
        overlap_s=0.0,
        chunk_start_s=0.0,
    )
    second = place_pieces(
        [Piece(1.5, 4.0, "continues", no_speech_prob=0.0)],
        overlap_s=2.0,
        chunk_start_s=15.0,
    )
    assert first[0][1] <= second[0][0]
    assert second[0][0] == 15000
