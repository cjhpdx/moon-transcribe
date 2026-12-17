"""Clean export is derived on demand and does not rewrite the raw transcript."""

from __future__ import annotations

from pathlib import Path

from app.clean import clean_transcript, export_filename, parse_raw

FIXTURES = Path(__file__).parent / "fixtures"


def _raw(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_metadata_and_timestamps_are_removed():
    raw = _raw("jfk-live-check.txt")
    clean = clean_transcript(raw)
    assert "session " not in clean
    assert "started " not in clean
    assert "-->" not in clean
    assert clean.startswith("JFK live check\n")


def test_exact_and_partial_overlap_are_joined():
    raw = """Demo

session aaaaaaaaaaaaaaaa
started 2026-12-04T00:00:00+00:00

[00:00.000 --> 00:02.000] I really like
[00:01.900 --> 00:04.000] I really like old school websites.
[00:10.000 --> 00:12.000] ask not what...
[00:11.500 --> 00:14.000] Ask not what your country can do.
"""
    assert clean_transcript(raw) == (
        "Demo\n\n"
        "I really like old school websites.\n\n"
        "ask not what your country can do.\n"
    )


def test_case_and_punctuation_do_not_block_a_real_overlap():
    raw = """Demo

session aaaaaaaaaaaaaaaa
started 2026-12-04T00:00:00+00:00

[00:00.000 --> 00:04.000] code changes
[00:03.800 --> 00:08.000] changes. What I would like is the interface
"""
    assert clean_transcript(raw) == (
        "Demo\n\n"
        "code changes. What I would like is the interface\n"
    )


def test_genuine_repetition_is_kept():
    raw = """Demo

session aaaaaaaaaaaaaaaa
started 2026-12-04T00:00:00+00:00

[00:02.300 --> 00:02.620] Tonight?
[00:04.960 --> 00:05.220] Tonight?
[00:31.380 --> 00:31.860] Okay.
[00:32.200 --> 00:32.440] Okay.
"""
    clean = clean_transcript(raw)
    assert clean.count("Tonight?") == 2
    assert clean.count("Okay.") == 2


def test_sentence_fragment_and_long_pause():
    raw = _raw("depot-briefing.txt")
    assert clean_transcript(raw) == (
        "Depot briefing\n\n"
        "Before we change the checklist I want to walk through the harbor sensor "
        "layout and the spare batteries\n\n"
        "The dock lights should stay on\n\n"
        "I really like the paper backup for the tide table.\n\n"
        "The current map is fine for the morning shift\n\n"
        "We can add one more column for the spare radios.\n"
    )


def test_empty_transcript():
    assert clean_transcript("") == ""
    assert clean_transcript("   \n") == ""
    titled = "Notes\n\nsession aaaaaaaaaaaaaaaa\nstarted 2026-12-04T00:00:00+00:00\n"
    assert clean_transcript(titled) == "Notes\n"
    assert parse_raw(titled)[1] == []


def test_previously_recorded_meetings_keep_their_raw_text(tmp_path: Path):
    for name in ("jfk-live-check.txt", "depot-briefing.txt", "overlap-sample.txt"):
        source = FIXTURES / name
        original = source.read_text(encoding="utf-8")
        copy = tmp_path / name
        copy.write_text(original, encoding="utf-8")
        clean = clean_transcript(copy.read_text(encoding="utf-8"))
        assert "-->" not in clean
        assert copy.read_text(encoding="utf-8") == original
        assert clean_transcript(original, title="ignored") .split("\n", 1)[0] == original.split("\n", 1)[0]


def test_recorded_jfk_and_overlap_sample_exports():
    assert clean_transcript(_raw("jfk-live-check.txt")) == (
        "JFK live check\n\n"
        "And so, my fellow Americans, ask not what your country can do for you, "
        "ask what you can do for your country.\n"
    )
    sample = clean_transcript(_raw("overlap-sample.txt"))
    assert "at the same time please" not in sample.lower()
    assert "Please." in sample
    assert "BEACON V" in sample
    assert "Beacon 5." in sample
    assert "Got one extra label." in sample


def test_distinct_words_inside_an_overlapping_window_are_kept():
    raw = """Demo

session aaaaaaaaaaaaaaaa
started 2026-12-04T00:00:00+00:00

[00:20.000 --> 00:22.000] hello there
[00:21.600 --> 00:21.900] hello there Bob
[05:28.150 --> 05:30.150] Beacon 5.
[05:30.000 --> 05:30.140] BEACON V
"""
    assert clean_transcript(raw) == (
        "Demo\n\n"
        "hello there Bob\n\n"
        "Beacon 5. BEACON V\n"
    )


def test_copy_and_download_names():
    assert export_filename("Depot briefing", "clean") == "Depot briefing-clean.txt"
    assert export_filename("Depot briefing", "raw") == "Depot briefing-raw.txt"
    assert export_filename("a/b:c", "raw") == "a-b-c-raw.txt"
    assert export_filename("  ", "clean") == "transcript-clean.txt"
    raw = _raw("depot-briefing.txt")
    assert raw == (FIXTURES / "depot-briefing.txt").read_text(encoding="utf-8")
    assert clean_transcript(raw) != raw
