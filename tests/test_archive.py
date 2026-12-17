"""Transcript archive listing, search, and pagination."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.store import Store
from test_service import StubEngine, finish, upload, wait_for
from wavutil import wav_bytes


def _make_meeting(client, title: str) -> str:
    session_id = client.post("/api/sessions", json={"title": title}).json()["id"]
    assert upload(client, session_id, 0, 0, wav_bytes(0.2, frequency=440)).status_code == 200
    final = finish(client, session_id, 0)
    assert final["status"] == "finalized"
    return session_id


def test_transcript_archive_search_and_pagination(tmp_path: Path):
    store = Store(tmp_path)
    engine = StubEngine()
    with TestClient(create_app(store, engine)) as client:
        ids = [
            _make_meeting(client, "Alpha standup"),
            _make_meeting(client, "Beta review"),
            _make_meeting(client, "Alpha planning"),
        ]
        all_listed = client.get("/api/transcripts").json()
        assert all_listed["total"] == 3
        assert len(all_listed["transcripts"]) == 3
        assert [item["id"] for item in all_listed["transcripts"]] == list(reversed(ids))

        page = client.get("/api/transcripts", params={"limit": 2, "offset": 0}).json()
        assert page["total"] == 3
        assert page["limit"] == 2
        assert page["offset"] == 0
        assert len(page["transcripts"]) == 2
        assert page["transcripts"][0]["id"] == ids[2]
        assert page["transcripts"][1]["id"] == ids[1]

        page2 = client.get("/api/transcripts", params={"limit": 2, "offset": 2}).json()
        assert page2["total"] == 3
        assert len(page2["transcripts"]) == 1
        assert page2["transcripts"][0]["id"] == ids[0]

        search = client.get("/api/transcripts", params={"q": "alpha"}).json()
        assert search["total"] == 2
        assert search["q"] == "alpha"
        titles = {item["title"] for item in search["transcripts"]}
        assert titles == {"Alpha standup", "Alpha planning"}

        limited = client.get("/api/transcripts", params={"limit": 5}).json()
        assert limited["total"] == 3
        assert len(limited["transcripts"]) == 3

        assert client.get("/archive").status_code == 200
        assert b"Transcript archive" in client.get("/archive").content

        bad = client.get("/api/transcripts", params={"limit": 0})
        assert bad.status_code == 400


def test_main_page_links_to_archive(tmp_path: Path):
    store = Store(tmp_path)
    with TestClient(create_app(store, StubEngine())) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert b'href="/archive"' in page.content
        assert b"System diagnostics" in page.content
        assert b"<details" in page.content
        assert b'id="recoverable" hidden' in page.content
        assert b"authorized to keep" not in page.content
        assert b'value="Note"' in page.content
