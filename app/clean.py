"""Deterministic clean transcript text.

The stored raw transcript is never rewritten. A clean reading copy drops the
session header and timestamps, removes a repeated prefix only when the next
segment starts inside the previous one or on the chunk boundary, and breaks
paragraphs on a pause of at least four seconds.

Overlap in time is not enough to delete a word. A word stays unless it is part
of that matched prefix. A short alternative hearing inside the previous
segment's window is kept when any of its words differ.
"""

from __future__ import annotations

import re

PAUSE_MS = 4000
BOUNDARY_GAP_MS = 150
LINE_RE = re.compile(r"^\[(\d{2}:\d{2}(?::\d{2})?\.\d{3}) --> (\d{2}:\d{2}(?::\d{2})?\.\d{3})\]\s?(.*)$")
WORD_RE = re.compile(r"[A-Za-z0-9']+")
SESSION_RE = re.compile(r"^session [0-9a-fA-F]{16,}$")
ENGINE_RE = re.compile(r"^engine ([A-Za-z0-9_-]+)$")


def parse_stamp(stamp: str) -> int:
    parts = stamp.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
    else:
        hours = "0"
        minutes, seconds = parts
    whole, milli = seconds.split(".")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(whole)) * 1000 + int(milli)


def transcript_engine(text: str) -> str | None:
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")[:8]:
        match = ENGINE_RE.match(line.strip())
        if match:
            return match.group(1)
    return None


def parse_raw(text: str) -> tuple[str, list[dict]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    title = ""
    entries: list[dict] = []
    if lines and not LINE_RE.match(lines[0]) and any(SESSION_RE.match(line) for line in lines[:6]):
        title = lines[0].strip()
    for line in lines:
        match = LINE_RE.match(line)
        if not match:
            continue
        spoken = re.sub(r"\s+", " ", match.group(3)).strip()
        if not spoken:
            continue
        entries.append(
            {
                "start_ms": parse_stamp(match.group(1)),
                "end_ms": parse_stamp(match.group(2)),
                "text": spoken,
            }
        )
    entries.sort(key=lambda item: (item["start_ms"], item["end_ms"]))
    return title, entries


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(match.group().casefold(), match.start(), match.end()) for match in WORD_RE.finditer(text)]


def _shared_prefix(previous: str, nxt: str) -> int:
    prev_tokens = _tokens(previous)
    next_tokens = _tokens(nxt)
    limit = min(len(prev_tokens), len(next_tokens))
    for size in range(limit, 0, -1):
        if [token[0] for token in prev_tokens[-size:]] == [token[0] for token in next_tokens[:size]]:
            return size
    return 0


def _remainder(text: str, shared: int) -> str:
    words = _tokens(text)
    if shared <= 0:
        return text.strip()
    if shared >= len(words):
        return ""
    return text[words[shared - 1][2] :].strip()


def _comparison(kept: list[dict]) -> str:
    if not kept:
        return ""
    last = kept[-1]["text"]
    if len(_tokens(last)) <= 3 and len(kept) > 1:
        return f"{kept[-2]['text']} {last}"
    return last


def _technical_repeat(previous: dict, nxt: dict) -> bool:
    gap = nxt["start_ms"] - previous["end_ms"]
    overlaps = nxt["start_ms"] < previous["end_ms"]
    contained = nxt["start_ms"] >= previous["start_ms"] and nxt["end_ms"] <= previous["end_ms"] + 200
    return overlaps or contained or gap <= BOUNDARY_GAP_MS


def _append(base: str, addition: str, *, continued: bool) -> str:
    addition = addition.strip()
    if not addition:
        return base
    if not base:
        return addition
    if continued and base.endswith("..."):
        base = base[:-3].rstrip()
    elif continued and base.endswith("…"):
        base = base[:-1].rstrip()
    if addition[0] in ".,;:!?":
        return base + addition
    return f"{base} {addition}"


def clean_entries(entries: list[dict], *, dedupe_overlap: bool = True) -> str:
    kept: list[dict] = []
    continued: list[bool] = []
    for entry in entries:
        text = entry["text"]
        did_continue = False
        if dedupe_overlap and kept and _technical_repeat(kept[-1], entry):
            shared = _shared_prefix(_comparison(kept), text)
            if shared:
                text = _remainder(text, shared)
                did_continue = True
        text = text.strip()
        if not text:
            continue
        kept.append({"start_ms": entry["start_ms"], "end_ms": entry["end_ms"], "text": text})
        continued.append(did_continue)

    paragraphs: list[str] = []
    current = ""
    previous: dict | None = None
    for entry, did_continue in zip(kept, continued):
        if previous is not None and entry["start_ms"] - previous["end_ms"] >= PAUSE_MS and current:
            paragraphs.append(current.strip())
            current = entry["text"]
        else:
            current = _append(current, entry["text"], continued=did_continue)
        previous = entry
    if current.strip():
        paragraphs.append(current.strip())
    return "\n\n".join(paragraphs)


def clean_transcript(raw: str, title: str = "") -> str:
    parsed_title, entries = parse_raw(raw)
    heading = (parsed_title or title or "").strip()
    # Native long-form results are already continuous. Do not run chunk-overlap dedup.
    body = clean_entries(entries, dedupe_overlap=transcript_engine(raw) != "longform")
    if heading and body:
        return f"{heading}\n\n{body}\n"
    if heading:
        return f"{heading}\n"
    if body:
        return f"{body}\n"
    return ""


def export_filename(title: str, kind: str) -> str:
    base = re.sub(r'[\\/:*?"<>|]+', "-", (title or "").strip()).strip() or "transcript"
    return f"{base}-{kind}.txt"
