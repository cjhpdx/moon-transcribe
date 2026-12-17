# Release notes

## v0.6.0

Automatic titles, and a finalization boundary that covers every stored chunk. The Whisper model and long-form settings are unchanged.

A new meeting starts as `Note`. After a complete long-form transcript is published, a meeting that is still titled `Note` and has not been renamed can receive one title from Qwen2.5-7B-Instruct Q4_K_M. The weights load only when the GPU has room, then unload. A failed or rejected result leaves `Note`. A hand-entered title is left as written. The title pass does not share the GPU with Whisper.

A host power loss during a recording showed a second failure mode. After the browser came back, it uploaded the locally stored tail and left its sequence counter behind that tail. Stop then asked the server to finalize an earlier sequence. The server accepted the short boundary. Retention kept the omitted files; with retention off, the old success path would have deleted every WAV in the session directory, including the tail.

The page now takes the next sequence from the server, its saved counter, and the highest known chunk. Unacknowledged audio stays in browser storage and blocks Stop. The server rejects a short boundary, a gap, or a checksum, layout, sample-count, or duration mismatch, and leaves the session active. An upload that arrives after finalization has started is refused and is not stored. Archived duration comes from the verified sample count. Source audio is removed only when retention is off, the boundary includes every stored sequence, and the transcript and word-timestamp files are already written and non-empty.

The restored recording used the existing long-form pass. Its title was not regenerated.

Known limitations:

- Meetings whose source audio and segment rows were deleted cannot be checked for a short boundary.
- Unacknowledged audio stays in the browser until the page can upload it. A short Stop does not delete server audio.
- Meetings longer than about three hours are refused.
- A generated title can still follow wording in the transcript. Validation rejects an empty title, an internal line break, more than 80 characters, control characters, and leftover special-token markers, and then leaves `Note`.
- The v0.5.2 limitations still apply where they do not conflict with this section.

## v0.5.2

Meeting page cleanup. The transcription engine is unchanged. Automatic title generation is not included in this version.

New meetings start with the title `Note`. Rename updates the session title and the first line of a stored transcript. The recoverable-meetings heading is hidden unless a session is still active or finalizing. The retention checkbox stays unchecked by default.

## v0.5.1

The main page lists the five most recent completed meetings and links to a transcript archive with title search and 25-meeting pages. Archive entries show local dates and times, duration, audio availability, Raw and Clean downloads, and retained-audio deletion.

Queue depth counts provisional chunks on active meetings and meetings waiting for long-form. Obsolete provisional rows on finalized meetings are excluded from that count and are not deleted.

## v0.5.0

Native long-form finalization. Live chunk transcription stays provisional until Stop. The worker then reconstructs continuous PCM without the in-memory overlap and runs one Faster-Whisper long-form pass: CUDA float16, English, VAD threshold 0.3, previous-text conditioning off, word timestamps on. The provisional transcript is replaced by that result. Source audio is kept until the pass succeeds.

## v0.4.0

Optional per-meeting source-audio retention, off by default. Retained audio is the original uploaded WAV files, not the two-second overlap. A later delete asks for confirmation and does not change the transcript.

## v0.3.0

Optional clean transcript export. The stored timestamped transcript is unchanged. Clean drops the session header and timestamps, joins a repeated prefix across an overlap, and starts a paragraph after a pause of at least four seconds. A different word inside the overlap is kept.

## v0.2.0

Classic browser page, measured diagnostics, and local WAV upload to the transcription service.

## v0.1.0

Local Faster-Whisper transcription on CUDA. CPU fallback is disabled.
