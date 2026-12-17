# Moon Transcribe

Moon Transcribe is a locally hosted meeting transcription application. It records in the browser, transcribes on an NVIDIA GPU, and keeps the audio and transcript on the machine that runs it. It is a self-hosted replacement for a commercial transcription service: there is no account, no upload to a vendor, and no cloud inference.

The browser shows a provisional transcript while you talk. When you press Stop, the service rebuilds the original recording and runs one long-form pass over the whole meeting. That pass replaces the provisional text. A meeting left titled `Note` can then receive a short automatic title.

Moon Transcribe is released under the [MIT license](LICENSE). `samples/jfk.flac` is the public-domain speech clip included in OpenAI Whisper's test suite, and this copy has the same SHA-256. The Python packages in `requirements.txt` remain under their own licenses.

## Architecture

```mermaid
flowchart TB
  mic[Microphone]
  page[Browser page]
  idb[IndexedDB]
  api[FastAPI over HTTPS]
  db[(SQLite)]
  wav[WAV files]
  worker[Single worker]
  whisper[Faster-Whisper Turbo]
  llama[Optional title model]

  mic --> page
  page --> idb
  page -->|15 second WAV chunks and Stop| api
  api --> db
  api --> wav
  worker --> db
  worker --> wav
  worker -->|provisional chunks, then one long-form pass| whisper
  worker -->|after a complete Note meeting| llama
```

The page and the worker share no process. The page keeps each captured chunk until the server acknowledges it. The worker is the only thing that calls a model, and it holds one GPU lock so live transcription and the final pass never run together.

## Stack

| Piece | Choice |
| --- | --- |
| Browser | Static page, no framework. Capture is 16 kHz, mono, 16-bit PCM. |
| Service | Python, FastAPI, Uvicorn, HTTPS |
| Data | SQLite in WAL mode, plus one WAV per chunk |
| Transcription | Faster-Whisper `turbo`, CUDA, float16. CPU fallback is disabled. |
| Titles | Optional. Qwen2.5-7B-Instruct Q4_K_M through llama.cpp. |
| Runtime | Docker, NVIDIA Container Toolkit, CDI device `nvidia.com/gpu=all` |

Live chunks are 15 seconds. For every chunk after the first, the worker prepends the last two seconds of the previous chunk in memory so a word on the cut is heard whole. Those two seconds are not stored. The final pass concatenates the stored WAV files in order and does not add that overlap back.

Long-form settings are fixed: English, voice-activity detection with threshold 0.3, previous-text conditioning off, and word timestamps on. Meetings longer than about three hours are refused.

## Recording and recovery

1. Start creates a session titled `Note` unless you type another title first. A typed title is treated as manual and is never replaced.
2. The page writes each 15 second WAV to IndexedDB, then uploads it. A failed or refused upload stays unacknowledged and is retried.
3. The next sequence is the highest of the server's next sequence, the saved counter, and one past the highest chunk the page or the server already knows. Resume and a later recording on the same session do not reuse a sequence.
4. Stop waits until every local chunk is acknowledged. It then sends a final sequence that covers those chunks. If the server reports that the boundary is short, the page reconciles once and retries only with a higher boundary.
5. The server rejects a boundary below the highest stored sequence, a gap inside the requested range, or a file whose checksum, layout, sample count, or duration does not match. The session stays active, and that rejection does not delete audio.
6. After the transcript file and the word-timestamp file are written and non-empty, source audio is deleted only when retention is off. Retention is unchecked by default.

Archived duration comes from the verified sample count at 16 kHz, not from the browser timer.

## Titles

Title generation runs only after a complete long-form transcript is published, and only when the title is still `Note` and has not been renamed. The weights load when the GPU has room, the process exits, and the memory is released. A failed or rejected title leaves `Note`. The title model does not share the GPU with Whisper and does not fall back to CPU.

Validation rejects an empty title, an internal line break, more than 80 characters, control characters, and leftover special-token markers. Spoken words can still influence a title that passes those checks. The page inserts titles as text, not HTML.

## Tests

The suite has 72 tests:

- Browser sequence reconciliation, including a recovered tail that must advance the counter before Stop.
- A stale Stop, a missing chunk, uploads that arrive during finalization, and repeated Stop.
- Retention on and off, and deletion only after the transcript and word timestamps exist.
- Clean export, which drops timestamps and a repeated overlap prefix while keeping a different word inside the same time window.
- CUDA tests for model load, a public-domain speech sample, native long-form, and a recovered second chunk.
- An optional negation check and an optional title pass. Those two skip unless their local fixtures are mounted.

GPU tests are skipped unless `MOON_GPU=1`. The negation test and the title test also skip when their local files are absent. A run on the development GPU, with the speech sample, the negation fixture, and the title model mounted, reported `72 passed in 44.71s` and skipped nothing.

## Run

You need Linux, Docker, an NVIDIA GPU, the NVIDIA Container Toolkit, and a TLS certificate and key. The service binds to `127.0.0.1:8765` and has no login. Keep it on the loopback interface.

```bash
cp .env.example .env
# Edit .env. Put Whisper weights in ./models/hub and a certificate pair in ./secrets.
docker compose build
docker compose up -d
```

Open `https://127.0.0.1:8765`. Trust the certificate in your browser.

The image sets `HF_HUB_OFFLINE=1`. Download the Faster-Whisper `turbo` weights into `models/hub` before the first start. `models/`, `data/`, and `secrets/` are gitignored.

Title generation is optional. Build with your own CUDA llama.cpp image, mounted GGUF directory, and the paths in `.env`:

```bash
docker compose build --build-arg LLAMA_IMAGE=your-llama-cuda-image:tag
```

`docker compose build` copies `/opt/llama` from `LLAMA_IMAGE`, so that image has to exist before the build. Without a mounted title model, transcription still runs and meetings stay titled `Note` or whatever you typed.

`samples/jfk.flac` is a short public-domain speech clip used by the CUDA tests.

### Checks

Health and readiness:

```bash
curl -k https://127.0.0.1:8765/health
curl -k https://127.0.0.1:8765/ready
```

The regression suite, from a container that can see the GPU and the model cache:

```bash
docker run --rm --device nvidia.com/gpu=all --entrypoint bash \
  -e MOON_GPU=1 -e HF_HUB_OFFLINE=1 -e MOON_MODEL_CACHE=/models/hub \
  -v "$PWD":/app -v "$PWD/models":/models:ro -v "$PWD/samples/jfk.flac":/samples/jfk.flac:ro \
  -w /app moon-transcribe:2.0 \
  -lc 'apt-get update -qq && apt-get install -y -qq nodejs && python -m pytest -q'
```

The sequence test needs Node. The negation test needs `MOON_RC001_PCM` pointed at a local float32 file. The title test needs `MOON_TITLE_MODEL`. Missing fixtures skip. They do not fail the rest of the suite.

## Screenshots

These pages were served from a throwaway process with invented meetings. They are not recordings from the development machine.

![Recorder ready, with synthetic meetings listed underneath](docs/screenshots/recorder.png)

![A synthetic transcript open in the console](docs/screenshots/transcript.png)

![Archive search over the same synthetic meetings](docs/screenshots/archive.png)

## Limits

- English only. One GPU. One transcription at a time.
- There is no user account. Do not publish port 8765 on a network you do not control.
- Historical meetings whose source audio was deleted cannot be checked for a short final boundary.
- A generated title can follow wording in the transcript.
- The optional title path requires you to supply llama.cpp and the GGUF. Neither is in this repository.
