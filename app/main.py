"""Serve Moon Transcribe over HTTPS."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn

from app.api import create_app
from app.runtime import WhisperEngine
from app.store import Store


def main() -> None:
    data = Path(os.environ.get("MOON_DATA", "/data"))
    cert = os.environ.get("MOON_CERT", "/certs/server.crt")
    key = os.environ.get("MOON_KEY", "/certs/server.key")
    if not Path(cert).is_file() or not Path(key).is_file():
        raise SystemExit(f"TLS certificate or key is missing ({cert}, {key}).")
    store = Store(data)
    engine = WhisperEngine(cache_dir=os.environ.get("MOON_MODEL_CACHE", "/models/hub"))
    app = create_app(store, engine, load_on_start=True)
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("MOON_PORT", "8765")),
        ssl_certfile=cert,
        ssl_keyfile=key,
        log_level="info",
    )


if __name__ == "__main__":
    main()
