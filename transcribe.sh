#!/usr/bin/env bash
# Run one transcription through CDI.
# GPU access is --device nvidia.com/gpu=all. This does not change the Docker daemon.
set -euo pipefail

offline=0
if [[ "${1:-}" == "--offline" ]]; then
  offline=1
  shift
fi

if [[ $# -lt 1 ]]; then
  echo "usage: transcribe.sh [--offline] audio-file [transcribe.py args...]" >&2
  exit 2
fi

audio=$(realpath "$1")
shift
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$root/models" "$root/output"

network=()
environment=()
mode=()
if [[ "$offline" -eq 1 ]]; then
  network=(--network none)
  environment=(-e HF_HUB_OFFLINE=1)
  mode=(--local-files-only)
fi

exec docker run --rm \
  --device nvidia.com/gpu=all \
  "${network[@]}" \
  "${environment[@]}" \
  -e HF_HOME=/models \
  -e HUGGINGFACE_HUB_CACHE=/models/hub \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -v "$root/models:/models" \
  -v "$audio:/input/audio:ro" \
  -v "$root/output:/output" \
  --entrypoint python \
  moon-transcribe:2.0 \
  /app/transcribe.py \
  /input/audio \
  "${mode[@]}" \
  "$@"
