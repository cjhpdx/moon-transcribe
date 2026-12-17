#!/usr/bin/env bash
# Copy a public snapshot of this tree. Does not commit, push, or touch Docker.
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: scripts/export-public.sh DEST" >&2
  exit 2
fi

dest=$(mkdir -p -- "$1" && cd -- "$1" && pwd)
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ "$dest" == "$root" || "$dest" == "$root"/* ]]; then
  echo "DEST must be outside the repository." >&2
  exit 2
fi

rsync -a \
  --exclude '.git/' \
  --exclude '.env' \
  --exclude 'docs/private/' \
  --exclude 'data/' \
  --exclude 'models/' \
  --exclude 'secrets/' \
  --exclude 'output/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude '*.sqlite' \
  --exclude '*.sqlite-*' \
  --exclude '*.wav' \
  --exclude '*.gguf' \
  --exclude '*.npy' \
  "$root/" "$dest/"

if find "$dest" -name '.env' -o -name '*.wav' -o -name '*.gguf' -o -name '*.sqlite' -o -path '*/docs/private/*' | grep -q .; then
  echo "Export still contains private files." >&2
  exit 1
fi

echo "Exported a public snapshot to $dest"
echo "Review it, then create a new repository there. Do not push this private history."
