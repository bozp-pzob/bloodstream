#!/usr/bin/env bash
set -euo pipefail

# One-command Bloodstream demo: generates a 3-second 720p30 H.264 sample clip
# (or uses $1) and records a playable full-color H.264 MP4 via native Rgb24.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -d "$ROOT_DIR/.deps/lib" ]; then
  export PATH="$ROOT_DIR/.deps:$ROOT_DIR/.deps/usr/bin:$PATH"
  export LD_LIBRARY_PATH="$ROOT_DIR/.deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [ -x "./bloodstream" ]; then
  BIN="./bloodstream"
elif [ -x "$ROOT_DIR/bloodstream" ]; then
  BIN="$ROOT_DIR/bloodstream"
elif command -v bloodstream >/dev/null 2>&1; then
  BIN="bloodstream"
else
  echo "Building bloodstream..."
  (cd "$ROOT_DIR" && make build)
  BIN="$ROOT_DIR/bloodstream"
fi

"$BIN" --version

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [ -n "${1:-}" ]; then
  INPUT="$1"
  if [ ! -f "$INPUT" ]; then
    echo "Error: input file not found: $INPUT" >&2
    exit 1
  fi
else
  INPUT="$TMP_DIR/test_input.mp4"
  echo "Generating 3-second 720p30 H.264 sample clip..."
  ffmpeg -nostdin -loglevel error -f lavfi -i "testsrc2=size=1280x720:rate=30" \
    -t 3 -c:v libx264 -preset ultrafast -pix_fmt yuv420p "$INPUT"
fi

OUT="${2:-bloodstream_demo.mp4}"
echo "Running native full-color Bloodstream pipeline -> $OUT ..."
"$BIN" --color --metrics --sink "file:$OUT" "$INPUT" 90
echo "Done! Recorded playable H.264 MP4: $OUT"
