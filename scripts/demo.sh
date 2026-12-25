#!/usr/bin/env bash
set -euo pipefail

# One-command Bloodstream demo: generates a test clip (or uses $1),
# compiles any local YOLOv8n ONNX model if present, and records a playable MP4.

BIN="./bloodstream"
if [ ! -x "$BIN" ]; then
  echo "Building bloodstream..."
  make build
fi

"$BIN" --version

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

INPUT="${1:-$TMP_DIR/test_input.mp4}"
if [ ! -f "$INPUT" ]; then
  echo "Generating 3-second 720p30 H.264 sample clip..."
  ffmpeg -nostdin -loglevel error -f lavfi -i "testsrc2=size=1280x720:rate=30" \
    -t 3 -c:v libx264 -preset ultrafast -pix_fmt yuv420p "$INPUT"
fi

OUT="${2:-bloodstream_demo.mp4}"
echo "Running native full-color Bloodstream pipeline -> $OUT ..."
"$BIN" --color --metrics --sink "file:$OUT" "$INPUT" 90
echo "Done! Recorded playable H.264 MP4: $OUT"
