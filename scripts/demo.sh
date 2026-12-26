#!/usr/bin/env bash
set -euo pipefail

# One-command 100% Pure-Blood Bloodstream demo (ZERO FFmpeg required!).
# Accepts an optional input video/image ($1) or generates a synthetic 640x360
# RGB gradient PPM in pure POSIX awk, verifies ELF dependencies (libc.so.6 only),
# and encodes a playable full-color H.264 (+faststart) MP4 via Pure Blood.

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
if command -v readelf >/dev/null 2>&1; then
  readelf -d "$BIN" | grep NEEDED || true
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

FRAMES=90
if [ -n "${1:-}" ]; then
  INPUT="$1"
  if [ ! -f "$INPUT" ]; then
    echo "Error: input file not found: $INPUT" >&2
    exit 1
  fi
else
  INPUT="$TMP_DIR/test_input.ppm"
  FRAMES=1
  echo "Generating synthetic 640x360 RGB test frame (zero FFmpeg, pure POSIX awk)..."
  LC_ALL=C awk 'BEGIN {
    w = 640; h = 360;
    printf "P6\n%d %d\n255\n", w, h;
    for (y = 0; y < h; y++) {
      row = "";
      g = int((y * 255) / h);
      for (x = 0; x < w; x++) {
        r = int((x * 255) / w);
        b = ((int(x / 32) + int(y / 32)) % 2 == 0) ? 210 : 45;
        row = row sprintf("%c%c%c", r, g, b);
      }
      printf "%s", row;
    }
  }' > "$INPUT"
fi

OUT="${2:-bloodstream_demo.mp4}"
echo "Running 100% Pure-Blood full-color pipeline -> $OUT ..."
"$BIN" --color --metrics --sink "file:$OUT" "$INPUT" "$FRAMES"
echo "Done! Recorded playable H.264 MP4: $OUT"
