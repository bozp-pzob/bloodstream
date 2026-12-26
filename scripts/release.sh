#!/usr/bin/env bash
set -euo pipefail

# Bloodstream production release packager.
# Runs full static checks, release build, unit + pipeline integration suites,
# assembles bloodstream-${VERSION}-linux-x86_64.tar.gz, and verifies SHA256SUMS.txt.

VERSION="v0.1.0"
OUT_DIR="dist"

usage() {
  cat <<'EOF'
Usage: scripts/release.sh [OPTIONS]

Options:
  --version VERSION   Release version tag (default: v0.1.0)
  --out-dir DIR       Output directory for tarball & SHA256SUMS.txt (default: dist)
  -h, --help          Show this help message and exit
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { echo "Error: --version requires an argument" >&2; exit 1; }
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --out-dir)
      [ "$#" -ge 2 ] || { echo "Error: --out-dir requires an argument" >&2; exit 1; }
      OUT_DIR="$2"
      shift 2
      ;;
    --out-dir=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [ -z "$VERSION" ] || [ -z "$OUT_DIR" ]; then
  echo "Error: --version and --out-dir must be non-empty" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

if [ -x "$ROOT_DIR/.deps/blood" ]; then
  export PATH="$ROOT_DIR/.deps:$ROOT_DIR/.deps/usr/bin:$PATH"
  export LD_LIBRARY_PATH="$ROOT_DIR/.deps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

mkdir -p "$OUT_DIR"
OUT_ABS="$(cd "$OUT_DIR" && pwd)"

echo "==> [1/5] Running blood check & blood lint..."
blood check
blood lint

echo "==> [2/5] Building release binary..."
make build
./bloodstream --version

echo "==> [3/5] Running release unit test suite..."
blood test --release

echo "==> [4/5] Running file pipeline integration suite..."
python3 tests/pipeline.py file
if [ -f tests/test_compilers.py ]; then
  echo "==> Running Python AOT compiler tests..."
  python3 tests/test_compilers.py
fi

echo "==> [5/5] Assembling release tarball..."
PKG_NAME="bloodstream-${VERSION}-linux-x86_64"
TARBALL_NAME="${PKG_NAME}.tar.gz"
STAGE_PARENT="$(mktemp -d)"
trap 'rm -rf "$STAGE_PARENT"' EXIT

PKG_DIR="$STAGE_PARENT/$PKG_NAME"
mkdir -p "$PKG_DIR/tools" "$PKG_DIR/examples" "$PKG_DIR/scripts"

cp -p bloodstream "$PKG_DIR/bloodstream"
chmod +x "$PKG_DIR/bloodstream"

# Copy tools/ excluding __pycache__ and compiled bytecode.
(
  cd tools
  find . -maxdepth 1 -mindepth 1 ! -name '__pycache__' ! -name '*.pyc' -exec cp -Rp {} "$PKG_DIR/tools/" \;
)
find "$PKG_DIR/tools" -type d -name '__pycache__' -exec rm -rf {} +
find "$PKG_DIR/tools" -type f -name '*.pyc' -delete

cp -Rp examples/. "$PKG_DIR/examples/"
cp -p scripts/demo.sh "$PKG_DIR/scripts/demo.sh"
chmod +x "$PKG_DIR/scripts/demo.sh"

for doc in LICENSE THIRD_PARTY_NOTICES.md README.md BENCHMARKS.md RELEASE_NOTES.md CHANGELOG.md; do
  cp -p "$doc" "$PKG_DIR/$doc"
done

tar -czf "$OUT_ABS/$TARBALL_NAME" -C "$STAGE_PARENT" "$PKG_NAME"

(
  cd "$OUT_ABS"
  sha256sum "$TARBALL_NAME" > SHA256SUMS.txt
  sha256sum -c SHA256SUMS.txt
)

echo "Release artifact ready: $OUT_ABS/$TARBALL_NAME"
echo "Checksums verified:     $OUT_ABS/SHA256SUMS.txt"
