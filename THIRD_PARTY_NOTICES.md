# Third-Party Notices

Bloodstream is written 100% in Pure Blood and licensed under the MIT License (see [LICENSE](LICENSE)).

## Runtime Dependencies

The compiled `bloodstream` binary has **zero external library dependencies** beyond the system C library:

1. **System C Library (`libc.so.6`)**
   - Dynamically linked by the host Linux operating system (`readelf -d ./bloodstream | grep NEEDED` reports only `libc.so.6`).
   - No FFmpeg (`libavcodec`, `libavformat`, `libavutil`, `libswscale`), no `libx264`, no `libonnxruntime`, and no GPU driver libraries are linked or loaded.

## Build & Optional Tooling

2. **Blood Compiler (`anomalyco/blood`)**
   - Used as the build toolchain (`blood build --release`). See https://github.com/anomalyco/blood for toolchain licensing.

3. **Optional Python Utilities (`tools/`, `tests/`)**
   - Not required to build or run `bloodstream` (including `scripts/demo.sh`, `bloodstream compile`, and `--onnx`).
   - `tools/compile_yolov8.py` (Python 3 + NumPy) is provided optionally for building specialized `.bsy` YOLOv8n bundles; `tests/pipeline.py` uses `ffmpeg` CLI and `mediamtx` only as external test oracles during development and CI.
