# Contributing to Bloodstream

Contributions are welcome! Bloodstream is written in **Pure Blood** (`anomalyco/blood`) with a thin C FFI strictly limited to FFmpeg demuxing/decoding/muxing and optional `dlopen` hooks for CUDA / ONNX Runtime.

## Core Engineering Rules
1. **Keep AI, tracking, OSD, tiling, muxing, and analytics 100% Pure Blood.** Do not add C wrappers for inference or CV kernels.
2. **Zero steady-state heap allocations** on per-frame hot paths (`OSD`, `StreamTiler`, `AnalyticsEngine`, `Tracker`). Verify with `@budget(max_heap_allocs: 0)` unit tests.
3. **Never use `@overflow(wrap)` on loop or index arithmetic** (it strips LLVM `nuw` flags and defeats bounds-check elimination).
4. **Keep the quality gate green** before opening a PR:
   ```sh
   blood check
   blood lint          # must report 0 lint findings
   make test           # release build + blood lint + blood test --release + pipeline integration
   ```

## Prerequisites
- Linux x86-64 CPU with AVX2 + FMA + F16C (`x86-64-v3`)
- [Blood 0.0.19](https://github.com/anomalyco/blood) & Clang 18
- FFmpeg development headers (`libavformat-dev libavcodec-dev libavutil-dev libswscale-dev`) and `ffmpeg` CLI (`libx264`)
- Python 3 + `numpy` (for offline AOT model compilation and integration tests)
