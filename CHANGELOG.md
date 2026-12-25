# Changelog

All notable changes to **Bloodstream** are documented in this file.

## [0.1.0] - 2026-12-25

Initial public release of **Bloodstream** — a Pure-Blood DeepStream-class CPU video streaming, AI inference, multi-camera orchestration, and spatial analytics pipeline.

### Highlights
- **Pure-Blood Typed Video Pipeline Core**: `Pix` (`Gray8`, `Rgb24`, `NV12`, `RGBA`, `Decoded`), zero-refcount linear `FramePool<F>` / `SlotEdge` / `FrameEdge`, monomorphized AVX2 SIMD pixel filters (`invert`, `brighten`, `darken`, `threshold`), concurrent `--tee` fan-out, live `--reconfig`, `--av-sync`, `--metrics`, and JSON `--config`.
- **Zero-Dependency Pure-Blood AOT Inference Engines**:
  - **YOLOv8n (`.bsy`)**: Stock 63-Conv YOLOv8n at any stride-32 resolution (`--aot-size 64..2048`) with `VNY80004` (`turbo` FP32 `4×24` + Winograd `F(4x4)` + sparse Detect head), `VNY80005` (`vpmadd` 41-layer 256-bit `vpmaddwd`, 16.5 MB), `VNY80006` (`turbo-rgb` full-color 3-ch stem), and `VNY80007` (`vpmadd-rgb` 16.5 MB full-color 41-layer `vpmaddwd`).
  - **General ONNX AOT Compiler & Runtime (`tools/compile_onnx.py` → `.bsm`)**: Static-liveness DAG engine supporting FP32, QDQ (`QuantizeLinear`/`DequantizeLinear`), dynamic `ConvInteger`, and `QLinear*` ONNX graphs, plus Vision Transformer / YOLOv11 attention ops (`Transpose`, `BatchedMatMul`, `Softmax`, `LayerNorm`, `Elemwise` + AVX2 `GELU`, `Pad`) and zero-alloc `PGIE → SGIE` ROI classification cascades.
- **DeepStream-Class Multi-Camera, Tracking, OSD & Analytics**:
  - Zero-alloc Pure-Blood ByteTrack + constant-velocity Kalman tracking (`--track`, `--infer-interval N`).
  - Zero-alloc AVX2 SIMD On-Screen Display (`--osd`) on `Gray8`, `RGBA`, and `Rgb24`.
  - Lockstep `StreamMux` (`--multi-in`, `--batch-size B`, `--batch-timeout-us`) with fault-isolated per-camera exponential-backoff `--reconnect N`.
  - AVX2 `StreamTiler` & `StreamTilerRgb24` (`--tile WxH`) with native-resolution per-cell OSD & HUD.
  - Zero-alloc `nvdsanalytics`-style polygon/rect `--zone` occupancy/dwell and directional `--line` tripwire counters with OSD overlays and JSONL enrichment.
- **Sinks & Release Hardening**:
  - Native H.264 `yuv420p` `.mp4` (`+faststart`) recorder (`--sink file:out.mp4`), H.264 RTSP publisher (`--sink rtsp://...`), 24-bit truecolor ANSI terminal preview (`--preview`), and `--fakesink`.
  - `--help` / `--version`, startup `x86-64-v3` (AVX2/FMA/F16C) CPUID guard, graceful `SIGINT`/`SIGTERM` MP4 trailer finalization, strict `.bsm`/`.bsy` header validation, FFmpeg 4/5/6/7 C API compatibility, `scripts/demo.sh`, `scripts/release.sh` (tarball + `SHA256SUMS.txt`), validated `examples/*.json` pipelines, `Dockerfile`, and GitHub Actions CI.
