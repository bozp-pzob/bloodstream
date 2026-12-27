# Changelog

All notable changes to **Bloodstream** are documented in this file.

## [0.1.0] - 2026-12-26

Initial public release of **Bloodstream** — a **100% Pure-Blood** CPU video streaming, H.264 codec, AI inference, multi-camera orchestration, and spatial analytics engine in a **single `<4 MB` binary with zero external dependencies**.

### Highlights
- **100% Pure-Blood Binary (Zero C, Zero FFmpeg, Zero ONNX Runtime)**:
  - **67,288 lines of Blood** across 36 `.blood` files (35 source modules + `package.blood`), **0 C files**, **0 external runtime dependencies** (standard OS `libc.so.6` only), single **`<4 MB`** release binary (`3.77 MiB`, `1.77 MiB` tarball), MIT license throughout.
- **Pure-Blood ITU-T H.264 Codec (`h264_bitstream.blood`, `h264_recon.blood`, `h264_decode.blood`, `h264_encode.blood`)**:
  - 8-bit 4:2:0 progressive Baseline / Main / High Profile H.264 decoder (SPS/PPS, CAVLC & all 460 CABAC contexts, 4×4 & 8×8 IDCT/Hadamard, all Intra modes, quarter-pel Luma / eighth-pel Chroma MC, weighted uni/bipred, DPB + POC B-frame reordering, Section 8.7 deblocking, and explicit rejection of unsupported 10-bit/4:2:2/interlaced/FMO/SP-SI streams), verified bit-exact against FFmpeg across High-Profile B-frame streams.
  - Pure-Blood H.264 Constrained Baseline encoder (`H264Encoder`, I+P+`P_Skip`, AVX2 diamond motion estimation, CAVLC, zero-drift local reconstruction, non-mod-16 cropping), verified bit-exact against FFmpeg.
- **Pure-Blood Media Containers, Streaming & Color SIMD (`mp4_demux.blood`, `mp4_mux.blood`, `rtsp_proto.blood`, `color_simd.blood`, `native_io.blood`, `pure_decoder.blood`)**:
  - Zero-alloc `@budget(max_heap_allocs: 0)` AVX2 `vpmaddwd` `YUV420P` ↔ `RGB24` and packed `RGB24`/`BGR24`/`RGBA`/`BGRA`/`GRAY8` converters (`color_simd.blood` also includes tested `NV12`/`YUV422P`/`YUV444P` kernels).
  - ISOBMFF MP4/MOV demuxer (`ctts` v0/v1 B-frames, audio PTS for `--av-sync`, `co64`), Annex-B H.264 AU splitter, native BMP/PGM/PPM decoding, and `+faststart` MP4 writer (`PureMp4Writer`).
  - RTSP/1.0 + SDP + RFC 6184 H.264 RTP TCP-interleaved live client (`PureRtspClient`) and live publisher (`PureRtspPublisher`), plus native POSIX signals and `/proc/cpuinfo` `x86-64-v3` (AVX2/FMA/F16C) guard.
- **Pure-Blood ONNX Compiler & AVX2 Inference Engines (`onnx_compile.blood`, `pure_onnx_infer.blood`, `aot_*.blood`)**:
  - Built-in `bloodstream compile INPUT.onnx OUTPUT.bsm [--size N] [--fp32]` subcommand and in-memory `--onnx MODEL.onnx` engine (protobuf parser + Conv+BN/Act/Residual fusion + INT16 `vpmaddwd` / FP32 codegen, zero `libonnxruntime.so`, zero Python).
  - **YOLOv8n (`.bsy`)**: Stock 63-Conv YOLOv8n at any stride-32 resolution (`--aot-size 64..2048`) in FP32 and 41-layer 256-bit `vpmaddwd` INT16 variants for both Gray8 and native full-color `Rgb24`.
  - **General Graph Engine (`.bsm`)**: Static-liveness DAG engine supporting curated FP32, QDQ, `ConvInteger`, `QLinear*`, and Vision Transformer attention ops (`Transpose`, `BatchedMatMul`, `Softmax`, `LayerNorm`, AVX2 `GELU`, `Pad`), plus zero-alloc `PGIE → SGIE` ROI classification cascades.
- **Multi-Camera Orchestration, Tracking, OSD & Spatial Analytics**:
  - Typed `Video<Gray8 | Rgb24>` via reusable `FramePool<F>` / `FrameEdge<F>`, AVX2 SIMD pixel filters (`invert`, `brighten`, `darken`, `threshold`), concurrent `--tee`, live `--reconfig`, `--av-sync`, `--metrics`, and JSON `--config` (including `"color": true`).
  - Zero-alloc ByteTrack + constant-velocity Kalman tracking (`--track`, `--infer-interval N`), 2-pass anti-colliding AVX2 SIMD OSD (`--osd`, `--no-hud`), lockstep `StreamMux` (`--multi-in`, `--batch-size B`, `--batch-timeout-us`) with exponential-backoff `--reconnect N` (Gray8, color, and multi-cam), AVX2 `StreamTiler` / `StreamTilerRgb24` (`--tile WxH`), zero-alloc polygon/rect `--zone` + tripwire `--line` analytics, and `wall_us` JSONL timestamps.
- **Sinks & Release Verification**:
  - Pure-Blood H.264 `.mp4` recorder (`--sink file:out.mp4`), live H.264 RTSP/TCP publisher (`--sink rtsp://...`), 24-bit truecolor ANSI terminal preview (`--preview`), and `--fakesink`.
  - `blood check` + `blood lint` (`0` findings), **161/161** release unit tests, file/RTSP/reconnect/ONNX integration suites, portable zero-FFmpeg `scripts/demo.sh`, `scripts/release.sh` (tarball + `SHA256SUMS.txt`), `BENCHMARKS.md`, validated `examples/*.json`, zero-FFmpeg `Dockerfile`, and GitHub Actions CI.
