# Changelog

All notable changes to **Bloodstream** are documented in this file.

## [0.1.0] - 2026-12-26

Initial public release of **Bloodstream** — a **100% Pure-Blood** CPU video streaming, H.264 codec, AI inference, multi-camera orchestration, and spatial analytics pipeline linking **only `libc.so.6`**.

### Highlights
- **100% Pure-Blood Binary (Zero C, Zero FFmpeg, Zero ONNX Runtime)**:
  - **67,812 lines of Pure Blood** across 35 `.blood` modules, **0 C files**, **0 external shared libraries** (`readelf -d ./bloodstream | grep NEEDED` → `libc.so.6` only), **3.8 MB** release binary, pure MIT licensing.
- **Pure-Blood ITU-T H.264 Codec (`h264_bitstream.blood`, `h264_recon.blood`, `h264_decode.blood`, `h264_encode.blood`)**:
  - Complete Baseline / Main / High Profile H.264 decoder (SPS/PPS, CAVLC & all 460 CABAC contexts, 4×4 & 8×8 IDCT/Hadamard, all Intra modes, quarter-pel Luma / eighth-pel Chroma MC, weighted uni/bipred, DPB + POC B-frame reordering, and Section 8.7 deblocking), verified byte-for-byte identical against FFmpeg across real High-Profile B-frame streams.
  - Pure-Blood H.264 Constrained Baseline encoder (`H264Encoder`, I+P+`P_Skip`, AVX2 diamond motion estimation, CAVLC, zero-drift local reconstruction, non-mod-16 cropping), verified bit-exact against FFmpeg.
- **Pure-Blood Media Containers, Streaming & Color SIMD (`mp4_demux.blood`, `mp4_mux.blood`, `rtsp_proto.blood`, `color_simd.blood`, `native_io.blood`, `pure_decoder.blood`)**:
  - Zero-alloc `@budget(max_heap_allocs: 0)` AVX2 `vpmaddwd` converters for `YUV420P`/`NV12`/`YUV422P`/`YUV444P` ↔ `RGB24`, `RGB24` → `YUV420P`, and packed `RGB24`/`BGR24`/`RGBA`/`BGRA`/`GRAY8` → `Gray8`/`RGB24`.
  - ISOBMFF MP4/MOV demuxer (`ctts` v0/v1 B-frames, interleaved audio for `--av-sync`, `co64`), Annex-B H.264/HEVC AU splitter, native BMP/PGM/PPM image decoding, and `+faststart` MP4 writer (`PureMp4Writer`).
  - RTSP/1.0 + SDP + RFC 6184 H.264 RTP TCP-interleaved live client (`PureRtspClient`) and live publisher (`PureRtspPublisher`), plus native POSIX signals and `/proc/cpuinfo` `x86-64-v3` (AVX2/FMA/F16C) guard.
- **Pure-Blood ONNX Compiler & AVX2 Inference Engines (`onnx_compile.blood`, `pure_onnx_infer.blood`, `aot_*.blood`)**:
  - Built-in `bloodstream compile INPUT.onnx OUTPUT.bsm [--size N] [--fp32]` subcommand and in-memory `--onnx MODEL.onnx` engine (protobuf parser + Conv+BN/Act/Residual fusion + INT16 `vpmaddwd` / FP32 codegen, zero `libonnxruntime.so`, zero Python).
  - **YOLOv8n (`.bsy`)**: Stock 63-Conv YOLOv8n at any stride-32 resolution (`--aot-size 64..2048`) with `VNY80004` (`turbo` FP32 `4×24` + Winograd `F(4x4)` + sparse Detect head), `VNY80005` (`vpmadd` 41-layer 256-bit `vpmaddwd`, 16.5 MB), `VNY80006` (`turbo-rgb` full-color 3-ch stem), and `VNY80007` (`vpmadd-rgb` 16.5 MB full-color 41-layer `vpmaddwd`).
  - **General Graph Engine (`.bsm`)**: Static-liveness DAG engine supporting FP32, QDQ (`QuantizeLinear`/`DequantizeLinear`), dynamic `ConvInteger`, and `QLinear*` ONNX graphs, Vision Transformer / attention ops (`Transpose`, `BatchedMatMul`, `Softmax`, `LayerNorm`, `Elemwise` + AVX2 `GELU`, `Pad`), and zero-alloc `PGIE → SGIE` ROI classification cascades.
- **Multi-Camera Orchestration, Tracking, OSD & Spatial Analytics**:
  - Typed `Pix` (`Gray8`, `Rgb24`, `NV12`, `RGBA`), linear `FramePool<F>` / `FrameEdge<F>`, AVX2 SIMD pixel filters (`invert`, `brighten`, `darken`, `threshold`), concurrent `--tee`, live `--reconfig`, `--av-sync`, `--metrics`, and JSON `--config`.
  - Zero-alloc ByteTrack + constant-velocity Kalman tracking (`--track`, `--infer-interval N`), AVX2 SIMD OSD (`--osd`), lockstep `StreamMux` (`--multi-in`, `--batch-size B`, `--batch-timeout-us`) with fault-isolated `--reconnect N`, AVX2 `StreamTiler` / `StreamTilerRgb24` (`--tile WxH`), and zero-alloc polygon/rect `--zone` + tripwire `--line` spatial analytics.
- **Sinks & Release Verification**:
  - Pure-Blood H.264 `.mp4` recorder (`--sink file:out.mp4`), live H.264 RTSP publisher (`--sink rtsp://...`), 24-bit truecolor ANSI terminal preview (`--preview`), and `--fakesink`.
  - `blood check` + `blood lint` (`0` findings), **161/161** release unit & integration tests, full E2E suite (`file`, `rtsp`, `rtspsink`, `reconnect`, `onnx`, `compile`), `scripts/demo.sh`, `scripts/release.sh` (tarball + `SHA256SUMS.txt`), validated `examples/*.json`, zero-FFmpeg `Dockerfile`, and GitHub Actions CI.
