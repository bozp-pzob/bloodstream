# Bloodstream `v0.1.0`

**A real-time CPU video streaming, H.264 codec, AI inference, tracking, and spatial analytics engine — written 100% in [Blood](https://github.com/anomalyco/blood).**

Single `<4 MB` binary. Zero external dependencies. Zero C. Zero FFmpeg. Zero ONNX Runtime. Zero GC pauses.

---

## Quick Try (Linux x86-64 AVX2/FMA/F16C, glibc ≥ 2.34)

```sh
curl -fsSLO https://github.com/bozp-pzob/bloodstream/releases/download/v0.1.0/bloodstream-v0.1.0-linux-x86_64.tar.gz
curl -fsSLO https://github.com/bozp-pzob/bloodstream/releases/download/v0.1.0/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
tar -xzf bloodstream-v0.1.0-linux-x86_64.tar.gz
cd bloodstream-v0.1.0-linux-x86_64
./bloodstream --version
./scripts/demo.sh
```

---

## What's Inside This Single `<4 MB` Binary (`3.77 MiB`, `1.77 MiB` Tarball)

- **Pure-Blood H.264 Codec:** 8-bit 4:2:0 progressive Baseline / Main / High Profile H.264 decoder (CAVLC + 460-context CABAC, B-frames, 8×8, weighted pred, deblocking) + Constrained Baseline H.264 encoder.
- **Pure-Blood Media & RTSP/TCP Stack:** ISOBMFF MP4/MOV demuxer & `+faststart` muxer, RTSP/1.0 + SDP + RFC 6184 H.264 RTP TCP client & publisher, BMP/PGM/PPM decode, and zero-alloc AVX2 YUV↔RGB conversion.
- **Pure-Blood ONNX Compiler & AVX2 Inference:** Built-in `bloodstream compile` (`onnx -> .bsm`), in-memory `--onnx`, and precompiled `.bsy`/`.bsm` FP32 & 256-bit `vpmaddwd` INT16 engines.
- **Multi-Camera AI Pipeline:** Lockstep `StreamMux` micro-batching, per-camera ByteTrack + Kalman tracking (`--infer-interval N`), `PGIE → SGIE` ROI cascades, zero-alloc polygon `--zone` & tripwire `--line` analytics, AVX2 `StreamTiler` (`--tile WxH`), 2-pass anti-colliding OSD (`--osd`, `--no-hud`), and live H.264 `.mp4` / `rtsp://` / `--preview` / `--fakesink` sinks.

## Pinned 4-Core Benchmark Summary (`taskset -c 0-3`, Stock `YOLOv8n-640`, Every Frame Inferred)

- **Bloodstream FP32 RGB (zero quantization):** **`2.68×`** faster than GStreamer 1.20 + ORT 1.20 FP32 · **`2.38×`** faster than FFmpeg `libav*` + ORT 1.20 FP32 (`0.991 IoU`)
- **Bloodstream W11A12 INT16 RGB + ByteTrack + OSD:** **`3.39×`** faster than GStreamer 1.20 + ORT 1.20 FP32 · **`3.01×`** faster than FFmpeg `libav*` + ORT 1.20 FP32 (`0.990 IoU`)
- Full methodology, 1w×4T vs 4w×1T comparisons, and honest caveats (including MobileNetV2 QDQ where ORT wins `2×`) are in [BENCHMARKS.md](BENCHMARKS.md).

## Verification Gate
- `blood check` & `blood lint` (`0` findings)
- `blood test --release`: `161 / 161` passed (`0` failed)
- Zero external runtime dependencies (`readelf -d ./bloodstream | grep NEEDED` reports only standard OS `libc.so.6`)
- `git ls-files '*.c' '*.h' '*.cpp'`: `0` files (`67,288` LOC across `36` `.blood` files)
