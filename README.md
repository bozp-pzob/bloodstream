<p align="center">
  <img src="assets/icon.svg" width="72" height="72" alt="Bloodstream">
</p>

<h1 align="center">Bloodstream</h1>

<p align="center">
  <strong>A real-time CPU video streaming, H.264 codec, AI inference, tracking, and spatial analytics engine — written in <a href="https://github.com/anomalyco/blood">Blood</a> (a compiled, zero-GC systems language).</strong>
</p>

<p align="center">
  Single <strong>&lt;4 MB</strong> binary &bull; Zero external dependencies &bull; Zero C &bull; Zero FFmpeg &bull; Zero ONNX Runtime &bull; Zero GC
</p>

---

Bloodstream is a general-purpose, real-time CPU video processing and AI inference pipeline written **100% in Blood** (`67,288` lines across `36` `.blood` files, `0` lines of C). It packs an H.264 decoder/encoder, MP4 demuxer/muxer, RTSP/TCP client & publisher, ONNX-to-AVX2 compiler, object tracking, SIMD overlays, and polygon/tripwire analytics into a **single `<4 MB` binary** (`3.77 MiB`, `1.77 MiB` tarball) with **zero external dependencies** (no FFmpeg, no GStreamer, no ONNX Runtime, no Python):

- **H.264 Codec & Media Stack in Blood** — 8-bit 4:2:0 progressive ITU-T H.264 Baseline/Main/High Profile decoder (`h264_bitstream.blood`, `h264_recon.blood`, `h264_decode.blood`, bit-exact vs FFmpeg), H.264 Constrained Baseline encoder (`h264_encode.blood`), ISOBMFF MP4/MOV demuxer & `+faststart` muxer (`mp4_demux.blood`, `mp4_mux.blood`), RTSP/1.0 + SDP + RFC 6184 H.264 RTP TCP client & publisher (`rtsp_proto.blood`, `native_io.blood`), BMP/PGM/PPM decoding, and zero-alloc AVX2 `vpmaddwd` YUV↔RGB conversion (`color_simd.blood`).
- **ONNX Compiler & AVX2 Inference Engines in Blood** — Compile supported stock `.onnx` vision models directly with `bloodstream compile` (`onnx_compile.blood`) or run `.onnx` models in-memory with `--onnx` (`pure_onnx_infer.blood`), or execute precompiled `.bsy` / `.bsm` binaries via AVX2 FMA + 256-bit `vpmaddwd` with **no ONNX Runtime, no PyTorch, no Python, and no C inference code**.
- **Full-Color Multi-Camera Orchestration** — Concurrent RTSP/file decoding, lockstep `StreamMux` micro-batching with per-camera fault-isolated reconnect, batched inference, optional `PGIE → SGIE` ROI classification cascades, per-stream ByteTrack + Kalman tracking (`--infer-interval N`), AVX2 `StreamTiler` grid composition, and 2-pass anti-colliding zero-alloc SIMD OSD (`--osd`, `--no-hud`).
- **Spatial Analytics & Direct Sinks** — Zero-allocation polygon/rectangle occupancy & dwell zones (`--zone`), oriented debounced IN/OUT virtual tripwires (`--line`), playable H.264 `yuv420p` `.mp4` (`+faststart`) recording, live H.264 RTSP/TCP republishing, 24-bit truecolor terminal preview (`--preview`), and `--fakesink`.

> **Zero external dependencies, verified:** Everything runs out of one self-contained `<4 MB` executable using only the standard Linux OS C library (`libc.so.6`). Want to verify? `readelf -d ./bloodstream | grep NEEDED` lists zero `libavcodec`/`libgstreamer`/`libx264`/`libonnxruntime` entries — MIT licensed throughout.

---

## Quick Start

### Option 1: Prebuilt Linux x86-64 Binary (10 Seconds, Zero Dependencies)

Requires any Linux x86-64 CPU with **AVX2 + FMA + F16C** (`x86-64-v3`, Intel Haswell 2013+ / AMD Excavator+) and glibc ≥ `2.34` (Ubuntu 22.04+, Debian 12+, RHEL 9+).

```sh
curl -fsSLO https://github.com/bozp-pzob/bloodstream/releases/download/v0.1.0/bloodstream-v0.1.0-linux-x86_64.tar.gz
tar -xzf bloodstream-v0.1.0-linux-x86_64.tar.gz
cd bloodstream-v0.1.0-linux-x86_64
./bloodstream --version
./scripts/demo.sh                        # Encodes a playable H.264 MP4 with zero FFmpeg
```

### Option 2: Build from Source

Prerequisites: Clang 18 + LLD 18 (`sudo apt-get install clang-18 lld-18` with `clang` linked to `clang-18`) and [Blood 0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19). No FFmpeg headers, no ONNX Runtime, and no C sources required.

```sh
git clone https://github.com/bozp-pzob/bloodstream.git
cd bloodstream
make build
./scripts/demo.sh
```

### Option 3: Run via Docker

```sh
docker build -t bloodstream .
docker run --rm bloodstream --version
docker run --rm -v "$PWD:/work" bloodstream --color --sink file:/work/out.mp4 /work/input.mp4 90
```

---

## Measured CPU Performance

Full methodology, hardware details, variance notes, and honest competitor wins (including MobileNetV2 QDQ where ONNX Runtime wins `2×`) are documented in [BENCHMARKS.md](BENCHMARKS.md).

### Pinned 4-Core 3-Way End-to-End Comparison (`taskset -c 0-3`)
Same `768×432` H.264 wildlife clip (`90` frames), stock `YOLOv8n-640` weights, **every frame inferred (`infer-interval=1`, zero skipping)**, `--fakesink`/no-encode scope, Intel Core i7-4790K (2014 4C/8T Haswell, pinned to 4 physical cores, zero GPU). Both competitors use a native `-O3 -march=native` C harness against ONNX Runtime `1.20.1` FP32 (ORT's fastest mode on non-VNNI Haswell):

| Pipeline | Threading | Median Loop | Speedup vs GSt / FF | Accuracy vs ORT FP32 | External Libs |
|---|---|---:|---:|---|---|
| **GStreamer 1.20.3 + ORT 1.20.1 FP32** (`C -O3`) | `1w×4T` (`4w×1T`) | `6,279 ms` (`5,758 ms`) | `1.00×` (`1.09×`) | reference | `160+` transitive (`libgstlibav` + ORT) |
| **FFmpeg `libav*` + ORT 1.20.1 FP32** (`C -O3`) | `1w×4T` (`4w×1T`) | `5,587 ms` (`6,802 ms`) | `1.12×` (`0.92×`) | reference | `126` transitive (`5` direct external) |
| **Bloodstream `v0.1.0` YOLOv8n FP32 RGB** (0 quant) | `4w×1T` | **`2,347 ms`** | **`2.68×` vs GSt · `2.38×` vs FF** | `360/364`, `0.991 IoU` | **`0`** *(standard OS libc only)* |
| **Bloodstream `v0.1.0` YOLOv8n INT16 RGB + Track + OSD** | `4w×1T` | **`1,854 ms`** (`2,023 ms` logged) | **`3.39×` vs GSt · `3.01×` vs FF** | `360/364`, `0.990 IoU` | **`0`** *(standard OS libc only)* |

*(Ubuntu's apt `libavcodec` is built with `--enable-everything`, inflating transitive `ldd` counts; a custom stripped static FFmpeg build would shrink `.so` count while still requiring C/asm + `libonnxruntime.so`. Bloodstream has `0` external libraries both direct and transitive — only standard OS `libc.so.6`.)*

### Additional Workloads (2014 Intel i7-4790K, 4C/8T Haswell, Zero GPU)

| Workload | Model / Engine | Resolution | Throughput / Latency | Notes |
|---|---|---:|---:|---|
| **4-Cam Full-Color + Analytics + H.264 MP4** | YOLOv8n INT16 RGB (`16.5 MB`) | `640` (`int=3`), `1280×720` 2×2 | **81.6 agg FPS** | Full color + ByteTrack + zones/tripwires + live MP4 encode |
| **4-Cam Full-Color Tiled OSD** | YOLOv8n FP32 RGB (`29.9 MB`) | `640` (`int=4`), `1280×720` 2×2 | **95.3 agg FPS** | Native `Rgb24` end-to-end, `--fakesink` |
| **4-Cam Full-Color High-Res** | YOLOv8n INT16 RGB (`16.5 MB`) | `1088` (`int=3`), `1280×720` 2×2 | **28.3 agg FPS** | +18.4% faster & 45% smaller than FP32 RGB |
| **Single-Cam INT8 ONNX → `.bsm`** | `yolov8n_640_int8.onnx` → `.bsm` (Gray8) | `640×640` (`4T`) | **35.9 ms (27.8 FPS)** | **2.43× faster than ORT INT8** (`87.3 ms`) |
| **Single-Cam High-Res YOLOv8n** | YOLOv8n FP32 Gray8 (`1w×4T` / `4w×2T`) | `1088×1088` | **71.1 ms (`14.0 FPS`) / `20.3 FPS`** | **3.56× (`4T`) / 4.15× (`8T`) vs ORT** (`0.9996 IoU`) |
| **General ONNX Classifiers → `.bsm`** | SqueezeNet 1.1 / MobileNetV2 FP32 | `224×224` (`4T`) | **354.0 / 203.5 FPS** | **1.47× / 1.28× vs ORT FP32** *(ORT wins `2×` on MobileNetV2 QDQ — see [BENCHMARKS.md](BENCHMARKS.md))* |

---

## Architecture

```
 Camera 0..N (RTSP/TCP / MP4 / Annex-B / BMP/PGM/PPM)
                       │
                       ▼  Pure-Blood PureDecoder (mp4_demux + rtsp_proto + h264_decode)
                       │  Typed Video<Gray8 | Rgb24> via reusable FramePool<F>
                       ▼
              StreamMux (lockstep unique-stream micro-batching)
                       │
                       ▼
      Pure-Blood AI Engine (--onnx in-memory | --aot .bsy / .bsm | bloodstream compile)
     ├── --infer-interval N (full infer every Nth frame)
     ├── --sgie MODEL.bsm (zero-alloc ROI crop classifier)
     └── Per-Stream ByteTrack + Kalman prediction (<50 µs skipped frames)
                       │
                       ▼
      Pure-Blood Analytics (polygon --zone + tripwire --line)
                       │
                       ▼
   AVX2 StreamTiler (1x2 / 2x2 / 3x3 / 4x4) + Zero-Alloc 2-Pass Anti-Colliding OSD
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
 Pure-Blood MP4   Pure-Blood RTSP   Preview / JSONL / Fake
(--sink file:.mp4) (--sink rtsp://) (--preview / --infer-log)
```

---

## Getting Stock ONNX Weights & Compiling

Bloodstream ships zero model weights. Grab standard open-source weights from ONNX Model Zoo or Ultralytics:

```sh
# Example: SqueezeNet 1.1 & MobileNetV2 from ONNX Model Zoo
curl -fsSLO https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
curl -fsSLO https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx

# Example: Export stock YOLOv8n (640x640 static shape)
# pip install ultralytics && yolo export model=yolov8n.pt format=onnx imgsz=640 simplify=True
```

### Compile Supported ONNX Vision Models in Blood (Zero Python)

```sh
# Built-in Blood ONNX -> .bsm compiler (INT16 vpmaddwd by default, or --fp32)
./bloodstream compile yolov8n_640.onnx yolov8n.bsm --size 640
./bloodstream compile mobilenetv2-12.onnx mobilenetv2.bsm
./bloodstream compile squeezenet1.1-7.onnx squeezenet1.1.bsm --fp32

# Or pass a supported .onnx file directly at runtime (compiled in-memory in Blood):
./bloodstream --onnx yolov8n_640.onnx --track --osd --sink file:out.mp4 input.mp4 90

# Optional Python tool for specialized 3-channel RGB24 YOLOv8n .bsy bundles:
python3 tools/compile_yolov8.py --dtype vpmadd-rgb yolov8n_640.onnx yolov8n_vpmadd_rgb.bsy
```

### Example Pipelines

```sh
# Full-color 4-camera mosaic with ByteTrack, zones, tripwires & direct H.264 MP4 output
./bloodstream --color \
  --multi-in cam0.mp4,cam1.mp4,cam2.mp4,cam3.mp4 \
  --batch-size 4 --reconnect 5 \
  --aot yolov8n_vpmadd_rgb.bsy --aot-size 640 --infer-interval 3 --onnx-threads 4 \
  --track --osd \
  --zone lot=360,160,740,420 --line gate=480,100,480,420 \
  --tile 1280x720 --sink file:quad_analytics.mp4 120

# Single-camera live RTSP/TCP ingest -> full-color AI + tracking + OSD -> live RTSP republish
./bloodstream --color --reconnect 10 \
  --aot yolov8n_vpmadd_rgb.bsy --aot-size 640 --infer-interval 3 --track --osd \
  --sink rtsp://127.0.0.1:8554/annotated rtsp://127.0.0.1:8554/camera 300

# Two-stage PGIE (detector) -> SGIE (ROI classifier) cascade with JSONL telemetry
./bloodstream --filter brighten:0 --aot yolov8n.bsm --sgie mobilenetv2.bsm \
  --onnx-threads 4 --infer-log detections.jsonl --fakesink --metrics sample.mp4 120

# Run any saved JSON pipeline definition (see examples/; "color": true is supported in JSON)
./bloodstream --config examples/quad_cam_analytics_mp4.json
./bloodstream --config examples/single_color_yolo.json
./bloodstream --config examples/pgie_sgie_cascade.json
```

---

## Supported Scope & Current Limitations (`v0.1.0`)

Transparency first—here is what `v0.1.0` supports today and what is intentionally out of scope:

| Area | Supported in `v0.1.0` | Not Yet Supported |
|---|---|---|
| **Platform / ISA** | Linux x86-64 with AVX2 + FMA + F16C (`x86-64-v3`), glibc ≥ `2.34` | ARM64/NEON, macOS, Windows, GPU/CUDA/VAAPI decode |
| **Video Decode** | H.264 Baseline / Main / High Profile, **8-bit 4:2:0 progressive** (CAVLC + CABAC, I/P/B frames, 8×8, weighted pred, deblocking); BMP/PGM/PPM | 10-bit High10, 4:2:2/4:4:4, interlaced PAFF/MBAFF, FMO/ASO, SP/SI slices (rejected cleanly); H.265/HEVC, VP9, AV1, MJPEG |
| **Video Encode** | H.264 Constrained Baseline (`yuv420p`, I+P+`P_Skip`, AVX2 ME, CAVLC, fixed QP) | B-frames, CABAC encode, in-loop deblocking on encode, CBR/VBR/CRF rate control |
| **Containers & RTSP** | Standard non-fragmented MP4/MOV (`moov`/`mdat`, `ctts`, `co64`, `+faststart` mux); plaintext `rtsp://` over **TCP interleaved** with Basic auth | Fragmented fMP4 (`moof`/`trun`), audio decode/mux (audio PTS read only for `--av-sync`), `rtsps://` TLS, RTSP over UDP, HTTP Digest auth, RTCP RR/SR; MP4 files are read into RAM on open |
| **ONNX Compiler** | Curated vision op set (~42 ONNX ops across 30 runtime ops): CNNs, YOLOv8, QDQ/`ConvInteger`, ViT attention (`LayerNorm`/`MatMul`/`Softmax`/`GELU`) | Arbitrary dynamic shapes, `ConvTranspose`, `GroupNorm`, `TopK`/`NMS` graph ops, RNN/LSTM; `bloodstream compile` outputs 1-ch Gray8 `.bsm` for zero-mean stems (use `tools/compile_yolov8.py --dtype vpmadd-rgb` for 3-ch RGB `.bsy`; single-cam `--color --track` requires `.bsy`) |
| **Zero-Alloc Proof** | 25 hot-path AI, color SIMD, OSD, tiler, tracker, analytics & pool functions verified with `@budget(max_heap_allocs: 0)` | H.264 bitstream splitting/RBSP & encode output buffers allocate per frame |

---

## CLI Reference Highlights

Run `./bloodstream --help` for the full flag list.

| Category | Flags / Subcommands |
|---|---|
| **Subcommands** | `compile INPUT.onnx OUTPUT.bsm [--size N] [--fp32]` |
| **General** | `-h`/`--help`, `-V`/`--version`, `--config FILE.json`, `--color`, `--decode-only`, `--latest`, `--av-sync`, `--reconnect N`, `--metrics` |
| **Filters & Sinks** | `--filter invert\|brighten[:N]\|darken[:N]\|threshold[:N]`, `--reconfig FRAME=SPEC`, `--tee SPEC=OUT`, `--sink fake\|preview[:WxH]\|rtsp://URL\|file:PATH` (`.mp4`/`.pgm`/`.ppm`) |
| **AI Inference** | `--aot MODEL.bsy\|.bsm\|.bsw`, `--sgie MODEL.bsm`, `--aot-size N`, `--onnx MODEL.onnx`, `--onnx-threads N`, `--onnx-workers N`, `--infer-interval N`, `--motion-threshold N`, `--infer-log PATH` |
| **Tracking & OSD** | `--track`, `--osd`, `--no-hud`, `--zone NAME=x1,y1,x2,y2[:cls]` (or polygon `x1,y1;...`), `--line NAME=x1,y1,x2,y2[:cls]` |
| **Multi-Camera** | `--multi-in URL1,URL2,...` (or repeatable `--in URL`), `--batch-size 1..8`, `--batch-timeout-us US`, `--tile WxH` |

---

## Testing & Verification

Building and running `./bloodstream` (and `blood check && blood lint && blood test --release`) requires **zero FFmpeg and zero Python**. The integration targets (`make test`, `make rtsp`, `make multi`, `make onnx`) use `python3`, `ffmpeg`/`ffprobe`, `mediamtx`, and GStreamer strictly as external ground-truth test oracles.

```sh
# 100% Pure-Blood verification (zero FFmpeg, zero Python)
blood check && blood lint && blood test --release

# Full build + lint + 161 unit tests + file pipeline integration suite
make test
make onnx        # Pure-Blood ONNX compiler, AOT engines, PGIE->SGIE cascade & QDQ checks
make rtsp        # Live 1080p30 RTSP/TCP ingest against MediaMTX
make rtspsink    # Live 1080p30 RTSP-in -> SIMD -> H.264 RTSP-out relay
make reconnect   # Publisher drop & exponential-backoff recovery test
./scripts/release.sh --version v0.1.0 --out-dir dist   # Verified tarball + SHA256SUMS.txt
```

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
