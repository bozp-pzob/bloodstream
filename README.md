<p align="center">
  <img src="assets/icon.svg" width="72" height="72" alt="Bloodstream">
</p>

<h1 align="center">Bloodstream</h1>

<p align="center">
  <strong>DeepStream-class multi-camera video streaming, AI inference, tracking, and spatial analytics on CPU — written in Pure <a href="https://github.com/anomalyco/blood">Blood</a>.</strong>
</p>

<p align="center">
  Zero GC &bull; Zero <code>libonnxruntime</code> for AOT &bull; Zero <code>libavformat</code> / <code>libswscale</code> &bull; Pure-Blood MP4, RTSP/RTP &amp; AVX2 SIMD
</p>

---

Bloodstream is a general-purpose, real-time video processing and AI inference pipeline designed to deliver NVIDIA DeepStream-class workflows on commodity x86-64 CPUs:

- **100% Pure-Blood AOT Inference Engines** — Offline-compile stock ONNX models (YOLOv8, MobileNetV2, SqueezeNet, QDQ/INT8 quantized networks, Vision Transformer / attention blocks) into standalone `.bsy` / `.bsm` binaries and execute them in Pure Blood AVX2 FMA + 256-bit `vpmaddwd` with **no ONNX Runtime, no PyTorch, and no C inference code**.
- **Full-Color Multi-Camera DeepStream Orchestration** — Concurrent RTSP/file decoding, lockstep `StreamMux` micro-batching with per-camera fault-isolated reconnect, true `B`-frame batched inference, optional `PGIE → SGIE` ROI classification cascades, per-stream ByteTrack + Kalman tracking (`--infer-interval N`), AVX2 `StreamTiler` grid composition, and native-resolution zero-alloc SIMD OSD.
- **Pure-Blood Spatial Analytics (`nvdsanalytics`-style)** — Zero-allocation polygon/rectangle occupancy & dwell zones (`--zone`) and oriented debounced IN/OUT virtual tripwires (`--line`) with live OSD overlays and PTS-sorted JSONL telemetry.
- **Direct Production Sinks** — Record playable H.264 `yuv420p` `.mp4` (`+faststart`) via Pure-Blood ISOBMFF muxing (`mp4_mux.blood`), republish live H.264 over RTSP/TCP via Pure-Blood RTSP/SDP/RFC 6184 (`rtsp_proto.blood`), inspect live 24-bit truecolor terminal previews, or benchmark cleanly with `--fakesink`.
- **Pure-Blood Media Stack (Zero `libavformat`, Zero `libswscale`)** — ISOBMFF MP4/MOV demuxer (`ctts` v0/v1 B-frames, interleaved audio, `co64`), Annex-B H.264/HEVC & BMP/PGM/PPM parsing (`mp4_demux.blood`), `+faststart` MP4 muxer (`mp4_mux.blood`), RTSP/1.0 + SDP + RFC 6184 H.264 RTP packetizer/depacketizer (`rtsp_proto.blood`), and zero-alloc AVX2 `vpmaddwd` YUV↔RGB color conversion (`color_simd.blood`).

> **Architecture boundary:** Direct ELF dependencies are strictly **3 shared libraries** (`libavcodec`, `libavutil`, `libc`). Thin C FFI is limited to `libavcodec` raw codec frames, POSIX sockets/`mmap`, and optional `dlopen` hooks (`--cuda`, `--onnx`). All MP4/RTSP/RTP/SDP container & protocol handling, YUV↔RGB SIMD color conversion, neural network kernels, tracking, OSD, tiling, muxing, and spatial analytics are 100% Pure Blood.

---

## Architecture

```
 Camera 0..N (RTSP / MP4) ──► Concurrent Decoders (FFmpeg FFI, fault-isolated --reconnect)
                                       │
                                       ▼  (Linear Video<Gray8 | Rgb24> via FramePool<F>)
                              StreamMux (lockstep unique-stream micro-batching)
                                       │
                                       ▼
                        Batched PGIE (Pure-Blood AOT: .bsy / .bsm)
                       ├── --infer-interval N (full infer every Nth frame)
                       ├── --sgie MODEL.bsm (zero-alloc ROI crop classifier)
                       └── Per-Stream ByteTrack + Kalman prediction (<50 µs skipped frames)
                                       │
                                       ▼
                      Pure-Blood Analytics (polygon --zone + tripwire --line)
                                       │
                                       ▼
                AVX2 StreamTiler (1x2 / 2x2 / 3x3 / 4x4) + Zero-Alloc SIMD OSD
                                       │
          ┌────────────────────────────┼────────────────────────────┐
          ▼                            ▼                            ▼
  Native H.264 MP4             Live H.264 RTSP               Preview / JSONL / Fake
 (--sink file:out.mp4)       (--sink rtsp://...)           (--preview / --infer-log)
```

---

## Measured CPU Performance

All benchmarks below were measured on a **2014 4-core Haswell Intel i7-4790K** (Linux x86-64, 4 threads, stock weights, zero GPU):

| Workload | Model / Engine | Resolution | Throughput / Latency | Notes |
|---|---|---:|---:|---|
| **4-Cam Full-Color + Analytics + H.264 MP4** | `VNY80007` (`vpmadd-rgb`, 16.5 MB) | `640` (`int=3`), `1280×720` 2×2 | **81.6 agg FPS** | Full color + ByteTrack + zones/tripwires + live MP4 encode |
| **4-Cam Full-Color Tiled OSD** | `VNY80006` (`turbo-rgb`, 29.9 MB) | `640` (`int=4`), `1280×720` 2×2 | **95.3 agg FPS** | Native `Rgb24` end-to-end, `--fakesink` |
| **4-Cam Full-Color High-Res** | `VNY80007` (`vpmadd-rgb`, 16.5 MB) | `1088` (`int=3`), `1280×720` 2×2 | **28.3 agg FPS** | +18.4% faster & 45% smaller than FP32 RGB |
| **4-Cam Gray8 Tiled OSD** | `VNY80005` (`vpmadd`, 16.5 MB) | `320` (`int=4`) / `640` (`int=4`) | **378.3 / 132.1 agg FPS** | Per-camera ByteTrack + 720p 2×2 OSD |
| **Single-Cam INT8 ONNX → `.bsm`** | `yolov8n_640_int8.onnx` → `.bsm` | `640×640` | **35.9 ms (27.8 FPS)** | **2.43× faster than ONNX Runtime INT8** (87.3 ms) |
| **Single-Cam High-Res YOLOv8n** | `VNY80004` (`turbo` FP32, `4w×2T`) | `1088×1088` | **71.1 ms / 20.3 FPS** | **4.15× faster than ONNX Runtime** (`105/105`, 0.9996 IoU) |
| **General ONNX Classifiers → `.bsm`** | SqueezeNet 1.1 / MobileNetV2 | `224×224` | **354.0 / 203.5 FPS** | **1.47× / 1.28× faster than ONNX Runtime FP32** |

*Modern CPUs (Intel 12th–15th Gen / AMD Zen 3–5) offer 2–5× higher IPC, L2/L3 bandwidth, and core counts than the 2014 4-core test host.*

---

## Quick Start

### Requirements
- **Linux x86-64** CPU with **AVX2 + FMA + F16C** (`x86-64-v3`, Intel Haswell 2013+ / AMD Excavator+)
- [Blood 0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19) & Clang 18
- Codec libraries (`libavcodec`/`libavutil` only — no `libavformat` or `libswscale` needed): `sudo apt install make libavcodec-dev libavutil-dev` (optional `ffmpeg` CLI for `scripts/demo.sh` & integration tests)
- Python 3 + NumPy (`pip install -r tools/requirements.txt`) for offline ONNX → `.bsm`/`.bsy` model compilation

### Build from Source

```sh
git clone https://github.com/<your-org>/bloodstream.git
cd bloodstream
mkdir -p .deps/include .deps/lib
make build
./bloodstream --version
./bloodstream --help
./scripts/demo.sh                # One-command full-color H.264 MP4 demo
```

### Run via Docker

```sh
docker build -t bloodstream .
docker run --rm bloodstream --version
docker run --rm -v "$PWD:/work" bloodstream --color --sink file:/work/out.mp4 /work/input.mp4 90
```

### Compile Any Stock ONNX Model to Pure Blood

```sh
# 1. Compile stock YOLOv8n ONNX into full-color 41-layer vpmaddwd (.bsy, 16.5 MB)
python3 tools/compile_yolov8.py --dtype vpmadd-rgb yolov8n.onnx yolov8n_vpmadd_rgb.bsy

# 2. Or compile ANY standard vision ONNX (FP32 / INT8-QDQ / ConvInteger / QLinear / ViT)
python3 tools/compile_onnx.py --dtype vpmadd --input-size 640 yolov8n_640_int8.onnx yolov8n_int8.bsm
python3 tools/compile_onnx.py --dtype vpmadd mobilenetv2-12-qdq.onnx mobilenetv2_qdq.bsm
```

### Example Pipelines

```sh
# Full-color 4-camera DeepStream mosaic with ByteTrack, zones, tripwires & direct H.264 MP4 output
./bloodstream --color \
  --multi-in cam0.mp4,cam1.mp4,cam2.mp4,cam3.mp4 \
  --batch-size 4 --reconnect 5 \
  --aot yolov8n_vpmadd_rgb.bsy --aot-size 640 --infer-interval 3 --onnx-threads 4 \
  --track --osd \
  --zone lot=360,160,740,420 --line gate=480,100,480,420 \
  --tile 1280x720 --sink file:quad_analytics.mp4 120

# Single-camera live RTSP ingest -> full-color AI + tracking + OSD -> live RTSP republish
./bloodstream --color --reconnect 10 \
  --aot yolov8n_vpmadd_rgb.bsy --aot-size 640 --infer-interval 3 --track --osd \
  --sink rtsp://127.0.0.1:8554/annotated rtsp://127.0.0.1:8554/camera 300

# Two-stage PGIE (detector) -> SGIE (ROI classifier) cascade with JSONL telemetry
./bloodstream --filter brighten:0 --aot yolov8n_int8.bsm --sgie mobilenetv2_qdq.bsm \
  --onnx-threads 4 --infer-log detections.jsonl --fakesink --metrics sample.mp4 120

# Run any saved JSON pipeline definition (see examples/; add --color for native Rgb24 models)
./bloodstream --color --config examples/quad_cam_analytics_mp4.json
./bloodstream --color --config examples/single_color_yolo.json
./bloodstream --config examples/pgie_sgie_cascade.json
```

---

## CLI Reference Highlights

Run `./bloodstream --help` for the full flag list.

| Category | Flags |
|---|---|
| **General** | `-h`/`--help`, `-V`/`--version`, `--config FILE.json`, `--color`, `--decode-only`, `--cuda [--host-filter]`, `--latest`, `--av-sync`, `--reconnect N`, `--metrics` |
| **Filters & Sinks** | `--filter invert\|brighten[:N]\|darken[:N]\|threshold[:N]`, `--reconfig FRAME=SPEC`, `--tee SPEC=OUT`, `--sink fake\|preview[:WxH]\|rtsp://URL\|file:PATH` (`.mp4`/`.pgm`/`.ppm`) |
| **Pure-Blood AOT AI** | `--aot MODEL.bsy\|.bsm\|.bsw`, `--sgie MODEL.bsm`, `--aot-size N`, `--onnx MODEL.onnx`, `--onnx-threads N`, `--onnx-workers N`, `--infer-interval N`, `--motion-threshold N`, `--infer-log PATH` |
| **Tracking & Analytics** | `--track`, `--osd`, `--zone NAME=x1,y1,x2,y2[:cls]` (or polygon `x1,y1;x2,y2;x3,y3[:cls]`), `--line NAME=x1,y1,x2,y2[:cls]` |
| **Multi-Camera** | `--multi-in URL1,URL2,...` (or repeatable `--in URL`), `--batch-size 1..8`, `--batch-timeout-us US`, `--tile WxH` |

---

## Testing & Benchmarks

```sh
make test        # blood build --release + blood lint (0 findings) + 110 release unit tests + file pipeline suite
make onnx        # ONNX Runtime parity, AOT engines, PGIE->SGIE cascade, multi-cam tiler & QDQ checks
make rtsp        # Live RTSP/TCP ingest against MediaMTX
make rtspsink    # Live RTSP-in -> SIMD -> H.264 RTSP-out relay
make reconnect   # Publisher drop & exponential-backoff recovery test
make bench       # Paired throughput benchmark vs FFmpeg
make multi       # 4-client CPU/frame comparison vs FFmpeg & GStreamer
./scripts/release.sh --version v0.1.0 --out-dir dist   # Verified release tarball + SHA256SUMS.txt
```

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
