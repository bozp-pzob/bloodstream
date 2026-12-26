<p align="center">
  <img src="assets/icon.svg" width="72" height="72" alt="Bloodstream">
</p>

<h1 align="center">Bloodstream</h1>

<p align="center">
  <strong>100% Pure-Blood CPU video streaming, H.264 codec, AI inference, tracking, and spatial analytics pipeline — written in <a href="https://github.com/anomalyco/blood">Blood</a>.</strong>
</p>

<p align="center">
  Zero C &bull; Zero FFmpeg &bull; Zero ONNX Runtime &bull; Zero GC &bull; Links <strong>only <code>libc.so.6</code></strong>
</p>

---

Bloodstream is a general-purpose, real-time video processing and AI inference pipeline written **100.0% in Pure Blood** (67,812 lines of Blood, 0 lines of C) delivering multi-camera video orchestration, neural inference, tracking, OSD, and spatial analytics in a single **3.8 MB** binary with **zero external library dependencies beyond `libc.so.6`**:

- **100% Pure-Blood H.264 Codec & Media Stack** — Full ITU-T H.264 Baseline/Main/High Profile decoder (`h264_bitstream.blood`, `h264_recon.blood`, `h264_decode.blood`, bit-exact vs FFmpeg), H.264 Constrained Baseline encoder (`h264_encode.blood`), ISOBMFF MP4/MOV demuxer & `+faststart` muxer (`mp4_demux.blood`, `mp4_mux.blood`), RTSP/1.0 + SDP + RFC 6184 H.264 RTP client & publisher (`rtsp_proto.blood`, `native_io.blood`), BMP/PGM/PPM image decoding, and zero-alloc AVX2 `vpmaddwd` YUV↔RGB color conversion (`color_simd.blood`).
- **100% Pure-Blood ONNX Compiler & AVX2 Inference Engines** — Compile stock `.onnx` models directly with `bloodstream compile` (`onnx_compile.blood`) or run `.onnx` models in-memory with `--onnx` (`pure_onnx_infer.blood`), or execute precompiled `.bsy` / `.bsm` binaries via AVX2 FMA + 256-bit `vpmaddwd` with **no ONNX Runtime, no PyTorch, no Python, and no C inference code**.
- **Full-Color Multi-Camera Orchestration** — Concurrent RTSP/file decoding, lockstep `StreamMux` micro-batching with per-camera fault-isolated reconnect, true `B`-frame batched inference, optional `PGIE → SGIE` ROI classification cascades, per-stream ByteTrack + Kalman tracking (`--infer-interval N`), AVX2 `StreamTiler` grid composition, and native-resolution zero-alloc SIMD OSD.
- **Pure-Blood Spatial Analytics** — Zero-allocation polygon/rectangle occupancy & dwell zones (`--zone`) and oriented debounced IN/OUT virtual tripwires (`--line`) with live OSD overlays and PTS-sorted JSONL telemetry.
- **Direct Production Sinks** — Record playable H.264 `yuv420p` `.mp4` (`+faststart`) via `PureMp4Writer`, republish live H.264 over RTSP/TCP via `PureRtspPublisher`, inspect live 24-bit truecolor terminal previews (`--preview`), or benchmark cleanly with `--fakesink`.

> **Zero external dependencies:** `readelf -d ./bloodstream | grep NEEDED` reports strictly **one** shared library: **`libc.so.6`**. Zero C sources, zero `libavcodec`/`libavformat`/`libavutil`/`libswscale`, zero `libx264`, zero `libonnxruntime`, and pure MIT licensing throughout.

---

## Architecture

```
 Camera 0..N (RTSP / MP4 / Annex-B / BMP/PGM/PPM)
                       │
                       ▼  Pure-Blood PureDecoder (mp4_demux + rtsp_proto + h264_decode)
                       │  Linear Video<Gray8 | Rgb24> via FramePool<F>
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
  AVX2 StreamTiler (1x2 / 2x2 / 3x3 / 4x4) + Zero-Alloc SIMD OSD
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
 Pure-Blood MP4   Pure-Blood RTSP   Preview / JSONL / Fake
(--sink file:.mp4) (--sink rtsp://) (--preview / --infer-log)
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
- **Runtime:** Any Linux x86-64 CPU with **AVX2 + FMA + F16C** (`x86-64-v3`, Intel Haswell 2013+ / AMD Excavator+) and standard `libc.so.6`. **Zero external shared libraries required.**
- **Build from source:** [Blood 0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19) & Clang 18 (linker). No FFmpeg dev headers, no ONNX Runtime, no C compiler inputs.

### Build from Source

```sh
git clone https://github.com/<your-org>/bloodstream.git
cd bloodstream
make build
readelf -d ./bloodstream | grep NEEDED   # -> ONLY libc.so.6!
./bloodstream --version
./bloodstream --help
./scripts/demo.sh                        # One-command full-color H.264 MP4 demo
```

### Run via Docker

```sh
docker build -t bloodstream .
docker run --rm bloodstream --version
docker run --rm -v "$PWD:/work" bloodstream --color --sink file:/work/out.mp4 /work/input.mp4 90
```

### Compile Any Stock ONNX Model in Pure Blood (Zero Python)

```sh
# Built-in Pure-Blood ONNX -> .bsm compiler (INT16 vpmaddwd by default, or --fp32)
./bloodstream compile yolov8n.onnx yolov8n.bsm --size 640
./bloodstream compile mobilenetv2-12.onnx mobilenetv2.bsm
./bloodstream compile squeezenet1.1-7.onnx squeezenet1.1.bsm --fp32

# Or pass a raw .onnx file directly at runtime (compiled in-memory in Pure Blood):
./bloodstream --onnx yolov8n_640.onnx --track --osd --sink file:out.mp4 input.mp4 90

# Optional Python compiler for specialized YOLOv8n full-color .bsy bundles (VNY80007):
python3 tools/compile_yolov8.py --dtype vpmadd-rgb yolov8n.onnx yolov8n_vpmadd_rgb.bsy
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

| Category | Flags / Subcommands |
|---|---|
| **Subcommands** | `compile INPUT.onnx OUTPUT.bsm [--size N] [--fp32]` |
| **General** | `-h`/`--help`, `-V`/`--version`, `--config FILE.json`, `--color`, `--decode-only`, `--latest`, `--av-sync`, `--reconnect N`, `--metrics` |
| **Filters & Sinks** | `--filter invert\|brighten[:N]\|darken[:N]\|threshold[:N]`, `--reconfig FRAME=SPEC`, `--tee SPEC=OUT`, `--sink fake\|preview[:WxH]\|rtsp://URL\|file:PATH` (`.mp4`/`.pgm`/`.ppm`) |
| **Pure-Blood AI** | `--aot MODEL.bsy\|.bsm\|.bsw`, `--sgie MODEL.bsm`, `--aot-size N`, `--onnx MODEL.onnx`, `--onnx-threads N`, `--onnx-workers N`, `--infer-interval N`, `--motion-threshold N`, `--infer-log PATH` |
| **Tracking & Analytics** | `--track`, `--osd`, `--zone NAME=x1,y1,x2,y2[:cls]` (or polygon `x1,y1;x2,y2;x3,y3[:cls]`), `--line NAME=x1,y1,x2,y2[:cls]` |
| **Multi-Camera** | `--multi-in URL1,URL2,...` (or repeatable `--in URL`), `--batch-size 1..8`, `--batch-timeout-us US`, `--tile WxH` |

---

## Testing & Benchmarks

```sh
make test        # blood build --release + blood lint (0 findings) + 161 release unit tests + file pipeline suite
make onnx        # Pure-Blood ONNX compiler, AOT engines, PGIE->SGIE cascade, multi-cam tiler & QDQ checks
make rtsp        # Live 1080p30 RTSP/TCP ingest against MediaMTX
make rtspsink    # Live 1080p30 RTSP-in -> SIMD -> Pure-Blood H.264 RTSP-out relay
make reconnect   # Publisher drop & exponential-backoff recovery test
make bench       # Paired throughput benchmark vs FFmpeg
make multi       # 4-client CPU/frame comparison vs FFmpeg & GStreamer
./scripts/release.sh --version v0.1.0 --out-dir dist   # Verified release tarball + SHA256SUMS.txt
```

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
