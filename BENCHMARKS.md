# Bloodstream `v0.1.0` — CPU Benchmark Methodology & Receipts

All numbers in `README.md` and the release showcase videos come from real, repeatable runs on stock `YOLOv8n`, `SqueezeNet 1.1`, and `MobileNetV2` ONNX weights. This document discloses exact hardware, pinning, competitor settings, accuracy parity, and cases where ONNX Runtime wins.

---

## 1. Test Environment

- **CPU:** Intel Core i7-4790K (2014 4-core / 8-thread Haswell, AVX2 + FMA + F16C, **no AVX-512 / no VNNI**)
- **OS:** Linux x86-64 (Ubuntu 22.04, glibc ≥ `2.34`)
- **Bloodstream Binary:** `bloodstream v0.1.0` (`3,954,960` bytes / `<4 MB` / `3.77 MiB` — **0 external libraries**, standard OS `libc.so.6` only)
- **Competitor Stack:**
  - **GStreamer `1.20.3`** (`gst-launch-1.0 filesrc ! qtdemux ! avdec_h264 max-threads=4 ! videoconvert ! video/x-raw,format=RGB ! fdsink`)
  - **FFmpeg `libavformat`/`libavcodec`/`libswscale`** (in-process C API, `dec->thread_count = 4`, `SWS_BILINEAR`, zero pipe copy)
  - **ONNX Runtime `1.20.1`** (`libonnxruntime.so.1.20.1`, `ORT_ENABLE_ALL`, C API harness compiled with `gcc -O3 -march=native -pthread`)
  - **Precision note for ORT on Haswell:** On non-VNNI AVX2 CPUs, ORT FP32 (`~5.6–6.3 s` for 90 frames) runs faster than ORT dynamic INT8 (`~8.54 s` for 90 frames), so we benchmark against **ORT FP32** as the stronger baseline. On modern CPUs with AVX-512 VNNI or AVX-VNNI, ORT INT8 will narrow the INT16 gap.

---

## 2. Pinned 4-Core End-to-End 3-Way Comparison (`taskset -c 0-3`)

- **Input:** `768×432` H.264 wildlife clip (`horse_walk.mp4`, `90` frames, `30 fps`)
- **Workload:** Decode H.264 → RGB24 → letterbox `640×640` → stock `YOLOv8n-640` inference on **every single frame (`infer-interval = 1`, zero frame skipping)** → NMS (`conf ≥ 0.28`, `IoU ≥ 0.45`) → discard (`fakesink`, matching ORT's no-encode scope)
- **Pinning:** Every process strictly pinned to 4 physical cores via `taskset -c 0-3` (eliminating hyperthread bleed). Warmed up prior to measurement; median of 3 runs reported.
- **Steelmanned threading:** Tested ORT in BOTH standard **`1w×4T`** (1 session, `intra_op=4`) AND **`4w×1T`** (4 parallel pthread worker sessions, `intra_op=1` each). On 4 pinned Haswell cores, `1w×4T` was FFmpeg+ORT's fastest mode (`5,587 ms` vs `6,802 ms` for `4w×1T`, due to L3 cache contention across 4 ORT session arenas), while `4w×1T` slightly helped GStreamer+ORT (`5,758 ms` vs `6,279 ms`).

| Pipeline | Precision | Concurrency | Open (ms) | Loop (ms) | FPS | vs GSt `1w×4T` | vs FF `1w×4T` | External Libs |
|---|---|---|---:|---:|---:|---:|---:|---|
| **GStreamer 1.20.3 + ORT 1.20.1** (`C -O3`) | FP32 | `1w×4T` | `65.0` | `6,278.8` | `14.33` | `1.00×` | `0.89×` | `160+` transitive (`libgstlibav`+ORT) |
| **GStreamer 1.20.3 + ORT 1.20.1** (`C -O3`) | FP32 | `4w×1T` (median of 3) | `153.9` | `5,758.3` | `15.63` | `1.09×` | `0.97×` | `160+` transitive |
| **FFmpeg `libav*` + ORT 1.20.1** (`C -O3`) | FP32 | `1w×4T` | `96.9` | `5,587.3` | `16.11` | `1.12×` | `1.00×` | `126` transitive (`5` direct external) |
| **FFmpeg `libav*` + ORT 1.20.1** (`C -O3`) | FP32 | `4w×1T` (median of 3) | `234.4` | `6,802.0` | `13.23` | `0.92×` | `0.82×` | `126` transitive (`5` direct external) |
| **Bloodstream `v0.1.0` Turbo RGB** (0 quant) | **FP32** | `4w×1T` (median of 3) | **`0.54`** | **`2,346.9`** | **`38.35`** | **`2.68×`** | **`2.38×`** | **`0`** *(OS `libc` only)* |
| **Bloodstream `v0.1.0` W11A12 RGB + Track + OSD** | **INT16** (`41` `vpmaddwd` + `22` FP32) | `4w×1T` (median of 3) | **`0.57`** | **`1,853.6`** | **`48.55`** | **`3.39×`** | **`3.01×`** | **`0`** *(OS `libc` only)* |
| **Bloodstream `v0.1.0` W11A12 RGB + Track + OSD** *(logged JSONL receipt used in video)* | **INT16** | `4w×1T` (with `--infer-log`) | **`0.53`** | **`2,022.9`** | **`44.49`** | **`3.10×`** | **`2.76×`** | **`0`** *(OS `libc` only)* |
| **Bloodstream `v0.1.0` W11A12 RGB + H.264 MP4 Encode** | **INT16** | `4w×1T` (`--sink file:.mp4`) | **`0.59`** | **`2,156.1`** | **`41.74`** | **`2.91×`** | **`2.59×`** | **`0`** *(OS `libc` only)* |

### Accuracy Parity on `horse_walk.mp4` (Raw Detections vs ORT FP32, `conf ≥ 0.45`)
- **Bloodstream Turbo FP32 RGB vs ORT FP32:** `360 / 364` detections matched (`IoU ≥ 0.5`), **mean matched IoU = `0.9909`** (differences come solely from `swscale` bilinear vs Bloodstream integer YUV→RGB + nearest letterbox; on identical input pixels at 1088p Gray8, mean IoU = **`0.9996`** with `105/105` matched).
- **Bloodstream W11A12 INT16 RGB vs ORT FP32:** `360 / 364` detections matched (`IoU ≥ 0.5`), **mean matched IoU = `0.9899`** (on identical input pixels at 1088p Gray8, V5 `vpmadd` INT16 mean IoU = **`0.9934`** with `105/105` matched).

### External Library Disclosure (`ldd` vs `readelf -d`, excluding standard OS `libc.so.6`)
- `./bloodstream`: **`0`** external shared libraries (`1` total `NEEDED` / `ldd` entry: standard OS `libc.so.6`).
- `ort_bench` (`libavformat` + `libavcodec` + `libswscale` + `libavutil` + `libonnxruntime` + `libm`): **`5`** direct external libraries (`6` total `NEEDED` including `libc`), **`126`** external transitive `=>` entries (`127` total) on Ubuntu 22.04 (Ubuntu's distro `libavcodec` enables optional codecs like `libx265`/`libvpx`/`libpulse`/`libvulkan`; a custom stripped static FFmpeg build would significantly reduce transitive `.so` count while still requiring C/asm + `libonnxruntime.so`).
- `gst-launch-1.0` + `libgstlibav.so` + `libonnxruntime.so`: **`160+`** external transitive `=>` entries (`163+` total).

---

## 3. Additional Model & Multi-Camera Benchmarks (Same Host)

| Benchmark | Bloodstream | ONNX Runtime `1.20.1` | Speedup | Notes |
|---|---:|---:|---:|---|
| **YOLOv8n `1088×1088` Gray8 FP32 (`1w×4T`)** | `71.1 ms` (`14.0 FPS`) | `253.2 ms` (`3.95 FPS`) | **`3.56×`** | `105/105`, `0.9996 IoU` |
| **YOLOv8n `1088×1088` Gray8 FP32 (`4w×2T`, 8 logical threads)** | `20.27 FPS` (~`197 ms` lat) | `4.89 FPS` (best ORT) | **`4.15×`** | Full 4C/8T saturation |
| **YOLOv8n `640×640` Gray8 INT8 → `.bsm` (`4T`)** | `35.9 ms` (`27.8 FPS`) | `87.3 ms` (`11.5 FPS`) | **`2.43×`** | Built-in `bloodstream compile` |
| **SqueezeNet 1.1 `224×224` FP32 → `.bsm` (`4T`)** | `354.0 FPS` | `240.8 FPS` | **`1.47×`** | Exact top-1 class parity |
| **MobileNetV2 `224×224` FP32 → `.bsm` (`4T`)** | `203.5 FPS` | `159.0 FPS` | **`1.28×`** | Exact top-1 class parity |
| **MobileNetV2 `224×224` QDQ INT8 → `.bsm` (`4T`)** | `7.24 ms` (`138.1 FPS`) | **`3.62 ms` (`276.6 FPS`)** | **`0.50×` (ORT wins `2×`)** | **Known weakness:** depthwise-separable QDQ convs favor ORT's MLAS INT8 kernel today |
| **4-Cam Full-Color `640` (`int=3`) + Track + Analytics + H.264 MP4** | **`81.6 agg FPS`** | — | — | `1280×720` 2×2 tiled MP4 |
| **4-Cam Full-Color `640` (`int=4`) + Track + OSD (`fakesink`)** | **`95.3 agg FPS`** | — | — | Native `Rgb24` end-to-end |

---

## 4. Reproducing on Your Machine

```sh
# 1. Verify ELF dependencies & run Pure-Blood unit tests
readelf -d ./bloodstream | grep NEEDED
blood test --release

# 2. Benchmark Bloodstream on any local H.264 MP4 (every frame inferred, real wall_us JSONL)
taskset -c 0-3 ./bloodstream --color \
  --aot yolov8n_vpmadd_rgb.bsy --infer-interval 1 --onnx-workers 4 \
  --track --osd --no-hud --infer-log timings.jsonl --sink fake input.mp4 90

# 3. Built-in paired throughput / multi-cam test harnesses
make onnx
make bench
make multi
```
