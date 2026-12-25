<img src="assets/icon.svg" width="64" height="64" alt="">

# veins

Veins reads RTSP over TCP or a local video, inverts grayscale pixels with
Blood SIMD, and optionally saves the last processed frame as a binary PGM.
Two Blood tasks overlap decoding and filtering with a bounded pool of frame slots.

## Build and run

Tested on Linux x86-64 with Blood 0.0.19, Clang 18 and FFmpeg 4.4.2.
Install [Blood](https://github.com/anomalyco/blood/releases/tag/v0.0.19)
and Clang 18 on PATH. On Debian or Ubuntu the remaining packages are
`make ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev`.
Tests use Python 3 and an FFmpeg build with libx264.

```sh
make build
./veins sample.mp4 30 last.pgm
./veins --filter brighten:40,invert sample.mp4 30 chain.ppm
./veins --filter brighten:40 --tee invert=branch.ppm sample.mp4 30 primary.pgm
./veins --filter invert --reconfig 15=threshold:128 --metrics sample.mp4 30 switched.pgm
./veins --fakesink sample.mp4 300
./veins --preview sample.mp4 60
./veins --filter invert --sink rtsp://127.0.0.1:8554/out rtsp://127.0.0.1:8554/in 300
./veins --onnx .deps/models/mobilenetv2-12-int8.onnx --onnx-workers 4 --onnx-threads 1 --fakesink --metrics sample.mp4 120
./veins --aot .deps/models/squeezenet1.1.veinsw --onnx-workers 4 --motion-threshold 5 --fakesink --metrics sample.mp4 120
./veins --color --aot .deps/models/yolov8n_vpmadd_rgb.veinsy --aot-size 640 --infer-interval 3 --track --osd --zone lot=360,160,740,420 --line gate=480,100,480,420 --sink file:out.mp4 sample.mp4 200
./veins --color --multi-in cam1.mp4,cam2.mp4,cam3.mp4,cam4.mp4 --batch-size 4 --infer-interval 3 --track --osd --zone lot=360,160,740,420 --line gate=480,100,480,420 --tile 1280x720 --aot .deps/models/yolov8n_vpmadd_rgb.veinsy --aot-size 640 --sink file:quad_color.mp4 120
./veins --aot .deps/models/yolov8n_640_int8_vpmadd.veinsm --sgie .deps/models/mobilenetv2_qdq_vpmadd.veinsm --onnx-threads 4 --fakesink sample.mp4 60
./veins --config pipeline.json
./veins rtsp://127.0.0.1:8554/stream 150 preview.pgm
./veins --decode-only rtsp://127.0.0.1:8554/stream 150
./veins --latest --reconnect 6 rtsp://127.0.0.1:8554/stream 900 live.pgm
./veins --cuda sample.mp4 90 gpu.pgm
```

Run `./veins [OPTIONS] INPUT [COUNT [OUTPUT.pgm|.ppm]]`. The default limit is 30
decoded frames. Output ending in `.ppm` runs typed `Gray8 -> RGBA` conversion
and writes binary P6 PPM; all other paths write binary P5 PGM. Choose a separate
destination because an existing output is overwritten. Use trusted inputs and
avoid credentials in command-line arguments.

- `--filter SPEC` selects one or more comma-separated Blood SIMD kernels:
  `invert` (default), `brighten[:N]` (0–255, default 32), `darken[:N]`
  (0–255, default 32), and `threshold[:N]` (0–255, default 128). The first
  stage runs directly on the borrowed decoder plane; subsequent stages chain
  through `transform_frame` and recycle `Video<Gray8>` buffers from
  `FramePool<Gray8>`. Cannot be combined with `--decode-only`.
- `--tee SPEC=OUTPUT` fans out filtered frames concurrently over a bounded
  `FrameEdge<Gray8>` to a second Blood task (`copy=PATH` or `FILTER_CHAIN=PATH`,
  writing `.pgm` or `.ppm`). Recycled buffers avoid per-frame heap allocations
  and refcount atomics. Cannot be combined with `--decode-only`.
- `--av-sync` tracks interleaved audio timestamps from the demuxer and classifies
  video frames against the audio clock via `SyncClock` (40 ms tolerance, 100 ms
  late-drop threshold), reporting `av_dropped`.
- `--metrics` enables fixed-capacity per-stage latency recording (`decode`,
  `filter`, and `tee`) with zero steady-state allocations, printing `avg_us`,
  `p50_us`, `p99_us`, and `max_us` per stage at exit.
- `--reconfig FRAME=FILTER_CHAIN` (repeatable) pushes live filter updates over
  `ControlBus` at decoded frame `FRAME` without reopening the decoder or
  dropping the connection — including live GPU-to-host transitions under `--cuda`.
- `--config FILE.json` loads a runtime pipeline definition (`input`, `count`,
  `output`, `filter`, `tee`, `sink`, `reconfig`, `metrics`, `av_sync`, `cuda`,
  etc.) via `std.json.Cursor` and dispatches over the same monomorphized stages.
- `--sink SPEC` selects an explicit output sink (also configurable via `"sink"`
  in `--config`):
  - `fake` / `null` (shortcut `--fakesink`): runs the full filter pipeline and
    discards processed frames with zero disk or network I/O (zero downloads
    under `--cuda`), reporting `sink=fake sink_frames=N sink_bytes=B`.
  - `rtsp://URL` / `rtsps://URL` (shortcut `--rtsp-sink URL`): encodes processed
    frames to H.264 (`libx264` ultrafast/zerolatency) and publishes live over
    RTSP/TCP on a concurrent Blood task fed by `FrameEdge<Gray8>`.
  - `preview` or `preview:WxH` (shortcut `--preview`): renders a live ANSI
    24-bit truecolor Unicode half-block (`▀`) preview with status bar over
    `FrameEdge<Gray8>` using a reusable zero-alloc frame buffer.
  - `file:PATH`: saves the final frame to `PATH` (`.pgm` or `.ppm`), OR when
    `PATH` ends in `.mp4` encodes the entire live stream (Gray8 or full-color
    `Rgb24`, single-camera or multi-camera tiled mosaic) directly to playable
    H.264 `yuv420p` MP4 (`+faststart`) on a concurrent Blood task via `Mp4Out`.
- `--onnx MODEL.onnx` attaches a concurrent ONNX Runtime inference stage over
  `FrameEdge<Gray8>` (`dlopen("libonnxruntime.so")`, so builds without ONNX
  Runtime stay independent). Blood preprocesses `Video<Gray8>` to NCHW `f32`
  via precomputed resize + ImageNet normalization LUTs (zero steady-state
  allocations), runs the model, and reports `infer_frames`, `infer_skipped`,
  `infer_top1`, `preprocess_us`, `infer_us`, and `stage=infer` under `--metrics`.
  Use `--onnx-threads N` (1–64) for intra-op CPU threads, `--onnx-workers N`
  (1–16) to run data-parallel Blood workers sharing one thread-safe `OrtSession`,
  and `--motion-threshold N` (1–1000 permille) to gate inference with Blood
  AVX2 `u8x32` frame differencing (`vpmovmskb` + `popcnt`, skipping static frames).
- `--aot MODEL.veinsw|MODEL.veinsy|MODEL.veinsm` runs the zero-dependency
  pure-Blood AOT inference engines with zero `libonnxruntime.so` and zero C
  inference code:
  - `.veinsm` (`aot_graph.blood`, compiled from **any** standard vision ONNX
    graph via `tools/compile_onnx.py` — tested on FP32/INT8/QDQ MobileNetV2,
    SqueezeNet 1.1, YOLOv8n, and ViT/Attention blocks): general static-liveness
    DAG runtime with Conv+BN folding, native INT8-QDQ / `ConvInteger` /
    `QLinear*` lowering, Vision Transformer / YOLOv11 ops (`Transpose`,
    `BatchedMatMul`, `Softmax`, `LayerNorm`, `Elemwise` + AVX2 `GELU`, `Pad`),
    `4×24` FP32 & `W11A12` `2×16_d2` `vpmaddwd`, direct zero-`im2col` `3×3 s=2`
    (FP32 & `W10A12` `vpmaddwd`), Winograd `F(4x4, 3x3)`, AVX2 depthwise `3×3`,
    separable `5×5` MaxPool, automatic factored `Resize2x+Concat+1×1` &
    `Concat2+1×1` fusion, automatic sparse demand-driven YOLO Detect box head,
    and Classifier / YOLO Detect heads.
  - `--sgie CLASSIFIER.veinsm` attaches a zero-alloc secondary ROI classifier
    (`PGIE → SGIE` cascade) that crops and classifies every detected box in
    pure Blood (single-stream and multi-stream).
  - `.veinsw` (`aot_cnn.blood`, compiled via `tools/compile_squeezenet.py`):
    SqueezeNet 1.1 with collapsed Gray8 stem, Winograd `F(2x2, 3x3)`, 6×16 AVX2
    `f32x8.fma`, and fused `Conv25+ReLU+GAP`.
  - `.veinsy` (`aot_yolo.blood` + `aot_yolo_turbo.blood` + `aot_yolo_vpmadd.blood`
    + `aot_yolo_rgb.blood` + `aot_yolo_batch.blood`, compiled via
    `tools/compile_yolov8.py`): stock 63-Conv YOLOv8n at any stride-32
    resolution via `--aot-size N` (64–2048, default `640`, e.g. `1088`),
    supporting six auto-detected binary formats:
    - `--dtype turbo` (`VNY80004`, 29.9 MB, **fastest FP32**, 0.9996 IoU / 100% match):
      `4×24` AVX2 FMA GEMMs (`MC=72`), zero-`vdivps` minimax `silu_pw66`,
      balanced Winograd `F(4x4, 3x3)` with strided zero-copy `C2f`, split-helper
      direct `3×3 s=2` `4×24`, rolling row-band cache-fused `model.2 + model.3`
      (eliminating `p2_out`), algebraically factored `upsample2x + 1×1`, fused
      `concat2 + 1×1`, separable parallel SPPF, fused Gray8 letterbox + 3-row
      L2 ring-buffer stem with 16:9 pad-row shortcut, zero-`cls_out` L1-tiled
      `cv3.2` + AVX2 scan, and 100% bit-exact sparse demand-driven Detect Box
      head (`cv2.{0,1,2}` evaluated only on surviving class anchors).
    - `--dtype turbo-rgb` (`VNY80006`, 29.9 MB, **native full-color RGB24**):
      keeps the full 3-channel RGB `model.0` stem (`K=27`) for `--color`
      pipelines (`0`-px / `0`-milli exact match vs ONNX Runtime RGB).
    - `--dtype vpmadd-rgb` (`VNY80007`, 16.5 MB, **full-color 41-layer `vpmaddwd`**):
      combines the 3-channel RGB24 `model.0` stem with all 41 `vpmaddwd` heavy
      layers (45% smaller weights and fastest 4-cam color throughput at `1088`).
    - `--dtype vpmadd` (`VNY80005`, 16.5 MB, **41-layer 256-bit `vpmaddwd`**, 0.998 IoU):
      compiles 41/63 heavy layers (18 Winograd `F(4x4)` + 19 `1×1` in `W11A12`,
      plus 4 direct zero-`im2col` `3×3 s=2` layers in `W10A12`) to overflow-proof
      signed 16-bit integer `vpmaddwd %ymm` (`2×16_d2` dual-accumulator
      `wrapping_sub`, SROA `vpbroadcastd`, 7-insn IEEE-754 magic-add quant,
      45% smaller weights, fastest at `640`/`320` on Haswell and unlocks 2×
      AVX2 FP32 compute ceiling on Zen 3–5 & Intel 12th–15th Gen CPUs).
    - `--dtype fp32` (`VNY80001`, 18.2 MB, Winograd `F(2x2, 3x3)`, bit-exact).
    - `--dtype f16` (`VNY80003`, 8.7 MB, hardware F16C `vcvtph2ps`, 0.9987 IoU).
    - `--dtype w8` (`VNY80002`, 4.5 MB, symmetric per-channel & per-Winograd-point
      INT8 weights, 3.9× smaller / L3-resident, 0.9728 IoU).
  - `--color` enables the native end-to-end `Rgb24` pipeline (`FramePool<Rgb24>`,
    3-channel `VNY80006` / RGB `.veinsm` inference, `Osd.draw_rgb24`, full-color
    H.264 `RtspSink`, 24-bit truecolor ANSI preview, and direct P6 PPM export).
  - `--track`, `--osd`, and `--infer-interval N` (1–64): runs DeepStream-style
    Pure-Blood ByteTrack + constant-velocity Kalman tracking (`tracker.blood`)
    and zero-alloc AVX2 SIMD On-Screen Display (`osd.blood` — 2px boxes, 5×7
    font labels, trajectory trails, FPS HUD on `Gray8`, `Rgb24`, and `RGBA`),
    running full detection every `N`th frame and Kalman prediction in `< 50 us`
    on intermediate frames.
  - `--in URL` (repeatable) / `--multi-in URL1,URL2,...`, `--batch-size B`
    (1–8), `--batch-timeout-us US`, `--reconnect N`, and `--tile WxH`: Pure-Blood
    lockstep `StreamMux` with per-stream fault-isolated reconnect (`mux.blood`),
    AVX2 SIMD `StreamTiler` / `StreamTilerRgb24` with native-resolution per-cell
    OSD & `CAM 0..N` badges (`tiler.blood`, `multi_color.blood`), per-camera
    ByteTrack + `--infer-interval` (`multi_pipeline.blood`), and true `B`-frame
    batched YOLOv8n (`VNY80004/5/6/7`) / `.veinsm` + `--sgie` feeding native
    H.264 `.mp4`, `RtspSink`, `PreviewSink`, `FakeSink`, or PGM/PPM output
    (also configurable via JSON `--config`).
  - `--zone NAME=x1,y1,x2,y2[:cls]` (or polygon `NAME=x1,y1;x2,y2;x3,y3[:cls]`)
    and `--line NAME=x1,y1,x2,y2[:cls]` (repeatable, or `"zones"`/`"lines"` in
    `--config`): zero-alloc Pure-Blood spatial analytics (`analytics.blood`) with
    live occupancy/unique/dwell tracking, oriented debounced IN/OUT tripwire
    counters, OSD overlays (Gray8, RGBA, Rgb24, and tiled cells), and JSONL
    `"analytics"` enrichment.
  - All engines support `--onnx-workers`, `--motion-threshold`, `--infer-log PATH`
    (lock-free `pts_us`-sorted JSONL), and JSON `--config`.

- `--cuda` requests NVIDIA hardware decoding via FFmpeg. It requires an
  FFmpeg build with CUDA support, a working NVIDIA driver and a compatible
  GPU and codec. The command fails if unavailable. CPU decoding is the default.
  For supported 8-bit YUV and gray formats, inversion runs on the GPU via PTX
  so frames stay on device with zero host downloads unless a snapshot is saved.
  Pass `--host-filter` with `--cuda` to download each frame and run Blood's
  CPU SIMD filter instead. Test with your actual workload before choosing a
  decoder.
- `--decode-only` skips filtering and file output. With CUDA this also skips
  downloading the decoded image.
- `--latest` replaces the waiting frame when a newer one arrives while the
  consumer is busy. This favors freshness over processing every frame. The
  count limit still applies to decoded frames. The last decoded frame is
  retained for output. Without this option frames are processed in order.
- `--reconnect N` enables up to N additional RTSP connection attempts across
  the entire run (1–100). Failed opens, read errors and early EOF trigger
  retries after 250 ms, doubling up to 4 seconds. Frame counts continue across
  connections. Source timestamps may restart. Each connection has its own
  decoder, geometry and buffers. Exhaustion before COUNT exits nonzero without
  saving a partial snapshot. Decode, render and output errors are fatal.
  By default a clean EOF after at least one frame succeeds.

The summary reports `frames` delivered to the consumer, `decoded` before
queue replacement, `dropped` by the application and `retries` attempted.
It does not count network packet loss.

## How frames move

1. FFmpeg opens the stream. For RTSP, Veins skips frame-rate estimation and
   selects slice threading to avoid frame-thread buffering. Keyframe spacing
   and network conditions still affect startup.
2. A producer takes a free slot, decodes into its AVFrame and sends the slot
   number through a bounded FIFO. Ordered mode uses two slots and waits
   for a free slot. Latest mode uses three slots so one frame can be in
   processing, one waiting and one decoding. FFmpeg and the network stack
   maintain their own buffers.
3. The consumer lends the plane to a synchronous Blood callback. For common
   host-side 8-bit YUV and gray formats it reads native luma directly, skips row padding
   and writes 255 minus each sample into one reusable packed output. There is
   no intermediate luma copy. Other formats use a reusable libswscale gray
   frame first. The decoder never writes a slot until the consumer returns it.
4. On EOF the decoder drains delayed frames. On consumer failure, an atomic
   cancellation flag interrupts pending reads and closing the queues wakes
   blocked tasks. The parent joins both tasks before releasing FFmpeg state.

The CLI samples presentation timestamps in microseconds on the first frame,
every 30 deliveries per connection and at the requested limit. Frame numbers
refer to decoded positions. `open_us` ends at the first successful open.
`first_frame_us` starts before opening and ends when the consumer finishes the
first frame. `loop_us` includes task startup, decoding, processing, progress
output, joining and subsequent reconnects. It excludes the final file write. `transform_ns_per_frame`
includes the render callback and any pixel conversion. It is zero in decode-only
mode. These wall times can overlap and should not be summed.

## Validate and benchmark

- `make test` runs lint, release-mode Blood tests and generated fixtures.
  Coverage includes SIMD tails, padded rows, early stops, draining B-frames,
  audio skipping, RGB conversion, producer and consumer failures, and pixel
  equality against FFmpeg's `extractplanes=y,negate`. Blood 0.0.19's default
  debug test link failed on the test host with a TLS symbol mismatch.
- `make cuda` compares CPU and CUDA snapshots, exercises decode-only mode,
  and checks that hiding the GPU causes a clear failure.
- `make bench` generates a 300-frame 1080p H.264 file, warms both CLIs, then
  alternates their order across six paired runs. Rates include process launch,
  decode, luma extraction, inversion and exit. FFmpeg uses a filter graph and
  null muxer. Neither pipeline saves an image.

Live targets require [MediaMTX](https://github.com/bluenviron/mediamtx)
(tested with 1.23.0) on PATH and free loopback port 18554. Run them one at a
time. They publish a pre-encoded 1080p30 H.264 clip with a one-second GOP.

- `make rtsp` checks 150 decoded frames and the output size.
- `make rtspsink` runs a live 1080p30 RTSP-in → Blood SIMD invert → H.264
  RTSP-out relay against MediaMTX while a second Veins reader verifies 45
  relayed frames, plus checks clean failure against an unreachable RTSP port.
- `make onnx` runs ONNX Runtime inference (`ONNX_MODEL`, defaulting to
  `.deps/models/mobilenetv2-12.onnx`) on a 1080p clip via CLI and JSON
  `--config`, checking `stage=infer` metrics and deterministic top-1 output.
- `make reconnect` stops the publisher after 30 frames, starts it again,
  verifies the combined output and checks that the retry budget is enforced.
- `make soak` runs four publishers on distinct RTSP paths with different
  images. Four Veins processes each decode and filter 1,800 frames. Use
  `make soak CUDA=1` for hardware decode or set `SECONDS_PER_STREAM=300`
  for five minutes of source frames per stream. The test checks frame
  counts and final image sizes. It reports elapsed time separately.
- `make latency BASELINE=/path/to/previous-veins` starts both binaries
  together six times, alternating launch order. Save the earlier executable
  outside the build target before rebuilding. It compares each CLI's
  `first_frame_us` on the same feed. This measures startup, not camera-to-screen
  delay.
- `make multi` runs four independent client processes against one publisher
  for each of Veins, FFmpeg and GStreamer. Each client must decode 120 frames.
  Three trials rotate the order of the tools. CPU milliseconds per frame use
  the clients' combined user and system CPU time including launch, probing
  and shutdown. The GStreamer client also starts a Python interpreter.
  All three use libavcodec with slice threading and discard decoded frames.
  Wall time includes waiting for the live publisher. This test needs Python
  GObject bindings, GStreamer introspection data, base/good plugins and libav
  (Ubuntu packages `python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-plugins-base
  gstreamer1.0-plugins-good gstreamer1.0-libav`).

## Pipeline library design

The end state is a video pipeline library that keeps GStreamer's mental
model — stages connected edge-to-edge — but moves almost all of its
machinery from runtime to compile time. GStreamer's elements, pads and
caps exist to work around what C cannot express: without a type system
across plugin boundaries it needs runtime caps negotiation, without an
ownership system it refcounts every buffer, and without scoped tasks it
needs a state machine and sentinel-based EOS. Blood can express all of
that directly, so the library is built as typed stage composition
instead:

1. **Caps as types.** A stage's frame type carries its pixel format and
   dimensions as type parameters — `Video<NV12, 1920, 1080>` — and a
   stage composes only when its input type matches the previous stage's
   output. "Caps negotiation" is a compile error, not a runtime
   `NOT_NEGOTIATED`. A `Supports<T>` trait picks the kernel for each
   format; where no native kernel exists, the builder inserts a
   swscale `convert` stage automatically, so no runtime format branch
   ever reaches the pixel loop. Each filter kernel monomorphizes per
   format, dropping the dispatch switch entirely.
2. **Linear frame ownership.** Frame slots are affine values handed
   exclusively through bounded channels — the discipline the CLI already
   uses, now proven by the type system. There are no buffer refcount
   atomics, no use-after-free or double-free classes of bug, and the
   decoder never writes a slot until the consumer returns it.
3. **Stages as scoped tasks.** Every edge is a bounded channel with
   back-pressure; every stage is a task forked inside one `all { ... }`
   group. Early stop, latest-mode frame dropping and reconnect become
   structured cancellation (`race`), and teardown is structural — no
   state machine, no sentinel values, no manual flush protocol.
4. **Effects in the signatures.** Stages declare what they can fail
   with (`fails { DecodeError }`) and what they need (`needs`), so the
   compiler enumerates failure paths instead of returning flow enums
   and hoping callers check them.
5. **DAGs for the rest.** Linear chains do not cover A/V merge at a
   sink or fan-out to preview and encode. A graph builder gives each
   edge its type, so a mismatched connection is again a compile error.
   Users who need pipelines assembled at runtime get a thin dynamic
   dispatcher over the same monomorphized stages.

Phases:

1. **Typed stage core** — landed across `format.blood`, `pipeline.blood`, and
   `main.blood`: `Pix` trait (`marker`, `name`, `row_stride`, `frame_bytes`)
   with `Gray8`, `NV12`, `RGBA`, and opaque `Decoded` markers; owned
   `Video<F>` frames recycled across frames and reconnects by `FramePool<F>`;
   compile-time `Gray8`-only `encode_pgm`; and linear `Slot<F>` tokens moved
   over bounded `SlotEdge` channels so zero-copy decoder AVFrame ownership is
   checked statically without magic sentinels or refcounts.
2. **Kernel specialization** — landed in `kernel.blood` and wired into
   `main.blood`: monomorphized `u8x32` Blood SIMD kernels (`Invert`,
   `Brighten`, `Darken`, `Threshold`) specialized per pixel format via
   `Supports<F>` on `Spec<K, F>` (`Gray8`, `NV12` luma+chroma, `RGBA`
   alpha-preserving), plus zero-allocation steady-state `transform_frame`
   chaining (verified with `@budget(max_heap_allocs: 0)`) and `--filter`
   CLI chaining. The C layer stays strictly for demux/decode and optional
   CUDA device execution.
3. **Conversion and graphs** — landed in `convert.blood`, `graph.blood`, and
   `main.blood`: typed `Converts<Src, Dst>` via `ConvertPlan<Src, Dst>`
   (`Gray8 <-> RGBA`, `Gray8 <-> NV12`, `NV12 -> RGBA`), compile-time `RGBA`-only
   `encode_ppm`, zero-alloc `convert_and_transform` bridging unsupported
   format/kernel pairs (`RGBA -> Gray8 -> Threshold`), concurrent pooled fan-out
   over `FrameEdge<F>` (`--tee SPEC=OUTPUT`), and audio-master `SyncClock`
   (`--av-sync` using demuxed audio PTS from `decoder.c`).
4. **Scheduling** — landed in `schedule.blood` and wired into `main.blood`:
   fixed-capacity zero-alloc per-stage latency metrics (`StageMetrics`: `avg`,
   `p50`, `p99`, `max` for `decode`, `filter`, and `tee`), lock-free live filter
   reconfiguration over `ControlBus` (`--reconfig FRAME=SPEC`, including live
   CUDA GPU-to-host switching), and a JSON runtime pipeline dispatcher
   (`--config FILE.json` via `std.json.Cursor`).
5. **UI & Sinks** — landed in `sink.blood`, `rtsp_sink.c`, and `main.blood`:
   unified `SinkKind` (`FakeSink`, `FileSink`, `RtspSink`, `PreviewSink`) over
   the same typed `FrameEdge<Gray8>` interface — including zero-I/O `--fakesink`,
   concurrent H.264/RTSP live publishing (`--sink rtsp://...`), and zero-alloc
   steady-state ANSI truecolor half-block live preview (`--preview` /
   `--sink preview:WxH`).

## Limits

Each process reads one stream. Resolution must remain fixed during a
connection and cannot exceed 8192² pixels. FFmpeg uses cooperative deadlines
of 15 seconds for opening and probing and 10 seconds per frame. Latest mode
cannot clear upstream network or decoder buffering. Loopback measurements
do not establish performance on external networks or physical cameras.
