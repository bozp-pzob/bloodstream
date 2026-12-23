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
./veins rtsp://127.0.0.1:8554/stream 150 preview.pgm
./veins --decode-only rtsp://127.0.0.1:8554/stream 150
./veins --latest --reconnect 6 rtsp://127.0.0.1:8554/stream 900 live.pgm
./veins --cuda sample.mp4 90 gpu.pgm
```

Run `./veins [OPTIONS] INPUT [COUNT [OUTPUT.pgm]]`. The default limit is 30
decoded frames. Choose a separate destination because an existing output is
overwritten. Use trusted inputs and avoid credentials in command-line arguments.

- `--cuda` requests NVIDIA hardware decoding via FFmpeg. It requires an
  FFmpeg build with CUDA support, a working NVIDIA driver and a compatible
  GPU and codec. The command fails if unavailable. CPU decoding is the default.
  Inversion still runs on the CPU, so rendered frames need a device-to-host
  transfer. Test with your actual workload before choosing a decoder.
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

The end state is a GStreamer-style pipeline library — elements connected
by pads, negotiated over caps — but with Blood's guarantees at every
layer: affine types make pad ownership and frame handoff static (no
use-after-free or double-free classes of bug), tasks are scoped, and
the filter kernel is generated code tuned per-architecture.

Phases:

1. **Elements and pads** — `Source` (demux/decode), `Filter` (GPU or
   native pixel transform), `Sink` (file/output). Typed pads carry
   frames; the typed arena (`FramePool`) hands AVFrame ownership between
   elements without copies.
2. **Caps and negotiation** — formats and dimensions negotiated at link
   time; a `convert` element (swscale fallback) is auto-inserted when
   producer and consumer disagree.
3. **Native Blood kernels** — SIMD pixel transforms in Blood itself,
   replacing the C filter; the C layer stays only for demux/decode and
   CUDA upload/download.
4. **Scheduling** — bounded queues with back-pressure between elements
   (already proven in soak: four concurrent 1080p feeds, zero drops),
   per-element latency metrics, and live reconfiguration.
5. **UI** — a preview window fed by the same sink interface.

## Limits

Each process reads one stream. Resolution must remain fixed during a
connection and cannot exceed 8192² pixels. FFmpeg uses cooperative deadlines
of 15 seconds for opening and probing and 10 seconds per frame. Latest mode
cannot clear upstream network or decoder buffering. Loopback measurements
do not establish performance on external networks or physical cameras.
