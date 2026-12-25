# Third-Party Notices

Bloodstream itself is licensed under the MIT License (see [LICENSE](LICENSE)).
When building or distributing binaries, note the licenses of optional or dynamically linked runtime dependencies:

1. **FFmpeg (`libavformat`, `libavcodec`, `libavutil`, `libswscale`)**
   - Dynamically linked by default for RTSP/file demuxing, decoding, and MP4/RTSP muxing.
   - Licensed under **LGPL-2.1+** (or **GPL-2.0+** / **GPL-3.0+** when built with GPL components such as `libx264`).
   - If you distribute prebuilt static bundles or container images containing FFmpeg with `libx264`, ensure you comply with the applicable GPL/LGPL terms.

2. **ONNX Runtime (`libonnxruntime.so`) — Optional**
   - Loaded dynamically via `dlopen` only when `--onnx MODEL.onnx` is explicitly invoked.
   - Not required for Pure-Blood AOT inference (`--aot MODEL.bsy|.bsm|.bsw`).
   - Licensed under the MIT License.

3. **NVIDIA CUDA Driver (`libcuda.so.1`) — Optional**
   - Loaded dynamically via `dlopen` only when `--cuda` is explicitly invoked.

4. **Blood Compiler (`anomalyco/blood`)**
   - Used as the build toolchain (`blood build --release`). See https://github.com/anomalyco/blood for toolchain licensing.
