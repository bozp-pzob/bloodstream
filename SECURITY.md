# Security Policy

## Supported Versions
| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Threat Model & Operational Guidance
- **Untrusted media & network inputs:** Bloodstream parses MP4 containers, H.264 bitstreams, RTSP/SDP/RTP packets, and BMP/PPM images directly in Pure Blood (`mp4_demux.blood`, `h264_bitstream.blood`, `h264_decode.blood`, `rtsp_proto.blood`, `native_io.blood`, `image_io.blood`) — it does **not** link FFmpeg or any third-party C media parser. While Blood enforces bounds checks and Bloodstream validates header dimensions, DPB limits, and sample caps, treat untrusted RTSP feeds and media files as hostile input and run Bloodstream inside standard OS/container isolation (seccomp, non-root user, memory limits).
- **RTSP transport & credentials:** `v0.1.0` supports plaintext `rtsp://` over TCP interleaved transport only (`rtsps://` TLS is not supported) with Basic authentication only. Avoid embedding credentials in shell command lines where they are visible in `ps`; prefer `--config FILE.json` with restrictive permissions (`chmod 600`) on isolated camera VLANs or over a VPN/WireGuard tunnel.
- **Model files (`.bsy` / `.bsm` / `.bsw` / `.onnx`):** Model loaders validate magic headers, tensor dimensions, payload lengths, and slot allocation caps before allocating, rejecting malformed files cleanly. Still treat third-party model weights as untrusted artifacts.
- **Pre-alpha toolchain notice:** Blood (`anomalyco/blood` 0.0.19) is an early pre-alpha systems language. Do not expose Bloodstream directly to untrusted public internet traffic without standard container/OS sandboxing.

## Reporting a Vulnerability
Please open a private security advisory on GitHub (`https://github.com/bozp-pzob/bloodstream/security/advisories/new`) with reproduction steps and affected commit/version. Do not open public issues for unpatched security vulnerabilities.
