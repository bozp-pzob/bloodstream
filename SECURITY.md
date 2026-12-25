# Security Policy

## Supported Versions
| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Threat Model & Operational Guidance
- **Untrusted inputs:** Bloodstream links system FFmpeg (`libavformat`/`libavcodec`) for demuxing and decoding. Keep your system FFmpeg packages patched when ingesting untrusted RTSP feeds or media files.
- **RTSP credentials:** Avoid embedding credentials in shell command lines where they are visible in `ps`. Prefer `--config FILE.json` with restrictive file permissions (`chmod 600`) or network-isolated camera VLANs.
- **Model files (`.bsy` / `.bsm` / `.bsw` / `.onnx`):** Compiled model loaders validate header dimensions, payload lengths, and slot allocation caps before allocating, rejecting malformed files cleanly. Still treat third-party model weights as untrusted artifacts.
- **Pre-alpha toolchain notice:** Blood (`anomalyco/blood` 0.0.19) is an early pre-alpha language. Do not expose Bloodstream directly to hostile public internet traffic without standard container/OS sandboxing.

## Reporting a Vulnerability
Please open a private security advisory on GitHub (or contact the repository maintainers directly) with reproduction steps and affected commit/version. Do not open public issues for unpatched security vulnerabilities.
