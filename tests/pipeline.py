"""Deterministic file checks and optional loopback and throughput runs."""
import json
import os
import re
import resource
import select
import statistics
import subprocess as sp
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

FFMPEG = ["ffmpeg", "-nostdin", "-loglevel", "error"]
SOURCE = ["-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30"]
ENCODER = ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-g", "30"]


def run(source, limit, output=None, *, flags=(), timeout=60):
    cmd = ["./bloodstream", *flags, source, str(limit)]
    if output:
        cmd.append(output)
    log = sp.check_output(cmd, text=True, timeout=timeout)
    print(log, end="")
    return {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", log)}


def file_test(tmp):
    clip = tmp / "clip.mp4"
    output = tmp / "last.pgm"
    # Padded rows, non-SIMD tail, interleaved audio and delayed video frames.
    sp.run(FFMPEG + ["-f", "lavfi", "-i", "testsrc2=s=322x182:r=30",
                     "-f", "lavfi", "-i", "sine", "-t", "1", "-c:v", "libx264",
                     "-bf", "3", "-c:a", "aac", clip], check=True)
    ref = sp.check_output(FFMPEG + ["-i", clip, "-vf", "extractplanes=y,negate",
                                    "-f", "rawvideo", "-"])
    size = 322 * 182
    assert len(ref) == 30 * size
    for limit in (7, 40):
        metrics = run(clip, limit, output)
        n = min(limit, 30)
        assert metrics["frames"] == n
        assert output.read_bytes() == b"P5\n322 182\n255\n" + ref[(n-1)*size:n*size]

    latest = run(clip, 40, output, flags=["--latest"])
    assert latest["decoded"] == latest["frames"] + latest["dropped"] == 30
    assert output.read_bytes() == b"P5\n322 182\n255\n" + ref[-size:]

    # Specialized Blood SIMD kernels and multi-stage filter chains.
    raw_y = bytes(255 - b for b in ref[(7 - 1) * size:7 * size])
    header = b"P5\n322 182\n255\n"
    for spec, expected in (
        ("brighten:40", bytes(min(255, b + 40) for b in raw_y)),
        ("darken:40", bytes(max(0, b - 40) for b in raw_y)),
        ("threshold:128", bytes(255 if b >= 128 else 0 for b in raw_y)),
        ("brighten:40,invert", bytes(255 - min(255, b + 40) for b in raw_y)),
    ):
        stats = run(clip, 7, output, flags=["--filter", spec])
        assert stats["frames"] == 7
        assert output.read_bytes() == header + expected

    # Typed Gray8 -> RGBA format conversion and binary P6 PPM output.
    ppm = tmp / "out.ppm"
    stats = run(clip, 7, ppm)
    assert stats["frames"] == 7
    expected_ppm = b"P6\n322 182\n255\n" + b"".join(bytes([b, b, b]) for b in ref[(7 - 1) * size:7 * size])
    assert ppm.read_bytes() == expected_ppm

    # Concurrent DAG fan-out (--tee): primary saves brighten:40 PGM while
    # concurrent tee branch applies invert and converts to RGBA PPM.
    tee_ppm = tmp / "tee.ppm"
    tee_stats = run(clip, 7, output, flags=["--filter", "brighten:40", "--tee", f"invert={tee_ppm}"])
    assert tee_stats["frames"] == 7 and tee_stats["tee_frames"] == 7
    bright_ref = bytes(min(255, b + 40) for b in raw_y)
    assert output.read_bytes() == header + bright_ref
    assert tee_ppm.read_bytes() == b"P6\n322 182\n255\n" + b"".join(bytes([255 - b, 255 - b, 255 - b]) for b in bright_ref)

    # A/V sync against clip.mp4's interleaved AAC audio stream.
    av_stats = run(clip, 30, output, flags=["--av-sync"])
    assert av_stats["frames"] + av_stats["av_dropped"] == 30

    # Live mid-stream filter reconfiguration (--reconfig) + per-stage --metrics.
    reconfig_log = sp.check_output(
        ["./bloodstream", "--filter", "invert", "--reconfig", "5=threshold:128", "--metrics", str(clip), "7", str(output)],
        text=True, timeout=15)
    assert "reconfigs=1" in reconfig_log, reconfig_log
    assert "stage=decode count=7 " in reconfig_log and "stage=filter count=7 " in reconfig_log, reconfig_log
    assert output.read_bytes() == header + bytes(255 if b >= 128 else 0 for b in raw_y)

    # Runtime JSON config dispatcher (--config) with tee + reconfig + metrics.
    cfg_out = tmp / "cfg_primary.pgm"
    cfg_tee = tmp / "cfg_tee.ppm"
    cfg_path = tmp / "pipeline.json"
    cfg_path.write_text(
        f'{{"input":"{clip}","count":7,"output":"{cfg_out}","metrics":true,'
        f'"filter":"brighten:40","tee":"invert={cfg_tee}",'
        f'"reconfig":[{{"at":4,"filter":"darken:40"}}]}}'
    )
    cfg_log = sp.check_output(["./bloodstream", "--config", str(cfg_path)], text=True, timeout=15)
    assert "frames=7 " in cfg_log and "tee_frames=7" in cfg_log and "reconfigs=1" in cfg_log, cfg_log
    assert "stage=decode count=7 " in cfg_log and "stage=filter count=7 " in cfg_log and "stage=tee count=7 " in cfg_log, cfg_log
    dark_ref = bytes(max(0, b - 40) for b in raw_y)
    assert cfg_out.read_bytes() == header + dark_ref
    assert cfg_tee.read_bytes() == b"P6\n322 182\n255\n" + b"".join(bytes([255 - b, 255 - b, 255 - b]) for b in dark_ref)

    # FakeSink (--sink fake / --fakesink): full filter pipeline, zero disk I/O.
    fake_stats = run(clip, 30, flags=["--fakesink"])
    assert fake_stats["frames"] == 30 and fake_stats["sink_frames"] == 30
    assert fake_stats["sink_bytes"] == 30 * size and fake_stats["transform_ns_per_frame"] > 0

    # PreviewSink (--sink preview:16x6): live ANSI truecolor half-block preview.
    preview_log = sp.check_output(
        ["./bloodstream", "--sink", "preview:16x6", "--metrics", str(clip), "7"],
        text=True, timeout=15)
    assert "\x1b[38;2;" in preview_log and "\u2580" in preview_log, preview_log
    assert "bloodstream preview frame=7 size=322x182" in preview_log, preview_log
    assert "sink=preview sink_frames=7 " in preview_log and "stage=sink count=7 " in preview_log, preview_log

    # Explicit FileSink (--sink file:PATH).
    file_sink_out = tmp / "sink_file.pgm"
    file_sink_stats = run(clip, 7, flags=["--sink", f"file:{file_sink_out}"])
    assert file_sink_stats["frames"] == 7
    assert file_sink_out.read_bytes() == header + ref[(7 - 1) * size:7 * size]

    # Packed RGB exercises the swscale fallback.
    rgb = tmp / "rgb.bmp"
    sp.run(FFMPEG + ["-f", "lavfi", "-i", "color=white:s=64x48",
                     "-frames:v", "1", rgb], check=True)
    assert run(rgb, 1, output)["frames"] == 1
    assert output.read_bytes() == b"P5\n64 48\n255\n" + bytes(64 * 48)

    decode = sp.check_output(["./bloodstream", "--decode-only", clip, "40"], text=True, timeout=5)
    assert "frames=30 " in decode and "transform_ns_per_frame=0" in decode

    # Force a producer error while the consumer is waiting for more frames.
    changed = tmp / "resize.h264"
    with changed.open("wb") as stream:
        for dims in ("320x180", "160x90"):
            sp.run(FFMPEG + ["-f", "lavfi", "-i", f"testsrc2=s={dims}:r=30",
                             "-c:v", "libx264", "-tune", "zerolatency",
                             "-frames:v", "15", "-f", "h264", "-"], stdout=stream, check=True)
    failed = sp.run(["./bloodstream", changed, "40"], capture_output=True, timeout=5)
    assert failed.returncode == 1 and b"frame size changed" in failed.stderr, failed
    assert b"frames=" not in failed.stdout

    # Closing the consumer must wake a producer waiting for a free slot.
    with open("/dev/full", "wb") as full:
        failed = sp.run(["./bloodstream", clip, "40"], stdout=full, stderr=sp.PIPE, timeout=5)
        assert failed.returncode == 1 and b"trap" not in failed.stderr, failed

    for args in ([], [tmp / "missing"], [clip, "0"], [clip, "1", clip],
                 ["--decode-only"], ["--decode-only", clip, "1", output],
                 ["--reconnect", "0", clip], ["--reconnect", "1", clip],
                 ["--reconnect", "101", clip], ["--unknown", clip], ["--host-filter", clip],
                 ["--cuda", "--host-filter", "--decode-only", clip],
                 ["--filter"], ["--filter", "bogus", clip], ["--filter", "brighten:256", clip],
                 ["--filter", "invert", "--decode-only", clip],
                 ["--tee"], ["--tee", "badspec", clip], ["--tee", f"copy={clip}", clip],
                 ["--tee", f"copy={output}", clip, "1", output],
                 ["--tee", f"copy={tmp / 't.pgm'}", "--decode-only", clip],
                 ["--reconfig"], ["--reconfig", "0=invert", clip],
                 ["--reconfig", "5=invert", "--decode-only", clip],
                 ["--config"], ["--config", tmp / "missing.json"],
                 ["--sink"], ["--sink", "bogus", clip],
                 ["--fakesink", clip, "1", output],
                 ["--fakesink", "--decode-only", clip],
                 ["--rtsp-sink", "http://bad", clip],
                 ["--sink", f"file:{output}", clip, "1", output],
                 ["--onnx"], ["--onnx", tmp / "missing.onnx", clip, "1"],
                 ["--onnx-threads", "0", clip], ["--onnx-threads", "65", clip],
                 ["--onnx-workers", "0", clip], ["--onnx-workers", "17", clip],
                 ["--motion-threshold", "0", clip], ["--motion-threshold", "1001", clip],
                 ["--aot"], ["--aot", tmp / "missing.bsw", clip, "1"],
                 ["--aot", tmp / "missing.bsm", clip, "1"],
                 ["--sgie"], ["--sgie", tmp / "missing.bsm", clip, "1"],
                 ["--aot-size", "300", clip], ["--aot-size", "32", clip],
                 ["--infer-interval", "0", clip], ["--infer-interval", "65", clip],
                 ["--track", clip, "1"], ["--osd", clip, "1"],
                 ["--osd", "--decode-only", clip],
                 ["--infer-log"],
                 ["--onnx", tmp / "missing.onnx", "--decode-only", clip]):
        result = sp.run(["./bloodstream", *args], capture_output=True, timeout=5)
        assert result.returncode == 1 and b"trap" not in result.stderr, result

    # Public CLI --help / --version flags exit cleanly with 0.
    ver = sp.check_output(["./bloodstream", "--version"], text=True, timeout=5)
    assert "bloodstream 0.1.0" in ver, ver
    hlp = sp.check_output(["./bloodstream", "--help"], text=True, timeout=5)
    assert "USAGE:" in hlp and "--multi-in" in hlp and "--zone" in hlp, hlp

    # Native full-color RGB24 single-stream and multi-stream H.264 MP4 recording.
    color_mp4 = tmp / "color_out.mp4"
    c_log = sp.check_output([
        "./bloodstream", "--color", "--sink", f"file:{color_mp4}", str(clip), "12"
    ], text=True, timeout=30)
    assert "fmt=rgb24" in c_log and "sink=mp4" in c_log and color_mp4.exists(), c_log
    probe = sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,nb_frames", "-of", "compact", str(color_mp4)
    ], text=True, timeout=15)
    assert "codec_name=h264" in probe and "pix_fmt=yuv420p" in probe, probe

    quad_mp4 = tmp / "quad_color.mp4"
    q_log = sp.check_output([
        "./bloodstream", "--color", "--multi-in", f"{clip},{clip}",
        "--batch-size", "2", "--tile", "640x360", "--sink", f"file:{quad_mp4}", "8"
    ], text=True, timeout=30)
    assert "streams=2" in q_log and "fmt=rgb24" in q_log and "sink=mp4" in q_log and quad_mp4.exists(), q_log
    q_probe = sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height", "-of", "compact", str(quad_mp4)
    ], text=True, timeout=15)
    assert "codec_name=h264" in q_probe and "width=640|height=360" in q_probe, q_probe

    # Corrupted .bsm and .bsy model files (bad magic + truncated payload) must exit 1 without trapping.
    bad_models = [
        ("bad_magic.bsm", b"BADMAGIC" + bytes(128), []),
        ("trunc.bsm", b"VNMG0001" + bytes(16), []),
        ("bad_magic.bsy", b"BADMAGIC" + bytes(128), []),
        ("trunc_v5.bsy", b"VNY80005" + bytes(16), []),
        ("trunc_v7.bsy", b"VNY80007" + bytes(16), ["--color"]),
    ]
    for fname, payload, extra_flags in bad_models:
        bad_path = tmp / fname
        bad_path.write_bytes(payload)
        res = sp.run(
            ["./bloodstream", *extra_flags, "--aot", str(bad_path), "--fakesink", str(clip), "2"],
            capture_output=True, timeout=10,
        )
        assert res.returncode == 1 and b"trap" not in res.stderr, (fname, res)

    # Validate examples/*.json schema strictly matches schedule.blood parse_pipeline_config keys.
    allowed_config_keys = {
        "input", "count", "output", "color", "decode_only", "cuda", "host_filter", "latest",
        "av_sync", "metrics", "retries", "filter", "tee", "sink", "onnx", "aot", "sgie",
        "onnx_threads", "onnx_workers", "aot_size", "motion_threshold", "infer_interval",
        "track", "osd", "infer_log", "reconfig", "multi_in", "batch_size",
        "batch_timeout_us", "tile", "zones", "lines",
    }
    for ex_name in ("single_color_yolo.json", "quad_cam_analytics_mp4.json", "pgie_sgie_cascade.json"):
        ex_path = Path("examples") / ex_name
        assert ex_path.exists(), ex_path
        ex_obj = json.loads(ex_path.read_text())
        assert isinstance(ex_obj, dict) and ex_obj, ex_name
        unknown = set(ex_obj.keys()) - allowed_config_keys
        assert not unknown, f"{ex_name} has unparsed schedule.blood keys: {unknown}"

    # --color --config end-to-end validation matching examples/quad_cam_analytics_mp4.json schema.
    cfg_color_mp4 = tmp / "cfg_quad_color.mp4"
    cfg_quad_path = tmp / "quad_example_schema.json"
    cfg_quad_path.write_text(json.dumps({
        "multi_in": [str(clip), str(clip)],
        "count": 8,
        "batch_size": 2,
        "batch_timeout_us": 50000,
        "tile": "640x360",
        "retries": 2,
        "sink": f"file:{cfg_color_mp4}",
        "metrics": True,
    }))
    cfg_q_log = sp.check_output(
        ["./bloodstream", "--color", "--config", str(cfg_quad_path)],
        text=True, timeout=30,
    )
    assert "streams=2" in cfg_q_log and "fmt=rgb24" in cfg_q_log and "sink=mp4" in cfg_q_log, cfg_q_log
    assert "stage=sink count=8 " in cfg_q_log and cfg_color_mp4.exists(), cfg_q_log
    cfg_q_probe = sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height", "-of", "compact", str(cfg_color_mp4),
    ], text=True, timeout=15)
    assert "codec_name=h264" in cfg_q_probe and "pix_fmt=yuv420p" in cfg_q_probe, cfg_q_probe
    assert "width=640|height=360" in cfg_q_probe, cfg_q_probe

    # Invalid --config JSON payloads must fail cleanly without trapping.
    for idx, bad_json in enumerate((
        "{not valid json",
        '{"multi_in": []}',
        '{"count": 0}',
        '{"tile": "bad"}',
        '{"retries": 101}',
    )):
        bad_cfg = tmp / f"bad_cfg_{idx}.json"
        bad_cfg.write_text(bad_json)
        res = sp.run(["./bloodstream", "--config", str(bad_cfg)], capture_output=True, timeout=5)
        assert res.returncode == 1 and b"trap" not in res.stderr, (bad_json, res)

    # scripts/demo.sh smoke check produces a valid playable H.264 MP4.
    demo_mp4 = tmp / "demo_smoke.mp4"
    demo_out = sp.check_output(["bash", "scripts/demo.sh", str(clip), str(demo_mp4)], text=True, timeout=30)
    assert "bloodstream 0.1.0" in demo_out and demo_mp4.exists(), demo_out
    demo_probe = sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt", "-of", "compact", str(demo_mp4),
    ], text=True, timeout=15)
    assert "codec_name=h264" in demo_probe and "pix_fmt=yuv420p" in demo_probe, demo_probe


@contextmanager
def background(command, tmp):
    proc = sp.Popen(command, cwd=tmp)
    try:
        time.sleep(0.6)
        if proc.poll() is not None:
            raise RuntimeError(f"{command[0]} exited during startup")
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()


@contextmanager
def live_server(tmp):
    url = "rtsp://127.0.0.1:18554/test"
    config = tmp / "local.yml"
    config.write_text("""logLevel: warn
rtspAddress: 127.0.0.1:18554
rtspTransports: [tcp]
rtmp: false
hls: false
webrtc: false
srt: false
moq: false
paths:
  all_others:
""")
    # Encode once so the publisher does not compete with the readers for CPU.
    clip = tmp / "source.mp4"
    sp.run(FFMPEG + SOURCE + ENCODER + ["-frames:v", "150", clip], check=True)
    with background(["mediamtx", config], tmp):
        yield url, clip


def publisher(clip, url):
    return background(FFMPEG + ["-re", "-stream_loop", "-1", "-i", clip, "-c", "copy",
                                "-f", "rtsp", "-rtsp_transport", "tcp", url], clip.parent)


@contextmanager
def live_source(tmp):
    with live_server(tmp) as (url, clip), publisher(clip, url):
        yield url


def rtsp(tmp):
    with live_source(tmp) as url:
        output = tmp / "live.pgm"
        metrics = run(url, 150, output)
        assert metrics["frames"] == 150
        assert output.stat().st_size == len(b"P5\n1920 1080\n255\n") + 1920 * 1080


def rtspsink(tmp):
    with live_source(tmp) as src_url:
        pub_url = "rtsp://127.0.0.1:18554/published"
        pub = sp.Popen(
            ["./bloodstream", "--filter", "invert", "--metrics", "--sink", pub_url, src_url, "150"],
            stdout=sp.PIPE, stderr=sp.PIPE, text=True)
        try:
            # Wait for the relay publisher to connect and emit its first frame.
            deadline = time.monotonic() + 10
            ready = False
            pub_head = ""
            while time.monotonic() < deadline:
                if pub.poll() is not None:
                    raise RuntimeError(f"publisher exited early: {pub.stderr.read()}")
                if select.select([pub.stdout], [], [], 0.2)[0]:
                    line = pub.stdout.readline()
                    pub_head += line
                    if "frame=1 " in line:
                        ready = True
                        break
            assert ready, pub_head
            time.sleep(0.5)
            relayed = tmp / "relayed.pgm"
            reader_stats = run(pub_url, 45, relayed, timeout=20)
            assert reader_stats["frames"] == 45
            assert relayed.stat().st_size == len(b"P5\n1920 1080\n255\n") + 1920 * 1080
            pub_tail, pub_err = pub.communicate(timeout=25)
            pub_log = pub_head + pub_tail
            print(pub_log, end="")
            assert pub.returncode == 0, pub_err
            assert "frames=150 " in pub_log and "sink=rtsp sink_frames=150 " in pub_log, pub_log
            assert "stage=sink count=150 " in pub_log, pub_log
        finally:
            if pub.poll() is None:
                pub.kill()
                pub.wait()

        # Publishing to a closed port must fail cleanly without trapping.
        bad = sp.run(
            ["./bloodstream", "--sink", "rtsp://127.0.0.1:18559/unreachable", src_url, "5"],
            capture_output=True, timeout=15)
        assert bad.returncode == 1 and b"trap" not in bad.stderr, bad


def reconnect(tmp):
    with live_server(tmp) as (url, clip), ExitStack() as stack:
        output = tmp / "reconnected.pgm"
        with publisher(clip, url):
            proc = stack.enter_context(sp.Popen(
                ["./bloodstream", "--reconnect", "6", url, "90", output],
                stdout=sp.PIPE, stderr=sp.PIPE, bufsize=0))
            stack.callback(proc.kill)
            # Stop only after the first connection has delivered frames.
            before = b""
            deadline = time.monotonic() + 10
            while b"frame=30 " not in before:
                assert select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))[0]
                part = proc.stdout.read(4096)
                assert part, before
                before += part
        time.sleep(0.8)
        with publisher(clip, url):
            after, errors = proc.communicate(timeout=25)
        log = before + after
        print(log.decode(), errors.decode())
        assert proc.returncode == 0 and log.count(b"codec=h264") >= 2
        assert re.search(rb"frames=90 decoded=90 dropped=0 retries=[1-6] ", log)
        assert output.read_bytes().startswith(b"P5\n1920 1080\n255\n")
        failed = sp.run(["./bloodstream", "--reconnect", "2", url + "-absent", "1"],
                        capture_output=True, timeout=10)
        assert failed.returncode == 1 and failed.stderr.count(b"reconnect=") == 2
        assert b"retry budget exhausted" in failed.stderr


def soak(tmp):
    seconds = int(os.environ.get("SECONDS_PER_STREAM", "60"))
    assert seconds >= 1
    frames = seconds * 30
    flags = ["--cuda"] if os.environ.get("CUDA") == "1" else []
    with live_server(tmp) as (base, clip), ExitStack() as stack:
        urls = [f"{base}{i}" for i in range(4)]
        clips = [clip]
        for i, filt in enumerate(("hflip", "vflip", "hflip,vflip")):
            path = tmp / f"source{i}.mp4"
            sp.run(FFMPEG + ["-i", clip, "-vf", filt] + ENCODER + [path], check=True)
            clips.append(path)
        for source, url in zip(clips, urls):
            stack.enter_context(publisher(source, url))

        def reader(i):
            output = tmp / f"cam{i}.pgm"
            cmd = ["./bloodstream", *flags, urls[i], str(frames), output]
            log = sp.check_output(cmd, text=True, timeout=seconds + 30)
            assert f"frames={frames} decoded={frames} dropped=0 retries=0 " in log, log
            if flags:
                assert f"gpu_frames={frames} downloads=1 " in log, log
            assert output.stat().st_size == 1920 * 1080 + len(b"P5\n1920 1080\n255\n")
            print(f"camera={i} {log.splitlines()[-1]}", flush=True)

        with ThreadPoolExecutor(4) as pool:
            start = time.perf_counter()
            list(pool.map(reader, range(4)))
            print(f"frames_total={4 * frames} wall_s={time.perf_counter() - start:.2f}")


def cuda(tmp):
    clip = tmp / "cuda.mp4"
    sp.run(FFMPEG + SOURCE + ENCODER + ["-frames:v", "90", clip], check=True)
    cpu = tmp / "cpu.pgm"
    gpu = tmp / "gpu.pgm"
    run(clip, 90, cpu)
    for options, gpu_frames, downloads in ((["--cuda"], 90, 1),
                                           (["--cuda", "--host-filter"], 0, 90)):
        stats = run(clip, 90, gpu, flags=options)
        assert stats["frames"] == 90 and stats["gpu_frames"] == gpu_frames
        assert stats["downloads"] == downloads and gpu.read_bytes() == cpu.read_bytes()
    filtered = run(clip, 90, flags=["--cuda"])
    assert filtered["gpu_frames"] == 90 and filtered["downloads"] == 0
    decoded = run(clip, 90, flags=["--cuda", "--decode-only"])
    assert decoded["frames"] == 90 and decoded["transform_ns_per_frame"] == 0
    assert decoded["gpu_frames"] == decoded["downloads"] == 0

    # Both dimensions extend past a whole number of 32x8 thread blocks.
    padded = tmp / "padded.mp4"
    sp.run(FFMPEG + ["-f", "lavfi", "-i", "testsrc2=size=322x182:rate=30",
                     "-c:v", "libx264", "-bf", "3", "-frames:v", "30", padded], check=True)
    for limit in (7, 40):
        run(padded, limit, cpu)
        stats = run(padded, limit, gpu, flags=["--cuda", "--latest"])
        assert stats["gpu_frames"] == stats["frames"] and stats["downloads"] == 1
        assert stats["decoded"] == min(30, limit)
        assert gpu.read_bytes() == cpu.read_bytes()

    # Non-invert specialized Blood SIMD kernels run cleanly with --cuda decode.
    run(padded, 7, cpu, flags=["--filter", "threshold:128"])
    stats = run(padded, 7, gpu, flags=["--cuda", "--filter", "threshold:128"])
    assert stats["frames"] == 7 and stats["gpu_frames"] == 0 and stats["downloads"] == 7
    assert gpu.read_bytes() == cpu.read_bytes()

    # Live reconfiguration transitions mid-stream from CUDA GPU invert (frames 1-4)
    # to host Blood SIMD threshold (frames 5-7) without reopening the decoder.
    reconf = run(padded, 7, gpu, flags=["--cuda", "--reconfig", "5=threshold:128"])
    assert reconf["frames"] == 7 and reconf["gpu_frames"] == 4 and reconf["downloads"] == 3
    assert reconf["reconfigs"] == 1 and gpu.read_bytes() == cpu.read_bytes()

    # Zero-copy GPU FakeSink: runs CUDA invert and discards with zero downloads.
    gpu_fake = run(clip, 90, flags=["--cuda", "--fakesink"])
    assert gpu_fake["frames"] == 90 and gpu_fake["gpu_frames"] == 90
    assert gpu_fake["downloads"] == 0 and gpu_fake["sink_frames"] == 90

    hidden = sp.run(["./bloodstream", "--cuda", clip, "1"], capture_output=True, timeout=10,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert hidden.returncode == 1 and b"CUDA" in hidden.stderr, hidden


def latency(tmp):
    # Start both builds against the same GOP so keyframe wait is comparable.
    baseline = os.environ["BASELINE"]
    samples = {"baseline": [], "current": []}
    with live_source(tmp) as url, ThreadPoolExecutor(2) as pool:
        def first_frame(binary):
            log = sp.check_output([binary, url, "1"], text=True, timeout=30)
            return int(re.search(r"first_frame_us=(\d+)", log).group(1)) / 1000

        for trial in range(6):
            pair = [("baseline", baseline), ("current", "./bloodstream")]
            if trial % 2:
                pair.reverse()
            results = pool.map(first_frame, [binary for _, binary in pair])
            for (name, _), ms in zip(pair, results):
                samples[name].append(ms)
                print(f"trial={trial + 1} build={name} first_frame_ms={ms:.1f}")
    for name, times in samples.items():
        print(f"build={name} median_first_frame_ms={statistics.median(times):.1f}")


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def multi(tmp):
    readers, frames = 4, 120
    with live_source(tmp) as url, ThreadPoolExecutor(readers) as pool:
        commands = {
            "bloodstream": ["./bloodstream", "--decode-only", url, str(frames)],
            "ffmpeg": FFMPEG + ["-rtsp_transport", "tcp", "-thread_type", "slice",
                                "-i", url, "-frames:v", str(frames), "-vsync", "0",
                                "-progress", "pipe:1", "-f", "null", "-"],
            "gstreamer": [sys.executable, "tests/gst_decode.py", url, str(frames)],
        }

        def read(cmd):
            log = sp.check_output(cmd, text=True, timeout=30)
            counts = re.findall(r"^frames?=(\d+)(?: |$)", log, re.MULTILINE)
            assert counts and int(counts[-1]) == frames, log

        # The publisher and server stay alive across groups. RUSAGE_CHILDREN
        # includes only reaped clients during each measurement.
        samples = {name: [] for name in commands}
        order = list(commands)
        for trial in range(3):
            for name in order:
                cpu = child_cpu()
                start = time.perf_counter()
                list(pool.map(read, [commands[name]] * readers))
                elapsed = time.perf_counter() - start
                ms = (child_cpu() - cpu) * 1000 / (frames * readers)
                samples[name].append(ms)
                print(f"trial={trial + 1} tool={name} readers={readers} frames_each={frames} "
                      f"wall_s={elapsed:.3f} cpu_ms_per_frame={ms:.3f}", flush=True)
            order = order[1:] + order[:1]
        for name, times in samples.items():
            print(f"tool={name} median_cpu_ms_per_frame={statistics.median(times):.3f}")


def bench(tmp):
    clip = tmp / "bench.mp4"
    sp.run(FFMPEG + SOURCE + ENCODER + ["-frames:v", "300", clip], check=True)
    commands = {
        "bloodstream": ["./bloodstream", clip, "300"],
        "ffmpeg": FFMPEG + ["-i", clip, "-vf", "extractplanes=y,negate",
                            "-frames:v", "300", "-progress", "pipe:1", "-f", "null", "-"],
    }
    cuda_bench = os.environ.get("CUDA") == "1"
    if cuda_bench:
        commands = {
            "device": ["./bloodstream", "--cuda", clip, "300"],
            "host": ["./bloodstream", "--cuda", "--host-filter", clip, "300"],
        }
    transforms = {name: [] for name in commands}
    samples = {name: [] for name in commands}
    # Warm both paths, then alternate order to reduce bias from CPU temperature.
    for trial in range(7):
        order = list(commands)
        if trial % 2:
            order.reverse()
        for name in order:
            start = time.perf_counter()
            log = sp.check_output(commands[name], text=True, timeout=60)
            elapsed = time.perf_counter() - start
            marker = "frame=300\n" if name == "ffmpeg" else "frames=300 "
            assert marker in log, log
            if cuda_bench:
                metrics = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", log)}
                assert metrics["downloads"] == (300 if name == "host" else 0), log
                assert metrics["gpu_frames"] == (300 if name == "device" else 0), log
                if trial:
                    transforms[name].append(metrics["transform_ns_per_frame"] / 1000)
            if trial:
                samples[name].append(300 / elapsed)
                print(f"trial={trial} tool={name} wall_fps={300 / elapsed:.1f}")
    for name, rates in samples.items():
        print(f"tool={name} median_wall_fps={statistics.median(rates):.1f}")
        if cuda_bench:
            print(f"tool={name} median_transform_us={statistics.median(transforms[name]):.1f}")


def onnx(tmp):
    model = Path(os.environ.get("ONNX_MODEL", ".deps/models/mobilenetv2-12.onnx"))
    assert model.exists(), f"missing ONNX model: {model}"
    clip = tmp / "onnx1080p.mp4"
    sp.run(FFMPEG + SOURCE + ENCODER + ["-frames:v", "60", clip], check=True)
    log1 = sp.check_output(
        ["./bloodstream", "--onnx", str(model), "--onnx-threads", "4", "--fakesink", "--metrics", str(clip), "60"],
        text=True, timeout=60)
    print(log1, end="")
    m1 = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log1)}
    assert m1["frames"] == 60 and m1["infer_frames"] == 60
    assert 0 <= m1["infer_top1"] < 1000
    assert "stage=infer count=60 " in log1, log1

    # Verify JSON --config dispatch + deterministic top-1 class.
    cfg = tmp / "onnx.json"
    cfg.write_text(
        f'{{"input":"{clip}","count":60,"sink":"fake","metrics":true,'
        f'"onnx":"{model}","onnx_threads":4}}'
    )
    log2 = sp.check_output(["./bloodstream", "--config", str(cfg)], text=True, timeout=60)
    m2 = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log2)}
    assert m2["infer_frames"] == 60 and m2["infer_top1"] == m1["infer_top1"]

    # Data-parallel worker pool (--onnx-workers 4 --onnx-threads 1) processes all 60 frames.
    log3 = sp.check_output(
        ["./bloodstream", "--onnx", str(model), "--onnx-workers", "4", "--onnx-threads", "1",
         "--fakesink", "--metrics", str(clip), "60"],
        text=True, timeout=60)
    print(log3, end="")
    m3 = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log3)}
    assert m3["frames"] == 60 and m3["infer_frames"] == 60 and m3["infer_skipped"] == 0
    assert 0 <= m3["infer_top1"] < 1000
    assert "stage=infer count=60 " in log3, log3

    # SIMD motion-gated inference (--motion-threshold 50) skips static frames after frame 1.
    static_clip = tmp / "static.mp4"
    sp.run(FFMPEG + ["-f", "lavfi", "-i", "color=c=gray:s=640x360:r=30"] + ENCODER + ["-frames:v", "30", static_clip], check=True)
    log4 = sp.check_output(
        ["./bloodstream", "--onnx", str(model), "--onnx-threads", "2", "--motion-threshold", "50",
         "--fakesink", str(static_clip), "30"],
        text=True, timeout=60)
    print(log4, end="")
    m4 = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log4)}
    assert m4["frames"] == 30 and m4["infer_frames"] == 1 and m4["infer_skipped"] == 29

    # Pure-Blood AOT SqueezeNet 1.1 matches Pure-Blood in-memory ONNX compiler (`--onnx`)
    # top-1 class and milli-logit score with zero external library dependency.
    sq_onnx = Path(".deps/models/squeezenet1.1-7.onnx")
    sq_aot = Path(".deps/models/squeezenet1.1.veinsw")
    if sq_onnx.exists() and sq_aot.exists():
        log_ort = sp.check_output(
            ["./bloodstream", "--onnx", str(sq_onnx), "--onnx-threads", "4", "--fakesink", str(clip), "60"],
            text=True, timeout=60)
        log_aot = sp.check_output(
            ["./bloodstream", "--aot", str(sq_aot), "--onnx-workers", "1", "--infer-log", str(tmp / "aot.jsonl"),
             "--fakesink", "--metrics", str(clip), "60"],
            text=True, timeout=60)
        print(log_aot, end="")
        m_ort = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log_ort)}
        m_aot = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log_aot)}
        assert m_aot["frames"] == 60 and m_aot["infer_frames"] == 60
        assert m_aot["infer_top1"] == m_ort["infer_top1"], (m_aot, m_ort)
        assert abs(m_aot["infer_score_milli"] - m_ort["infer_score_milli"]) <= 5, (m_aot, m_ort)
        assert "stage=infer count=60 " in log_aot, log_aot
        log_lines = (tmp / "aot.jsonl").read_text().splitlines()
        assert len(log_lines) == 60 and '"top1":' in log_lines[-1] and '"pts_us":1966667' in log_lines[-1]

    # Pure-Blood AOT YOLOv8n (.bsy) matches Pure-Blood in-memory ONNX compiler (`--onnx`)
    # detections at 640x640 with zero external library dependency.
    y_onnx = Path(".deps/models/yolov8n_640.onnx")
    y_aot = Path(".deps/models/yolov8n.veinsy")
    sample_vid = Path(".deps/samples/person-bicycle-car-detection.mp4")
    if y_onnx.exists() and y_aot.exists() and sample_vid.exists():
        sp.check_output([
            "./bloodstream", "--filter", "brighten:0", "--onnx", str(y_onnx),
            "--onnx-workers", "1", "--onnx-threads", "4",
            "--infer-log", str(tmp / "y_ort.jsonl"), "--fakesink", str(sample_vid), "26"
        ], text=True, timeout=60)
        log_ya = sp.check_output([
            "./bloodstream", "--filter", "brighten:0", "--aot", str(y_aot), "--aot-size", "640",
            "--onnx-workers", "1", "--onnx-threads", "4",
            "--infer-log", str(tmp / "y_aot.jsonl"), "--fakesink", str(sample_vid), "26"
        ], text=True, timeout=60)
        print(log_ya, end="")
        import json
        ro = [json.loads(l) for l in (tmp / "y_ort.jsonl").read_text().splitlines()]
        ra = [json.loads(l) for l in (tmp / "y_aot.jsonl").read_text().splitlines()]
        assert len(ro) == 26 and len(ra) == 26
        assert ro[25]["dets"] and ro[25]["dets"][0]["cls"] == ra[25]["dets"][0]["cls"] == 0
        assert abs(ro[25]["dets"][0]["score_milli"] - ra[25]["dets"][0]["score_milli"]) <= 5

    # Pure-Blood Tracker + SIMD OSD + --infer-interval 3 end-to-end verification.
    y_turbo = Path(".deps/models/yolov8n_turbo.veinsy")
    if y_turbo.exists() and sample_vid.exists():
        osd_ppm = tmp / "osd_tracked.ppm"
        osd_log = tmp / "osd_tracked.jsonl"
        log_tr = sp.check_output([
            "./bloodstream", "--filter", "brighten:0", "--aot", str(y_turbo), "--aot-size", "640",
            "--onnx-workers", "2", "--onnx-threads", "2",
            "--infer-interval", "3", "--track", "--osd",
            "--infer-log", str(osd_log), str(sample_vid), "30", str(osd_ppm)
        ], text=True, timeout=60)
        print(log_tr, end="")
        m_tr = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log_tr)}
        assert m_tr["frames"] == 30 and m_tr["infer_frames"] == 10 and m_tr["infer_skipped"] == 20
        assert m_tr["tracked_ids"] >= 1
        assert osd_ppm.exists() and osd_ppm.read_bytes().startswith(b"P6\n768 432\n255\n")
        import json
        trows = [json.loads(l) for l in osd_log.read_text().splitlines()]
        assert len(trows) == 30 and all("tracks" in r for r in trows)

    # General Pure-Blood ONNX -> .bsm (VNMG0001) compiler + runtime parity on
    # MobileNetV2 and SqueezeNet 1.1 + PGIE (YOLOv8n) -> SGIE (MobileNetV2) cascade.
    mn_onnx = Path(".deps/models/mobilenetv2-12.onnx")
    if mn_onnx.exists() and sq_onnx.exists():
        mn_vm = tmp / "mobilenetv2.bsm"
        sq_vm = tmp / "squeezenet1.1.bsm"
        sp.run([sys.executable, "tools/compile_onnx.py", str(mn_onnx), str(mn_vm)], check=True)
        sp.run([sys.executable, "tools/compile_onnx.py", str(sq_onnx), str(sq_vm)], check=True)

        log_mn_vm = sp.check_output(
            ["./bloodstream", "--aot", str(mn_vm), "--onnx-threads", "4", "--fakesink", str(clip), "60"],
            text=True, timeout=60)
        print(log_mn_vm, end="")
        m_mn_vm = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log_mn_vm)}
        assert m_mn_vm["frames"] == 60 and m_mn_vm["infer_frames"] == 60
        assert m_mn_vm["infer_top1"] == m1["infer_top1"], (m_mn_vm, m1)
        assert abs(m_mn_vm["infer_score_milli"] - m1["infer_score_milli"]) <= 5, (m_mn_vm, m1)

        log_sq_vm = sp.check_output(
            ["./bloodstream", "--aot", str(sq_vm), "--onnx-threads", "4", "--fakesink", str(clip), "60"],
            text=True, timeout=60)
        print(log_sq_vm, end="")
        m_sq_vm = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log_sq_vm)}
        assert m_sq_vm["frames"] == 60 and m_sq_vm["infer_frames"] == 60
        assert m_sq_vm["infer_top1"] == m_ort["infer_top1"], (m_sq_vm, m_ort)
        assert abs(m_sq_vm["infer_score_milli"] - m_ort["infer_score_milli"]) <= 5, (m_sq_vm, m_ort)

        y_vp = Path(".deps/models/yolov8n_vpmadd.veinsy")
        if y_vp.exists() and sample_vid.exists():
            casc_log = tmp / "cascade.jsonl"
            log_casc = sp.check_output([
                "./bloodstream", "--filter", "brighten:0", "--aot", str(y_vp), "--aot-size", "640",
                "--sgie", str(mn_vm), "--onnx-threads", "4",
                "--infer-log", str(casc_log), "--fakesink", str(sample_vid), "26"
            ], text=True, timeout=60)
            print(log_casc, end="")
            import json
            rc = [json.loads(l) for l in casc_log.read_text().splitlines()]
            assert len(rc) == 26 and rc[25]["dets"] and len(rc[25]["sgie"]) == len(rc[25]["dets"])
            assert 0 <= rc[25]["sgie"][0]["cls"] < 1000

    # Multi-stream StreamMux + SIMD StreamTiler + true B=4 batched YOLOv8n end-to-end check.
    car_vid = Path(".deps/samples/car-detection.mp4")
    ppl_vid = Path(".deps/samples/people-detection.mp4")
    if y_turbo.exists() and car_vid.exists() and ppl_vid.exists() and sample_vid.exists():
        tiled_pgm = tmp / "tiled_2x2.pgm"
        log_ms = sp.check_output([
            "./bloodstream", "--multi-in", f"{car_vid},{ppl_vid},{sample_vid},{car_vid}",
            "--batch-size", "4", "--tile", "640x360",
            "--aot", str(y_turbo), "--aot-size", "320",
            "--onnx-workers", "1", "--onnx-threads", "4",
            "8", str(tiled_pgm)
        ], text=True, timeout=60)
        print(log_ms, end="")
        m_ms = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log_ms)}
        assert m_ms["streams"] == 4 and m_ms["frames"] == 32 and m_ms["infer_frames"] == 32
        assert tiled_pgm.exists() and tiled_pgm.read_bytes().startswith(b"P5\n640 360\n255\n")

    # Wave 5: VNY80007 (vpmadd-rgb) + color multi-cam + polygon zone/tripwire + fault-isolated reconnect + native MP4.
    y_vrgb = Path(".deps/models/yolov8n_vpmadd_rgb.veinsy")
    if y_vrgb.exists() and car_vid.exists() and ppl_vid.exists():
        w5_mp4 = tmp / "wave5_color_analytics.mp4"
        log_w5 = sp.check_output([
            "./bloodstream", "--color",
            "--multi-in", f"{car_vid},{tmp / 'missing_cam.mp4'},{ppl_vid}",
            "--reconnect", "1", "--batch-size", "3", "--batch-timeout-us", "15000",
            "--aot", str(y_vrgb), "--aot-size", "320", "--infer-interval", "3", "--onnx-threads", "4",
            "--track", "--osd", "--zone", "road=200,150,700,420", "--line", "gate=400,100,400,420",
            "--tile", "960x360", "--sink", f"file:{w5_mp4}", "15"
        ], text=True, timeout=60)
        print(log_w5, end="")
        assert "fmt=rgb24" in log_w5 and "reconnects=1" in log_w5 and "failed_streams=1" in log_w5
        assert "zones=road:" in log_w5 and "lines=gate:" in log_w5 and w5_mp4.exists()

    # Wave 5: Quantized INT8 ONNX -> .bsm compiler & Pure-Blood runtime check.
    y_int8 = Path(".deps/models/yolov8n_640_int8.onnx")
    if y_int8.exists() and sample_vid.exists():
        y_int8_bsm = tmp / "yolov8n_int8.bsm"
        sp.run([sys.executable, "tools/compile_onnx.py", "--dtype", "vpmadd", "--input-size", "640",
                str(y_int8), str(y_int8_bsm)], check=True)
        log_q = sp.check_output([
            "./bloodstream", "--aot", str(y_int8_bsm), "--onnx-threads", "4",
            "--fakesink", str(sample_vid), "12"
        ], text=True, timeout=60)
        print(log_q, end="")
        m_q = {k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", log_q)}
        assert m_q["frames"] == 12 and m_q["infer_frames"] == 12


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        tests = {"file": file_test, "rtsp": rtsp, "bench": bench, "multi": multi, "latency": latency}
        tests.update(cuda=cuda, reconnect=reconnect, soak=soak, rtspsink=rtspsink, onnx=onnx)
        tests[sys.argv[1]](Path(directory))
