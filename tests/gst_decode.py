"""Decode one RTSP stream and verify the number of buffers rendered."""
import sys

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst

Gst.init(None)
pipeline = Gst.parse_launch(
    "rtspsrc name=source protocols=tcp latency=0 ! rtph264depay ! "
    "avdec_h264 thread-type=slice ! fakesink name=out sync=false"
)
pipeline.get_by_name("source").set_property("location", sys.argv[1])
sink = pipeline.get_by_name("out")
sink.set_property("num-buffers", int(sys.argv[2]))
try:
    pipeline.set_state(Gst.State.PLAYING)
    msg = pipeline.get_bus().timed_pop_filtered(
        25 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR
    )
    if not msg:
        raise TimeoutError("GStreamer did not finish")
    if msg.type == Gst.MessageType.ERROR:
        raise RuntimeError(msg.parse_error())
    print("frames=" + str(sink.get_property("stats").get_value("rendered")))
finally:
    pipeline.set_state(Gst.State.NULL)
