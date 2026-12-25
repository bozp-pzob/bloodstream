#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct RtspSink RtspSink;

RtspSink *veins_rtsp_open(const uint8_t *url, size_t len, uint64_t width, uint64_t height, uint32_t fps);
int32_t veins_rtsp_push(RtspSink *s, const uint8_t *data, size_t len, uint64_t width, uint64_t height, uint64_t stride, int64_t pts_us);
int32_t veins_rtsp_sink_push_rgb24(RtspSink *s, const uint8_t *rgb, size_t len, int64_t pts_us);
int32_t veins_rtsp_close(RtspSink *s);
