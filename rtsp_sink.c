#include "rtsp_sink.h"
#include <stdio.h>
#include <string.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libavutil/time.h>
#include <libswscale/swscale.h>

struct RtspSink {
    AVFormatContext *oc;
    AVCodecContext *codec;
    AVStream *stream;
    AVFrame *frame;
    AVPacket *packet;
    struct SwsContext *rgb_sws;
    int width, height;
    int enc_w, enc_h;
    int fps;
    int is_mp4;
    int64_t first_pts_us;
    int64_t next_pts;
    int64_t last_pts;
    int header_written;
    int64_t deadline;
};

static int rtsp_interrupted(void *opaque) {
    RtspSink *s = opaque;
    return av_gettime_relative() >= s->deadline;
}

static int sink_report(const char *kind, const char *stage, int error) {
    char message[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(error, message, sizeof message);
    fprintf(stderr, "%s sink %s: %s\n", kind, stage, message);
    return -1;
}

static int rtsp_report(const char *stage, int error) {
    return sink_report("rtsp", stage, error);
}

static int mp4_report(const char *stage, int error) {
    return sink_report("mp4", stage, error);
}

static int drain_packets(RtspSink *s) {
    const char *kind = s->is_mp4 ? "mp4" : "rtsp";
    int64_t step = 90000 / s->fps;
    for (;;) {
        int rc = avcodec_receive_packet(s->codec, s->packet);
        if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) return 0;
        if (rc < 0) return sink_report(kind, "receive packet", rc);
        s->packet->stream_index = s->stream->index;
        if (s->is_mp4 && s->packet->duration <= 0) {
            s->packet->duration = step;
        }
        av_packet_rescale_ts(s->packet, s->codec->time_base, s->stream->time_base);
        rc = av_interleaved_write_frame(s->oc, s->packet);
        av_packet_unref(s->packet);
        if (rc < 0) return sink_report(kind, "write packet", rc);
    }
}

static void free_sink(RtspSink *s) {
    if (!s) return;
    sws_freeContext(s->rgb_sws);
    av_packet_free(&s->packet);
    av_frame_free(&s->frame);
    avcodec_free_context(&s->codec);
    if (s->oc) {
        if (s->oc->oformat && !(s->oc->oformat->flags & AVFMT_NOFILE) && s->oc->pb) {
            avio_closep(&s->oc->pb);
        }
        avformat_free_context(s->oc);
    }
    av_free(s);
}

static void assign_frame_pts(RtspSink *s, int64_t pts_us) {
    int64_t step = 90000 / s->fps;
    int64_t pts = s->next_pts;
    if (pts_us != AV_NOPTS_VALUE && pts_us >= 0) {
        if (s->is_mp4) {
            if (s->first_pts_us == AV_NOPTS_VALUE) {
                s->first_pts_us = pts_us;
            }
            if (pts_us >= s->first_pts_us) {
                int64_t scaled = av_rescale_q(pts_us - s->first_pts_us, AV_TIME_BASE_Q, s->codec->time_base);
                if (s->last_pts == AV_NOPTS_VALUE || scaled > s->last_pts)
                    pts = scaled;
                else
                    pts = s->last_pts + step;
            } else {
                pts = (s->last_pts == AV_NOPTS_VALUE) ? 0 : (s->last_pts + step);
            }
        } else {
            int64_t scaled = av_rescale_q(pts_us, AV_TIME_BASE_Q, s->codec->time_base);
            if (s->last_pts == AV_NOPTS_VALUE || scaled > s->last_pts)
                pts = scaled;
            else
                pts = s->last_pts + step;
        }
    }
    s->frame->pts = pts;
    s->last_pts = pts;
    s->next_pts = pts + step;
}

RtspSink *bloodstream_rtsp_open(const uint8_t *url_bytes, size_t len, uint64_t width, uint64_t height, uint32_t fps) {
    if (!url_bytes || !len || memchr(url_bytes, 0, len) || width == 0 || height == 0 ||
        width > 8192 || height > 8192) {
        rtsp_report("arguments", AVERROR(EINVAL));
        return NULL;
    }
    av_log_set_level(AV_LOG_QUIET);
    RtspSink *s = av_mallocz(sizeof *s);
    if (!s) return NULL;
    s->width = (int)width;
    s->height = (int)height;
    // YUV420P H.264 requires even dimensions.
    s->enc_w = (s->width + 1) & ~1;
    s->enc_h = (s->height + 1) & ~1;
    s->fps = fps > 0 && fps <= 240 ? (int)fps : 30;
    s->is_mp4 = 0;
    s->first_pts_us = AV_NOPTS_VALUE;
    s->last_pts = AV_NOPTS_VALUE;

    int rc = AVERROR(ENOMEM);
    const char *stage = "allocate";
    char *url = av_strndup((const char *)url_bytes, len);
    if (!url) goto fail;

    stage = "alloc output";
    rc = avformat_alloc_output_context2(&s->oc, NULL, "rtsp", url);
    av_free(url);
    if (rc < 0 || !s->oc) goto fail;
    s->oc->interrupt_callback = (AVIOInterruptCB){rtsp_interrupted, s};
    s->deadline = av_gettime_relative() + 15000000;

    stage = "find encoder";
    const AVCodec *enc = avcodec_find_encoder_by_name("libx264");
    if (!enc) enc = avcodec_find_encoder(AV_CODEC_ID_H264);
    if (!enc) {
        rc = AVERROR_ENCODER_NOT_FOUND;
        goto fail;
    }

    stage = "new stream";
    s->stream = avformat_new_stream(s->oc, NULL);
    if (!s->stream) {
        rc = AVERROR(ENOMEM);
        goto fail;
    }

    stage = "alloc codec";
    s->codec = avcodec_alloc_context3(enc);
    if (!s->codec) {
        rc = AVERROR(ENOMEM);
        goto fail;
    }
    s->codec->width = s->enc_w;
    s->codec->height = s->enc_h;
    s->codec->pix_fmt = AV_PIX_FMT_YUV420P;
    s->codec->time_base = (AVRational){1, 90000};
    s->codec->framerate = (AVRational){s->fps, 1};
    s->codec->gop_size = s->fps;
    s->codec->max_b_frames = 0;
    if (s->oc->oformat && (s->oc->oformat->flags & AVFMT_GLOBALHEADER))
        s->codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (s->codec->priv_data && enc->name && strncmp(enc->name, "libx264", 7) == 0) {
        (void)av_opt_set(s->codec->priv_data, "preset", "ultrafast", 0);
        (void)av_opt_set(s->codec->priv_data, "tune", "zerolatency", 0);
    }

    stage = "open encoder";
    rc = avcodec_open2(s->codec, enc, NULL);
    if (rc < 0) goto fail;

    stage = "stream params";
    rc = avcodec_parameters_from_context(s->stream->codecpar, s->codec);
    if (rc < 0) goto fail;
    s->stream->time_base = s->codec->time_base;

    stage = "alloc frame";
    s->frame = av_frame_alloc();
    s->packet = av_packet_alloc();
    if (!s->frame || !s->packet) {
        rc = AVERROR(ENOMEM);
        goto fail;
    }
    s->frame->format = AV_PIX_FMT_YUV420P;
    s->frame->width = s->enc_w;
    s->frame->height = s->enc_h;
    rc = av_frame_get_buffer(s->frame, 32);
    if (rc < 0) goto fail;

    // Pre-fill chroma planes with neutral 128 once for Gray8 input.
    int chroma_h = s->enc_h / 2;
    size_t chroma_w = (size_t)(s->enc_w / 2);
    for (int y = 0; y < chroma_h; ++y) {
        memset(s->frame->data[1] + (ptrdiff_t)y * s->frame->linesize[1], 128, chroma_w);
        memset(s->frame->data[2] + (ptrdiff_t)y * s->frame->linesize[2], 128, chroma_w);
    }

    AVDictionary *opts = NULL;
    av_dict_set(&opts, "rtsp_transport", "tcp", 0);
    stage = "write header";
    rc = avformat_write_header(s->oc, &opts);
    av_dict_free(&opts);
    if (rc < 0) goto fail;
    s->header_written = 1;
    return s;

fail:
    rtsp_report(stage, rc);
    free_sink(s);
    return NULL;
}

int32_t bloodstream_rtsp_push(RtspSink *s, const uint8_t *data, size_t len, uint64_t width, uint64_t height, uint64_t stride, int64_t pts_us) {
    if (!s || !data || (int)width != s->width || (int)height != s->height || stride < width)
        return rtsp_report("invalid frame", AVERROR(EINVAL));
    size_t needed = (size_t)(height - 1) * (size_t)stride + (size_t)width;
    if (len < needed) return rtsp_report("short frame", AVERROR(EINVAL));

    s->deadline = av_gettime_relative() + 10000000;
    int rc = av_frame_make_writable(s->frame);
    if (rc < 0) return rtsp_report("make writable", rc);

    // Ensure chroma planes remain neutral if libx264 reallocated backing buffers.
    int chroma_h = s->enc_h / 2;
    size_t chroma_w = (size_t)(s->enc_w / 2);
    for (int y = 0; y < chroma_h; ++y) {
        memset(s->frame->data[1] + (ptrdiff_t)y * s->frame->linesize[1], 128, chroma_w);
        memset(s->frame->data[2] + (ptrdiff_t)y * s->frame->linesize[2], 128, chroma_w);
    }

    for (int y = 0; y < s->height; ++y) {
        uint8_t *dst_row = s->frame->data[0] + (ptrdiff_t)y * s->frame->linesize[0];
        const uint8_t *src_row = data + (size_t)y * (size_t)stride;
        memcpy(dst_row, src_row, (size_t)s->width);
        if (s->enc_w > s->width) dst_row[s->width] = src_row[s->width - 1];
    }
    if (s->enc_h > s->height) {
        uint8_t *dst_row = s->frame->data[0] + (ptrdiff_t)s->height * s->frame->linesize[0];
        const uint8_t *prev = s->frame->data[0] + (ptrdiff_t)(s->height - 1) * s->frame->linesize[0];
        memcpy(dst_row, prev, (size_t)s->enc_w);
    }

    assign_frame_pts(s, pts_us);

    rc = avcodec_send_frame(s->codec, s->frame);
    if (rc < 0) return rtsp_report("send frame", rc);
    return drain_packets(s);
}

int32_t bloodstream_rtsp_sink_push_rgb24(RtspSink *s, const uint8_t *rgb, size_t len, int64_t pts_us) {
    if (!s || !rgb) return rtsp_report("invalid rgb24 frame", AVERROR(EINVAL));
    size_t row_bytes = (size_t)s->width * 3;
    size_t needed = row_bytes * (size_t)s->height;
    if (len < needed) return rtsp_report("short rgb24 frame", AVERROR(EINVAL));

    s->deadline = av_gettime_relative() + 10000000;
    int rc = av_frame_make_writable(s->frame);
    if (rc < 0) return rtsp_report("make writable", rc);

    s->rgb_sws = sws_getCachedContext(
        s->rgb_sws, s->width, s->height, AV_PIX_FMT_RGB24,
        s->enc_w, s->enc_h, AV_PIX_FMT_YUV420P, SWS_BILINEAR, NULL, NULL, NULL);
    if (!s->rgb_sws) return rtsp_report("create rgb24 scaler", AVERROR(ENOMEM));

    const uint8_t *src_data[4] = { rgb, NULL, NULL, NULL };
    int src_linesize[4] = { (int)row_bytes, 0, 0, 0 };
    int rows = sws_scale(s->rgb_sws, src_data, src_linesize, 0, s->height,
                         s->frame->data, s->frame->linesize);
    if (rows != s->enc_h) return rtsp_report("convert rgb24 to yuv420p", AVERROR_INVALIDDATA);

    assign_frame_pts(s, pts_us);

    rc = avcodec_send_frame(s->codec, s->frame);
    if (rc < 0) return rtsp_report("send rgb24 frame", rc);
    return drain_packets(s);
}

int32_t bloodstream_rtsp_close(RtspSink *s) {
    if (!s) return 0;
    s->deadline = av_gettime_relative() + 10000000;
    int rc = 0;
    if (s->header_written) {
        if (avcodec_send_frame(s->codec, NULL) == 0) {
            if (drain_packets(s) < 0) rc = -1;
        }
        int tr = av_write_trailer(s->oc);
        if (tr < 0) {
            rtsp_report("write trailer", tr);
            rc = -1;
        }
    }
    free_sink(s);
    return rc;
}

Mp4Sink *bloodstream_mp4_open(const uint8_t *path_bytes, size_t len, uint64_t width, uint64_t height, uint32_t fps) {
    if (!path_bytes || !len || memchr(path_bytes, 0, len) || width == 0 || height == 0 ||
        width > 8192 || height > 8192) {
        mp4_report("arguments", AVERROR(EINVAL));
        return NULL;
    }
    av_log_set_level(AV_LOG_QUIET);
    Mp4Sink *s = av_mallocz(sizeof *s);
    if (!s) return NULL;
    s->width = (int)width;
    s->height = (int)height;
    // YUV420P H.264 requires even dimensions.
    s->enc_w = (s->width + 1) & ~1;
    s->enc_h = (s->height + 1) & ~1;
    s->fps = fps > 0 && fps <= 240 ? (int)fps : 30;
    s->is_mp4 = 1;
    s->first_pts_us = AV_NOPTS_VALUE;
    s->last_pts = AV_NOPTS_VALUE;

    int rc = AVERROR(ENOMEM);
    const char *stage = "allocate";
    char *path = av_strndup((const char *)path_bytes, len);
    if (!path) goto fail;

    stage = "alloc output";
    rc = avformat_alloc_output_context2(&s->oc, NULL, "mp4", path);
    if (rc < 0 || !s->oc) goto fail;

    stage = "find encoder";
    const AVCodec *enc = avcodec_find_encoder_by_name("libx264");
    if (!enc) enc = avcodec_find_encoder(AV_CODEC_ID_H264);
    if (!enc) {
        rc = AVERROR_ENCODER_NOT_FOUND;
        goto fail;
    }

    stage = "new stream";
    s->stream = avformat_new_stream(s->oc, NULL);
    if (!s->stream) {
        rc = AVERROR(ENOMEM);
        goto fail;
    }

    stage = "alloc codec";
    s->codec = avcodec_alloc_context3(enc);
    if (!s->codec) {
        rc = AVERROR(ENOMEM);
        goto fail;
    }
    s->codec->width = s->enc_w;
    s->codec->height = s->enc_h;
    s->codec->pix_fmt = AV_PIX_FMT_YUV420P;
    s->codec->time_base = (AVRational){1, 90000};
    s->codec->framerate = (AVRational){s->fps, 1};
    s->codec->gop_size = s->fps;
    s->codec->max_b_frames = 0;
    if (s->oc->oformat && (s->oc->oformat->flags & AVFMT_GLOBALHEADER))
        s->codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (s->codec->priv_data && enc->name && strncmp(enc->name, "libx264", 7) == 0) {
        (void)av_opt_set(s->codec->priv_data, "preset", "ultrafast", 0);
    }

    stage = "open encoder";
    rc = avcodec_open2(s->codec, enc, NULL);
    if (rc < 0) goto fail;

    stage = "stream params";
    rc = avcodec_parameters_from_context(s->stream->codecpar, s->codec);
    if (rc < 0) goto fail;
    s->stream->time_base = s->codec->time_base;
    s->stream->avg_frame_rate = (AVRational){s->fps, 1};
    s->stream->r_frame_rate = (AVRational){s->fps, 1};

    stage = "alloc frame";
    s->frame = av_frame_alloc();
    s->packet = av_packet_alloc();
    if (!s->frame || !s->packet) {
        rc = AVERROR(ENOMEM);
        goto fail;
    }
    s->frame->format = AV_PIX_FMT_YUV420P;
    s->frame->width = s->enc_w;
    s->frame->height = s->enc_h;
    rc = av_frame_get_buffer(s->frame, 32);
    if (rc < 0) goto fail;

    // Pre-fill chroma planes with neutral 128 once for Gray8 input.
    int chroma_h = s->enc_h / 2;
    size_t chroma_w = (size_t)(s->enc_w / 2);
    for (int y = 0; y < chroma_h; ++y) {
        memset(s->frame->data[1] + (ptrdiff_t)y * s->frame->linesize[1], 128, chroma_w);
        memset(s->frame->data[2] + (ptrdiff_t)y * s->frame->linesize[2], 128, chroma_w);
    }

    if (s->oc->oformat && !(s->oc->oformat->flags & AVFMT_NOFILE)) {
        stage = "open file";
        rc = avio_open(&s->oc->pb, path, AVIO_FLAG_WRITE);
        if (rc < 0) goto fail;
    }
    av_free(path);
    path = NULL;

    AVDictionary *opts = NULL;
    av_dict_set(&opts, "movflags", "+faststart", 0);
    stage = "write header";
    rc = avformat_write_header(s->oc, &opts);
    av_dict_free(&opts);
    if (rc < 0) goto fail;
    s->header_written = 1;
    return s;

fail:
    av_free(path);
    mp4_report(stage, rc);
    free_sink(s);
    return NULL;
}

int32_t bloodstream_mp4_push_gray8(Mp4Sink *s, const uint8_t *gray, size_t len, int64_t pts_us) {
    if (!s || !gray) return mp4_report("invalid gray8 frame", AVERROR(EINVAL));
    size_t needed = (size_t)s->width * (size_t)s->height;
    if (len < needed) return mp4_report("short gray8 frame", AVERROR(EINVAL));

    int rc = av_frame_make_writable(s->frame);
    if (rc < 0) return mp4_report("make writable", rc);

    int chroma_h = s->enc_h / 2;
    size_t chroma_w = (size_t)(s->enc_w / 2);
    for (int y = 0; y < chroma_h; ++y) {
        memset(s->frame->data[1] + (ptrdiff_t)y * s->frame->linesize[1], 128, chroma_w);
        memset(s->frame->data[2] + (ptrdiff_t)y * s->frame->linesize[2], 128, chroma_w);
    }

    for (int y = 0; y < s->height; ++y) {
        uint8_t *dst_row = s->frame->data[0] + (ptrdiff_t)y * s->frame->linesize[0];
        const uint8_t *src_row = gray + (size_t)y * (size_t)s->width;
        memcpy(dst_row, src_row, (size_t)s->width);
        if (s->enc_w > s->width) dst_row[s->width] = src_row[s->width - 1];
    }
    if (s->enc_h > s->height) {
        uint8_t *dst_row = s->frame->data[0] + (ptrdiff_t)s->height * s->frame->linesize[0];
        const uint8_t *prev = s->frame->data[0] + (ptrdiff_t)(s->height - 1) * s->frame->linesize[0];
        memcpy(dst_row, prev, (size_t)s->enc_w);
    }

    assign_frame_pts(s, pts_us);

    rc = avcodec_send_frame(s->codec, s->frame);
    if (rc < 0) return mp4_report("send gray8 frame", rc);
    return drain_packets(s);
}

int32_t bloodstream_mp4_push_rgb24(Mp4Sink *s, const uint8_t *rgb, size_t len, int64_t pts_us) {
    if (!s || !rgb) return mp4_report("invalid rgb24 frame", AVERROR(EINVAL));
    size_t row_bytes = (size_t)s->width * 3;
    size_t needed = row_bytes * (size_t)s->height;
    if (len < needed) return mp4_report("short rgb24 frame", AVERROR(EINVAL));

    int rc = av_frame_make_writable(s->frame);
    if (rc < 0) return mp4_report("make writable", rc);

    // Zero per-frame mallocs after frame 0 via cached SwsContext.
    s->rgb_sws = sws_getCachedContext(
        s->rgb_sws, s->width, s->height, AV_PIX_FMT_RGB24,
        s->enc_w, s->enc_h, AV_PIX_FMT_YUV420P, SWS_BILINEAR, NULL, NULL, NULL);
    if (!s->rgb_sws) return mp4_report("create rgb24 scaler", AVERROR(ENOMEM));

    const uint8_t *src_data[4] = { rgb, NULL, NULL, NULL };
    int src_linesize[4] = { (int)row_bytes, 0, 0, 0 };
    int rows = sws_scale(s->rgb_sws, src_data, src_linesize, 0, s->height,
                         s->frame->data, s->frame->linesize);
    if (rows != s->enc_h) return mp4_report("convert rgb24 to yuv420p", AVERROR_INVALIDDATA);

    assign_frame_pts(s, pts_us);

    rc = avcodec_send_frame(s->codec, s->frame);
    if (rc < 0) return mp4_report("send rgb24 frame", rc);
    return drain_packets(s);
}

int32_t bloodstream_mp4_close(Mp4Sink *s) {
    if (!s) return 0;
    int rc = 0;
    if (s->header_written) {
        if (avcodec_send_frame(s->codec, NULL) == 0) {
            if (drain_packets(s) < 0) rc = -1;
        }
        int tr = av_write_trailer(s->oc);
        if (tr < 0) {
            mp4_report("write trailer", tr);
            rc = -1;
        }
    }
    if (s->oc && s->oc->oformat && !(s->oc->oformat->flags & AVFMT_NOFILE) && s->oc->pb) {
        int cr = avio_closep(&s->oc->pb);
        if (cr < 0) {
            mp4_report("close file", cr);
            rc = -1;
        }
    }
    free_sink(s);
    return rc;
}
