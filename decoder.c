#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "cuda_filter.h"
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/time.h>
#include <libavutil/hwcontext.h>
#include <libswscale/swscale.h>

static atomic_bool g_sig_interrupted = 0;

static void handle_stop_signal(int sig) {
    (void)sig;
    atomic_store_explicit(&g_sig_interrupted, 1, memory_order_relaxed);
}

void bloodstream_install_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = handle_stop_signal;
    sa.sa_flags = SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

int32_t bloodstream_check_cpu(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") ||
        !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) {
        return 0;
    }
#endif
    return 1;
}

typedef struct {
    AVFormatContext *input;
    AVCodecContext *codec;
    AVFrame *frames[3];
    CudaFilter *filter;
    AVFrame *download;
    AVFrame *gray;
    AVFrame *rgb;
    atomic_bool cancelled;
    AVPacket *packet;
    struct SwsContext *scale;
    struct SwsContext *rgb_scale;
    int video, audio, width, height;
    AVRational time_base;
    AVRational audio_time_base;
    atomic_int_least64_t audio_pts_us;
    int64_t deadline;
} Decoder;

static int interrupted(void *opaque) {
    Decoder *d = opaque;
    return atomic_load(&d->cancelled) ||
           atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed) ||
           av_gettime_relative() >= d->deadline;
}

static int report(const char *stage, int error) {
    char message[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(error, message, sizeof message);
    fprintf(stderr, "%s: %s\n", stage, message);
    return -1;
}

void bloodstream_close(Decoder *d) {
    cuda_filter_free(d->filter);
    sws_freeContext(d->scale);
    sws_freeContext(d->rgb_scale);
    av_packet_free(&d->packet);
    av_frame_free(&d->rgb);
    av_frame_free(&d->gray);
    av_frame_free(&d->download);
    for (int i = 0; i < 3; ++i) av_frame_free(&d->frames[i]);
    avcodec_free_context(&d->codec);
    avformat_close_input(&d->input);
    av_free(d);
}

// Explicit hardware requests must never silently fall back to CPU decoding.
static enum AVPixelFormat cuda_format(AVCodecContext *ctx, const enum AVPixelFormat *formats) {
    (void)ctx;
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
        if (*formats == AV_PIX_FMT_CUDA) return *formats;
    return AV_PIX_FMT_NONE;
}

static int enable_cuda(AVCodecContext *ctx, const AVCodec *codec) {
    for (int i = 0; ; ++i) {
        const AVCodecHWConfig *config = avcodec_get_hw_config(codec, i);
        if (!config) return AVERROR(ENOSYS);
        if (config->device_type == AV_HWDEVICE_TYPE_CUDA &&
            config->pix_fmt == AV_PIX_FMT_CUDA &&
            (config->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) {
            ctx->get_format = cuda_format;
            ctx->thread_count = 1;
            ctx->extra_hw_frames = 3;
            return av_hwdevice_ctx_create(&ctx->hw_device_ctx, AV_HWDEVICE_TYPE_CUDA,
                                          NULL, NULL, 0);
        }
    }
}

Decoder *bloodstream_open(const uint8_t *source, size_t len, uint32_t cuda) {
    if (!source || !len || memchr(source, 0, len)) {
        report("input", AVERROR(EINVAL));
        return NULL;
    }
    // This CLI owns the process. Suppress libav diagnostics that may echo URLs.
    av_log_set_level(AV_LOG_QUIET);
    Decoder *d = av_mallocz(sizeof *d);
    if (!d) return NULL;
    int rc = AVERROR(ENOMEM);
    const char *stage = "allocate decoder";
    d->input = avformat_alloc_context();
    atomic_init(&d->cancelled, 0);
    atomic_init(&d->audio_pts_us, AV_NOPTS_VALUE);
    d->audio = -1;
    for (int i = 0; i < 3; ++i) {
        d->frames[i] = av_frame_alloc();
        if (!d->frames[i]) goto fail;
    }
    d->packet = av_packet_alloc();
    if (!d->input || !d->packet) goto fail;

    char *url = av_strndup((const char *)source, len);
    if (!url) goto fail;
    d->input->interrupt_callback = (AVIOInterruptCB){interrupted, d};
    d->deadline = av_gettime_relative() + 15000000;
    AVDictionary *options = NULL;
    av_dict_set(&options, "rtsp_transport", "tcp", 0);
    stage = "open input";
    rc = avformat_open_input(&d->input, url, NULL, &options);
    av_dict_free(&options);
    av_free(url);
    if (rc < 0) goto fail;

    // We consume timestamps directly and do not need a frame rate estimate.
    int live = d->input->iformat && d->input->iformat->name &&
               !strcmp(d->input->iformat->name, "rtsp");
    if (live) d->input->fps_probe_size = 0;
    stage = "probe streams";
    rc = avformat_find_stream_info(d->input, NULL);
    if (rc < 0) goto fail;
    stage = "find video";
    rc = av_find_best_stream(d->input, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    if (rc < 0) goto fail;
    d->video = rc;
    int audio = av_find_best_stream(d->input, AVMEDIA_TYPE_AUDIO, -1, -1, NULL, 0);
    if (audio >= 0) {
        d->audio = audio;
        d->audio_time_base = d->input->streams[audio]->time_base;
    }
    AVCodecParameters *params = d->input->streams[d->video]->codecpar;
    const AVCodec *codec = avcodec_find_decoder(params->codec_id);
    if (!codec) {
        rc = AVERROR_DECODER_NOT_FOUND;
        goto fail;
    }
    stage = "open decoder";
    d->codec = avcodec_alloc_context3(codec);
    if (!d->codec) {
        rc = AVERROR(ENOMEM);
        goto fail;
    }
    rc = avcodec_parameters_to_context(d->codec, params);
    if (rc < 0) goto fail;
    d->time_base = d->input->streams[d->video]->time_base;
    d->codec->pkt_timebase = d->time_base;
    d->codec->thread_count = 0;
    // Avoid frame-thread buffering on live streams.
    if (live)
        d->codec->thread_type = FF_THREAD_SLICE;
    if (cuda) {
        stage = "initialize CUDA decoder";
        rc = enable_cuda(d->codec, codec);
        if (rc < 0) goto fail;
        stage = "open CUDA decoder";
    }
    rc = avcodec_open2(d->codec, codec, NULL);
    if (rc < 0) goto fail;
    d->width = d->codec->width;
    d->height = d->codec->height;
    if (d->width <= 0 || d->height <= 0 ||
        (int64_t)d->width * d->height > 8192LL * 8192) {
        stage = "unsupported dimensions";
        rc = AVERROR(EINVAL);
        goto fail;
    }
    printf("codec=%s width=%d height=%d decoder=%s\n", codec->name, d->width, d->height,
           cuda ? "cuda" : "cpu");
    fflush(stdout);
    return d;
fail:
    report(stage, rc);
    bloodstream_close(d);
    return NULL;
}

uint64_t bloodstream_width(Decoder *d) { return (uint64_t)d->width; }
uint64_t bloodstream_height(Decoder *d) { return (uint64_t)d->height; }

void bloodstream_cancel(Decoder *d) { atomic_store(&d->cancelled, 1); }

int64_t bloodstream_pts(Decoder *d, uint32_t slot) {
    if (slot >= 3) return AV_NOPTS_VALUE;
    int64_t pts = d->frames[slot]->best_effort_timestamp;
    if (pts == AV_NOPTS_VALUE) return pts;
    return av_rescale_q(pts, d->time_base, AV_TIME_BASE_Q);
}

int64_t bloodstream_audio_pts(Decoder *d) {
    return atomic_load_explicit(&d->audio_pts_us, memory_order_acquire);
}

// Only the consumer touches the converter and scratch frame. Keep padding for
// swscale SIMD writes outside the tightly packed Blood output.
static AVFrame *gray_plane(Decoder *d, AVFrame *f) {
    switch (f->format) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_NV12:
    case AV_PIX_FMT_GRAY8:
        return f;
    default:
        break;
    }
    if (!d->gray) {
        d->gray = av_frame_alloc();
        if (!d->gray) return NULL;
        d->gray->format = AV_PIX_FMT_GRAY8;
        d->gray->width = d->width;
        d->gray->height = d->height;
        if (av_frame_get_buffer(d->gray, 32) < 0) return NULL;
    }
    d->scale = sws_getCachedContext(d->scale, f->width, f->height, (enum AVPixelFormat)f->format,
        f->width, f->height, AV_PIX_FMT_GRAY8, SWS_BILINEAR, NULL, NULL, NULL);
    if (!d->scale) return NULL;
    int rows = sws_scale(d->scale, (const uint8_t *const *)f->data, f->linesize,
                         0, f->height, d->gray->data, d->gray->linesize);
    return rows == f->height ? d->gray : NULL;
}

int32_t bloodstream_device_filter(Decoder *d, uint32_t slot) {
    if (slot >= 3) return -1;
    return cuda_filter_run(&d->filter, d->frames[slot]);
}

int32_t bloodstream_snapshot(Decoder *d, uint8_t *dst, size_t size) {
    return cuda_filter_snapshot(d->filter, dst, size);
}

typedef void (*Filter)(const uint8_t *, size_t, uint64_t, uint64_t, uint64_t, uint64_t, uint8_t *, size_t);

// The callback borrows the plane only while this slot belongs to the consumer.
int32_t bloodstream_render(Decoder *d, uint32_t slot, Filter filter, uint64_t param, uint8_t *dst, size_t length) {
    if (slot >= 3 || !dst || length != (size_t)d->width * (size_t)d->height)
        return report("invalid render target", AVERROR(EINVAL));
    AVFrame *source = d->frames[slot];
    // Transfer only frames actually requested by the consumer. A discarded
    // slot or a decode-only run never needs a host copy.
    if (source->format == AV_PIX_FMT_CUDA) {
        if (!source->hw_frames_ctx) return report("download CUDA frame", AVERROR_INVALIDDATA);
        if (!d->download) d->download = av_frame_alloc();
        if (!d->download) return report("allocate download frame", AVERROR(ENOMEM));
        if (d->download->format != ((AVHWFramesContext *)source->hw_frames_ctx->data)->sw_format)
            av_frame_unref(d->download);
        int rc = av_hwframe_transfer_data(d->download, source, 0);
        if (rc < 0) return report("download CUDA frame", rc);
        source = d->download;
    }
    AVFrame *f = gray_plane(d, source);
    if (!f) return report("convert frame", AVERROR_INVALIDDATA);
    ptrdiff_t stride = f->linesize[0];
    if (stride < 0) {
        size_t w = (size_t)f->width;
        for (int y = 0; y < f->height; ++y)
            filter(f->data[0] + (ptrdiff_t)y * stride, w, (uint64_t)w, 1, (uint64_t)w, param,
                   dst + (size_t)y * w, w);
    } else {
        size_t span = (size_t)(f->height - 1) * (size_t)stride + (size_t)f->width;
        filter(f->data[0], span, (uint64_t)f->width, (uint64_t)f->height, (uint64_t)stride, param, dst, length);
    }
    return 0;
}

// Convert decoded AVFrame directly to packed RGB24 into the Blood-owned buffer
// via a cached SwsContext (zero per-frame mallocs).
int32_t bloodstream_render_rgb24(Decoder *d, uint32_t slot, uint8_t *dst, size_t length) {
    size_t row_bytes = (size_t)d->width * 3;
    if (slot >= 3 || !dst || length != row_bytes * (size_t)d->height)
        return report("invalid rgb24 render target", AVERROR(EINVAL));
    AVFrame *source = d->frames[slot];
    if (source->format == AV_PIX_FMT_CUDA) {
        if (!source->hw_frames_ctx) return report("download CUDA frame", AVERROR_INVALIDDATA);
        if (!d->download) d->download = av_frame_alloc();
        if (!d->download) return report("allocate download frame", AVERROR(ENOMEM));
        if (d->download->format != ((AVHWFramesContext *)source->hw_frames_ctx->data)->sw_format)
            av_frame_unref(d->download);
        int rc = av_hwframe_transfer_data(d->download, source, 0);
        if (rc < 0) return report("download CUDA frame", rc);
        source = d->download;
    }
    if (source->format == AV_PIX_FMT_RGB24) {
        ptrdiff_t stride = source->linesize[0];
        if (stride == (ptrdiff_t)row_bytes) {
            memcpy(dst, source->data[0], length);
        } else {
            for (int y = 0; y < d->height; ++y)
                memcpy(dst + (size_t)y * row_bytes, source->data[0] + (ptrdiff_t)y * stride, row_bytes);
        }
        return 0;
    }
    d->rgb_scale = sws_getCachedContext(
        d->rgb_scale, source->width, source->height, (enum AVPixelFormat)source->format,
        d->width, d->height, AV_PIX_FMT_RGB24, SWS_BILINEAR, NULL, NULL, NULL);
    if (!d->rgb_scale) return report("create rgb24 scaler", AVERROR(ENOMEM));

    if ((row_bytes & 31) == 0) {
        uint8_t *dst_data[4] = { dst, NULL, NULL, NULL };
        int dst_linesize[4] = { (int)row_bytes, 0, 0, 0 };
        int rows = sws_scale(d->rgb_scale, (const uint8_t *const *)source->data, source->linesize,
                             0, source->height, dst_data, dst_linesize);
        if (rows != d->height) return report("convert rgb24 frame", AVERROR_INVALIDDATA);
        return 0;
    }

    if (!d->rgb) {
        d->rgb = av_frame_alloc();
        if (!d->rgb) return report("allocate rgb24 scratch", AVERROR(ENOMEM));
        d->rgb->format = AV_PIX_FMT_RGB24;
        d->rgb->width = d->width;
        d->rgb->height = d->height;
        int rc = av_frame_get_buffer(d->rgb, 32);
        if (rc < 0) return report("allocate rgb24 buffer", rc);
    }
    int rows = sws_scale(d->rgb_scale, (const uint8_t *const *)source->data, source->linesize,
                         0, source->height, d->rgb->data, d->rgb->linesize);
    if (rows != d->height) return report("convert rgb24 frame", AVERROR_INVALIDDATA);
    for (int y = 0; y < d->height; ++y)
        memcpy(dst + (size_t)y * row_bytes, d->rgb->data[0] + (size_t)y * (size_t)d->rgb->linesize[0], row_bytes);
    return 0;
}

// Only the producer uses the demuxer, packet and codec. Slot ownership is
// transferred via Blood channels. A slot is reused only after processing.
int32_t bloodstream_next(Decoder *d, uint32_t slot) {
    if (slot >= 3) return report("invalid slot", AVERROR(EINVAL));
    AVFrame *frame = d->frames[slot];
    d->deadline = av_gettime_relative() + 10000000;
    for (;;) {
        if (atomic_load(&d->cancelled)) return -1;
        if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
        int rc = avcodec_receive_frame(d->codec, frame);
        if (rc == 0) {
            if (d->codec->hw_device_ctx && frame->format != AV_PIX_FMT_CUDA)
                return report("CUDA decoding unavailable", AVERROR(ENOSYS));
            if (frame->width != d->width || frame->height != d->height)
                return report("frame size changed", AVERROR(EINVAL));
            return 1;
        }
        if (rc == AVERROR_EOF) return 0;
        if (rc != AVERROR(EAGAIN)) {
            if (atomic_load(&d->cancelled)) return -1;
            if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
            return report("receive frame", rc);
        }

        // The decoder requested input. At demux EOF send a null packet once
        // so reordered frames are returned by subsequent receive calls.
        for (;;) {
            if (atomic_load(&d->cancelled)) return -1;
            if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
            if (interrupted(d)) {
                report("read timeout", AVERROR(ETIMEDOUT));
                return -2;
            }
            rc = av_read_frame(d->input, d->packet);
            if (rc == AVERROR_EOF) {
                rc = avcodec_send_packet(d->codec, NULL);
                break;
            }
            if (rc < 0) {
                if (atomic_load(&d->cancelled)) return -1;
                if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
                report("read packet", rc);
                return -2;
            }
            if (d->packet->stream_index == d->video) {
                rc = avcodec_send_packet(d->codec, d->packet);
                av_packet_unref(d->packet);
                break;
            }
            if (d->packet->stream_index == d->audio) {
                int64_t pts = d->packet->pts != AV_NOPTS_VALUE ? d->packet->pts : d->packet->dts;
                if (pts != AV_NOPTS_VALUE) {
                    int64_t us = av_rescale_q(pts, d->audio_time_base, AV_TIME_BASE_Q);
                    atomic_store_explicit(&d->audio_pts_us, us, memory_order_release);
                }
            }
            av_packet_unref(d->packet);
        }
        if (rc < 0) {
            if (atomic_load(&d->cancelled)) return -1;
            if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
            return report("send packet", rc);
        }
    }
}
