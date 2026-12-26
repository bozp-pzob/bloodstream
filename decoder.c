#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "blood_media.h"
#include "cuda_filter.h"
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/time.h>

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

typedef enum {
    SRC_NONE = 0,
    SRC_MP4 = 1,
    SRC_ANNEXB = 2,
    SRC_RAW_IMAGE = 3,
    SRC_RTSP = 4
} SourceKind;

typedef struct {
    SourceKind kind;
    AVCodecContext *codec;
    AVFrame *frames[3];
    AVFrame *primed;
    int has_primed;
    CudaFilter *filter;
    AVFrame *download;
    AVFrame *gray;
    atomic_bool cancelled;
    AVPacket *packet;
    int width, height;
    AVRational time_base;
    atomic_int_least64_t audio_pts_us;
    int64_t deadline;

    /* File-backed mmap source (MP4 / Annex-B / Raw Image) */
    const uint8_t *file_data;
    size_t file_size;
    uint64_t *sample_offsets;
    uint32_t *sample_sizes;
    uint32_t *sample_flags;
    int64_t *sample_pts_us;
    int64_t *sample_dts_us;
    size_t sample_count;
    size_t sample_index;
    int eof_sent;

    /* Pure-Blood RTSP/TCP live source */
    int sock_fd;
    char rtsp_url[1024];
    char rtsp_session[256];
    char rtsp_auth_b64[512];
    uint32_t rtsp_cseq;
    uint32_t rtp_channel;
    uint32_t rtp_pt;
    uint32_t rtp_clock_rate;
    uint8_t *rx_buf;
    size_t rx_cap;
    size_t rx_len;
    size_t rx_pos;
    uint8_t *au_buf;
    size_t au_cap;
    uint64_t rtp_state[8];
} Decoder;

static int is_cancelled(const Decoder *d) {
    return atomic_load(&d->cancelled) ||
           atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed);
}

static int is_interrupted(const Decoder *d) {
    return is_cancelled(d) || av_gettime_relative() >= d->deadline;
}

static int report(const char *stage, int error) {
    char message[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(error, message, sizeof message);
    fprintf(stderr, "%s: %s\n", stage, message);
    return -1;
}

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

/* --- Nonblocking TCP socket helpers for Pure-Blood RTSP/RTP --- */

static int poll_fd_until(Decoder *d, int fd, short events) {
    for (;;) {
        if (atomic_load(&d->cancelled)) return AVERROR_EXIT;
        if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return AVERROR_EOF;
        int64_t now = av_gettime_relative();
        if (now >= d->deadline) return AVERROR(ETIMEDOUT);
        int64_t rem_ms = (d->deadline - now) / 1000;
        if (rem_ms > 50) rem_ms = 50;
        if (rem_ms < 1) rem_ms = 1;
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = events;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, (int)rem_ms);
        if (pr > 0) {
            if (pfd.revents & (POLLERR | POLLNVAL)) return AVERROR(EIO);
            return 0;
        }
        if (pr < 0 && errno != EINTR) return AVERROR(errno);
    }
}

static int tcp_connect_nb(Decoder *d, const char *host, uint32_t port) {
    char port_str[16];
    snprintf(port_str, sizeof port_str, "%u", port);
    struct addrinfo hints;
    memset(&hints, 0, sizeof hints);
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo *res = NULL;
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || !res) {
        return AVERROR(EHOSTUNREACH);
    }
    int fd = -1;
    int last_err = AVERROR(ECONNREFUSED);
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) {
            last_err = AVERROR(errno);
            continue;
        }
        int fl = fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        int cr = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (cr == 0) break;
        if (errno == EINPROGRESS) {
            int pr = poll_fd_until(d, fd, POLLOUT);
            if (pr == 0) {
                int so_err = 0;
                socklen_t slen = sizeof so_err;
                if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                    break;
                }
                last_err = so_err ? AVERROR(so_err) : AVERROR(ECONNREFUSED);
            } else {
                last_err = pr;
            }
        } else {
            last_err = AVERROR(errno);
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return last_err;
    d->sock_fd = fd;
    return 0;
}

static int tcp_send_all(Decoder *d, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int pr = poll_fd_until(d, d->sock_fd, POLLOUT);
        if (pr < 0) return pr;
#ifdef MSG_NOSIGNAL
        ssize_t n = send(d->sock_fd, buf + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = send(d->sock_fd, buf + sent, len - sent, 0);
#endif
        if (n > 0) {
            sent += (size_t)n;
        } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        } else {
            return n == 0 ? AVERROR_EOF : AVERROR(errno);
        }
    }
    return 0;
}

static int rx_ensure(Decoder *d, size_t need) {
    if (d->rx_len - d->rx_pos >= need) return 0;
    if (d->rx_pos > 0) {
        size_t rem = d->rx_len - d->rx_pos;
        if (rem > 0) memmove(d->rx_buf, d->rx_buf + d->rx_pos, rem);
        d->rx_len = rem;
        d->rx_pos = 0;
    }
    if (need > d->rx_cap) {
        size_t ncap = d->rx_cap ? d->rx_cap * 2 : 65536;
        while (ncap < need) ncap *= 2;
        if (ncap > 8u * 1024u * 1024u) return AVERROR(ENOMEM);
        uint8_t *nb = realloc(d->rx_buf, ncap);
        if (!nb) return AVERROR(ENOMEM);
        d->rx_buf = nb;
        d->rx_cap = ncap;
    }
    while (d->rx_len - d->rx_pos < need) {
        int pr = poll_fd_until(d, d->sock_fd, POLLIN);
        if (pr < 0) return pr;
        ssize_t n = recv(d->sock_fd, d->rx_buf + d->rx_len, d->rx_cap - d->rx_len, 0);
        if (n > 0) {
            d->rx_len += (size_t)n;
        } else if (n == 0) {
            return AVERROR_EOF;
        } else if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
        } else {
            return AVERROR(errno);
        }
    }
    return 0;
}

static int rtsp_roundtrip(
    Decoder *d, uint32_t method_id, const char *uri,
    const char *transport, const uint8_t *body, size_t body_len,
    uint8_t *resp_body, size_t resp_body_cap, size_t *resp_body_len,
    char *content_base, size_t content_base_cap, uint64_t *out_status)
{
    uint8_t req[4096];
    d->rtsp_cseq += 1;
    int64_t rlen = bloodstream_rtsp_build_request(
        method_id,
        (const uint8_t *)uri, strlen(uri),
        d->rtsp_cseq,
        (const uint8_t *)d->rtsp_session, strlen(d->rtsp_session),
        (const uint8_t *)(transport ? transport : ""), transport ? strlen(transport) : 0,
        (const uint8_t *)d->rtsp_auth_b64, strlen(d->rtsp_auth_b64),
        body ? body : (const uint8_t *)"", body_len,
        req, sizeof req);
    if (rlen <= 0) return AVERROR(EINVAL);
    int rc = tcp_send_all(d, req, (size_t)rlen);
    if (rc < 0) return rc;

    /* Read until full RTSP response headers + Content-Length body arrive */
    for (;;) {
        /* Skip any interleaved '$' frames that may arrive before an RTSP response */
        while (d->rx_len > d->rx_pos && d->rx_buf[d->rx_pos] == '$') {
            rc = rx_ensure(d, 4);
            if (rc < 0) return rc;
            uint16_t flen = (uint16_t)(((uint16_t)d->rx_buf[d->rx_pos + 2] << 8) |
                                       (uint16_t)d->rx_buf[d->rx_pos + 3]);
            rc = rx_ensure(d, 4u + (size_t)flen);
            if (rc < 0) return rc;
            d->rx_pos += 4u + (size_t)flen;
        }
        if (d->rx_len == d->rx_pos) {
            rc = rx_ensure(d, 1);
            if (rc < 0) return rc;
            continue;
        }
        uint8_t sess[256];
        uint8_t cbase[512];
        uint64_t meta[6] = {0, 0, 0, 0, 0, 0};
        int32_t pr = bloodstream_rtsp_parse_response(
            d->rx_buf + d->rx_pos, d->rx_len - d->rx_pos,
            sess, sizeof sess - 1,
            cbase, sizeof cbase - 1,
            meta, 6);
        if (pr < 0) return AVERROR_INVALIDDATA;
        if (pr == 0) {
            rc = rx_ensure(d, (d->rx_len - d->rx_pos) + 1);
            if (rc < 0) return rc;
            continue;
        }
        size_t hdr_len = (size_t)meta[1];
        size_t clen = (size_t)meta[2];
        if (clen > 1024u * 1024u) return AVERROR_INVALIDDATA;
        rc = rx_ensure(d, hdr_len + clen);
        if (rc < 0) return rc;
        if (meta[3] > 0 && meta[3] < sizeof d->rtsp_session) {
            memcpy(d->rtsp_session, sess, (size_t)meta[3]);
            d->rtsp_session[meta[3]] = '\0';
        }
        if (content_base && meta[4] > 0 && meta[4] < content_base_cap) {
            memcpy(content_base, cbase, (size_t)meta[4]);
            content_base[meta[4]] = '\0';
        }
        if (method_id == BS_RTSP_SETUP) {
            d->rtp_channel = (uint32_t)meta[5];
        }
        if (resp_body && resp_body_len) {
            size_t copy_n = clen < resp_body_cap ? clen : resp_body_cap;
            if (copy_n > 0) memcpy(resp_body, d->rx_buf + d->rx_pos + hdr_len, copy_n);
            *resp_body_len = copy_n;
        }
        d->rx_pos += hdr_len + clen;
        if (out_status) *out_status = meta[0];
        return meta[0] == 200 ? 0 : AVERROR(EACCES);
    }
}

static void resolve_track_uri(const char *base_url, const char *content_base,
                              const char *control, char *out, size_t out_cap)
{
    if (!control || !control[0] || strcmp(control, "*") == 0) {
        snprintf(out, out_cap, "%s", (content_base && content_base[0]) ? content_base : base_url);
        return;
    }
    if (strncmp(control, "rtsp://", 7) == 0) {
        snprintf(out, out_cap, "%s", control);
        return;
    }
    const char *base = (content_base && content_base[0]) ? content_base : base_url;
    size_t blen = strlen(base);
    if (control[0] == '/') {
        /* Root-relative: attach after scheme://host[:port] */
        const char *after_scheme = strstr(base, "://");
        const char *slash = after_scheme ? strchr(after_scheme + 3, '/') : NULL;
        size_t prefix = slash ? (size_t)(slash - base) : blen;
        snprintf(out, out_cap, "%.*s%s", (int)prefix, base, control);
    } else if (blen > 0 && base[blen - 1] == '/') {
        snprintf(out, out_cap, "%s%s", base, control);
    } else {
        snprintf(out, out_cap, "%s/%s", base, control);
    }
}

static int rtsp_read_next_au(Decoder *d, size_t *out_len, int64_t *out_pts_us) {
    for (;;) {
        if (atomic_load(&d->cancelled)) return AVERROR_EXIT;
        if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return AVERROR_EOF;
        int rc = rx_ensure(d, 1);
        if (rc < 0) return rc;
        uint8_t first = d->rx_buf[d->rx_pos];
        if (first == '$') {
            rc = rx_ensure(d, 4);
            if (rc < 0) return rc;
            uint8_t ch = d->rx_buf[d->rx_pos + 1];
            uint16_t flen = (uint16_t)(((uint16_t)d->rx_buf[d->rx_pos + 2] << 8) |
                                       (uint16_t)d->rx_buf[d->rx_pos + 3]);
            rc = rx_ensure(d, 4u + (size_t)flen);
            if (rc < 0) return rc;
            const uint8_t *payload = d->rx_buf + d->rx_pos + 4;
            d->rx_pos += 4u + (size_t)flen;
            if ((uint32_t)ch != d->rtp_channel) continue;
            int32_t dr = bloodstream_rtp_h264_depacketize(
                payload, (size_t)flen, d->rtp_pt,
                d->au_buf, d->au_cap, d->rtp_state, 8);
            if (dr == 1) {
                *out_len = (size_t)d->rtp_state[6];
                uint64_t ticks = d->rtp_state[7];
                uint64_t clk = d->rtp_clock_rate ? d->rtp_clock_rate : 90000u;
                uint64_t q = ticks / clk;
                uint64_t r = ticks % clk;
                *out_pts_us = (int64_t)(q * 1000000u + (r * 1000000u) / clk);
                return 0;
            }
            /* dr == 0 (more fragments) or negative (malformed RTP packet skipped) */
            continue;
        }
        /* Handle interleaved server RTSP keepalive / response text cleanly */
        if (first == 'R' || first == 'A' || first == 'G' || first == 'O' || first == 'S') {
            uint8_t sess[64];
            uint8_t cbase[64];
            uint64_t meta[6] = {0, 0, 0, 0, 0, 0};
            int32_t pr = bloodstream_rtsp_parse_response(
                d->rx_buf + d->rx_pos, d->rx_len - d->rx_pos,
                sess, sizeof sess, cbase, sizeof cbase, meta, 6);
            if (pr == 1) {
                size_t skip = (size_t)meta[1] + (size_t)meta[2];
                rc = rx_ensure(d, skip);
                if (rc < 0) return rc;
                d->rx_pos += skip;
                continue;
            }
            if (pr == 0) {
                rc = rx_ensure(d, (d->rx_len - d->rx_pos) + 1);
                if (rc < 0) return rc;
                continue;
            }
        }
        /* Resync byte-by-byte to next '$' marker */
        d->rx_pos += 1;
    }
}

static int decode_one_frame_internal(Decoder *d, AVFrame *frame) {
    for (;;) {
        if (atomic_load(&d->cancelled)) return -1;
        if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
        int rc = avcodec_receive_frame(d->codec, frame);
        if (rc == 0) return 1;
        if (rc == AVERROR_EOF) return 0;
        if (rc != AVERROR(EAGAIN)) {
            if (atomic_load(&d->cancelled)) return -1;
            if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
            return report("receive frame", rc);
        }

        if (d->kind == SRC_MP4 || d->kind == SRC_ANNEXB) {
            int sent = 0;
            while (d->sample_index < d->sample_count) {
                size_t idx = d->sample_index++;
                uint32_t fl = d->sample_flags[idx];
                if (fl & BS_SAMPLE_AUDIO) {
                    if (d->sample_pts_us) {
                        atomic_store_explicit(&d->audio_pts_us, d->sample_pts_us[idx], memory_order_release);
                    }
                    continue;
                }
                uint64_t off = d->sample_offsets[idx];
                uint32_t sz = d->sample_sizes[idx];
                if (off > d->file_size || sz > d->file_size - off) {
                    return report("sample bounds", AVERROR_INVALIDDATA);
                }
                av_packet_unref(d->packet);
                rc = av_new_packet(d->packet, (int)sz);
                if (rc < 0) return report("alloc packet", rc);
                memcpy(d->packet->data, d->file_data + off, (size_t)sz);
                if (d->sample_pts_us) {
                    d->packet->pts = d->sample_pts_us[idx];
                    d->packet->dts = d->sample_dts_us[idx];
                } else {
                    d->packet->pts = (int64_t)idx * 33333;
                    d->packet->dts = (int64_t)idx * 33333;
                }
                if (fl & BS_SAMPLE_KEYFRAME) d->packet->flags |= AV_PKT_FLAG_KEY;
                rc = avcodec_send_packet(d->codec, d->packet);
                av_packet_unref(d->packet);
                sent = 1;
                break;
            }
            if (!sent) {
                if (!d->eof_sent) {
                    d->eof_sent = 1;
                    rc = avcodec_send_packet(d->codec, NULL);
                } else {
                    return 0;
                }
            }
            if (rc < 0) {
                if (atomic_load(&d->cancelled)) return -1;
                if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
                return report("send packet", rc);
            }
        } else if (d->kind == SRC_RTSP) {
            if (is_interrupted(d)) {
                if (atomic_load(&d->cancelled)) return -1;
                if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
                report("read timeout", AVERROR(ETIMEDOUT));
                return -2;
            }
            size_t au_len = 0;
            int64_t au_pts_us = AV_NOPTS_VALUE;
            rc = rtsp_read_next_au(d, &au_len, &au_pts_us);
            if (rc < 0) {
                if (atomic_load(&d->cancelled)) return -1;
                if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
                report("read rtsp", rc);
                return -2;
            }
            av_packet_unref(d->packet);
            rc = av_new_packet(d->packet, (int)au_len);
            if (rc < 0) return report("alloc packet", rc);
            memcpy(d->packet->data, d->au_buf, au_len);
            d->packet->pts = au_pts_us;
            d->packet->dts = au_pts_us;
            rc = avcodec_send_packet(d->codec, d->packet);
            av_packet_unref(d->packet);
            if (rc < 0 && rc != AVERROR_INVALIDDATA) {
                if (atomic_load(&d->cancelled)) return -1;
                if (atomic_load_explicit(&g_sig_interrupted, memory_order_relaxed)) return 0;
                return report("send packet", rc);
            }
        } else {
            return 0;
        }
    }
}

void bloodstream_close(Decoder *d) {
    if (!d) return;
    if (d->kind == SRC_RTSP && d->sock_fd >= 0) {
        if (d->rtsp_session[0]) {
            uint8_t req[1024];
            d->rtsp_cseq += 1;
            int64_t rlen = bloodstream_rtsp_build_request(
                BS_RTSP_TEARDOWN,
                (const uint8_t *)d->rtsp_url, strlen(d->rtsp_url),
                d->rtsp_cseq,
                (const uint8_t *)d->rtsp_session, strlen(d->rtsp_session),
                (const uint8_t *)"", 0,
                (const uint8_t *)d->rtsp_auth_b64, strlen(d->rtsp_auth_b64),
                (const uint8_t *)"", 0,
                req, sizeof req);
            if (rlen > 0) {
                d->deadline = av_gettime_relative() + 1000000;
                (void)tcp_send_all(d, req, (size_t)rlen);
            }
        }
        close(d->sock_fd);
        d->sock_fd = -1;
    }
    cuda_filter_free(d->filter);
    av_packet_free(&d->packet);
    av_frame_free(&d->gray);
    av_frame_free(&d->download);
    av_frame_free(&d->primed);
    for (int i = 0; i < 3; ++i) av_frame_free(&d->frames[i]);
    avcodec_free_context(&d->codec);
    if (d->file_data && d->file_size > 0) {
        munmap((void *)(uintptr_t)d->file_data, d->file_size);
    }
    free(d->sample_offsets);
    free(d->sample_sizes);
    free(d->sample_flags);
    free(d->sample_pts_us);
    free(d->sample_dts_us);
    free(d->rx_buf);
    free(d->au_buf);
    av_free(d);
}

static enum AVCodecID map_codec_id(uint32_t cid) {
    switch (cid) {
    case BS_CODEC_H264:  return AV_CODEC_ID_H264;
    case BS_CODEC_HEVC:  return AV_CODEC_ID_HEVC;
    case BS_CODEC_MPEG4: return AV_CODEC_ID_MPEG4;
    case BS_CODEC_MJPEG: return AV_CODEC_ID_MJPEG;
    default:             return AV_CODEC_ID_NONE;
    }
}

static int open_avcodec(Decoder *d, enum AVCodecID cid, const uint8_t *extradata,
                        size_t extra_len, int width, int height, int live, uint32_t cuda,
                        const char **codec_name_out)
{
    const AVCodec *codec = avcodec_find_decoder(cid);
    if (!codec) return AVERROR_DECODER_NOT_FOUND;
    d->codec = avcodec_alloc_context3(codec);
    if (!d->codec) return AVERROR(ENOMEM);
    if (extradata && extra_len > 0) {
        d->codec->extradata = av_mallocz(extra_len + AV_INPUT_BUFFER_PADDING_SIZE);
        if (!d->codec->extradata) return AVERROR(ENOMEM);
        memcpy(d->codec->extradata, extradata, extra_len);
        d->codec->extradata_size = (int)extra_len;
    }
    if (width > 0 && height > 0) {
        d->codec->width = width;
        d->codec->height = height;
    }
    d->time_base = (AVRational){1, 1000000};
    d->codec->pkt_timebase = d->time_base;
    d->codec->thread_count = 0;
    if (live) d->codec->thread_type = FF_THREAD_SLICE;
    if (cuda) {
        int rc = enable_cuda(d->codec, codec);
        if (rc < 0) return rc;
    }
    int rc = avcodec_open2(d->codec, codec, NULL);
    if (rc < 0) return rc;
    if (codec_name_out) *codec_name_out = codec->name;
    return 0;
}

Decoder *bloodstream_open(const uint8_t *source, size_t len, uint32_t cuda) {
    if (!source || !len || len >= 1024 || memchr(source, 0, len)) {
        report("input", AVERROR(EINVAL));
        return NULL;
    }
    av_log_set_level(AV_LOG_QUIET);
    Decoder *d = av_mallocz(sizeof *d);
    if (!d) return NULL;
    d->sock_fd = -1;
    atomic_init(&d->cancelled, 0);
    atomic_init(&d->audio_pts_us, AV_NOPTS_VALUE);

    int rc = AVERROR(ENOMEM);
    const char *stage = "allocate decoder";
    const char *codec_name = "unknown";

    for (int i = 0; i < 3; ++i) {
        d->frames[i] = av_frame_alloc();
        if (!d->frames[i]) goto fail;
    }
    d->primed = av_frame_alloc();
    d->packet = av_packet_alloc();
    if (!d->primed || !d->packet) goto fail;

    char url[1024];
    memcpy(url, source, len);
    url[len] = '\0';

    if (strncmp(url, "rtsp://", 7) == 0) {
        /* --- Pure-Blood RTSP/TCP Client --- */
        d->kind = SRC_RTSP;
        memcpy(d->rtsp_url, url, len + 1);
        d->deadline = av_gettime_relative() + 15000000;
        d->au_cap = 2u * 1024u * 1024u;
        d->au_buf = malloc(d->au_cap);
        if (!d->au_buf) goto fail;

        uint8_t host[256];
        uint8_t path[512];
        uint8_t auth[512];
        uint64_t umeta[4] = {0, 0, 0, 0};
        stage = "parse rtsp url";
        if (bloodstream_rtsp_parse_url(
                (const uint8_t *)url, len,
                host, sizeof host - 1,
                path, sizeof path - 1,
                auth, sizeof auth - 1,
                umeta, 4) < 0) {
            rc = AVERROR(EINVAL);
            goto fail;
        }
        host[umeta[1]] = '\0';
        auth[umeta[3]] = '\0';
        memcpy(d->rtsp_auth_b64, auth, (size_t)umeta[3] + 1);

        stage = "connect rtsp";
        rc = tcp_connect_nb(d, (const char *)host, (uint32_t)umeta[0]);
        if (rc < 0) goto fail;

        stage = "rtsp options";
        rc = rtsp_roundtrip(d, BS_RTSP_OPTIONS, url, NULL, NULL, 0, NULL, 0, NULL, NULL, 0, NULL);
        if (rc < 0) goto fail;

        uint8_t sdp[16384];
        size_t sdp_len = 0;
        char cbase[512];
        cbase[0] = '\0';
        stage = "rtsp describe";
        rc = rtsp_roundtrip(d, BS_RTSP_DESCRIBE, url, NULL, NULL, 0,
                            sdp, sizeof sdp, &sdp_len, cbase, sizeof cbase, NULL);
        if (rc < 0) goto fail;

        uint8_t ctrl[512];
        uint8_t extra[4096];
        uint64_t smeta[5] = {0, 0, 0, 0, 0};
        stage = "parse sdp";
        if (bloodstream_sdp_parse_video(sdp, sdp_len, ctrl, sizeof ctrl - 1,
                                        extra, sizeof extra, smeta, 5) < 0) {
            rc = AVERROR_STREAM_NOT_FOUND;
            goto fail;
        }
        ctrl[smeta[3]] = '\0';
        d->rtp_pt = (uint32_t)smeta[1];
        d->rtp_clock_rate = smeta[2] ? (uint32_t)smeta[2] : 90000u;

        char track_uri[1024];
        resolve_track_uri(url, cbase, (const char *)ctrl, track_uri, sizeof track_uri);

        stage = "rtsp setup";
        rc = rtsp_roundtrip(d, BS_RTSP_SETUP, track_uri,
                            "RTP/AVP/TCP;unicast;interleaved=0-1",
                            NULL, 0, NULL, 0, NULL, NULL, 0, NULL);
        if (rc < 0) goto fail;

        stage = "rtsp play";
        rc = rtsp_roundtrip(d, BS_RTSP_PLAY, url, NULL, NULL, 0, NULL, 0, NULL, NULL, 0, NULL);
        if (rc < 0) goto fail;

        stage = "open decoder";
        rc = open_avcodec(d, map_codec_id((uint32_t)smeta[0]),
                          extra, (size_t)smeta[4], 0, 0, 1, cuda, &codec_name);
        if (rc < 0) goto fail;

        /* Prime first frame so width & height are immediately known on open() */
        stage = "prime rtsp frame";
        int dr = decode_one_frame_internal(d, d->primed);
        if (dr != 1) {
            rc = AVERROR(ETIMEDOUT);
            goto fail;
        }
        d->has_primed = 1;
        d->width = d->primed->width;
        d->height = d->primed->height;
    } else {
        /* --- Pure-Blood Local File Demuxer (MP4 / Annex-B / BMP / PGM / PPM) --- */
        stage = "open input";
        int fd = open(url, O_RDONLY);
        if (fd < 0) {
            rc = AVERROR(errno);
            goto fail;
        }
        struct stat st;
        if (fstat(fd, &st) < 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            close(fd);
            rc = AVERROR(EINVAL);
            goto fail;
        }
        size_t fsz = (size_t)st.st_size;
        void *mapped = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) {
            rc = AVERROR(errno);
            goto fail;
        }
        d->file_data = (const uint8_t *)mapped;
        d->file_size = fsz;

        stage = "probe input";
        uint32_t probe = bloodstream_demux_probe(d->file_data, d->file_size);
        if (probe == BS_DEMUX_PROBE_MP4) {
            d->kind = SRC_MP4;
            uint64_t meta[8] = {0};
            uint8_t extra[8192];
            stage = "parse mp4";
            if (bloodstream_mp4_parse_meta(d->file_data, d->file_size, meta, 8,
                                           extra, sizeof extra) < 0) {
                rc = AVERROR_INVALIDDATA;
                goto fail;
            }
            size_t total = (size_t)meta[5];
            if (total == 0 || total > 50000000u) {
                rc = AVERROR_INVALIDDATA;
                goto fail;
            }
            d->sample_offsets = malloc(total * sizeof(uint64_t));
            d->sample_sizes   = malloc(total * sizeof(uint32_t));
            d->sample_flags   = malloc(total * sizeof(uint32_t));
            d->sample_pts_us  = malloc(total * sizeof(int64_t));
            d->sample_dts_us  = malloc(total * sizeof(int64_t));
            if (!d->sample_offsets || !d->sample_sizes || !d->sample_flags ||
                !d->sample_pts_us || !d->sample_dts_us) {
                rc = AVERROR(ENOMEM);
                goto fail;
            }
            int64_t parsed = bloodstream_mp4_parse_samples(
                d->file_data, d->file_size,
                d->sample_offsets, total,
                d->sample_sizes, total,
                d->sample_flags, total,
                d->sample_pts_us, total,
                d->sample_dts_us, total);
            if (parsed <= 0) {
                rc = AVERROR_INVALIDDATA;
                goto fail;
            }
            d->sample_count = (size_t)parsed;
            stage = "open decoder";
            rc = open_avcodec(d, map_codec_id((uint32_t)meta[0]),
                              extra, (size_t)meta[4],
                              (int)meta[1], (int)meta[2], 0, cuda, &codec_name);
            if (rc < 0) goto fail;
            d->width = (int)meta[1];
            d->height = (int)meta[2];
        } else if (probe == BS_DEMUX_PROBE_ANNEXB) {
            d->kind = SRC_ANNEXB;
            uint32_t is_hevc = (len >= 5 && (strcmp(url + len - 5, ".hevc") == 0 ||
                                             strcmp(url + len - 4, ".265") == 0)) ? 1u : 0u;
            stage = "parse annexb";
            int64_t n_aus = bloodstream_annexb_count_aus(d->file_data, d->file_size, is_hevc);
            if (n_aus <= 0 || n_aus > 50000000) {
                rc = AVERROR_INVALIDDATA;
                goto fail;
            }
            d->sample_offsets = malloc((size_t)n_aus * sizeof(uint64_t));
            d->sample_sizes   = malloc((size_t)n_aus * sizeof(uint32_t));
            d->sample_flags   = malloc((size_t)n_aus * sizeof(uint32_t));
            if (!d->sample_offsets || !d->sample_sizes || !d->sample_flags) {
                rc = AVERROR(ENOMEM);
                goto fail;
            }
            int64_t parsed = bloodstream_annexb_parse_aus(
                d->file_data, d->file_size, is_hevc,
                d->sample_offsets, (size_t)n_aus,
                d->sample_sizes, (size_t)n_aus,
                d->sample_flags, (size_t)n_aus);
            if (parsed <= 0) {
                rc = AVERROR_INVALIDDATA;
                goto fail;
            }
            d->sample_count = (size_t)parsed;
            stage = "open decoder";
            rc = open_avcodec(d, is_hevc ? AV_CODEC_ID_HEVC : AV_CODEC_ID_H264,
                              NULL, 0, 0, 0, 0, cuda, &codec_name);
            if (rc < 0) goto fail;
            stage = "prime annexb frame";
            int dr = decode_one_frame_internal(d, d->primed);
            if (dr != 1) {
                rc = AVERROR_INVALIDDATA;
                goto fail;
            }
            d->has_primed = 1;
            d->width = d->primed->width;
            d->height = d->primed->height;
        } else if (probe == BS_DEMUX_PROBE_BMP || probe == BS_DEMUX_PROBE_PGM ||
                   probe == BS_DEMUX_PROBE_PPM) {
            if (cuda) {
                stage = "initialize CUDA decoder";
                rc = AVERROR(ENOSYS);
                goto fail;
            }
            d->kind = SRC_RAW_IMAGE;
            uint64_t meta[4] = {0};
            stage = "parse image";
            if (bloodstream_raw_image_parse_meta(d->file_data, d->file_size, meta, 4) < 0) {
                rc = AVERROR_INVALIDDATA;
                goto fail;
            }
            int w = (int)meta[1];
            int h = (int)meta[2];
            if (w <= 0 || h <= 0 || (int64_t)w * h > 8192LL * 8192) {
                rc = AVERROR(EINVAL);
                goto fail;
            }
            enum AVPixelFormat pfmt = AV_PIX_FMT_GRAY8;
            size_t bpp = 1;
            if (meta[0] == BS_CODEC_RAW_BGR24) { pfmt = AV_PIX_FMT_BGR24; bpp = 3; codec_name = "bmp"; }
            else if (meta[0] == BS_CODEC_RAW_RGB24) { pfmt = AV_PIX_FMT_RGB24; bpp = 3; codec_name = "ppm"; }
            else { pfmt = AV_PIX_FMT_GRAY8; bpp = 1; codec_name = "pgm"; }

            d->primed->format = pfmt;
            d->primed->width = w;
            d->primed->height = h;
            d->primed->pts = 0;
            d->primed->best_effort_timestamp = 0;
            rc = av_frame_get_buffer(d->primed, 1);
            if (rc < 0) goto fail;
            /* Decode tightly into temp buffer then copy respecting linesize */
            size_t tight = (size_t)w * (size_t)h * bpp;
            uint8_t *tmp = malloc(tight);
            if (!tmp) { rc = AVERROR(ENOMEM); goto fail; }
            int32_t dr = bloodstream_raw_image_decode(d->file_data, d->file_size, tmp, tight);
            if (dr < 0) { free(tmp); rc = AVERROR_INVALIDDATA; goto fail; }
            size_t rb = (size_t)w * bpp;
            for (int y = 0; y < h; ++y) {
                memcpy(d->primed->data[0] + (ptrdiff_t)y * d->primed->linesize[0],
                       tmp + (size_t)y * rb, rb);
            }
            free(tmp);
            d->has_primed = 1;
            d->time_base = (AVRational){1, 1000000};
            d->width = w;
            d->height = h;
        } else {
            rc = AVERROR_INVALIDDATA;
            goto fail;
        }
    }

    if (d->width <= 0 || d->height <= 0 ||
        (int64_t)d->width * d->height > 8192LL * 8192) {
        stage = "unsupported dimensions";
        rc = AVERROR(EINVAL);
        goto fail;
    }
    printf("codec=%s width=%d height=%d decoder=%s\n", codec_name, d->width, d->height,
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
    if (pts == AV_NOPTS_VALUE) pts = d->frames[slot]->pts;
    if (pts == AV_NOPTS_VALUE) return pts;
    return av_rescale_q(pts, d->time_base, AV_TIME_BASE_Q);
}

int64_t bloodstream_audio_pts(Decoder *d) {
    return atomic_load_explicit(&d->audio_pts_us, memory_order_acquire);
}

/* Pure-Blood SIMD replacement for libswscale Gray8 conversion */
static AVFrame *gray_plane(Decoder *d, AVFrame *f) {
    uint32_t packed_fmt = 0;
    size_t bpp = 0;
    switch (f->format) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P:
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVJ422P:
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_YUVJ444P:
    case AV_PIX_FMT_NV12:
    case AV_PIX_FMT_GRAY8:
        return f;
    case AV_PIX_FMT_RGB24: packed_fmt = BS_PACKED_RGB24; bpp = 3; break;
    case AV_PIX_FMT_BGR24: packed_fmt = BS_PACKED_BGR24; bpp = 3; break;
    case AV_PIX_FMT_RGBA:  packed_fmt = BS_PACKED_RGBA;  bpp = 4; break;
    case AV_PIX_FMT_BGRA:  packed_fmt = BS_PACKED_BGRA;  bpp = 4; break;
    default:
        return NULL;
    }
    if (!d->gray) {
        d->gray = av_frame_alloc();
        if (!d->gray) return NULL;
        d->gray->format = AV_PIX_FMT_GRAY8;
        d->gray->width = d->width;
        d->gray->height = d->height;
        if (av_frame_get_buffer(d->gray, 32) < 0) return NULL;
    }
    ptrdiff_t s_stride = f->linesize[0];
    size_t d_stride = (size_t)d->gray->linesize[0];
    size_t d_span = (size_t)(f->height - 1) * d_stride + (size_t)f->width;
    if (s_stride < 0) {
        size_t rb = (size_t)f->width * bpp;
        for (int y = 0; y < f->height; ++y) {
            bloodstream_simd_packed_to_gray8(
                f->data[0] + (ptrdiff_t)y * s_stride, rb, (uint64_t)rb,
                (uint64_t)f->width, 1u, packed_fmt,
                d->gray->data[0] + (size_t)y * d_stride, (size_t)f->width, (uint64_t)f->width);
        }
    } else {
        size_t s_span = (size_t)(f->height - 1) * (size_t)s_stride + (size_t)f->width * bpp;
        bloodstream_simd_packed_to_gray8(
            f->data[0], s_span, (uint64_t)s_stride,
            (uint64_t)f->width, (uint64_t)f->height, packed_fmt,
            d->gray->data[0], d_span, (uint64_t)d_stride);
    }
    return d->gray;
}

int32_t bloodstream_device_filter(Decoder *d, uint32_t slot) {
    if (slot >= 3) return -1;
    return cuda_filter_run(&d->filter, d->frames[slot]);
}

int32_t bloodstream_snapshot(Decoder *d, uint8_t *dst, size_t size) {
    return cuda_filter_snapshot(d->filter, dst, size);
}

typedef void (*Filter)(const uint8_t *, size_t, uint64_t, uint64_t, uint64_t, uint64_t, uint8_t *, size_t);

int32_t bloodstream_render(Decoder *d, uint32_t slot, Filter filter, uint64_t param, uint8_t *dst, size_t length) {
    if (slot >= 3 || !dst || length != (size_t)d->width * (size_t)d->height)
        return report("invalid render target", AVERROR(EINVAL));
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

/* Pure-Blood AVX2 SIMD replacement for libswscale RGB24 conversion (zero allocs) */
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

    uint64_t w = (uint64_t)d->width;
    uint64_t h = (uint64_t)d->height;
    uint32_t full_range = (source->color_range == AVCOL_RANGE_JPEG ||
                           source->format == AV_PIX_FMT_YUVJ420P ||
                           source->format == AV_PIX_FMT_YUVJ422P ||
                           source->format == AV_PIX_FMT_YUVJ444P) ? 1u : 0u;

    switch (source->format) {
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUVJ420P: {
        uint64_t ys = (uint64_t)source->linesize[0];
        uint64_t us = (uint64_t)source->linesize[1];
        uint64_t vs = (uint64_t)source->linesize[2];
        uint64_t ch = (h + 1) / 2;
        uint64_t cw = (w + 1) / 2;
        size_t y_len = (size_t)((h - 1) * ys + w);
        size_t u_len = (size_t)((ch - 1) * us + cw);
        size_t v_len = (size_t)((ch - 1) * vs + cw);
        bloodstream_simd_yuv420p_to_rgb24(
            source->data[0], y_len, ys,
            source->data[1], u_len, us,
            source->data[2], v_len, vs,
            w, h, full_range, dst, length);
        return 0;
    }
    case AV_PIX_FMT_NV12: {
        uint64_t ys = (uint64_t)source->linesize[0];
        uint64_t uvs = (uint64_t)source->linesize[1];
        uint64_t ch = (h + 1) / 2;
        uint64_t cw2 = ((w + 1) / 2) * 2;
        size_t y_len = (size_t)((h - 1) * ys + w);
        size_t uv_len = (size_t)((ch - 1) * uvs + cw2);
        bloodstream_simd_nv12_to_rgb24(
            source->data[0], y_len, ys,
            source->data[1], uv_len, uvs,
            w, h, full_range, dst, length);
        return 0;
    }
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVJ422P: {
        uint64_t ys = (uint64_t)source->linesize[0];
        uint64_t us = (uint64_t)source->linesize[1];
        uint64_t vs = (uint64_t)source->linesize[2];
        uint64_t cw = (w + 1) / 2;
        size_t y_len = (size_t)((h - 1) * ys + w);
        size_t u_len = (size_t)((h - 1) * us + cw);
        size_t v_len = (size_t)((h - 1) * vs + cw);
        bloodstream_simd_yuv422p_to_rgb24(
            source->data[0], y_len, ys,
            source->data[1], u_len, us,
            source->data[2], v_len, vs,
            w, h, full_range, dst, length);
        return 0;
    }
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_YUVJ444P: {
        uint64_t ys = (uint64_t)source->linesize[0];
        uint64_t us = (uint64_t)source->linesize[1];
        uint64_t vs = (uint64_t)source->linesize[2];
        size_t y_len = (size_t)((h - 1) * ys + w);
        size_t u_len = (size_t)((h - 1) * us + w);
        size_t v_len = (size_t)((h - 1) * vs + w);
        bloodstream_simd_yuv444p_to_rgb24(
            source->data[0], y_len, ys,
            source->data[1], u_len, us,
            source->data[2], v_len, vs,
            w, h, full_range, dst, length);
        return 0;
    }
    case AV_PIX_FMT_RGB24:
    case AV_PIX_FMT_BGR24:
    case AV_PIX_FMT_RGBA:
    case AV_PIX_FMT_BGRA:
    case AV_PIX_FMT_GRAY8: {
        uint32_t fmt_code = BS_PACKED_RGB24;
        size_t bpp = 3;
        if (source->format == AV_PIX_FMT_BGR24) { fmt_code = BS_PACKED_BGR24; bpp = 3; }
        else if (source->format == AV_PIX_FMT_RGBA) { fmt_code = BS_PACKED_RGBA; bpp = 4; }
        else if (source->format == AV_PIX_FMT_BGRA) { fmt_code = BS_PACKED_BGRA; bpp = 4; }
        else if (source->format == AV_PIX_FMT_GRAY8) { fmt_code = BS_PACKED_GRAY8; bpp = 1; }
        ptrdiff_t s_stride = source->linesize[0];
        if (s_stride < 0) {
            size_t rb = (size_t)w * bpp;
            for (int y = 0; y < d->height; ++y) {
                bloodstream_simd_packed_to_rgb24(
                    source->data[0] + (ptrdiff_t)y * s_stride, rb, (uint64_t)rb,
                    w, 1u, fmt_code, dst + (size_t)y * row_bytes, row_bytes);
            }
        } else {
            size_t s_span = (size_t)(h - 1) * (size_t)s_stride + (size_t)w * bpp;
            bloodstream_simd_packed_to_rgb24(
                source->data[0], s_span, (uint64_t)s_stride,
                w, h, fmt_code, dst, length);
        }
        return 0;
    }
    default:
        return report("unsupported rgb24 pixel format", AVERROR(ENOSYS));
    }
}

int32_t bloodstream_next(Decoder *d, uint32_t slot) {
    if (slot >= 3) return report("invalid slot", AVERROR(EINVAL));
    AVFrame *frame = d->frames[slot];
    d->deadline = av_gettime_relative() + 10000000;

    if (d->has_primed) {
        d->has_primed = 0;
        av_frame_unref(frame);
        av_frame_move_ref(frame, d->primed);
        if (d->codec && d->codec->hw_device_ctx && frame->format != AV_PIX_FMT_CUDA)
            return report("CUDA decoding unavailable", AVERROR(ENOSYS));
        if (frame->width != d->width || frame->height != d->height)
            return report("frame size changed", AVERROR(EINVAL));
        return 1;
    }
    if (d->kind == SRC_RAW_IMAGE) return 0;

    int rc = decode_one_frame_internal(d, frame);
    if (rc == 1) {
        if (d->codec->hw_device_ctx && frame->format != AV_PIX_FMT_CUDA)
            return report("CUDA decoding unavailable", AVERROR(ENOSYS));
        if (frame->width != d->width || frame->height != d->height)
            return report("frame size changed", AVERROR(EINVAL));
    }
    return rc;
}
