#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "blood_media.h"
#include "rtsp_sink.h"
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include <libavcodec/avcodec.h>
#include <libavutil/opt.h>
#include <libavutil/time.h>

struct RtspSink {
    AVCodecContext *codec;
    AVFrame *frame;
    AVPacket *packet;
    int width, height;
    int enc_w, enc_h;
    int fps;
    int is_mp4;
    int64_t first_pts_us;
    int64_t next_pts;
    int64_t last_pts;
    int header_written;
    int64_t deadline;

    /* Pure-Blood MP4 muxing state (mp4_mux.blood) */
    char mp4_path[1024];
    char tmp_path[1048];
    FILE *mdat_fp;
    uint8_t avcc[4096];
    size_t avcc_len;
    uint8_t *pkt_scratch;
    size_t pkt_scratch_cap;
    uint32_t *sample_sizes;
    int64_t *sample_pts;
    uint32_t *sample_flags;
    size_t sample_count;
    size_t sample_cap;
    uint64_t mdat_bytes;

    /* Pure-Blood RTSP/TCP publishing state (rtsp_proto.blood) */
    int sock_fd;
    char rtsp_url[1024];
    char rtsp_session[256];
    char rtsp_auth_b64[512];
    uint32_t rtsp_cseq;
    uint32_t rtp_channel;
    uint32_t rtp_seq;
    uint32_t rtp_ssrc;
    uint8_t *rtp_out;
    size_t rtp_out_cap;
    uint8_t sps_pps_annexb[4096];
    size_t sps_pps_annexb_len;
};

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

/* --- Nonblocking TCP helpers for Pure-Blood RTSP publishing --- */

static int poll_sink_fd(RtspSink *s, int fd, short events) {
    for (;;) {
        int64_t now = av_gettime_relative();
        if (now >= s->deadline) return AVERROR(ETIMEDOUT);
        int64_t rem_ms = (s->deadline - now) / 1000;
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

static int sink_tcp_connect(RtspSink *s, const char *host, uint32_t port) {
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
            int pr = poll_sink_fd(s, fd, POLLOUT);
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
    s->sock_fd = fd;
    return 0;
}

static int sink_send_all(RtspSink *s, const uint8_t *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int pr = poll_sink_fd(s, s->sock_fd, POLLOUT);
        if (pr < 0) return pr;
#ifdef MSG_NOSIGNAL
        ssize_t n = send(s->sock_fd, buf + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = send(s->sock_fd, buf + sent, len - sent, 0);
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

static int sink_rtsp_roundtrip(RtspSink *s, uint32_t method_id, const char *uri,
                               const char *transport, const uint8_t *body, size_t body_len)
{
    uint8_t req[8192];
    s->rtsp_cseq += 1;
    int64_t rlen = bloodstream_rtsp_build_request(
        method_id,
        (const uint8_t *)uri, strlen(uri),
        s->rtsp_cseq,
        (const uint8_t *)s->rtsp_session, strlen(s->rtsp_session),
        (const uint8_t *)(transport ? transport : ""), transport ? strlen(transport) : 0,
        (const uint8_t *)s->rtsp_auth_b64, strlen(s->rtsp_auth_b64),
        body ? body : (const uint8_t *)"", body_len,
        req, sizeof req);
    if (rlen <= 0) return AVERROR(EINVAL);
    int rc = sink_send_all(s, req, (size_t)rlen);
    if (rc < 0) return rc;

    uint8_t rx[8192];
    size_t rx_len = 0;
    for (;;) {
        if (rx_len >= sizeof rx) return AVERROR_INVALIDDATA;
        int pr = poll_sink_fd(s, s->sock_fd, POLLIN);
        if (pr < 0) return pr;
        ssize_t n = recv(s->sock_fd, rx + rx_len, sizeof rx - rx_len, 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return AVERROR(errno);
        }
        if (n == 0) return AVERROR_EOF;
        rx_len += (size_t)n;

        uint8_t sess[256];
        uint8_t cbase[256];
        uint64_t meta[6] = {0, 0, 0, 0, 0, 0};
        int32_t res = bloodstream_rtsp_parse_response(
            rx, rx_len, sess, sizeof sess - 1, cbase, sizeof cbase - 1, meta, 6);
        if (res < 0) return AVERROR_INVALIDDATA;
        if (res == 0) continue;
        if (meta[3] > 0 && meta[3] < sizeof s->rtsp_session) {
            memcpy(s->rtsp_session, sess, (size_t)meta[3]);
            s->rtsp_session[meta[3]] = '\0';
        }
        if (method_id == BS_RTSP_SETUP) {
            s->rtp_channel = (uint32_t)meta[5];
        }
        return meta[0] == 200 ? 0 : AVERROR(EACCES);
    }
}

/* Convert AVCC extradata into Annex-B SPS/PPS to prepend on live RTSP keyframes */
static void extract_annexb_sps_pps(const uint8_t *avcc, size_t avcc_len,
                                   uint8_t *out, size_t out_cap, size_t *out_len)
{
    *out_len = 0;
    if (avcc_len < 7 || avcc[0] != 1) return;
    size_t pos = 5;
    size_t w = 0;
    uint8_t n_sps = avcc[pos++] & 0x1Fu;
    for (uint8_t i = 0; i < n_sps && pos + 2 <= avcc_len; ++i) {
        uint16_t slen = (uint16_t)(((uint16_t)avcc[pos] << 8) | avcc[pos + 1]);
        pos += 2;
        if (pos + slen > avcc_len || w + 4u + slen > out_cap) return;
        out[w++] = 0; out[w++] = 0; out[w++] = 0; out[w++] = 1;
        memcpy(out + w, avcc + pos, slen);
        w += slen;
        pos += slen;
    }
    if (pos >= avcc_len) { *out_len = w; return; }
    uint8_t n_pps = avcc[pos++];
    for (uint8_t i = 0; i < n_pps && pos + 2 <= avcc_len; ++i) {
        uint16_t plen = (uint16_t)(((uint16_t)avcc[pos] << 8) | avcc[pos + 1]);
        pos += 2;
        if (pos + plen > avcc_len || w + 4u + plen > out_cap) return;
        out[w++] = 0; out[w++] = 0; out[w++] = 0; out[w++] = 1;
        memcpy(out + w, avcc + pos, plen);
        w += plen;
        pos += plen;
    }
    *out_len = w;
}

static int ensure_scratch(uint8_t **buf, size_t *cap, size_t need) {
    if (*cap >= need) return 0;
    size_t nc = *cap ? *cap * 2 : 65536;
    while (nc < need) nc *= 2;
    uint8_t *nb = realloc(*buf, nc);
    if (!nb) return AVERROR(ENOMEM);
    *buf = nb;
    *cap = nc;
    return 0;
}

static int mp4_record_packet(RtspSink *s, const AVPacket *pkt) {
    if (pkt->size <= 0) return 0;
    size_t need = (size_t)pkt->size + 64u;
    if (ensure_scratch(&s->pkt_scratch, &s->pkt_scratch_cap, need) < 0)
        return AVERROR(ENOMEM);

    int64_t avcc_n = bloodstream_h264_packet_to_avcc(
        pkt->data, (size_t)pkt->size, s->pkt_scratch, s->pkt_scratch_cap);
    if (avcc_n <= 0) return AVERROR_INVALIDDATA;

    if (fwrite(s->pkt_scratch, 1, (size_t)avcc_n, s->mdat_fp) != (size_t)avcc_n)
        return AVERROR(EIO);

    if (s->sample_count >= s->sample_cap) {
        size_t ncap = s->sample_cap ? s->sample_cap * 2 : 512;
        uint32_t *nsz = realloc(s->sample_sizes, ncap * sizeof(uint32_t));
        int64_t  *npt = realloc(s->sample_pts,   ncap * sizeof(int64_t));
        uint32_t *nfl = realloc(s->sample_flags, ncap * sizeof(uint32_t));
        if (!nsz || !npt || !nfl) {
            if (nsz) s->sample_sizes = nsz;
            if (npt) s->sample_pts = npt;
            if (nfl) s->sample_flags = nfl;
            return AVERROR(ENOMEM);
        }
        s->sample_sizes = nsz;
        s->sample_pts = npt;
        s->sample_flags = nfl;
        s->sample_cap = ncap;
    }
    s->sample_sizes[s->sample_count] = (uint32_t)avcc_n;
    s->sample_pts[s->sample_count] = pkt->pts;
    s->sample_flags[s->sample_count] = (pkt->flags & AV_PKT_FLAG_KEY) ? BS_SAMPLE_KEYFRAME : 0u;
    s->sample_count += 1;
    s->mdat_bytes += (uint64_t)avcc_n;
    return 0;
}

static int rtsp_send_packet(RtspSink *s, const AVPacket *pkt) {
    if (pkt->size <= 0) return 0;
    const uint8_t *au_ptr = pkt->data;
    size_t au_len = (size_t)pkt->size;

    /* Prepend Annex-B SPS/PPS on keyframes so late-joining RTSP readers decode cleanly */
    if ((pkt->flags & AV_PKT_FLAG_KEY) && s->sps_pps_annexb_len > 0) {
        /* Convert packet NALUs to Annex-B if needed, or send SPS/PPS in first RTP frame + packet */
        uint32_t seq_box[1] = { s->rtp_seq };
        size_t sp_cap = s->sps_pps_annexb_len * 2 + 256;
        if (ensure_scratch(&s->rtp_out, &s->rtp_out_cap, sp_cap) < 0) return AVERROR(ENOMEM);
        int64_t sp_n = bloodstream_rtp_h264_packetize_interleaved(
            s->sps_pps_annexb, s->sps_pps_annexb_len,
            s->rtp_channel, 96u, (uint32_t)pkt->pts, s->rtp_ssrc, 1400u,
            seq_box, 1, s->rtp_out, s->rtp_out_cap);
        if (sp_n > 0) {
            /* Clear M bit on the SPS/PPS prefix so the keyframe slice carries M=1 */
            if (sp_n >= 6) s->rtp_out[5] &= 0x7Fu;
            s->rtp_seq = seq_box[0];
            int rc = sink_send_all(s, s->rtp_out, (size_t)sp_n);
            if (rc < 0) return rc;
        }
    }

    size_t out_need = au_len + (au_len / 1300u + 8u) * 32u + 512u;
    if (ensure_scratch(&s->rtp_out, &s->rtp_out_cap, out_need) < 0)
        return AVERROR(ENOMEM);

    uint32_t seq_box[1] = { s->rtp_seq };
    int64_t n = bloodstream_rtp_h264_packetize_interleaved(
        au_ptr, au_len,
        s->rtp_channel, 96u, (uint32_t)pkt->pts, s->rtp_ssrc, 1400u,
        seq_box, 1, s->rtp_out, s->rtp_out_cap);
    if (n < 0) return AVERROR_INVALIDDATA;
    s->rtp_seq = seq_box[0];
    if (n == 0) return 0;
    return sink_send_all(s, s->rtp_out, (size_t)n);
}

static int drain_packets(RtspSink *s) {
    const char *kind = s->is_mp4 ? "mp4" : "rtsp";
    for (;;) {
        int rc = avcodec_receive_packet(s->codec, s->packet);
        if (rc == AVERROR(EAGAIN) || rc == AVERROR_EOF) return 0;
        if (rc < 0) return sink_report(kind, "receive packet", rc);
        rc = s->is_mp4 ? mp4_record_packet(s, s->packet) : rtsp_send_packet(s, s->packet);
        av_packet_unref(s->packet);
        if (rc < 0) return sink_report(kind, "write packet", rc);
    }
}

static void free_sink(RtspSink *s) {
    if (!s) return;
    if (s->sock_fd >= 0) {
        close(s->sock_fd);
        s->sock_fd = -1;
    }
    if (s->mdat_fp) {
        fclose(s->mdat_fp);
        s->mdat_fp = NULL;
    }
    if (s->tmp_path[0]) {
        (void)remove(s->tmp_path);
        s->tmp_path[0] = '\0';
    }
    av_packet_free(&s->packet);
    av_frame_free(&s->frame);
    avcodec_free_context(&s->codec);
    free(s->pkt_scratch);
    free(s->sample_sizes);
    free(s->sample_pts);
    free(s->sample_flags);
    free(s->rtp_out);
    av_free(s);
}

static void assign_frame_pts(RtspSink *s, int64_t pts_us) {
    int64_t step = 90000 / s->fps;
    int64_t pts = s->next_pts;
    if (pts_us != AV_NOPTS_VALUE && pts_us >= 0) {
        if (s->is_mp4) {
            if (s->first_pts_us == AV_NOPTS_VALUE) s->first_pts_us = pts_us;
            if (pts_us >= s->first_pts_us) {
                int64_t scaled = av_rescale_q(pts_us - s->first_pts_us, AV_TIME_BASE_Q, s->codec->time_base);
                if (s->last_pts == AV_NOPTS_VALUE || scaled > s->last_pts) pts = scaled;
                else pts = s->last_pts + step;
            } else {
                pts = (s->last_pts == AV_NOPTS_VALUE) ? 0 : (s->last_pts + step);
            }
        } else {
            int64_t scaled = av_rescale_q(pts_us, AV_TIME_BASE_Q, s->codec->time_base);
            if (s->last_pts == AV_NOPTS_VALUE || scaled > s->last_pts) pts = scaled;
            else pts = s->last_pts + step;
        }
    }
    s->frame->pts = pts;
    s->last_pts = pts;
    s->next_pts = pts + step;
}

static int init_h264_encoder(RtspSink *s, int zerolatency) {
    const AVCodec *enc = avcodec_find_encoder_by_name("libx264");
    if (!enc) enc = avcodec_find_encoder(AV_CODEC_ID_H264);
    if (!enc) return AVERROR_ENCODER_NOT_FOUND;

    s->codec = avcodec_alloc_context3(enc);
    if (!s->codec) return AVERROR(ENOMEM);
    s->codec->width = s->enc_w;
    s->codec->height = s->enc_h;
    s->codec->pix_fmt = AV_PIX_FMT_YUV420P;
    s->codec->time_base = (AVRational){1, 90000};
    s->codec->framerate = (AVRational){s->fps, 1};
    s->codec->gop_size = s->fps;
    s->codec->max_b_frames = 0;
    s->codec->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    if (s->codec->priv_data && enc->name && strncmp(enc->name, "libx264", 7) == 0) {
        (void)av_opt_set(s->codec->priv_data, "preset", "ultrafast", 0);
        if (zerolatency) (void)av_opt_set(s->codec->priv_data, "tune", "zerolatency", 0);
    }

    int rc = avcodec_open2(s->codec, enc, NULL);
    if (rc < 0) return rc;

    s->frame = av_frame_alloc();
    s->packet = av_packet_alloc();
    if (!s->frame || !s->packet) return AVERROR(ENOMEM);
    s->frame->format = AV_PIX_FMT_YUV420P;
    s->frame->width = s->enc_w;
    s->frame->height = s->enc_h;
    rc = av_frame_get_buffer(s->frame, 32);
    if (rc < 0) return rc;

    int chroma_h = s->enc_h / 2;
    size_t chroma_w = (size_t)(s->enc_w / 2);
    for (int y = 0; y < chroma_h; ++y) {
        memset(s->frame->data[1] + (ptrdiff_t)y * s->frame->linesize[1], 128, chroma_w);
        memset(s->frame->data[2] + (ptrdiff_t)y * s->frame->linesize[2], 128, chroma_w);
    }
    return 0;
}

/* Pure-Blood AVX2 SIMD RGB24 -> YUV420P (replaces libswscale completely) */
static void convert_rgb24_to_frame(RtspSink *s, const uint8_t *rgb, size_t len) {
    uint64_t ys = (uint64_t)s->frame->linesize[0];
    uint64_t us = (uint64_t)s->frame->linesize[1];
    uint64_t vs = (uint64_t)s->frame->linesize[2];
    uint64_t eh = (uint64_t)s->enc_h;
    uint64_t ew = (uint64_t)s->enc_w;
    size_t y_len = (size_t)((eh - 1) * ys + ew);
    size_t u_len = (size_t)((eh / 2 - 1) * us + ew / 2);
    size_t v_len = (size_t)((eh / 2 - 1) * vs + ew / 2);
    bloodstream_simd_rgb24_to_yuv420p(
        rgb, len, (uint64_t)s->width, (uint64_t)s->height, ew, eh,
        s->frame->data[0], y_len, ys,
        s->frame->data[1], u_len, us,
        s->frame->data[2], v_len, vs);
}

RtspSink *bloodstream_rtsp_open(const uint8_t *url_bytes, size_t len, uint64_t width, uint64_t height, uint32_t fps) {
    if (!url_bytes || !len || len >= 1024 || memchr(url_bytes, 0, len) ||
        width == 0 || height == 0 || width > 8192 || height > 8192) {
        rtsp_report("arguments", AVERROR(EINVAL));
        return NULL;
    }
    av_log_set_level(AV_LOG_QUIET);
    RtspSink *s = av_mallocz(sizeof *s);
    if (!s) return NULL;
    s->sock_fd = -1;
    s->width = (int)width;
    s->height = (int)height;
    s->enc_w = (s->width + 1) & ~1;
    s->enc_h = (s->height + 1) & ~1;
    s->fps = fps > 0 && fps <= 240 ? (int)fps : 30;
    s->is_mp4 = 0;
    s->first_pts_us = AV_NOPTS_VALUE;
    s->last_pts = AV_NOPTS_VALUE;
    s->rtp_ssrc = 0xB100D57Au;
    s->deadline = av_gettime_relative() + 15000000;
    memcpy(s->rtsp_url, url_bytes, len);
    s->rtsp_url[len] = '\0';

    int rc = AVERROR(ENOMEM);
    const char *stage = "parse rtsp url";
    uint8_t host[256];
    uint8_t path[512];
    uint8_t auth[512];
    uint64_t umeta[4] = {0, 0, 0, 0};
    if (bloodstream_rtsp_parse_url(
            url_bytes, len,
            host, sizeof host - 1, path, sizeof path - 1,
            auth, sizeof auth - 1, umeta, 4) < 0) {
        rc = AVERROR(EINVAL);
        goto fail;
    }
    host[umeta[1]] = '\0';
    auth[umeta[3]] = '\0';
    memcpy(s->rtsp_auth_b64, auth, (size_t)umeta[3] + 1);

    stage = "open encoder";
    rc = init_h264_encoder(s, 1);
    if (rc < 0) goto fail;

    stage = "build sdp";
    int64_t avcc_n = bloodstream_h264_build_avcc(
        s->codec->extradata, (size_t)s->codec->extradata_size, s->avcc, sizeof s->avcc);
    if (avcc_n > 0) {
        s->avcc_len = (size_t)avcc_n;
        extract_annexb_sps_pps(s->avcc, s->avcc_len, s->sps_pps_annexb,
                               sizeof s->sps_pps_annexb, &s->sps_pps_annexb_len);
    }
    uint8_t sdp[4096];
    int64_t sdp_len = bloodstream_sdp_build_h264(
        s->codec->extradata, (size_t)s->codec->extradata_size,
        (uint32_t)s->enc_w, (uint32_t)s->enc_h, sdp, sizeof sdp);
    if (sdp_len <= 0) {
        rc = AVERROR_INVALIDDATA;
        goto fail;
    }

    stage = "connect rtsp";
    rc = sink_tcp_connect(s, (const char *)host, (uint32_t)umeta[0]);
    if (rc < 0) goto fail;

    stage = "rtsp options";
    rc = sink_rtsp_roundtrip(s, BS_RTSP_OPTIONS, s->rtsp_url, NULL, NULL, 0);
    if (rc < 0) goto fail;

    stage = "rtsp announce";
    rc = sink_rtsp_roundtrip(s, BS_RTSP_ANNOUNCE, s->rtsp_url, NULL, sdp, (size_t)sdp_len);
    if (rc < 0) goto fail;

    char track_uri[1088];
    if (len > 0 && s->rtsp_url[len - 1] == '/') {
        snprintf(track_uri, sizeof track_uri, "%sstreamid=0", s->rtsp_url);
    } else {
        snprintf(track_uri, sizeof track_uri, "%s/streamid=0", s->rtsp_url);
    }
    stage = "rtsp setup";
    rc = sink_rtsp_roundtrip(s, BS_RTSP_SETUP, track_uri,
                             "RTP/AVP/TCP;unicast;interleaved=0-1;mode=record", NULL, 0);
    if (rc < 0) goto fail;

    stage = "rtsp record";
    rc = sink_rtsp_roundtrip(s, BS_RTSP_RECORD, s->rtsp_url, NULL, NULL, 0);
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
    size_t needed = (size_t)s->width * 3u * (size_t)s->height;
    if (len < needed) return rtsp_report("short rgb24 frame", AVERROR(EINVAL));

    s->deadline = av_gettime_relative() + 10000000;
    int rc = av_frame_make_writable(s->frame);
    if (rc < 0) return rtsp_report("make writable", rc);

    convert_rgb24_to_frame(s, rgb, len);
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
        if (s->sock_fd >= 0 && s->rtsp_session[0]) {
            s->deadline = av_gettime_relative() + 2000000;
            (void)sink_rtsp_roundtrip(s, BS_RTSP_TEARDOWN, s->rtsp_url, NULL, NULL, 0);
        }
    }
    free_sink(s);
    return rc;
}

Mp4Sink *bloodstream_mp4_open(const uint8_t *path_bytes, size_t len, uint64_t width, uint64_t height, uint32_t fps) {
    if (!path_bytes || !len || len >= 1000 || memchr(path_bytes, 0, len) ||
        width == 0 || height == 0 || width > 8192 || height > 8192) {
        mp4_report("arguments", AVERROR(EINVAL));
        return NULL;
    }
    av_log_set_level(AV_LOG_QUIET);
    Mp4Sink *s = av_mallocz(sizeof *s);
    if (!s) return NULL;
    s->sock_fd = -1;
    s->width = (int)width;
    s->height = (int)height;
    s->enc_w = (s->width + 1) & ~1;
    s->enc_h = (s->height + 1) & ~1;
    s->fps = fps > 0 && fps <= 240 ? (int)fps : 30;
    s->is_mp4 = 1;
    s->first_pts_us = AV_NOPTS_VALUE;
    s->last_pts = AV_NOPTS_VALUE;
    memcpy(s->mp4_path, path_bytes, len);
    s->mp4_path[len] = '\0';
    snprintf(s->tmp_path, sizeof s->tmp_path, "%s.bs_mdat.tmp", s->mp4_path);

    int rc = AVERROR(ENOMEM);
    const char *stage = "open encoder";
    rc = init_h264_encoder(s, 0);
    if (rc < 0) goto fail;

    stage = "build avcc";
    int64_t avcc_n = bloodstream_h264_build_avcc(
        s->codec->extradata, (size_t)s->codec->extradata_size, s->avcc, sizeof s->avcc);
    if (avcc_n <= 0) {
        rc = AVERROR_INVALIDDATA;
        goto fail;
    }
    s->avcc_len = (size_t)avcc_n;

    stage = "open temp mdat";
    s->mdat_fp = fopen(s->tmp_path, "wb");
    if (!s->mdat_fp) {
        rc = AVERROR(errno);
        goto fail;
    }
    s->header_written = 1;
    return s;

fail:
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
    size_t needed = (size_t)s->width * 3u * (size_t)s->height;
    if (len < needed) return mp4_report("short rgb24 frame", AVERROR(EINVAL));

    int rc = av_frame_make_writable(s->frame);
    if (rc < 0) return mp4_report("make writable", rc);

    convert_rgb24_to_frame(s, rgb, len);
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
        if (s->mdat_fp) {
            if (fclose(s->mdat_fp) != 0) rc = -1;
            s->mdat_fp = NULL;
        }
        if (rc == 0 && s->sample_count > 0) {
            uint32_t *durations = malloc(s->sample_count * sizeof(uint32_t));
            uint32_t default_step = (uint32_t)(90000 / s->fps);
            uint64_t kf_count = 0;
            if (!durations) {
                mp4_report("alloc durations", AVERROR(ENOMEM));
                rc = -1;
            } else {
                for (size_t i = 0; i < s->sample_count; ++i) {
                    if (s->sample_flags[i] & BS_SAMPLE_KEYFRAME) kf_count += 1;
                    if (i + 1 < s->sample_count && s->sample_pts[i + 1] > s->sample_pts[i]) {
                        int64_t d = s->sample_pts[i + 1] - s->sample_pts[i];
                        durations[i] = (d > 0 && d <= 900000) ? (uint32_t)d : default_step;
                    } else {
                        durations[i] = default_step;
                    }
                }
                uint32_t use_co64 = (s->mdat_bytes > 0xFFFF0000ULL) ? 1u : 0u;
                uint64_t hdr_cap = bloodstream_mp4_header_size(
                    (uint64_t)s->sample_count, kf_count, (uint64_t)s->avcc_len, use_co64);
                uint8_t *hdr = malloc((size_t)hdr_cap);
                if (!hdr) {
                    mp4_report("alloc mp4 header", AVERROR(ENOMEM));
                    rc = -1;
                } else {
                    int64_t hdr_len = bloodstream_mp4_build_faststart_prefix(
                        (uint32_t)s->enc_w, (uint32_t)s->enc_h, 90000u,
                        s->avcc, s->avcc_len,
                        s->sample_sizes, s->sample_count,
                        durations, s->sample_count,
                        s->sample_flags, s->sample_count,
                        s->mdat_bytes, hdr, (size_t)hdr_cap);
                    if (hdr_len <= 0) {
                        mp4_report("build faststart header", AVERROR_INVALIDDATA);
                        rc = -1;
                    } else {
                        FILE *out_fp = fopen(s->mp4_path, "wb");
                        FILE *in_fp = fopen(s->tmp_path, "rb");
                        if (!out_fp || !in_fp) {
                            mp4_report("open final mp4", AVERROR(errno));
                            rc = -1;
                        } else {
                            if (fwrite(hdr, 1, (size_t)hdr_len, out_fp) != (size_t)hdr_len) {
                                mp4_report("write mp4 header", AVERROR(EIO));
                                rc = -1;
                            }
                            uint8_t chunk[65536];
                            while (rc == 0) {
                                size_t got = fread(chunk, 1, sizeof chunk, in_fp);
                                if (got > 0) {
                                    if (fwrite(chunk, 1, got, out_fp) != got) {
                                        mp4_report("write mp4 mdat", AVERROR(EIO));
                                        rc = -1;
                                    }
                                }
                                if (got < sizeof chunk) {
                                    if (ferror(in_fp)) {
                                        mp4_report("read temp mdat", AVERROR(EIO));
                                        rc = -1;
                                    }
                                    break;
                                }
                            }
                        }
                        if (in_fp) fclose(in_fp);
                        if (out_fp && fclose(out_fp) != 0) rc = -1;
                    }
                    free(hdr);
                }
                free(durations);
            }
        }
    }
    free_sink(s);
    return rc;
}
