#ifndef BLOODSTREAM_BLOOD_MEDIA_H
#define BLOODSTREAM_BLOOD_MEDIA_H

#include <stddef.h>
#include <stdint.h>

/* Shared constants matching mp4_demux.blood */
#define BS_DEMUX_PROBE_UNKNOWN 0u
#define BS_DEMUX_PROBE_MP4     1u
#define BS_DEMUX_PROBE_BMP     2u
#define BS_DEMUX_PROBE_PGM     3u
#define BS_DEMUX_PROBE_PPM     4u
#define BS_DEMUX_PROBE_ANNEXB  5u

#define BS_CODEC_NONE      0u
#define BS_CODEC_H264      1u
#define BS_CODEC_HEVC      2u
#define BS_CODEC_MPEG4     3u
#define BS_CODEC_MJPEG     4u
#define BS_CODEC_RAW_BGR24 10u
#define BS_CODEC_RAW_RGB24 11u
#define BS_CODEC_RAW_GRAY8 12u

#define BS_SAMPLE_KEYFRAME 1u
#define BS_SAMPLE_AUDIO    2u
#define BS_SAMPLE_ANNEXB   4u

/* Packed format codes matching color_simd.blood */
#define BS_PACKED_RGB24 1u
#define BS_PACKED_BGR24 2u
#define BS_PACKED_RGBA  3u
#define BS_PACKED_BGRA  4u
#define BS_PACKED_GRAY8 5u

/* RTSP method IDs matching rtsp_proto.blood */
#define BS_RTSP_OPTIONS  1u
#define BS_RTSP_DESCRIBE 2u
#define BS_RTSP_SETUP    3u
#define BS_RTSP_PLAY     4u
#define BS_RTSP_ANNOUNCE 5u
#define BS_RTSP_RECORD   6u
#define BS_RTSP_TEARDOWN 7u

/* --- color_simd.blood (Pure-Blood AVX2 SIMD replacing libswscale) --- */
extern void bloodstream_simd_yuv420p_to_rgb24(
    const uint8_t *y_ptr, size_t y_len, uint64_t y_stride,
    const uint8_t *u_ptr, size_t u_len, uint64_t u_stride,
    const uint8_t *v_ptr, size_t v_len, uint64_t v_stride,
    uint64_t width, uint64_t height, uint32_t full_range,
    uint8_t *dst_ptr, size_t dst_len);

extern void bloodstream_simd_nv12_to_rgb24(
    const uint8_t *y_ptr, size_t y_len, uint64_t y_stride,
    const uint8_t *uv_ptr, size_t uv_len, uint64_t uv_stride,
    uint64_t width, uint64_t height, uint32_t full_range,
    uint8_t *dst_ptr, size_t dst_len);

extern void bloodstream_simd_yuv422p_to_rgb24(
    const uint8_t *y_ptr, size_t y_len, uint64_t y_stride,
    const uint8_t *u_ptr, size_t u_len, uint64_t u_stride,
    const uint8_t *v_ptr, size_t v_len, uint64_t v_stride,
    uint64_t width, uint64_t height, uint32_t full_range,
    uint8_t *dst_ptr, size_t dst_len);

extern void bloodstream_simd_yuv444p_to_rgb24(
    const uint8_t *y_ptr, size_t y_len, uint64_t y_stride,
    const uint8_t *u_ptr, size_t u_len, uint64_t u_stride,
    const uint8_t *v_ptr, size_t v_len, uint64_t v_stride,
    uint64_t width, uint64_t height, uint32_t full_range,
    uint8_t *dst_ptr, size_t dst_len);

extern void bloodstream_simd_rgb24_to_yuv420p(
    const uint8_t *rgb_ptr, size_t rgb_len,
    uint64_t src_w, uint64_t src_h, uint64_t enc_w, uint64_t enc_h,
    uint8_t *y_ptr, size_t y_len, uint64_t y_stride,
    uint8_t *u_ptr, size_t u_len, uint64_t u_stride,
    uint8_t *v_ptr, size_t v_len, uint64_t v_stride);

extern void bloodstream_simd_packed_to_gray8(
    const uint8_t *src_ptr, size_t src_len, uint64_t src_stride,
    uint64_t width, uint64_t height, uint32_t fmt_code,
    uint8_t *dst_ptr, size_t dst_len, uint64_t dst_stride);

extern void bloodstream_simd_packed_to_rgb24(
    const uint8_t *src_ptr, size_t src_len, uint64_t src_stride,
    uint64_t width, uint64_t height, uint32_t fmt_code,
    uint8_t *dst_ptr, size_t dst_len);

/* --- mp4_demux.blood (Pure-Blood ISOBMFF + Annex-B + BMP/PGM/PPM) --- */
extern uint32_t bloodstream_demux_probe(
    const uint8_t *data_ptr, size_t data_len);

extern int32_t bloodstream_mp4_parse_meta(
    const uint8_t *data_ptr, size_t data_len,
    uint64_t *meta_out_ptr, size_t meta_out_len,
    uint8_t *extra_out_ptr, size_t extra_out_len);

extern int64_t bloodstream_mp4_parse_samples(
    const uint8_t *data_ptr, size_t data_len,
    uint64_t *offsets_ptr, size_t offsets_len,
    uint32_t *sizes_ptr, size_t sizes_len,
    uint32_t *flags_ptr, size_t flags_len,
    int64_t *pts_us_ptr, size_t pts_us_len,
    int64_t *dts_us_ptr, size_t dts_us_len);

extern int64_t bloodstream_annexb_count_aus(
    const uint8_t *data_ptr, size_t data_len,
    uint32_t is_hevc);

extern int64_t bloodstream_annexb_parse_aus(
    const uint8_t *data_ptr, size_t data_len,
    uint32_t is_hevc,
    uint64_t *offsets_ptr, size_t offsets_len,
    uint32_t *sizes_ptr, size_t sizes_len,
    uint32_t *flags_ptr, size_t flags_len);

extern int32_t bloodstream_raw_image_parse_meta(
    const uint8_t *data_ptr, size_t data_len,
    uint64_t *meta_out_ptr, size_t meta_out_len);

extern int32_t bloodstream_raw_image_decode(
    const uint8_t *data_ptr, size_t data_len,
    uint8_t *dst_ptr, size_t dst_len);

/* --- mp4_mux.blood (Pure-Blood +faststart ISOBMFF MP4 muxer) --- */
extern int64_t bloodstream_h264_build_avcc(
    const uint8_t *extradata_ptr, size_t extradata_len,
    uint8_t *out_avcc_ptr, size_t out_avcc_len);

extern int64_t bloodstream_h264_packet_to_avcc(
    const uint8_t *pkt_ptr, size_t pkt_len,
    uint8_t *out_avcc_ptr, size_t out_avcc_len);

extern uint64_t bloodstream_mp4_header_size(
    uint64_t sample_count,
    uint64_t keyframe_count,
    uint64_t avcc_len,
    uint32_t use_co64);

extern int64_t bloodstream_mp4_build_faststart_prefix(
    uint32_t width,
    uint32_t height,
    uint32_t timescale,
    const uint8_t *avcc_ptr, size_t avcc_len,
    const uint32_t *sample_sizes_ptr, size_t sample_sizes_len,
    const uint32_t *sample_durations_ptr, size_t sample_durations_len,
    const uint32_t *sample_flags_ptr, size_t sample_flags_len,
    uint64_t mdat_payload_bytes,
    uint8_t *out_buf_ptr, size_t out_buf_len);

/* --- rtsp_proto.blood (Pure-Blood RTSP 1.0 + SDP + RFC 6184 H.264 RTP) --- */
extern int32_t bloodstream_rtsp_parse_url(
    const uint8_t *url, size_t url_len,
    uint8_t *host_out, size_t host_cap,
    uint8_t *path_out, size_t path_cap,
    uint8_t *auth_b64_out, size_t auth_b64_cap,
    uint64_t *meta_out, size_t meta_len);

extern int64_t bloodstream_rtsp_build_request(
    uint32_t method_id,
    const uint8_t *req_uri, size_t req_uri_len,
    uint32_t cseq,
    const uint8_t *session, size_t session_len,
    const uint8_t *transport, size_t transport_len,
    const uint8_t *auth_b64, size_t auth_b64_len,
    const uint8_t *body, size_t body_len,
    uint8_t *out_buf, size_t out_cap);

extern int32_t bloodstream_rtsp_parse_response(
    const uint8_t *buf, size_t buf_len,
    uint8_t *session_out, size_t session_cap,
    uint8_t *control_out, size_t control_cap,
    uint64_t *meta_out, size_t meta_len);

extern int32_t bloodstream_sdp_parse_video(
    const uint8_t *sdp, size_t sdp_len,
    uint8_t *control_out, size_t control_cap,
    uint8_t *extradata_out, size_t extradata_cap,
    uint64_t *meta_out, size_t meta_len);

extern int64_t bloodstream_sdp_build_h264(
    const uint8_t *extradata, size_t extradata_len,
    uint32_t width, uint32_t height,
    uint8_t *out_sdp, size_t out_sdp_cap);

extern int32_t bloodstream_rtp_h264_depacketize(
    const uint8_t *rtp_pkt, size_t rtp_pkt_len,
    uint32_t expected_pt,
    uint8_t *au_buf, size_t au_buf_cap,
    uint64_t *state, size_t state_len);

extern int64_t bloodstream_rtp_h264_packetize_interleaved(
    const uint8_t *au_data, size_t au_data_len,
    uint32_t rtp_channel, uint32_t payload_type,
    uint32_t rtp_ts, uint32_t ssrc, uint32_t mtu,
    uint32_t *seq_in_out, size_t seq_len,
    uint8_t *out_buf, size_t out_cap);

#endif
