#include "onnx_infer.h"
#include <stdio.h>

#if !defined(BLOODSTREAM_NO_ONNX)
#if defined(__has_include)
#if __has_include(<onnxruntime_c_api.h>)
#define BLOODSTREAM_HAS_ONNX 1
#endif
#endif
#endif

#if defined(BLOODSTREAM_HAS_ONNX)
#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>
#include <onnxruntime_c_api.h>

struct OnnxSession {
    void *lib;
    const OrtApi *api;
    OrtEnv *env;
    OrtSessionOptions *opts;
    OrtSession *session;
    OrtAllocator *alloc;
    OrtMemoryInfo *mem;
    char *input_name;
    char *output_name;
    int64_t input_shape[4];
    size_t input_rank;
    size_t input_elems;
    int64_t output_shape[8];
    size_t output_rank;
    int output_static;
    uint64_t channels;
    uint64_t height;
    uint64_t width;
    uint64_t out_len;
};

static int ort_check(const OrtApi *api, OrtStatus *st, const char *stage) {
    if (!st) return 0;
    fprintf(stderr, "onnx %s: %s\n", stage, api->GetErrorMessage(st));
    api->ReleaseStatus(st);
    return -1;
}

void bloodstream_onnx_close(OnnxSession *s) {
    if (!s) return;
    const OrtApi *api = s->api;
    if (api) {
        if (s->alloc && s->input_name) {
            OrtStatus *st = api->AllocatorFree(s->alloc, s->input_name);
            if (st) api->ReleaseStatus(st);
        }
        if (s->alloc && s->output_name) {
            OrtStatus *st = api->AllocatorFree(s->alloc, s->output_name);
            if (st) api->ReleaseStatus(st);
        }
        if (s->mem) api->ReleaseMemoryInfo(s->mem);
        if (s->session) api->ReleaseSession(s->session);
        if (s->opts) api->ReleaseSessionOptions(s->opts);
        if (s->env) api->ReleaseEnv(s->env);
    }
    if (s->lib) dlclose(s->lib);
    free(s);
}

OnnxSession *bloodstream_onnx_open(const uint8_t *path_bytes, size_t len, uint32_t threads) {
    if (!path_bytes || !len || memchr(path_bytes, 0, len)) {
        fprintf(stderr, "onnx open: invalid model path\n");
        return NULL;
    }
    OnnxSession *s = calloc(1, sizeof *s);
    if (!s) return NULL;

    s->lib = dlopen("libonnxruntime.so", RTLD_NOW | RTLD_LOCAL);
    if (!s->lib) s->lib = dlopen("libonnxruntime.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!s->lib) {
        const char *err = dlerror();
        fprintf(stderr, "onnx load libonnxruntime: %s\n", err ? err : "unknown error");
        free(s);
        return NULL;
    }

    typedef const OrtApiBase *(*GetApiBaseFn)(void);
    GetApiBaseFn get_base = NULL;
    void *sym = dlsym(s->lib, "OrtGetApiBase");
    if (!sym) {
        const char *err = dlerror();
        fprintf(stderr, "onnx load OrtGetApiBase: %s\n", err ? err : "unknown error");
        bloodstream_onnx_close(s);
        return NULL;
    }
    memcpy(&get_base, &sym, sizeof get_base);
    s->api = get_base()->GetApi(ORT_API_VERSION);
    if (!s->api) {
        fprintf(stderr, "onnx: incompatible ORT API version %d\n", ORT_API_VERSION);
        bloodstream_onnx_close(s);
        return NULL;
    }
    const OrtApi *api = s->api;

    if (ort_check(api, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "bloodstream", &s->env), "create env") ||
        ort_check(api, api->CreateSessionOptions(&s->opts), "create options") ||
        ort_check(api, api->SetSessionGraphOptimizationLevel(s->opts, ORT_ENABLE_ALL), "graph opt") ||
        ort_check(api, api->SetSessionExecutionMode(s->opts, ORT_SEQUENTIAL), "exec mode")) {
        bloodstream_onnx_close(s);
        return NULL;
    }
    if (threads > 0) {
        if (ort_check(api, api->SetIntraOpNumThreads(s->opts, (int)threads), "intra threads") ||
            ort_check(api, api->SetInterOpNumThreads(s->opts, 1), "inter threads")) {
            bloodstream_onnx_close(s);
            return NULL;
        }
        if (threads == 1) {
            OrtStatus *spin_st = api->AddSessionConfigEntry(s->opts, "session.intra_op.allow_spinning", "0");
            if (spin_st) api->ReleaseStatus(spin_st);
        }
    }

    char *path = malloc(len + 1);
    if (!path) {
        bloodstream_onnx_close(s);
        return NULL;
    }
    memcpy(path, path_bytes, len);
    path[len] = '\0';
    int open_rc = ort_check(api, api->CreateSession(s->env, path, s->opts, &s->session), "open model");
    free(path);
    if (open_rc) {
        bloodstream_onnx_close(s);
        return NULL;
    }

    if (ort_check(api, api->GetAllocatorWithDefaultOptions(&s->alloc), "allocator") ||
        ort_check(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &s->mem), "mem info") ||
        ort_check(api, api->SessionGetInputName(s->session, 0, s->alloc, &s->input_name), "input name") ||
        ort_check(api, api->SessionGetOutputName(s->session, 0, s->alloc, &s->output_name), "output name")) {
        bloodstream_onnx_close(s);
        return NULL;
    }

    // Introspect input NCHW shape [N, C, H, W] (accepts 4D vision tensors).
    OrtTypeInfo *in_info = NULL;
    if (ort_check(api, api->SessionGetInputTypeInfo(s->session, 0, &in_info), "input type")) {
        bloodstream_onnx_close(s);
        return NULL;
    }
    const OrtTensorTypeAndShapeInfo *in_tensor = NULL;
    size_t dims_count = 0;
    int shape_ok = 0;
    if (!ort_check(api, api->CastTypeInfoToTensorInfo(in_info, &in_tensor), "cast input") &&
        !ort_check(api, api->GetDimensionsCount(in_tensor, &dims_count), "input rank") &&
        dims_count == 4) {
        int64_t dims[4] = {1, 3, 224, 224};
        if (!ort_check(api, api->GetDimensions(in_tensor, dims, 4), "input dims")) {
            int64_t n = dims[0] > 0 ? dims[0] : 1;
            int64_t c = dims[1] > 0 ? dims[1] : 3;
            int64_t h = dims[2] > 0 ? dims[2] : 224;
            int64_t w = dims[3] > 0 ? dims[3] : 224;
            if (n == 1 && (c == 1 || c == 3) && h > 0 && w > 0 && h <= 4096 && w <= 4096) {
                s->input_rank = 4;
                s->input_shape[0] = n;
                s->input_shape[1] = c;
                s->input_shape[2] = h;
                s->input_shape[3] = w;
                s->channels = (uint64_t)c;
                s->height = (uint64_t)h;
                s->width = (uint64_t)w;
                s->input_elems = (size_t)(n * c * h * w);
                shape_ok = 1;
            }
        }
    }
    api->ReleaseTypeInfo(in_info);
    if (!shape_ok) {
        fprintf(stderr, "onnx: unsupported input shape (expected 4D NCHW with N=1 and C in {1,3})\n");
        bloodstream_onnx_close(s);
        return NULL;
    }

    // Introspect output element count.
    OrtTypeInfo *out_info = NULL;
    if (ort_check(api, api->SessionGetOutputTypeInfo(s->session, 0, &out_info), "output type")) {
        bloodstream_onnx_close(s);
        return NULL;
    }
    const OrtTensorTypeAndShapeInfo *out_tensor = NULL;
    size_t out_rank = 0;
    uint64_t out_elems = 1;
    if (!ort_check(api, api->CastTypeInfoToTensorInfo(out_info, &out_tensor), "cast output") &&
        !ort_check(api, api->GetDimensionsCount(out_tensor, &out_rank), "output rank") &&
        out_rank > 0 && out_rank <= 8) {
        int64_t odims[8];
        if (!ort_check(api, api->GetDimensions(out_tensor, odims, out_rank), "output dims")) {
            int all_pos = 1;
            for (size_t i = 0; i < out_rank; ++i) {
                if (odims[i] <= 0) all_pos = 0;
                int64_t d = odims[i] > 0 ? odims[i] : 1;
                s->output_shape[i] = d;
                out_elems *= (uint64_t)d;
            }
            s->output_rank = out_rank;
            s->output_static = all_pos;
        }
    }
    api->ReleaseTypeInfo(out_info);
    s->out_len = out_elems > 0 ? out_elems : 1;
    return s;
}

uint64_t bloodstream_onnx_channels(OnnxSession *s) { return s ? s->channels : 0; }
uint64_t bloodstream_onnx_height(OnnxSession *s) { return s ? s->height : 0; }
uint64_t bloodstream_onnx_width(OnnxSession *s) { return s ? s->width : 0; }
uint64_t bloodstream_onnx_out_len(OnnxSession *s) { return s ? s->out_len : 0; }

int64_t bloodstream_onnx_run(OnnxSession *s, const float *input, size_t input_len, float *output, size_t output_cap) {
    if (!s || !input || (!output && output_cap > 0) || input_len != s->input_elems) return -1;
    const OrtApi *api = s->api;
    OrtValue *in_val = NULL;
    if (ort_check(api, api->CreateTensorWithDataAsOrtValue(
            s->mem, (void *)input, input_len * sizeof(float),
            s->input_shape, s->input_rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_val), "wrap input")) {
        return -1;
    }
    const char *in_names[] = {s->input_name};
    const char *out_names[] = {s->output_name};
    OrtValue *out_val = NULL;
    int prebound = 0;
    if (s->output_static && output_cap == s->out_len) {
        if (!ort_check(api, api->CreateTensorWithDataAsOrtValue(
                s->mem, (void *)output, output_cap * sizeof(float),
                s->output_shape, s->output_rank, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &out_val), "wrap output")) {
            prebound = 1;
        }
    }
    int rc = ort_check(api, api->Run(s->session, NULL, in_names, (const OrtValue *const *)&in_val, 1,
                                     out_names, 1, &out_val), "run");
    api->ReleaseValue(in_val);
    if (rc || !out_val) {
        if (out_val) api->ReleaseValue(out_val);
        return -1;
    }
    if (prebound) {
        api->ReleaseValue(out_val);
        return (int64_t)s->out_len;
    }

    float *raw_out = NULL;
    OrtTensorTypeAndShapeInfo *out_shape = NULL;
    size_t count = 0;
    if (ort_check(api, api->GetTensorMutableData(out_val, (void **)&raw_out), "output data") ||
        ort_check(api, api->GetTensorTypeAndShape(out_val, &out_shape), "output shape") ||
        ort_check(api, api->GetTensorShapeElementCount(out_shape, &count), "output count")) {
        if (out_shape) api->ReleaseTensorTypeAndShapeInfo(out_shape);
        api->ReleaseValue(out_val);
        return -1;
    }
    size_t copy_n = count < output_cap ? count : output_cap;
    memcpy(output, raw_out, copy_n * sizeof(float));
    api->ReleaseTensorTypeAndShapeInfo(out_shape);
    api->ReleaseValue(out_val);
    return (int64_t)copy_n;
}
#else
OnnxSession *bloodstream_onnx_open(const uint8_t *path, size_t len, uint32_t threads) {
    (void)path; (void)len; (void)threads;
    fprintf(stderr, "onnx: built without onnxruntime_c_api.h\n");
    return NULL;
}
uint64_t bloodstream_onnx_channels(OnnxSession *s) { (void)s; return 0; }
uint64_t bloodstream_onnx_height(OnnxSession *s) { (void)s; return 0; }
uint64_t bloodstream_onnx_width(OnnxSession *s) { (void)s; return 0; }
uint64_t bloodstream_onnx_out_len(OnnxSession *s) { (void)s; return 0; }
int64_t bloodstream_onnx_run(OnnxSession *s, const float *input, size_t input_len, float *output, size_t output_cap) {
    (void)s; (void)input; (void)input_len; (void)output; (void)output_cap;
    return -1;
}
void bloodstream_onnx_close(OnnxSession *s) { (void)s; }
#endif
