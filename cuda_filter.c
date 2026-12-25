#include "cuda_filter.h"

#if !defined(BLOODSTREAM_NO_CUDA_FILTER)
#if defined(__has_include)
#if __has_include(<cuda.h>)
#define BLOODSTREAM_HAS_CUDA_FILTER 1
#endif
#endif
#endif

#if defined(BLOODSTREAM_HAS_CUDA_FILTER)
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>

// Keep the CPU executable independent of the NVIDIA runtime. Resolve the
// versioned entry points selected by the installed CUDA driver headers.
#define DRIVER_OPS(X) \
    X(cuCtxPushCurrent) X(cuCtxPopCurrent) X(cuGetErrorString) \
    X(cuModuleLoadData) X(cuModuleUnload) X(cuModuleGetFunction) \
    X(cuMemAlloc) X(cuMemFree) X(cuLaunchKernel) X(cuStreamSynchronize) \
    X(cuMemcpyDtoH)

struct CudaFilter {
    void *driver;
    CUcontext context;
    CUstream stream;
    CUmodule module;
    CUfunction kernel;
    CUdeviceptr output;
    size_t size;
#define DECLARE(name) __typeof__(&name) name;
    DRIVER_OPS(DECLARE)
#undef DECLARE
};

// A 32x8 block reads coalesced bytes from the pitched luma plane. Write to
// a separate packed image because the decoder may reuse a reference frame.
// The CUDA driver JITs this small PTX module once per decoder.
static const char invert_ptx[] =
    ".version 6.0\n.target sm_50\n.address_size 64\n"
    ".visible .entry invert(.param .u64 src, .param .u64 dst,\n"
    "    .param .u32 pitch, .param .u32 width, .param .u32 height) {\n"
    " .reg .pred p; .reg .u32 x,y,w,h,s,t,v; .reg .u64 a,b,offset;\n"
    " mov.u32 t,%ctaid.x; mov.u32 x,%tid.x; mad.lo.u32 x,t,32,x;\n"
    " mov.u32 t,%ctaid.y; mov.u32 y,%tid.y; mad.lo.u32 y,t,8,y;\n"
    " ld.param.u32 w,[width]; ld.param.u32 h,[height];\n"
    " setp.ge.u32 p,x,w; @p ret; setp.ge.u32 p,y,h; @p ret;\n"
    " ld.param.u64 a,[src]; ld.param.u64 b,[dst]; ld.param.u32 s,[pitch];\n"
    " mul.wide.u32 offset,y,s; add.u64 a,a,offset;\n"
    " mul.wide.u32 offset,y,w; add.u64 b,b,offset;\n"
    " cvt.u64.u32 offset,x; add.u64 a,a,offset; add.u64 b,b,offset;\n"
    " ld.global.u8 v,[a]; xor.b32 v,v,255; st.global.u8 [b],v; ret;\n"
    "}\n";

static int check(CudaFilter *f, CUresult result, const char *op) {
    if (result == CUDA_SUCCESS) return 0;
    const char *reason = NULL;
    f->cuGetErrorString(result, &reason);
    fprintf(stderr, "CUDA %s: %s (%d)\n", op, reason ? reason : "unknown error", (int)result);
    return -1;
}

#define STR_IMPL(x) #x
#define STR(x) STR_IMPL(x)
static CudaFilter *create(AVCUDADeviceContext *hw, size_t size) {
    CudaFilter *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    f->driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!f->driver) goto fail;
#define LOAD(name) do { \
    void *sym_ = dlsym(f->driver, STR(name)); \
    if (!sym_) goto fail; \
    memcpy(&f->name, &sym_, sizeof f->name); \
} while (0);
    DRIVER_OPS(LOAD)
#undef LOAD
    f->context = hw->cuda_ctx;
    f->stream = hw->stream;
    f->size = size;
    return f;
fail:
    {
        const char *err = dlerror();
        fprintf(stderr, "CUDA driver load: %s\n", err ? err : "unknown error");
    }
    if (f->driver) dlclose(f->driver);
    free(f);
    return NULL;
}

static int push(CudaFilter *f) {
    return check(f, f->cuCtxPushCurrent(f->context), "push context");
}

static int pop(CudaFilter *f) {
    CUcontext previous;
    return check(f, f->cuCtxPopCurrent(&previous), "pop context");
}

void cuda_filter_free(CudaFilter *f) {
    if (!f) return;
    if (push(f) == 0) {
        if (f->output) check(f, f->cuMemFree(f->output), "free image");
        if (f->module) check(f, f->cuModuleUnload(f->module), "unload kernel");
        pop(f);
    }
    dlclose(f->driver);
    free(f);
}

static int launch(CudaFilter *f, const AVFrame *src) {
    if (!f->module) {
        if (check(f, f->cuModuleLoadData(&f->module, invert_ptx), "load PTX") ||
            check(f, f->cuModuleGetFunction(&f->kernel, f->module, "invert"), "find kernel") ||
            check(f, f->cuMemAlloc(&f->output, f->size), "allocate image"))
            return -1;
    }
    CUdeviceptr input = (CUdeviceptr)(uintptr_t)src->data[0];
    unsigned pitch = (unsigned)src->linesize[0], w = (unsigned)src->width, h = (unsigned)src->height;
    void *args[] = {&input, &f->output, &pitch, &w, &h};
    if (check(f, f->cuLaunchKernel(f->kernel, (w + 31) / 32, (h + 7) / 8, 1,
                                    32, 8, 1, 0, f->stream, args, NULL), "launch invert"))
        return -1;
    // The producer can recycle this slot as soon as the callback returns.
    return check(f, f->cuStreamSynchronize(f->stream), "finish invert");
}

int cuda_filter_run(CudaFilter **state, const AVFrame *src) {
    if (!state || !src || src->format != AV_PIX_FMT_CUDA || !src->hw_frames_ctx ||
        src->width <= 0 || src->height <= 0 || src->linesize[0] < src->width) return 0;
    AVHWFramesContext *frames = (AVHWFramesContext *)src->hw_frames_ctx->data;
    switch (frames->sw_format) {
    case AV_PIX_FMT_NV12:
    case AV_PIX_FMT_YUV420P:
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUV444P:
    case AV_PIX_FMT_GRAY8:
        break;
    default:
        return 0;
    }
    AVCUDADeviceContext *hw = frames->device_ctx->hwctx;
    size_t size = (size_t)src->width * (size_t)src->height;
    if (!*state) *state = create(hw, size);
    CudaFilter *f = *state;
    if (!f || f->context != hw->cuda_ctx || f->size != size || push(f)) return -1;
    int rc = launch(f, src);
    if (pop(f) || rc) return -1;
    return 1;
}

int cuda_filter_snapshot(CudaFilter *f, uint8_t *dst, size_t size) {
    if (!f || !dst || size != f->size || push(f)) return -1;
    int rc = check(f, f->cuMemcpyDtoH(dst, f->output, size), "copy snapshot");
    return pop(f) ? -1 : rc;
}
#else
int cuda_filter_run(CudaFilter **state, const AVFrame *src) {
    (void)state;
    (void)src;
    return 0;
}
int cuda_filter_snapshot(CudaFilter *state, uint8_t *dst, size_t size) {
    (void)state;
    (void)dst;
    (void)size;
    return -1;
}
void cuda_filter_free(CudaFilter *state) { (void)state; }
#endif
