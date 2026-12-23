#pragma once

#include <stddef.h>
#include <stdint.h>
#include <libavutil/frame.h>

typedef struct CudaFilter CudaFilter;

// 1 means the device buffer holds the result, 0 requests the CPU path,
// and -1 means the device operation failed.
int cuda_filter_run(CudaFilter **state, const AVFrame *source);
int cuda_filter_snapshot(CudaFilter *state, uint8_t *dst, size_t size);
void cuda_filter_free(CudaFilter *state);
