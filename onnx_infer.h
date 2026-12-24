#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct OnnxSession OnnxSession;

OnnxSession *veins_onnx_open(const uint8_t *path, size_t len, uint32_t threads);
uint64_t veins_onnx_channels(OnnxSession *s);
uint64_t veins_onnx_height(OnnxSession *s);
uint64_t veins_onnx_width(OnnxSession *s);
uint64_t veins_onnx_out_len(OnnxSession *s);
int64_t veins_onnx_run(OnnxSession *s, const float *input, size_t input_len, float *output, size_t output_cap);
void veins_onnx_close(OnnxSession *s);
