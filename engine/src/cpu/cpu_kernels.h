// AVX2/FMA GEMV directly on the on-disk .sub4 block layouts, plus repacking into the SoA layouts the GPU uses.
#pragma once
#include <cstdint>
#include <vector>

#include "sub4/sub4_format.h"

namespace sub4::cpu {

// y[r - r0] = W[r] . x for r in [r0, r1). `w` is the start of the whole rows x cols payload.
void gemv(QType q, const uint8_t* w, uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1, const float* x, float* y);
// One row (or any run of whole blocks) to FP32.
void dequant_row(QType q, const uint8_t* w, uint32_t rows, uint32_t cols, uint32_t row, float* out);
uint64_t payload_bytes(QType q, uint64_t rows, uint64_t cols);

enum class GpuType : uint32_t { F32 = 0, Q4 = 1, Q3 = 2, IQ2 = 3, Q8 = 4 };
GpuType  gpu_type(QType q);                                 // TQ1_8 -> IQ2 (palette -1,0,1), F16/BF16 -> F32
uint64_t gpu_words(QType q, uint64_t rows, uint64_t cols);  // u32 words of the repacked tensor
void     to_gpu(QType q, const uint8_t* src, uint64_t rows, uint64_t cols, uint32_t* dst);

void silu_mul(const float* gate, const float* up, float* out, uint32_t n);  // out = silu(gate) * up
void hadamard(const float* x, float* out, uint32_t n);  // orthonormal Walsh-Hadamard transform, n a power of two >= 16
void axpy(float a, const float* x, float* y, uint32_t n);

// x rounded to 16-bit integers with one scale per 256 values: relative error 1.5e-5 of the segment's largest value.
// Multiplying codes and x as integers (vpmaddwd) is about twice as fast as widening every code to float.
struct X16 {
  std::vector<int16_t> v;
  std::vector<float>   scale;
  std::vector<float>   x;      // the original, for weight types without an integer kernel
  bool                 exact = false;  // gemv16 then uses the float kernels (reference tests)
  void set(const float* src, uint32_t n);
};
// Same as gemv() up to the rounding of x. Q8_0, Q4_0, Q3_0, TQ1_8 and IQ2_P (if its palette is a
// multiple of small integers, as the packer writes it) use integers, other types fall back to gemv().
void gemv16(QType q, const uint8_t* w, uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1, const X16& x, float* y);

}  // namespace sub4::cpu
