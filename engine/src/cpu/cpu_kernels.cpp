#include "cpu/cpu_kernels.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace sub4::cpu {
namespace {

inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}
inline float half1(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
// 32 signed bytes . 32 floats, unreduced
inline __m256 dot32(__m256i q, const float* x) {
  const __m128i a = _mm256_castsi256_si128(q), b = _mm256_extracti128_si256(q, 1);
  __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), _mm256_loadu_ps(x));
  __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(a, 8))), _mm256_loadu_ps(x + 8));
  s0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), _mm256_loadu_ps(x + 16), s0);
  s1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))), _mm256_loadu_ps(x + 24), s1);
  return _mm256_add_ps(s0, s1);
}
inline __m256i unpack_q8(const uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline __m256i unpack_q4(const uint8_t* p) {
  const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), m = _mm_set1_epi8(15);
  return _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b, 4), m), _mm_and_si128(b, m)), _mm256_set1_epi8(8));
}
inline __m256i unpack_q3(const uint8_t* p) {
  uint64_t lo;
  uint32_t hi;
  std::memcpy(&lo, p, 8);
  std::memcpy(&hi, p + 8, 4);
  constexpr uint64_t M = 0x0707070707070707ull;
  const uint64_t g2 = (lo >> 48) | (uint64_t(hi) << 16);
  return _mm256_sub_epi8(_mm256_set_epi64x(static_cast<long long>(_pdep_u64(hi >> 8, M)), static_cast<long long>(_pdep_u64(g2, M)),
                                           static_cast<long long>(_pdep_u64(lo >> 24, M)), static_cast<long long>(_pdep_u64(lo, M))),
                         _mm256_set1_epi8(4));
}
struct TritLut {
  uint64_t v[256];
  TritLut() {
    for (int i = 0; i < 256; ++i) {
      int8_t b[8] = {};
      for (int j = 0, k = i; j < 5; ++j, k /= 3) b[j] = static_cast<int8_t>(k % 3 - 1);
      std::memcpy(&v[i], b, 8);
    }
  }
};
const TritLut kTrit;
inline void unpack_tq1(const uint8_t* p, int8_t* t /* >= 264 */) {
  for (int i = 0; i < 52; ++i) std::memcpy(t + i * 5, &kTrit.v[p[i]], 8);
}
constexpr size_t kTq1Block = 58;

inline __m256 dot32_iq2(const uint32_t* c, __m256 pal, const float* x) {
  const __m256i s0 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), s1 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
  const __m256i a = _mm256_set1_epi32(static_cast<int>(c[0])), b = _mm256_set1_epi32(static_cast<int>(c[1]));
  // permutevar uses the low 2 bits of every lane, so no masking is needed
  __m256 r0 = _mm256_mul_ps(_mm256_permutevar_ps(pal, _mm256_srlv_epi32(a, s0)), _mm256_loadu_ps(x));
  __m256 r1 = _mm256_mul_ps(_mm256_permutevar_ps(pal, _mm256_srlv_epi32(a, s1)), _mm256_loadu_ps(x + 8));
  r0 = _mm256_fmadd_ps(_mm256_permutevar_ps(pal, _mm256_srlv_epi32(b, s0)), _mm256_loadu_ps(x + 16), r0);
  r1 = _mm256_fmadd_ps(_mm256_permutevar_ps(pal, _mm256_srlv_epi32(b, s1)), _mm256_loadu_ps(x + 24), r1);
  return _mm256_add_ps(r0, r1);
}
}  // namespace

uint64_t payload_bytes(QType q, uint64_t rows, uint64_t cols) {
  const uint64_t n = rows * cols;
  switch (q) {
    case QType::F32: return n * 4;
    case QType::F16: case QType::BF16: return n * 2;
    case QType::Q8_0: return n / 32 * 34;
    case QType::Q4_0: return n / 32 * 18;
    case QType::Q3_0: return n / 32 * 14;
    case QType::TQ1_8: return n / 256 * kTq1Block;
    case QType::IQ2_P: return iq2p_bytes(rows, cols);
    default: throw std::runtime_error("unsupported weight qtype");
  }
}

void gemv(QType q, const uint8_t* w, uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1, const float* x, float* y) {
  switch (q) {
    case QType::Q8_0: case QType::Q4_0: case QType::Q3_0: {
      const bool q4 = q == QType::Q4_0, q8 = q == QType::Q8_0;
      const size_t bb = q8 ? 34 : q4 ? 18 : 14, nb = cols / 32;
      for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* p = w + size_t(r) * nb * bb;
        __m256 acc = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; ++b, p += bb)
          acc = _mm256_fmadd_ps(dot32(q8 ? unpack_q8(p + 2) : q4 ? unpack_q4(p + 2) : unpack_q3(p + 2), x + b * 32), _mm256_set1_ps(half1(p)), acc);
        y[r - r0] = hsum(acc);
      }
      return;
    }
    case QType::TQ1_8: {
      const size_t nb = cols / 256;
      alignas(32) int8_t t[272];
      for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* p = w + size_t(r) * nb * kTq1Block;
        __m256 acc = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; ++b, p += kTq1Block) {
          uint32_t subs;
          std::memcpy(&subs, p + 2, 4);
          const float d = half1(p) / 16.0f;
          unpack_tq1(p + 6, t);
          for (int s = 0; s < 8; ++s)
            acc = _mm256_fmadd_ps(dot32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + s * 32)), x + b * 256 + s * 32),
                                  _mm256_set1_ps(d * float((subs >> (4 * s) & 15) + 1)), acc);
        }
        y[r - r0] = hsum(acc);
      }
      return;
    }
    case QType::IQ2_P: {
      const Iq2pView v = iq2p_view(w, rows, cols);
      const __m256 pal = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(v.palette));
      const size_t nb = cols / 256;
      for (uint32_t r = r0; r < r1; ++r) {
        __m256 acc = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; ++b) {
          const size_t g = size_t(r) * nb + b;
          const float d = half1(reinterpret_cast<const uint8_t*>(v.d + g)) / 16.0f;
          for (int s = 0; s < 8; ++s)
            acc = _mm256_fmadd_ps(dot32_iq2(v.codes + g * 16 + s * 2, pal, x + b * 256 + s * 32),
                                  _mm256_set1_ps(d * float((v.subscales[g] >> (4 * s) & 15) + 1)), acc);
        }
        y[r - r0] = hsum(acc);
      }
      return;
    }
    case QType::BF16: {
      auto load = [](const uint8_t* p) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
      };
      for (uint32_t r = r0; r < r1; ++r) {
        const uint8_t* p = w + size_t(r) * cols * 2;
        __m256 a = _mm256_setzero_ps(), b = a;
        uint32_t i = 0;
        for (; i + 16 <= cols; i += 16) {
          a = _mm256_fmadd_ps(load(p + i * 2), _mm256_loadu_ps(x + i), a);
          b = _mm256_fmadd_ps(load(p + i * 2 + 16), _mm256_loadu_ps(x + i + 8), b);
        }
        float s = hsum(_mm256_add_ps(a, b));
        for (; i < cols; ++i) {
          uint16_t h;
          std::memcpy(&h, p + i * 2, 2);
          s += std::bit_cast<float>(uint32_t(h) << 16) * x[i];
        }
        y[r - r0] = s;
      }
      return;
    }
    case QType::F32: {
      for (uint32_t r = r0; r < r1; ++r) {
        const float* p = reinterpret_cast<const float*>(w) + size_t(r) * cols;
        __m256 a = _mm256_setzero_ps(), b = a;
        uint32_t i = 0;
        for (; i + 16 <= cols; i += 16) {
          a = _mm256_fmadd_ps(_mm256_loadu_ps(p + i), _mm256_loadu_ps(x + i), a);
          b = _mm256_fmadd_ps(_mm256_loadu_ps(p + i + 8), _mm256_loadu_ps(x + i + 8), b);
        }
        float s = hsum(_mm256_add_ps(a, b));
        for (; i < cols; ++i) s += p[i] * x[i];
        y[r - r0] = s;
      }
      return;
    }
    default: {
      std::vector<float> row(cols);
      for (uint32_t r = r0; r < r1; ++r) {
        dequant_row(q, w, rows, cols, r, row.data());
        gemv(QType::F32, reinterpret_cast<const uint8_t*>(row.data()), 1, cols, 0, 1, x, y + (r - r0));
      }
    }
  }
}

void X16::set(const float* src, uint32_t n) {
  v.resize((n + 15) / 16 * 16);
  scale.resize((n + 255) / 256);
  x.assign(src, src + n);
  for (uint32_t b = 0; b < n; b += 256) {
    const uint32_t e = std::min(n, b + 256);
    float mx = 0;
    for (uint32_t i = b; i < e; ++i) mx = std::max(mx, std::fabs(src[i]));
    const float s = mx / 32767.0f, inv = s > 0 ? 1.0f / s : 0.0f;
    scale[b / 256] = s;
    for (uint32_t i = b; i < e; ++i) v[i] = static_cast<int16_t>(std::clamp(std::nearbyint(src[i] * inv), -32767.0f, 32767.0f));
  }
}

namespace {
// Per 16 values: which byte holds the code, and the multiplier that isolates it in a 16-bit lane.
struct Iso { alignas(32) uint8_t sh[32]; alignas(32) uint16_t mul[16]; };
struct Isos {
  Iso q3[2];    // values 0-15 from bytes 0-7, values 16-31 from bytes 4-11 of the 12-byte payload
  Iso tq1[16];  // half segment h (16 values) of a 256-value block, from the 8 bytes at (h / 2 * 32) / 5
  Isos() {
    for (int h = 0; h < 2; ++h)
      for (int i = 0; i < 16; ++i) {
        const int bit = (h * 16 + i) * 3 - h * 32;  // move the 3 bits to the top of the lane
        q3[h].sh[i * 2] = static_cast<uint8_t>(bit / 8);
        q3[h].sh[i * 2 + 1] = static_cast<uint8_t>(bit / 8 + 1 < 8 ? bit / 8 + 1 : 0x80);
        q3[h].mul[i] = static_cast<uint16_t>(1u << (13 - bit % 8));
      }
    static constexpr uint16_t m[5] = {21846, 7282, 2428, 810, 270};  // ceil(65536 / 3^(j+1))
    for (int h = 0; h < 16; ++h)
      for (int i = 0; i < 16; ++i) {
        const int k = h * 16 + i, base = h / 2 * 32 / 5;
        tq1[h].sh[i * 2] = static_cast<uint8_t>(k / 5 - base);
        tq1[h].sh[i * 2 + 1] = 0x80;  // zero
        tq1[h].mul[i] = m[k % 5];
      }
  }
};
const Isos kIso;
constexpr float kSub[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
inline __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
inline __m256i bcast64(const uint8_t* p) {
  long long v;
  std::memcpy(&v, p, 8);
  return _mm256_set1_epi64x(v);
}
inline __m256i lanes(__m256i bytes, const Iso& t) {
  return _mm256_mullo_epi16(_mm256_shuffle_epi8(bytes, load256(t.sh)), load256(t.mul));
}
// the kernels return sum(code * x16) over 32 values as 8 partial int32 sums
inline __m256i sum_q4(const uint8_t* p, const int16_t* x) {
  const __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), z = _mm256_set1_epi16(8);
  const __m256i lo = _mm256_sub_epi16(_mm256_and_si256(b, _mm256_set1_epi16(15)), z), hi = _mm256_sub_epi16(_mm256_srli_epi16(b, 4), z);
  return _mm256_add_epi32(_mm256_madd_epi16(lo, load256(x)), _mm256_madd_epi16(hi, load256(x + 16)));
}
inline __m256i sum_q3(const uint8_t* p, const int16_t* x) {
  const __m256i z = _mm256_set1_epi16(4);
  const __m256i lo = _mm256_sub_epi16(_mm256_srli_epi16(lanes(bcast64(p), kIso.q3[0]), 13), z);
  const __m256i hi = _mm256_sub_epi16(_mm256_srli_epi16(lanes(bcast64(p + 4), kIso.q3[1]), 13), z);
  return _mm256_add_epi32(_mm256_madd_epi16(lo, load256(x)), _mm256_madd_epi16(hi, load256(x + 16)));
}
inline __m256i sum_tq1(const uint8_t* p, int seg, const int16_t* x) {
  // digit j of b in base 3 = floor(3 * frac(b / 3^(j+1)))
  const __m256i b = bcast64(p + seg * 32 / 5), three = _mm256_set1_epi16(3), one = _mm256_set1_epi16(1);
  const __m256i lo = _mm256_sub_epi16(_mm256_mulhi_epu16(lanes(b, kIso.tq1[seg * 2]), three), one);
  const __m256i hi = _mm256_sub_epi16(_mm256_mulhi_epu16(lanes(b, kIso.tq1[seg * 2 + 1]), three), one);
  return _mm256_add_epi32(_mm256_madd_epi16(lo, load256(x)), _mm256_madd_epi16(hi, load256(x + 16)));
}
inline __m256i sum_bytes(__m256i q, const int16_t* x) {  // 32 signed bytes; at most 127 * 32767 * 32 in total, which fits
  return _mm256_add_epi32(_mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)), load256(x)),
                          _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(q, 1)), load256(x + 16)));
}
// The palette as unit * signed bytes, placed so that a code can be looked up at bits 0-1 or 2-3 of an index.
bool palette_lut(const float* pal, __m256i& lut, float& unit) {
  float mx = 0;
  for (int i = 0; i < 4; ++i) mx = std::max(mx, std::fabs(pal[i]));
  unit = mx / 127.0f;
  alignas(16) int8_t t[16] = {};
  for (int i = 0; i < 4 && mx > 0; ++i) {
    const float r = pal[i] / unit, n = std::nearbyint(r);
    if (std::fabs(r - n) > 1e-4f) return false;
    t[i] = t[i * 4] = static_cast<int8_t>(n);
  }
  lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(t)));
  return true;
}
inline __m256i unpack_iq2(const uint8_t* p, __m256i lut) {  // 8 bytes of codes -> 32 palette bytes
  const __m256i rep = _mm256_setr_epi8(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
  const __m256i v = _mm256_shuffle_epi8(bcast64(p), rep);
  return _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_blend_epi16(v, _mm256_srli_epi16(v, 4), 0xAA), _mm256_set1_epi32(0x0C030C03)));
}
}  // namespace

void gemv16(QType q, const uint8_t* w, uint32_t rows, uint32_t cols, uint32_t r0, uint32_t r1, const X16& x, float* y) {
  const int16_t* xv = x.v.data();
  const float*   xs = x.scale.data();
  float          pal_unit = 0;
  if (x.exact) return gemv(q, w, rows, cols, r0, r1, x.x.data(), y);
  if (q == QType::Q8_0 || q == QType::Q4_0 || q == QType::Q3_0) {
    const bool q4 = q == QType::Q4_0, q8 = q == QType::Q8_0;
    const size_t bb = q8 ? 34 : q4 ? 18 : 14, nb = cols / 32;
    for (uint32_t r = r0; r < r1; ++r) {
      const uint8_t* p = w + size_t(r) * nb * bb;
      __m256 acc = _mm256_setzero_ps();
      for (size_t b = 0; b < nb; ++b, p += bb) {
        const __m256i s = q8 ? sum_bytes(unpack_q8(p + 2), xv + b * 32) : q4 ? sum_q4(p + 2, xv + b * 32) : sum_q3(p + 2, xv + b * 32);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(half1(p) * xs[b / 8]), acc);
      }
      y[r - r0] = hsum(acc);
    }
  } else if (q == QType::TQ1_8) {
    const size_t nb = cols / 256;
    for (uint32_t r = r0; r < r1; ++r) {
      const uint8_t* p = w + size_t(r) * nb * kTq1Block;
      __m256 acc = _mm256_setzero_ps();
      for (size_t b = 0; b < nb; ++b, p += kTq1Block) {
        uint32_t subs;
        std::memcpy(&subs, p + 2, 4);
        __m256 s = _mm256_setzero_ps();
        for (int g = 0; g < 8; ++g)
          s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_tq1(p + 6, g, xv + b * 256 + g * 32)), _mm256_broadcast_ss(&kSub[subs >> (4 * g) & 15]), s);
        acc = _mm256_fmadd_ps(s, _mm256_set1_ps(half1(p) / 16.0f * xs[b]), acc);
      }
      y[r - r0] = hsum(acc);
    }
  } else if (__m256i lut; q == QType::IQ2_P && palette_lut(iq2p_view(w, rows, cols).palette, lut, pal_unit)) {
    const Iq2pView v = iq2p_view(w, rows, cols);
    const size_t nb = cols / 256;
    for (uint32_t r = r0; r < r1; ++r) {
      __m256 acc = _mm256_setzero_ps();
      for (size_t b = 0; b < nb; ++b) {
        const size_t   g = size_t(r) * nb + b;
        const uint32_t subs = v.subscales[g];
        const auto*    c = reinterpret_cast<const uint8_t*>(v.codes + g * 16);
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < 8; ++k)
          s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_bytes(unpack_iq2(c + k * 8, lut), xv + b * 256 + k * 32)), _mm256_broadcast_ss(&kSub[subs >> (4 * k) & 15]), s);
        acc = _mm256_fmadd_ps(s, _mm256_set1_ps(half1(reinterpret_cast<const uint8_t*>(v.d + g)) / 16.0f * pal_unit * xs[b]), acc);
      }
      y[r - r0] = hsum(acc);
    }
  } else {
    gemv(q, w, rows, cols, r0, r1, x.x.data(), y);
  }
}

void dequant_row(QType q, const uint8_t* w, uint32_t rows, uint32_t cols, uint32_t row, float* out) {
  const size_t first = size_t(row) * cols;
  auto put = [](__m256i v, float d, float* o) {
    alignas(32) int8_t t[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), v);
    for (int i = 0; i < 32; ++i) o[i] = t[i] * d;
  };
  switch (q) {
    case QType::F32: std::memcpy(out, w + first * 4, size_t(cols) * 4); return;
    case QType::F16: for (uint32_t i = 0; i < cols; ++i) out[i] = half1(w + (first + i) * 2); return;
    case QType::BF16:
      for (uint32_t i = 0; i < cols; ++i) {
        uint16_t h;
        std::memcpy(&h, w + (first + i) * 2, 2);
        const uint32_t u = uint32_t(h) << 16;
        std::memcpy(out + i, &u, 4);
      }
      return;
    case QType::Q8_0: for (uint32_t b = 0; b < cols / 32; ++b) { const uint8_t* p = w + (first / 32 + b) * 34; put(unpack_q8(p + 2), half1(p), out + b * 32); } return;
    case QType::Q4_0: for (uint32_t b = 0; b < cols / 32; ++b) { const uint8_t* p = w + (first / 32 + b) * 18; put(unpack_q4(p + 2), half1(p), out + b * 32); } return;
    case QType::Q3_0: for (uint32_t b = 0; b < cols / 32; ++b) { const uint8_t* p = w + (first / 32 + b) * 14; put(unpack_q3(p + 2), half1(p), out + b * 32); } return;
    case QType::TQ1_8:
      for (uint32_t b = 0; b < cols / 256; ++b) {
        const uint8_t* p = w + (first / 256 + b) * kTq1Block;
        int8_t t[272];
        uint32_t subs;
        std::memcpy(&subs, p + 2, 4);
        unpack_tq1(p + 6, t);
        for (int i = 0; i < 256; ++i) out[b * 256 + i] = t[i] * (half1(p) / 16.0f * float((subs >> (i / 32 * 4) & 15) + 1));
      }
      return;
    case QType::IQ2_P: {
      const Iq2pView v = iq2p_view(w, rows, cols);
      for (uint32_t i = 0; i < cols; ++i) {
        const size_t k = first + i, g = k / 256;
        out[i] = v.palette[v.codes[k / 16] >> (k % 16 * 2) & 3] * half1(reinterpret_cast<const uint8_t*>(v.d + g)) *
                 float((v.subscales[g] >> (k % 256 / 32 * 4) & 15) + 1) / 16.0f;
      }
      return;
    }
    default: throw std::runtime_error("dequant_row: unsupported qtype");
  }
}

GpuType gpu_type(QType q) {
  switch (q) {
    case QType::Q8_0: return GpuType::Q8;
    case QType::Q4_0: return GpuType::Q4;
    case QType::Q3_0: return GpuType::Q3;
    case QType::IQ2_P: case QType::TQ1_8: return GpuType::IQ2;
    default: return GpuType::F32;
  }
}

uint64_t gpu_words(QType q, uint64_t rows, uint64_t cols) {
  const uint64_t n = rows * cols, nb = n / 32;
  switch (gpu_type(q)) {
    case GpuType::Q8: return nb * 8 + (nb + 1) / 2;
    case GpuType::Q4: return nb * 4 + (nb + 1) / 2;
    case GpuType::Q3: return nb * 3 + (nb + 1) / 2;
    case GpuType::IQ2: return iq2p_bytes(rows, cols) / 4;
    default: return n;
  }
}

void to_gpu(QType q, const uint8_t* src, uint64_t rows, uint64_t cols, uint32_t* dst) {
  const uint64_t n = rows * cols, nb = n / 32;
  switch (q) {
    case QType::Q8_0: {
      auto* d = reinterpret_cast<uint16_t*>(dst + nb * 8);
      if (nb & 1) d[nb] = 0;
      for (uint64_t b = 0; b < nb; ++b, src += 34) {
        std::memcpy(d + b, src, 2);
        std::memcpy(dst + b * 8, src + 2, 32);
      }
      return;
    }
    case QType::Q4_0: {
      auto* d = reinterpret_cast<uint16_t*>(dst + nb * 4);
      if (nb & 1) d[nb] = 0;
      const __m128i m = _mm_set1_epi8(15), k = _mm_set1_epi16(0x1001);  // lo + hi * 16
      for (uint64_t b = 0; b < nb; ++b, src += 18) {
        std::memcpy(d + b, src, 2);
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2));
        const __m128i lo = _mm_and_si128(v, m), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b * 4), _mm_packus_epi16(_mm_maddubs_epi16(lo, k), _mm_maddubs_epi16(hi, k)));
      }
      return;
    }
    case QType::Q3_0: {
      auto* d = reinterpret_cast<uint16_t*>(dst + nb * 3);
      if (nb & 1) d[nb] = 0;
      for (uint64_t b = 0; b < nb; ++b, src += 14) {
        std::memcpy(d + b, src, 2);
        std::memcpy(dst + b * 3, src + 2, 12);
      }
      return;
    }
    case QType::IQ2_P: std::memcpy(dst, src, iq2p_bytes(rows, cols)); return;
    case QType::TQ1_8: {
      const uint64_t bb = n / 256;
      const float pal[4] = {-1.0f, 0.0f, 1.0f, 0.0f};
      std::memcpy(dst, pal, 16);
      uint32_t* codes = dst + 4;
      uint32_t* subs = codes + bb * 16;
      auto* d = reinterpret_cast<uint16_t*>(subs + bb);
      if (bb & 1) d[bb] = 0;
      for (uint64_t b = 0; b < bb; ++b, src += kTq1Block) {
        std::memcpy(d + b, src, 2);
        std::memcpy(subs + b, src + 2, 4);
        int8_t t[272];
        unpack_tq1(src + 6, t);
        for (int i = 0; i < 16; ++i) {
          const __m128i v = _mm_add_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t + i * 16)), _mm_set1_epi8(1));
          uint64_t a[2];
          _mm_storeu_si128(reinterpret_cast<__m128i*>(a), v);
          codes[b * 16 + i] = static_cast<uint32_t>(_pext_u64(a[0], 0x0303030303030303ull) | _pext_u64(a[1], 0x0303030303030303ull) << 16);
        }
      }
      return;
    }
    default:
      for (uint64_t r = 0; r < rows; ++r)
        dequant_row(q, src, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), static_cast<uint32_t>(r), reinterpret_cast<float*>(dst) + r * cols);
  }
}

void hadamard(const float* x, float* y, uint32_t n) {
  const __m256 s = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(n)));
  for (uint32_t i = 0; i < n; i += 8) {  // strides 1, 2 and 4 inside one register
    __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), s);
    v = _mm256_addsub_ps(_mm256_moveldup_ps(v), _mm256_movehdup_ps(v));  // even lanes a - b, odd lanes a + b
    v = _mm256_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));  // -> a + b, a - b
    const __m256 lo2 = _mm256_permute_ps(v, _MM_SHUFFLE(1, 0, 1, 0)), hi2 = _mm256_permute_ps(v, _MM_SHUFFLE(3, 2, 3, 2));
    v = _mm256_add_ps(lo2, _mm256_xor_ps(hi2, _mm256_setr_ps(0.f, 0.f, -0.f, -0.f, 0.f, 0.f, -0.f, -0.f)));
    const __m256 lo4 = _mm256_permute2f128_ps(v, v, 0x00), hi4 = _mm256_permute2f128_ps(v, v, 0x11);
    _mm256_storeu_ps(y + i, _mm256_add_ps(lo4, _mm256_xor_ps(hi4, _mm256_setr_ps(0.f, 0.f, 0.f, 0.f, -0.f, -0.f, -0.f, -0.f))));
  }
  for (uint32_t h = 8; h < n; h *= 2)
    for (uint32_t i = 0; i < n; i += 2 * h)
      for (uint32_t j = i; j < i + h; j += 8) {
        const __m256 a = _mm256_loadu_ps(y + j), b = _mm256_loadu_ps(y + j + h);
        _mm256_storeu_ps(y + j, _mm256_add_ps(a, b));
        _mm256_storeu_ps(y + j + h, _mm256_sub_ps(a, b));
      }
}

void silu_mul(const float* g, const float* u, float* out, uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) out[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
}
void axpy(float a, const float* x, float* y, uint32_t n) {
  const __m256 va = _mm256_set1_ps(a);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
  for (; i < n; ++i) y[i] += a * x[i];
}

}  // namespace sub4::cpu
