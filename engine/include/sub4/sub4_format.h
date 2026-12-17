// .sub4 container format v3 (v2 added QType::I64, v3 Q8_0 and kHadamard; v2 files stay readable). Mirror of packer/sub4_format.py: change both together.
#pragma once
#include <cstddef>
#include <cstdint>

namespace sub4 {

inline constexpr char     kMagic[4]        = {'S', 'U', 'B', '4'};
inline constexpr uint32_t kVersion         = 3;
inline constexpr uint32_t kMinVersion      = 2;
inline constexpr uint32_t kAlign           = 4096;
inline constexpr uint32_t kHeaderBytes     = 4096;
inline constexpr uint32_t kChunkEntryBytes = 64;
inline constexpr uint32_t kHeaderCrcOffset = kHeaderBytes - 4;
inline constexpr uint32_t kNone            = 0xFFFFFFFFu;

enum class Kind : uint32_t {
  Invalid = 0, Embed = 1, Norm = 2, Attn = 3, SharedExpert = 4, Router = 5, Expert = 6, Mtp = 7,
  PleHot = 8, PleHotIndex = 9, PleCold = 10, LmHead = 11, Other = 12,
};

enum class QType : uint16_t {
  F32 = 0, F16 = 1, BF16 = 2, U32 = 3, I64 = 4, Q4_0 = 10, Q3_0 = 11, IQ2_P = 12, TQ1_8 = 13,
  Q8_0 = 14,  // 32 values: f16 d, 32 signed bytes; x = q * d
};

enum Flag : uint16_t { kPinVram = 1, kPinRam = 2, kDirectIo = 4, kPruned = 8,
  kHadamard = 16,  // stored weights are W H: y = stored . (H x), H = orthonormal Walsh-Hadamard of `cols` values
};
enum Proj : uint32_t { kGate = 0, kUp = 1, kDown = 2 };

#pragma pack(push, 1)
struct FileHeader {
  char     magic[4];
  uint32_t version;
  uint32_t header_bytes;
  uint32_t alignment;
  uint64_t file_bytes;
  uint64_t chunk_table_offset;
  uint32_t chunk_count;
  uint32_t chunk_entry_bytes;
  uint64_t meta_offset;
  uint64_t meta_bytes;
  uint32_t n_layers;
  uint32_t n_experts;
  uint32_t n_active;
  uint32_t hidden;
  uint32_t moe_inter;
  uint32_t vocab;
  uint64_t ple_rows;
  uint32_t ple_row_bytes;
  uint32_t ple_hot_rows;
  uint32_t ple_qtype;
  uint32_t flags;
};
struct ChunkEntry {
  uint32_t kind;
  uint16_t qtype;
  uint16_t flags;
  uint32_t layer;
  uint32_t expert;
  uint32_t tensor_id;
  uint32_t crc32;
  uint64_t offset;
  uint64_t bytes;
  uint64_t raw_bytes;
  uint32_t rows;
  uint32_t cols;
  uint32_t proj;
  uint32_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(FileHeader) == 104);
static_assert(offsetof(FileHeader, file_bytes) == 16);
static_assert(offsetof(FileHeader, ple_rows) == 80);
static_assert(sizeof(ChunkEntry) == kChunkEntryBytes);
static_assert(offsetof(ChunkEntry, offset) == 24);

// IQ2_P: 256 values per block, 8 sub-blocks of 32. SoA payload:
//   [palette f32 x4][codes u32 x n/16][subscales u32 x nb][d f16 x nb, padded to 4 bytes]
//   value = d * (s + 1) / 16 * palette[code]
struct Iq2pView {
  const float*    palette;
  const uint32_t* codes;
  const uint32_t* subscales;
  const uint16_t* d;  // fp16 bits
  uint64_t        n_blocks;
};

inline uint64_t iq2p_bytes(uint64_t rows, uint64_t cols) {
  const uint64_t n = rows * cols, nb = n / 256;
  return 16 + n / 16 * 4 + nb * 4 + (nb * 2 + 3) / 4 * 4;
}

inline Iq2pView iq2p_view(const void* payload, uint64_t rows, uint64_t cols) {
  const auto* p = static_cast<const uint8_t*>(payload);
  const uint64_t n = rows * cols, nb = n / 256;
  Iq2pView v{};
  v.palette   = reinterpret_cast<const float*>(p);
  v.codes     = reinterpret_cast<const uint32_t*>(p + 16);
  v.subscales = reinterpret_cast<const uint32_t*>(p + 16 + n / 16 * 4);
  v.d         = reinterpret_cast<const uint16_t*>(p + 16 + n / 16 * 4 + nb * 4);
  v.n_blocks  = nb;
  return v;
}

uint32_t crc32(const void* data, size_t n, uint32_t crc = 0);
float    half_to_float(uint16_t h);
uint16_t float_to_half(float f);

}  // namespace sub4
