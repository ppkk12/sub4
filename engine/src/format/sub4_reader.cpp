#include "format/sub4_reader.h"

#include <cstring>

namespace sub4 {

namespace {
uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
uint64_t align_down(uint64_t x, uint64_t a) { return x / a * a; }

bool read_range(const io::DirectFile& f, uint64_t off, uint64_t len, std::vector<uint8_t>& out, std::string* err) {
  const uint32_t sec = f.sector();
  const uint64_t a0 = align_down(off, sec), a1 = align_up(off + len, sec);
  io::AlignedBuffer b(static_cast<size_t>(a1 - a0));
  if (!b.data()) {
    if (err) *err = "out of memory";
    return false;
  }
  if (!f.read_aligned(a0, b.data(), static_cast<uint32_t>(a1 - a0), err)) return false;
  out.assign(b.data() + (off - a0), b.data() + (off - a0) + len);
  return true;
}
}  // namespace

bool Sub4File::open(const std::wstring& path, std::string* err) {
  if (!file_.open(path, err)) return false;
  std::vector<uint8_t> h;
  if (!read_range(file_, 0, kHeaderBytes, h, err)) return false;
  uint32_t stored;
  std::memcpy(&stored, h.data() + kHeaderCrcOffset, 4);
  if (crc32(h.data(), kHeaderCrcOffset) != stored) {
    if (err) *err = "header CRC mismatch";
    return false;
  }
  std::memcpy(&hdr_, h.data(), sizeof(hdr_));
  if (std::memcmp(hdr_.magic, kMagic, 4) != 0 || hdr_.version < kMinVersion || hdr_.version > kVersion || hdr_.alignment != kAlign ||
      hdr_.chunk_entry_bytes != kChunkEntryBytes) {
    if (err) *err = "not a sub4 v2 file";
    return false;
  }
  if (hdr_.file_bytes != file_.size()) {
    if (err) *err = "file size does not match header (truncated?)";
    return false;
  }
  std::vector<uint8_t> t;
  if (!read_range(file_, hdr_.chunk_table_offset, uint64_t(hdr_.chunk_count) * kChunkEntryBytes, t, err)) return false;
  chunks_.resize(hdr_.chunk_count);
  if (!t.empty()) std::memcpy(chunks_.data(), t.data(), t.size());
  std::vector<uint8_t> m;
  if (!read_range(file_, hdr_.meta_offset, hdr_.meta_bytes, m, err)) return false;
  meta_.assign(m.begin(), m.end());
  for (const auto& c : chunks_) {
    if (c.bytes && (c.offset % kAlign || c.offset + c.bytes > hdr_.file_bytes || c.raw_bytes > c.bytes)) {
      if (err) *err = "bad chunk geometry, tensor_id=" + std::to_string(c.tensor_id);
      return false;
    }
  }
  return true;
}

bool Sub4File::read_chunk(const ChunkEntry& c, io::AlignedBuffer& out, std::string* err, bool verify_crc) const {
  if (c.bytes == 0) {
    out.reset(0);
    return true;
  }
  out.reset(static_cast<size_t>(c.bytes));
  if (!out.data()) {
    if (err) *err = "out of memory";
    return false;
  }
  constexpr uint64_t kStep = 64ull << 20;
  for (uint64_t done = 0; done < c.bytes; done += kStep) {
    const uint64_t n = c.bytes - done < kStep ? c.bytes - done : kStep;
    if (!file_.read_aligned(c.offset + done, out.data() + done, static_cast<uint32_t>(n), err)) return false;
  }
  if (verify_crc && crc32(out.data(), static_cast<size_t>(c.raw_bytes)) != c.crc32) {
    if (err) *err = "chunk CRC mismatch, tensor_id=" + std::to_string(c.tensor_id);
    return false;
  }
  return true;
}

std::vector<const ChunkEntry*> Sub4File::find(Kind kind, uint32_t layer, uint32_t expert, uint32_t proj) const {
  std::vector<const ChunkEntry*> r;
  for (const auto& c : chunks_) {
    if (c.kind != static_cast<uint32_t>(kind)) continue;
    if (layer != kNone && c.layer != layer) continue;
    if (expert != kNone && c.expert != expert) continue;
    if (proj != kNone && c.proj != proj) continue;
    r.push_back(&c);
  }
  return r;
}

}  // namespace sub4
