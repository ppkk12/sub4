// Reads the .sub4 header, chunk table and meta JSON through Direct I/O (no mmap, no page cache).
#pragma once
#include <string>
#include <vector>

#include "io/direct_io.h"
#include "sub4/sub4_format.h"

namespace sub4 {

class Sub4File {
 public:
  bool open(const std::wstring& path, std::string* err);

  const FileHeader&              header() const { return hdr_; }
  const std::vector<ChunkEntry>& chunks() const { return chunks_; }
  const std::string&             meta_json() const { return meta_; }
  const io::DirectFile&          file() const { return file_; }

  // Reads a whole chunk payload into `out` (resized to chunk.bytes, sector aligned) and checks CRC32.
  bool read_chunk(const ChunkEntry& c, io::AlignedBuffer& out, std::string* err, bool verify_crc = true) const;

  std::vector<const ChunkEntry*> find(Kind kind, uint32_t layer = kNone, uint32_t expert = kNone,
                                      uint32_t proj = kNone) const;

 private:
  io::DirectFile          file_;
  FileHeader              hdr_{};
  std::vector<ChunkEntry> chunks_;
  std::string             meta_;
};

}  // namespace sub4
