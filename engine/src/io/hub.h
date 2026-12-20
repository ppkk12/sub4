// Downloads a model from Hugging Face without any other tool: resumable, checked against the published SHA-256.
#pragma once
#include <cstdint>
#include <string>

namespace sub4::io {

// Number of pieces NTFS keeps the file in, 0 if unknown.
uint64_t file_extents(const std::wstring& path);
// True if reading 1 MiB at random places would often cross a border between pieces.
bool badly_fragmented(uint64_t extents, uint64_t bytes);

// Brings FILE of REPO ("owner/name") to dir\FILE. A file that is already there is kept, also without a network.
// An interrupted download continues from dir\FILE.part. HF_ENDPOINT replaces https://huggingface.co.
bool hub_fetch(const std::string& repo, const std::string& file, const std::wstring& dir, std::string* err);

}  // namespace sub4::io
