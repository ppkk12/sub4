"""Definition of the .sub4 container format (v3).

v2: adds QType.I64 (raw int64 tensors, e.g. hash multipliers of the N-gram PLE).
v3: adds QType.Q8_0 and Flag.HADAMARD. v2 files stay readable: v3 only adds values.

This file and engine/include/sub4/sub4_format.h are the two sources of truth.
Change them together and bump SUB4_VERSION.

Layout (all integers little-endian, every chunk starts on a 4096-byte boundary):

    0       FileHeader            4096 bytes, zero padded, CRC32 of bytes [0, 4092) at 4092
    4096    ChunkEntry[count]     64 bytes each, then zero padded to 4096
    meta    Meta JSON (UTF-8)     then zero padded to 4096
    ...     chunk payloads        each 4096 aligned, `bytes` = raw_bytes rounded up to 4096
"""
from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass, field
from typing import BinaryIO

SUB4_MAGIC = b"SUB4"
SUB4_VERSION = 3
SUB4_READABLE = (2, 3)
SUB4_ALIGN = 4096
SUB4_HEADER_BYTES = 4096
SUB4_CHUNK_ENTRY_BYTES = 64
SUB4_NONE = 0xFFFFFFFF


class Kind:
    INVALID = 0
    EMBED = 1
    NORM = 2
    ATTN = 3            # per-layer common weights (attention / GDN / layer misc)
    SHARED_EXPERT = 4
    ROUTER = 5
    EXPERT = 6
    MTP = 7
    PLE_HOT = 8         # RAM-pinned copy of frequent PLE rows
    PLE_HOT_INDEX = 9   # sorted uint32 keys of PLE_HOT rows
    PLE_COLD = 10       # full PLE table, read with Direct I/O
    LM_HEAD = 11
    OTHER = 12

    NAMES = {
        0: "INVALID", 1: "EMBED", 2: "NORM", 3: "ATTN", 4: "SHARED_EXPERT", 5: "ROUTER",
        6: "EXPERT", 7: "MTP", 8: "PLE_HOT", 9: "PLE_HOT_INDEX", 10: "PLE_COLD",
        11: "LM_HEAD", 12: "OTHER",
    }


class QType:
    F32 = 0
    F16 = 1
    BF16 = 2
    U32 = 3       # raw uint32 array (indices)
    I64 = 4       # raw int64 array (stored exactly, never quantized)
    Q4_0 = 10
    Q3_0 = 11
    IQ2_P = 12
    TQ1_8 = 13
    Q8_0 = 14

    NAMES = {0: "F32", 1: "F16", 2: "BF16", 3: "U32", 4: "I64", 10: "Q4_0", 11: "Q3_0", 12: "IQ2_P", 13: "TQ1_8", 14: "Q8_0"}
    BY_NAME = {v.lower(): k for k, v in NAMES.items()}


class Flag:
    PIN_VRAM = 1
    PIN_RAM = 2
    DIRECT_IO = 4
    PRUNED = 8
    HADAMARD = 16  # stored weights are W H: y = W x = stored . (H x), H = orthonormal Walsh-Hadamard of `cols` values


class Proj:
    NONE = SUB4_NONE
    GATE = 0
    UP = 1
    DOWN = 2


# --------------------------------------------------------------------------- header
# fmt: magic, version, header_bytes, alignment, file_bytes, chunk_table_offset,
#      chunk_count, chunk_entry_bytes, meta_offset, meta_bytes,
#      n_layers, n_experts, n_active, hidden, moe_inter, vocab,
#      ple_rows, ple_row_bytes, ple_hot_rows, ple_qtype, flags
HEADER_FMT = "<4sIIIQQIIQQIIIIIIQIIII"
HEADER_STRUCT = struct.Struct(HEADER_FMT)
assert HEADER_STRUCT.size == 104, HEADER_STRUCT.size
HEADER_CRC_OFFSET = SUB4_HEADER_BYTES - 4

# fmt: kind, qtype, flags, layer, expert, tensor_id, crc32, offset, bytes, raw_bytes,
#      rows, cols, proj, reserved
CHUNK_FMT = "<IHHIIIIQQQIIII"
CHUNK_STRUCT = struct.Struct(CHUNK_FMT)
assert CHUNK_STRUCT.size == SUB4_CHUNK_ENTRY_BYTES, CHUNK_STRUCT.size


def align_up(x: int, a: int = SUB4_ALIGN) -> int:
    return (x + a - 1) // a * a


def crc32(data: bytes | memoryview, value: int = 0) -> int:
    return zlib.crc32(data, value) & 0xFFFFFFFF


@dataclass
class FileHeader:
    file_bytes: int = 0
    chunk_table_offset: int = SUB4_HEADER_BYTES
    chunk_count: int = 0
    meta_offset: int = 0
    meta_bytes: int = 0
    n_layers: int = 0
    n_experts: int = 0
    n_active: int = 0
    hidden: int = 0
    moe_inter: int = 0
    vocab: int = 0
    ple_rows: int = 0
    ple_row_bytes: int = 0
    ple_hot_rows: int = 0
    ple_qtype: int = 0
    flags: int = 0
    version: int = SUB4_VERSION

    def pack(self) -> bytes:
        body = HEADER_STRUCT.pack(
            SUB4_MAGIC, self.version, SUB4_HEADER_BYTES, SUB4_ALIGN, self.file_bytes,
            self.chunk_table_offset, self.chunk_count, SUB4_CHUNK_ENTRY_BYTES,
            self.meta_offset, self.meta_bytes,
            self.n_layers, self.n_experts, self.n_active, self.hidden, self.moe_inter, self.vocab,
            self.ple_rows, self.ple_row_bytes, self.ple_hot_rows, self.ple_qtype, self.flags,
        )
        buf = bytearray(SUB4_HEADER_BYTES)
        buf[: len(body)] = body
        struct.pack_into("<I", buf, HEADER_CRC_OFFSET, crc32(bytes(buf[:HEADER_CRC_OFFSET])))
        return bytes(buf)

    @classmethod
    def unpack(cls, buf: bytes) -> "FileHeader":
        if len(buf) < SUB4_HEADER_BYTES:
            raise ValueError("short header")
        (magic, version, header_bytes, alignment, file_bytes, cto, cc, ceb, mo, mb,
         nl, ne, na, hid, mi, voc, pr, prb, phr, pq, flags) = HEADER_STRUCT.unpack_from(buf, 0)
        if magic != SUB4_MAGIC:
            raise ValueError(f"bad magic {magic!r}")
        if version not in SUB4_READABLE:
            raise ValueError(f"unsupported version {version}")
        if header_bytes != SUB4_HEADER_BYTES or alignment != SUB4_ALIGN or ceb != SUB4_CHUNK_ENTRY_BYTES:
            raise ValueError("unexpected header geometry")
        (stored,) = struct.unpack_from("<I", buf, HEADER_CRC_OFFSET)
        if stored != crc32(bytes(buf[:HEADER_CRC_OFFSET])):
            raise ValueError("header CRC mismatch")
        return cls(file_bytes, cto, cc, mo, mb, nl, ne, na, hid, mi, voc, pr, prb, phr, pq, flags, version)


@dataclass
class ChunkEntry:
    kind: int
    qtype: int
    flags: int = 0
    layer: int = SUB4_NONE
    expert: int = SUB4_NONE
    tensor_id: int = SUB4_NONE
    crc32: int = 0
    offset: int = 0
    bytes: int = 0
    raw_bytes: int = 0
    rows: int = 0
    cols: int = 0
    proj: int = SUB4_NONE
    reserved: int = 0
    name: str = field(default="", compare=False)  # not stored in the table; lives in meta

    def pack(self) -> bytes:
        return CHUNK_STRUCT.pack(
            self.kind, self.qtype, self.flags, self.layer, self.expert, self.tensor_id, self.crc32,
            self.offset, self.bytes, self.raw_bytes, self.rows, self.cols, self.proj, self.reserved,
        )

    @classmethod
    def unpack(cls, buf: bytes | memoryview, off: int = 0) -> "ChunkEntry":
        v = CHUNK_STRUCT.unpack_from(buf, off)
        return cls(*v)


def write_padding(f: BinaryIO, to_offset: int) -> None:
    pos = f.tell()
    if pos > to_offset:
        raise ValueError(f"overrun: at {pos}, expected <= {to_offset}")
    if pos < to_offset:
        f.write(b"\0" * (to_offset - pos))


class Sub4Reader:
    """Small reader used by tests and tools (not the engine's I/O path)."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            self.header = FileHeader.unpack(f.read(SUB4_HEADER_BYTES))
            f.seek(self.header.chunk_table_offset)
            table = f.read(self.header.chunk_count * SUB4_CHUNK_ENTRY_BYTES)
            self.chunks = [ChunkEntry.unpack(table, i * SUB4_CHUNK_ENTRY_BYTES)
                           for i in range(self.header.chunk_count)]
            f.seek(self.header.meta_offset)
            self.meta = json.loads(f.read(self.header.meta_bytes).decode("utf-8"))
        for c, name in zip(self.chunks, self.meta.get("chunk_names", [])):
            c.name = name

    def read_chunk(self, c: ChunkEntry, verify: bool = True) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(c.offset)
            data = f.read(c.raw_bytes)
        if verify and crc32(data) != c.crc32:
            raise ValueError(f"chunk CRC mismatch: {c.name or c}")
        return data

    def find(self, kind: int, layer: int = SUB4_NONE, expert: int = SUB4_NONE, proj: int = SUB4_NONE):
        return [c for c in self.chunks if c.kind == kind
                and (layer == SUB4_NONE or c.layer == layer)
                and (expert == SUB4_NONE or c.expert == expert)
                and (proj == SUB4_NONE or c.proj == proj)]
