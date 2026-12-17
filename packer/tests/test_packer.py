"""Unit tests for the packer:  python -m unittest discover -s packer/tests -v"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import pack_sub4  # noqa: E402
import quants  # noqa: E402
from calib_stats import CalibStats  # noqa: E402
from make_tiny_model import CFG, make_model, make_qwen4_like, make_stats  # noqa: E402
from safetensors_np import SafeTensors  # noqa: E402
from sub4_format import (SUB4_ALIGN, SUB4_NONE, ChunkEntry, FileHeader, Flag, Kind, Proj, QType,  # noqa: E402
                         Sub4Reader, crc32)
from tensor_map import TensorMap  # noqa: E402


def rel_rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-12))


class TestQuants(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(0).standard_normal((64, 512)).astype(np.float32) * 0.02

    def _roundtrip(self, qt, bound, bpw):
        buf = quants.quantize(qt, self.w)
        self.assertEqual(len(buf), quants.quantized_bytes(qt, *self.w.shape))
        got = quants.dequantize(qt, buf, *self.w.shape)
        err = rel_rmse(got, self.w)
        self.assertLess(err, bound, f"{QType.NAMES[qt]} rel_rmse={err:.4f}")
        self.assertAlmostEqual(len(buf) * 8 / self.w.size, bpw, delta=0.05)
        return err

    def test_q4_0(self):
        self._roundtrip(QType.Q4_0, 0.12, 4.5)

    def test_q4_0_ggml_layout(self):
        # block of 32: max magnitude value maps to q=0 (d = max/-8), nibble order j | j+16 << 4
        x = np.zeros((1, 32), np.float32)
        x[0, 0], x[0, 16] = -8.0, 4.0
        buf = quants.quantize_q4_0(x)
        d = np.frombuffer(buf[:2], np.float16)[0]
        self.assertEqual(float(d), 1.0)
        self.assertEqual(buf[2], 0 | (12 << 4))  # x0=-8 -> 0, x16=4 -> 12

    def test_q3_0(self):
        self._roundtrip(QType.Q3_0, 0.25, 3.5)

    def test_iq2_p(self):
        err = self._roundtrip(QType.IQ2_P, 0.45, 2.19)
        imp = np.random.default_rng(1).random(512).astype(np.float32)
        buf = quants.quantize_iq2_p(self.w, imp)
        self.assertLess(rel_rmse(quants.dequantize_iq2_p(buf, 64, 512), self.w), 0.5)
        self.assertLess(err, 0.45)

    def test_tq1_8(self):
        self._roundtrip(QType.TQ1_8, 0.65, 1.8125)

    def test_q8_0(self):
        self._roundtrip(QType.Q8_0, 0.008, 8.5)

    def test_hadamard(self):
        h = quants.hadamard(self.w)
        np.testing.assert_allclose(quants.hadamard(h), self.w, atol=1e-7)
        H = quants.hadamard(np.eye(512, dtype=np.float32))
        np.testing.assert_allclose(h, self.w @ H, atol=1e-6)
        w = self.w * np.random.default_rng(2).lognormal(0, 1, (1, 512)).astype(np.float32)  # loud and quiet columns
        x = np.random.default_rng(3).standard_normal((512, 16)).astype(np.float32)

        def out_err(flags):
            v = quants.hadamard(w) if flags else w
            return rel_rmse(quants.restore(QType.IQ2_P, flags, quants.quantize(QType.IQ2_P, v), 64, 512) @ x, w @ x)
        self.assertLess(out_err(Flag.HADAMARD), out_err(0))

    def test_scale_search(self):
        imp = np.random.default_rng(1).lognormal(0, 1, 512).astype(np.float32)
        for qt in (QType.Q4_0, QType.Q3_0):
            def err(b, i=1.0):
                return float((((quants.dequantize(qt, b, 64, 512) - self.w) ** 2) * i).sum())
            plain, best = quants.quantize(qt, self.w), quants.quantize(qt, self.w, search=True)
            self.assertLess(err(best), 0.97 * err(plain))
            self.assertLess(err(quants.quantize(qt, self.w, imp, True), imp), err(best, imp))

    def test_palette_is_integer_ratio(self):
        pal = quants.split_iq2_p(quants.quantize_iq2_p(self.w), 64, 512)[0]
        r = pal / (np.abs(pal).max() / 127)
        np.testing.assert_allclose(r, np.rint(r), atol=1e-4)

    def test_ordering_of_error(self):
        errs = {qt: rel_rmse(quants.dequantize(qt, quants.quantize(qt, self.w), 64, 512), self.w)
                for qt in (QType.Q4_0, QType.Q3_0, QType.IQ2_P, QType.TQ1_8)}
        self.assertLess(errs[QType.Q4_0], errs[QType.Q3_0])
        self.assertLess(errs[QType.Q3_0], errs[QType.IQ2_P])

    def test_bf16(self):
        x = np.array([[1.0, -2.5, 3.14159, 1e-3]], np.float32)
        y = quants.bf16_to_f32(quants.f32_to_bf16(x))
        np.testing.assert_allclose(y, x, rtol=1e-2)


class TestFormat(unittest.TestCase):
    def test_header_roundtrip(self):
        h = FileHeader(file_bytes=123 * 4096, chunk_count=7, meta_offset=8192, meta_bytes=99, n_layers=40,
                       n_experts=256, n_active=8, hidden=2048, ple_rows=10, ple_row_bytes=1152)
        b = h.pack()
        self.assertEqual(len(b), 4096)
        self.assertEqual(FileHeader.unpack(b), h)
        h.version = 2  # files written before v3
        self.assertEqual(FileHeader.unpack(h.pack()), h)
        bad = bytearray(b)
        bad[20] ^= 1
        with self.assertRaises(ValueError):
            FileHeader.unpack(bytes(bad))

    def test_chunk_roundtrip(self):
        c = ChunkEntry(kind=Kind.EXPERT, qtype=QType.IQ2_P, flags=Flag.PIN_VRAM, layer=3, expert=200,
                       tensor_id=5, crc32=0xDEADBEEF, offset=4096 * 9, bytes=8192, raw_bytes=8000, rows=512,
                       cols=2048, proj=Proj.DOWN)
        self.assertEqual(ChunkEntry.unpack(c.pack()), c)

    def test_tensor_map(self):
        tm = TensorMap()
        r = tm.classify("model.layers.12.mlp.experts.255.down_proj.weight")
        self.assertEqual((r.kind, r.layer, r.expert, r.proj), ("EXPERT", 12, 255, Proj.DOWN))
        self.assertEqual(tm.classify("model.layers.3.mlp.experts.gate_up_proj").kind, "EXPERT_FUSED")
        self.assertEqual(tm.classify("model.layers.3.mlp.gate.weight").kind, "ROUTER")
        self.assertEqual(tm.classify("model.layers.3.self_attn.q_norm.weight").kind, "NORM")
        self.assertEqual(tm.classify("model.per_layer_embed.7.weight").kind, "PLE")
        self.assertEqual(tm.classify("mtp.layers.0.mlp.up_proj.weight").kind, "MTP")


class TestPackEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.model_dir = os.path.join(d, "tiny")
        cls.tensors = make_model(cls.model_dir)
        cls.stats_path = os.path.join(d, "calib.npz")
        cls.stats = make_stats(cls.stats_path)
        cls.out = os.path.join(d, "tiny.sub4")
        rc = pack_sub4.main([cls.model_dir, "--out", cls.out, "--stats", cls.stats_path,
                             "--prune-dead-experts", "--mid-qtype", "iq2_p", "--ple-hot-mib", "1",
                             "--ple-batch-rows", "1000", "--vram-pin-mib", "1"])
        assert rc == 0
        cls.r = Sub4Reader(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_jobs_write_the_same_file(self):
        out = self.out + ".jobs"
        self.assertEqual(pack_sub4.main([self.model_dir, "--out", out, "--stats", self.stats_path, "--prune-dead-experts",
                                         "--mid-qtype", "iq2_p", "--ple-hot-mib", "1", "--ple-batch-rows", "1000",
                                         "--vram-pin-mib", "1", "--jobs", "2"]), 0)
        a, b = self.r, Sub4Reader(out)
        self.assertEqual([c.crc32 for c in a.chunks], [c.crc32 for c in b.chunks])

    def test_default_recipe(self):
        ex = [c for c in self.r.find(Kind.EXPERT) if not c.flags & Flag.PRUNED]
        self.assertTrue(all(c.flags & Flag.HADAMARD for c in ex))
        self.assertEqual({c.qtype for c in ex}, {QType.Q4_0, QType.IQ2_P})

    def test_header_and_alignment(self):
        h = self.r.header
        self.assertEqual((h.n_layers, h.n_experts, h.hidden), (4, 16, 256))
        self.assertEqual(h.file_bytes, os.path.getsize(self.out))
        self.assertEqual(h.meta_offset % SUB4_ALIGN, 0)
        for c in self.r.chunks:
            if c.bytes:
                self.assertEqual(c.offset % SUB4_ALIGN, 0, c.name)
                self.assertEqual(c.bytes % SUB4_ALIGN, 0, c.name)
                self.assertLessEqual(c.offset + c.bytes, h.file_bytes)

    def test_no_overlap_and_crc(self):
        spans = sorted((c.offset, c.offset + c.bytes) for c in self.r.chunks if c.bytes)
        for (a0, a1), (b0, _) in zip(spans, spans[1:]):
            self.assertLessEqual(a1, b0)
        for c in self.r.chunks:
            if c.bytes:
                self.r.read_chunk(c, verify=True)

    def test_tiers_and_prune(self):
        experts = self.r.find(Kind.EXPERT)
        self.assertEqual(len(experts), 4 * 16 * 3)
        pruned = [c for c in experts if c.flags & Flag.PRUNED]
        self.assertEqual(len(pruned), 3 * 3)  # 3 dead experts in layer 0
        self.assertTrue(all(c.layer == 0 and c.expert >= 13 and c.bytes == 0 for c in pruned))
        qts = {c.qtype for c in experts if not c.flags & Flag.PRUNED}
        self.assertEqual(qts, {QType.Q4_0, QType.IQ2_P})
        t = self.r.meta["tiers"]
        self.assertEqual(sum(t.values()), 64)
        self.assertTrue(any(c.flags & Flag.PIN_VRAM for c in experts))

    def test_expert_roundtrip_all_layouts(self):
        st = SafeTensors(self.model_dir)
        for (L, E, p) in [(0, 0, Proj.GATE), (1, 5, Proj.DOWN), (3, 2, Proj.UP), (3, 7, Proj.DOWN)]:
            (c,) = self.r.find(Kind.EXPERT, L, E, p)
            if c.flags & Flag.PRUNED:
                continue
            got = quants.restore(c.qtype, c.flags, self.r.read_chunk(c), c.rows, c.cols)
            if L == 3:
                full = st.get_f32(f"model.layers.3.mlp.experts.{'down' if p == Proj.DOWN else 'gate_up'}_proj")[E]
                ref = full[256:] if p == Proj.UP else full
            else:
                pn = {Proj.GATE: "gate", Proj.UP: "up", Proj.DOWN: "down"}[p]
                ref = st.get_f32(f"model.layers.{L}.mlp.experts.{E}.{pn}_proj.weight")
            bound = {QType.Q4_0: 0.12, QType.Q3_0: 0.25, QType.IQ2_P: 0.5, QType.TQ1_8: 0.7}[c.qtype]
            self.assertLess(rel_rmse(got, ref), bound, (c.name, QType.NAMES[c.qtype]))

    def test_ple_hot_cold(self):
        h = self.r.header
        (cold,) = self.r.find(Kind.PLE_COLD)
        (hot,) = self.r.find(Kind.PLE_HOT)
        (idx,) = self.r.find(Kind.PLE_HOT_INDEX)
        self.assertEqual(h.ple_rows, CFG["ple_rows"])
        self.assertEqual(cold.cols, 4 * CFG["ple_dim"])
        keys = np.frombuffer(self.r.read_chunk(idx), np.uint32)
        self.assertEqual(keys.size, h.ple_hot_rows)
        self.assertGreater(keys.size, 0)
        self.assertTrue(np.all(np.diff(keys.astype(np.int64)) > 0))
        self.assertLessEqual(keys.size * h.ple_row_bytes, 1 << 20)
        cold_b = self.r.read_chunk(cold)
        hot_b = self.r.read_chunk(hot)
        rb = h.ple_row_bytes
        for j in (0, keys.size // 2, keys.size - 1):
            k = int(keys[j])
            self.assertEqual(hot_b[j * rb:(j + 1) * rb], cold_b[k * rb:(k + 1) * rb])
        # the most frequent key must be hot
        self.assertIn(int(np.argmax(self.stats.ple_counts)), set(keys.tolist()))
        # cold row k == quantized concat of per-layer tables
        st = SafeTensors(self.model_dir)
        k = 1234
        row = np.concatenate([st.get_f32(f"model.per_layer_embed.{l}.weight")[k] for l in range(4)])
        got = quants.dequantize(cold.qtype, cold_b[k * rb:(k + 1) * rb], 1, cold.cols)[0]
        self.assertLess(rel_rmse(got, row), 0.12)

    def test_index_json(self):
        import json
        with open(self.out + ".index.json", encoding="utf-8") as f:
            idx = json.load(f)
        self.assertEqual(len(idx["chunks"]), len(self.r.chunks))
        self.assertEqual(idx["chunks"][0]["crc32"], self.r.chunks[0].crc32)

    def test_no_stats_mode(self):
        out = os.path.join(self.tmp.name, "nostats.sub4")
        self.assertEqual(pack_sub4.main([self.model_dir, "--out", out]), 0)
        r = Sub4Reader(out)
        self.assertEqual({c.qtype for c in r.find(Kind.EXPERT)}, {QType.Q3_0})
        self.assertEqual(r.header.ple_hot_rows, 0)


class TestPackQwen4Layout(unittest.TestCase):
    """The real Qwen4-35B-A3B layout: language_model prefix, fused experts everywhere, row-sharded
    N-gram PLE with int64 buffers, nested text_config, vision tower skipped, sharded safetensors."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        cls.model_dir = os.path.join(d, "q4")
        cls.tensors = make_qwen4_like(cls.model_dir)
        cls.stats_path = os.path.join(d, "calib.npz")
        cls.stats = make_stats(cls.stats_path)
        cls.out = os.path.join(d, "q4.sub4")
        rc = pack_sub4.main([cls.model_dir, "--out", cls.out, "--stats", cls.stats_path, "--ple-hot-mib", "1",
                             "--ple-batch-rows", "700", "--vram-pin-mib", "1"])
        assert rc == 0
        cls.r = Sub4Reader(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tensor_map_real_names(self):
        tm = TensorMap()
        lm = "model.language_model.layers.7"
        r = tm.classify(f"{lm}.mlp.experts.gate_up_proj")
        self.assertEqual((r.kind, r.layer, r.proj), ("EXPERT_FUSED", 7, -1))
        self.assertEqual((tm.classify(f"{lm}.mlp.gate.weight").kind, tm.classify(f"{lm}.mlp.gate.weight").layer),
                         ("ROUTER", 7))
        self.assertEqual(tm.classify(f"{lm}.mlp.shared_expert_gate.weight").kind, "SHARED_EXPERT")
        r = tm.classify(f"{lm}.attn_hyper_connection.hc_norm.weight")
        self.assertEqual((r.kind, r.layer), ("NORM", 7))
        self.assertEqual(tm.classify(f"{lm}.linear_attn.A_log").kind, "ATTN")
        r = tm.classify("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_17.weight")
        self.assertEqual((r.kind, r.layer), ("PLE", 1))
        self.assertEqual(tm.classify("model.language_model.layers.1.ple.key_proj.weight").kind, "ATTN")
        self.assertEqual(tm.classify("model.language_model.embed_tokens.weight").kind, "EMBED")
        self.assertEqual(tm.classify("model.visual.blocks.3.attn.qkv.weight").kind, "SKIP")
        r = tm.classify("mtp.layers.0.mlp.experts.down_proj")
        self.assertEqual((r.kind, r.layer), ("MTP", SUB4_NONE))

    def test_header_and_config(self):
        h = self.r.header
        self.assertEqual((h.n_layers, h.n_experts, h.n_active, h.hidden, h.moe_inter, h.vocab),
                         (4, 16, 4, 256, 256, 1000))
        self.assertEqual(len(self.r.find(Kind.EXPERT)), 4 * 16 * 3)
        m = self.r.meta
        self.assertEqual(sorted(m["skipped"]), ["model.visual.blocks.0.attn.qkv.weight",
                                                "model.visual.patch_embed.proj.weight"])
        self.assertFalse(any("visual" in n for n in m["chunk_names"]))
        self.assertEqual((m["ple"]["mode"], m["ple"]["layer"], len(m["ple"]["tensors"])), ("rows", 1, 4))
        for c in self.r.chunks:
            if c.bytes:
                self.r.read_chunk(c, verify=True)

    def test_layers_get_their_common_weights(self):
        names = self.r.meta["chunk_names"]
        by_name = {names[c.tensor_id]: c for c in self.r.chunks}
        for n, c in by_name.items():
            if n.startswith("model.language_model.layers."):
                self.assertEqual(c.layer, int(n.split(".")[3]), n)
        hc = by_name["model.language_model.layers.2.mlp_hyper_connection.hc_norm.weight"]
        self.assertEqual((hc.kind, hc.layer), (Kind.NORM, 2))
        # N-D dense tensors are stacked matrices: rows = prod(shape[:-1]), cols = shape[-1]
        conv = by_name["model.language_model.layers.0.linear_attn.conv1d.weight"]
        self.assertEqual((conv.rows, conv.cols), (2 * 128 + 256, 4))
        mtp = by_name["mtp.layers.0.mlp.experts.gate_up_proj"]
        self.assertEqual((mtp.kind, mtp.rows, mtp.cols), (Kind.MTP, 16 * 512, 256))

    def test_int64_buffers_exact(self):
        names = self.r.meta["chunk_names"]
        for suffix in ("layer_multipliers", "ngram_heads_offsets"):
            (c,) = [c for c in self.r.chunks if names[c.tensor_id].endswith(suffix)]
            self.assertEqual(c.qtype, QType.I64)
            got = np.frombuffer(self.r.read_chunk(c), "<i8")
            ref = self.tensors[f"model.language_model.layers.1.ple.ple_embedding.{suffix}"]
            np.testing.assert_array_equal(got, ref)

    def test_fused_expert_halves(self):
        st = SafeTensors(self.model_dir)
        full = st.get_f32("model.language_model.layers.2.mlp.experts.gate_up_proj")[5]
        for p, ref in ((Proj.GATE, full[:256]), (Proj.UP, full[256:])):
            (c,) = self.r.find(Kind.EXPERT, 2, 5, p)
            got = quants.restore(c.qtype, c.flags, self.r.read_chunk(c), c.rows, c.cols)
            self.assertLess(rel_rmse(got, ref), 0.7)
            other = full[256:] if p == Proj.GATE else full[:256]
            self.assertGreater(rel_rmse(got, other), 1.0)  # not the other half

    def test_ple_rows_across_shards(self):
        h = self.r.header
        (cold,) = self.r.find(Kind.PLE_COLD)
        (hot,) = self.r.find(Kind.PLE_HOT)
        (idx,) = self.r.find(Kind.PLE_HOT_INDEX)
        self.assertEqual((h.ple_rows, cold.cols), (CFG["ple_rows"], CFG["ple_dim"]))
        rb = h.ple_row_bytes
        cold_b, hot_b = self.r.read_chunk(cold), self.r.read_chunk(hot)
        table = self.tensors["__ple_table__"]
        # rows at shard edges (shards of 1024 rows, batches of 700 rows)
        for k in (0, 699, 700, 1023, 1024, 2047, 2100, 3071, 3072, 4095):
            got = quants.dequantize(cold.qtype, cold_b[k * rb:(k + 1) * rb], 1, cold.cols)[0]
            self.assertLess(rel_rmse(got, table[k]), 0.12, k)
        keys = np.frombuffer(self.r.read_chunk(idx), np.uint32)
        self.assertGreater(keys.size, 0)
        for j in (0, keys.size - 1):
            k = int(keys[j])
            self.assertEqual(hot_b[j * rb:(j + 1) * rb], cold_b[k * rb:(k + 1) * rb])

    def test_plan_only_writes_nothing(self):
        out = os.path.join(self.tmp.name, "plan.sub4")
        self.assertEqual(pack_sub4.main([self.model_dir, "--out", out, "--plan-only"]), 0)
        self.assertFalse(os.path.exists(out))


class TestCalibStats(unittest.TestCase):
    def test_add_and_io(self):
        s = CalibStats(2, 4, 8, 10)
        s.add_routing(1, np.array([[0, 2], [2, 3]]), np.array([[0.6, 0.4], [0.5, 0.5]]), np.ones((2, 8)))
        s.add_ple(np.array([1, 1, 9, 42, -1]))
        s.tokens = 2
        self.assertEqual(s.counts[1].tolist(), [1, 0, 2, 1])
        self.assertAlmostEqual(s.gate_sum[1, 2], 0.9)
        self.assertEqual(s.imatrix_in[1, 2, 0], 2.0)
        self.assertEqual(s.ple_counts.tolist(), [0, 2, 0, 0, 0, 0, 0, 0, 0, 1])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.npz")
            s.save(p)
            t = CalibStats.load(p)
        np.testing.assert_array_equal(t.counts, s.counts)
        self.assertEqual(t.hot_ple_keys(0.1).tolist(), [1])


if __name__ == "__main__":
    unittest.main()
