"""Local CPU (and Colab PyTorch) unit tests for Phase 2 extraction math."""

from __future__ import annotations

import math
import unittest

import numpy as np

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - local CPU test env without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

from scripts.colab_extract_nippers import (
    compute_chunk_pool_stats,
    compute_doc_prob_stats,
    compute_nll_stats,
    decompose_token_head,
    pack_int4_groupwise,
    repeat2_copy2_chunk_slice,
    repeat2_copy2_token_slice,
    unpack_int4_groupwise,
)

if nn is not None:
    from scripts.colab_extract_nippers import FrozenINT4Experts


class Phase2ExtractorHelpersTests(unittest.TestCase):
    def test_repeat2_copy2_token_and_chunk_slices(self) -> None:
        self.assertEqual(repeat2_copy2_token_slice(64), slice(64, 128))
        self.assertEqual(repeat2_copy2_chunk_slice(64), slice(1, 2))
        self.assertEqual(repeat2_copy2_chunk_slice(100), slice(1, 4))
        self.assertEqual(repeat2_copy2_chunk_slice(65), slice(1, 3))

    def test_compute_doc_prob_stats_early_late_split(self) -> None:
        logits = np.zeros((90, 3), dtype=np.float32)
        logits[:64, 0] = 6.0  # Strong class 0 in first 64 tokens
        logits[64:, 2] = 6.0  # Strong class 2 in remaining 26 tokens
        stats = compute_doc_prob_stats(logits)
        self.assertGreater(stats["early64_probs_mean"][0], 0.99)
        self.assertGreater(stats["late_probs_mean"][2], 0.99)
        self.assertAlmostEqual(float(stats["doc_probs_mean"].sum()), 1.0, places=5)
        self.assertGreater(float(stats["doc_token_entropy"]), 0.0)

    def test_chunk_pool_stats_entropy_bounds(self) -> None:
        w = np.full((4, 64), 1.0 / 64.0, dtype=np.float32)
        ent, mx = compute_chunk_pool_stats(w, slice(1, 3))
        self.assertAlmostEqual(ent, math.log(64), places=4)
        self.assertAlmostEqual(mx, 1.0 / 64.0, places=5)

    @unittest.skipIf(torch is None, "PyTorch not installed in local CPU venv (runs on Colab)")
    def test_compute_nll_stats_matches_gpu_and_vocab_chunked_paths(self) -> None:
        torch.manual_seed(0)
        hidden = torch.randn((17, 12), dtype=torch.float32)
        ids = torch.randint(0, 50, (17,), dtype=torch.long)
        lm_head = torch.randn((50, 12), dtype=torch.float32)

        ref = compute_nll_stats(hidden, ids, lm_head)
        chunked = compute_nll_stats(hidden, ids, lm_head, vocab_chunk=16, force_chunked=True)
        full_logits = torch.nn.functional.linear(hidden[:-1], lm_head)
        expected_nll = torch.nn.functional.cross_entropy(full_logits, ids[1:]).item()
        self.assertAlmostEqual(ref["nll_mean"], expected_nll, places=5)
        self.assertAlmostEqual(ref["ppl"], math.exp(expected_nll), places=4)
        for key in ref:
            self.assertAlmostEqual(chunked[key], ref[key], places=4)

    @unittest.skipIf(torch is None, "PyTorch not installed in local CPU venv (runs on Colab)")
    def test_decompose_token_head_ablations(self) -> None:
        class TinyHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.token = nn.Linear(8, 4, bias=False)
                self.context = nn.Linear(8, 4, bias=False)
                self.norm = nn.LayerNorm(4)
                self.out = nn.Linear(4, 3)

        torch.manual_seed(7)
        head = TinyHead()
        tokens = torch.randn((2, 128, 8))
        chunks = torch.randn((2, 2, 8))
        out = decompose_token_head(head, tokens, chunks, decoder_stride=64)
        self.assertEqual(tuple(out["full_logits"].shape), (2, 128, 3))
        self.assertEqual(tuple(out["token_only_logits"].shape), (2, 128, 3))
        self.assertEqual(tuple(out["context_only_logits"].shape), (2, 128, 3))
        out_zero_ctx = decompose_token_head(head, tokens, torch.zeros_like(chunks), decoder_stride=64)
        self.assertTrue(torch.allclose(out_zero_ctx["full_logits"], out_zero_ctx["token_only_logits"], atol=1e-6))

    def test_int4_pack_unpack_roundtrip_numpy(self) -> None:
        rng = np.random.default_rng(123)
        w = (rng.normal(0.0, 0.25, size=(4, 16, 256))).astype(np.float32)
        packed, scales = pack_int4_groupwise(w, group_size=128)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed.shape, (4, 16, 128))
        self.assertEqual(scales.shape, (4, 16, 2))
        restored = unpack_int4_groupwise(packed, scales, group_size=128)
        rel_err = np.linalg.norm(restored - w) / np.linalg.norm(w)
        self.assertLess(rel_err, 0.12)

    @unittest.skipIf(torch is None, "PyTorch not installed in local CPU venv (runs on Colab)")
    def test_frozen_int4_experts_forward_and_adapter_toggle(self) -> None:
        class TinySelectedLoRA(nn.Module):
            def __init__(self, experts, selected, in_features, out_features, rank, alpha, device):
                super().__init__()
                mapping = torch.arange(experts, device=device, dtype=torch.int32)
                self.register_buffer("mapping", mapping)
                self.a = nn.Parameter(torch.randn(experts, rank, in_features, device=device) * 0.1)
                self.b = nn.Parameter(torch.randn(experts, out_features, rank, device=device) * 0.1)
                self.scale = alpha / rank

        torch.manual_seed(42)
        E, H, I = 8, 256, 128
        gu = torch.randn(E, 2 * I, H) * 0.2
        dn = torch.randn(E, H, I) * 0.2
        mod = FrozenINT4Experts(gu, dn, group_size=128)
        mod._lora_factory = TinySelectedLoRA
        mod.install_adapters(list(range(E)), rank=2, alpha=32.0)

        x = torch.randn(5, H)
        logits = torch.randn(5, E)
        vals, idx = logits.softmax(-1).topk(2, dim=-1)
        weights = vals / vals.sum(-1, keepdim=True)

        out_base = mod.forward_with_adapters(x, idx, weights, adapters_enabled=False)
        out_adapt = mod.forward_with_adapters(x, idx, weights, adapters_enabled=True)
        self.assertEqual(tuple(out_base.shape), (5, H))
        self.assertFalse(torch.allclose(out_base, out_adapt, atol=1e-4))

        # Reference quantized dense forward (no adapters) -> proves indexing & packing match exactly
        gu_q = unpack_int4_groupwise(mod.gate_up_q4, mod.gate_up_scale, group_size=128, dtype=torch.float32)
        dn_q = unpack_int4_groupwise(mod.down_q4, mod.down_scale, group_size=128, dtype=torch.float32)
        ref_q = torch.zeros_like(x)
        ref_fp32 = torch.zeros_like(x)
        for ti in range(5):
            for ki in range(2):
                eid = int(idx[ti, ki])
                g_q, u_q = torch.nn.functional.linear(x[ti], gu_q[eid]).chunk(2, -1)
                ref_q[ti] += torch.nn.functional.linear(torch.nn.functional.silu(g_q) * u_q, dn_q[eid]) * weights[ti, ki]
                g_f, u_f = torch.nn.functional.linear(x[ti], gu[eid]).chunk(2, -1)
                ref_fp32[ti] += torch.nn.functional.linear(torch.nn.functional.silu(g_f) * u_f, dn[eid]) * weights[ti, ki]
        self.assertTrue(torch.allclose(out_base, ref_q, atol=1e-4))
        rel = (out_base - ref_fp32).norm() / ref_fp32.norm()
        self.assertLess(float(rel), 0.25)


if __name__ == "__main__":
    unittest.main()
