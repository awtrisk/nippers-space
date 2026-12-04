"""Local CPU (and Modal H100 PyTorch) unit tests for Phase 4 causal hooks and helpers."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError:  # pragma: no cover - local CPU test env without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from scripts.phase4_causal_core import (
    apply_steering_np_or_torch,
    apply_surface_corruption,
    compute_uniform_pool_weights,
    validate_matched_expert_controls,
)

if nn is not None:
    from scripts.phase4_causal_core import install_causal_hooks_on_layers


class Phase4CausalHelpersTests(unittest.TestCase):
    def test_steering_erase_and_add_numpy(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 2.0, size=(3, 12, 64)).astype(np.float32)
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(64, 5)))
        U = q.T.astype(np.float32)  # (5, 64) orthonormal rows
        u0 = U[0]

        x_e1 = apply_steering_np_or_torch(x, "erase_1d", u0 * 3.5)
        self.assertLess(float(np.max(np.abs(x_e1 @ u0))), 1e-5)
        # Orthogonal component along u1 preserved
        self.assertTrue(np.allclose(x_e1 @ U[1], x @ U[1], atol=1e-5))

        x_e5 = apply_steering_np_or_torch(x, "erase_subspace", U)
        self.assertLess(float(np.max(np.abs(x_e5 @ U.T))), 1e-5)

        x_add = apply_steering_np_or_torch(x, "add_vec", u0, alpha=-2.5)
        self.assertTrue(np.allclose(x_add - x, -2.5 * u0, atol=1e-5))

    def test_uniform_pool_weights_numpy(self) -> None:
        valid = np.array(
            [
                [True] * 64,
                [True] * 10 + [False] * 54,
                [False] * 64,
            ]
        )
        w = compute_uniform_pool_weights(valid)
        self.assertAlmostEqual(float(w[0].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(w[1, :10].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(w[1, 10:].sum()), 0.0, places=6)
        self.assertAlmostEqual(float(w[2].sum()), 0.0, places=6)

    def test_surface_corruption_determinism_and_quirks(self) -> None:
        text = (
            "Modern autonomous systems rely on well-calibrated sensors. "
            "However, they don't always handle edge-case weather cleanly. "
            "In addition, engineers can't ignore long-tail failures, because it's risky."
        )
        m1, st1 = apply_surface_corruption(text, level="mild", seed=123)
        m2, st2 = apply_surface_corruption(text, level="mild", seed=123)
        self.assertEqual(m1, m2)
        self.assertEqual(st1, st2)
        h1, sth = apply_surface_corruption(text, level="heavy", seed=123)
        self.assertEqual(len(text.split()), len(h1.split()))
        self.assertGreater(sth["apos_dropped"] + sth["hyphens_removed"] + sth["lc_after_dot"], 2)

    def test_matched_expert_controls_validation(self) -> None:
        d_mat = np.zeros((4, 16), dtype=np.float32)
        d_mat[1, 2] = 3.5
        d_mat[2, 5] = 2.8
        validate_matched_expert_controls([[1, 2], [2, 5]], [[1, 8], [2, 9]], d_mat)
        with self.assertRaises(ValueError):
            validate_matched_expert_controls([[1, 2], [2, 5]], [[1, 8], [1, 9]], d_mat)  # wrong layer
        d_mat[1, 8] = 0.9
        with self.assertRaises(ValueError):
            validate_matched_expert_controls([[1, 2], [2, 5]], [[1, 8], [2, 9]], d_mat)  # non-neutral

    def test_prepared_audit_and_inputs_if_present(self) -> None:
        p_in = Path("outputs/04_phase4_causal/phase4_inputs.json")
        p_au = Path("outputs/04_phase4_causal/external_humanizer_audit.json")
        if not (p_in.exists() and p_au.exists()):
            self.skipTest("phase4_inputs.json not yet generated")
        data = json.loads(p_in.read_text(encoding="utf-8"))
        audit = json.loads(p_au.read_text(encoding="utf-8"))
        self.assertEqual(len(data["cohort1_records"]), 288)
        self.assertEqual(len(data["cohort2_mild"]), 60)
        self.assertEqual(len(data["cohort2_heavy"]), 60)
        self.assertEqual(len(data["cohort3_stability"]), 180)
        self.assertEqual(audit["dedup_stats"]["exact_text_overlap"], 60)

    @unittest.skipIf(torch is None, "PyTorch not installed in local CPU venv (runs on Modal H100)")
    def test_causal_hooks_zero_mask_lora_and_teardown(self) -> None:
        class MockExperts(nn.Module):
            def __init__(self, e_cnt: int, hidden: int, inter: int) -> None:
                super().__init__()
                self.experts = e_cnt
                self.hidden = hidden
                self.gu_w = nn.Parameter(torch.randn(e_cnt, 2 * inter, hidden) * 0.1)
                self.dn_w = nn.Parameter(torch.randn(e_cnt, hidden, inter) * 0.1)

                class _Lora(nn.Module):
                    def __init__(self, in_d: int, out_d: int) -> None:
                        super().__init__()
                        self.w = nn.Parameter(torch.randn(out_d, in_d) * 0.05)

                    def forward(self, x: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
                        return F.linear(x, self.w)

                self.gate_up_lora = _Lora(hidden, 2 * inter)
                self.down_lora = _Lora(inter, hidden)

            def _linear(self, x: torch.Tensor, kind: str, offsets: torch.Tensor) -> torch.Tensor:
                out = torch.empty((x.shape[0], self.gu_w.shape[1] if kind == "gate_up" else self.dn_w.shape[1]), device=x.device, dtype=x.dtype)
                start = 0
                w_all = self.gu_w if kind == "gate_up" else self.dn_w
                for ei, end in enumerate(offsets.tolist()):
                    if end > start:
                        out[start:end] = F.linear(x[start:end], w_all[ei])
                    start = end
                return out

        class MockSharedLin(nn.Module):
            def __init__(self, dim: int) -> None:
                super().__init__()
                self.base = nn.Linear(dim, dim, bias=False)
                self.a = nn.Parameter(torch.randn(2, dim) * 0.1)
                self.b = nn.Parameter(torch.randn(dim, 2) * 0.1)
                self.scale = 1.0

        class MockGate(nn.Module):
            def __init__(self, dim: int, e_cnt: int) -> None:
                super().__init__()
                self.hidden_dim = dim
                self.top_k = 2
                self.weight = nn.Parameter(torch.randn(e_cnt, dim) * 0.1)

        class MockLayer(nn.Module):
            def __init__(self, dim: int, e_cnt: int, inter: int) -> None:
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.experts = MockExperts(e_cnt, dim, inter)
                self.mlp.gate = MockGate(dim, e_cnt)
                self.mlp.shared_expert = nn.Module()
                self.mlp.shared_expert.gate_proj = MockSharedLin(dim)
                self.mlp.shared_expert.up_proj = MockSharedLin(dim)
                self.mlp.shared_expert.down_proj = MockSharedLin(dim)

        torch.manual_seed(11)
        layers = [MockLayer(16, 6, 8) for _ in range(3)]
        adapter_state: dict[str, object] = {"enabled": True, "capture_routes": {0: None, 1: None, 2: None}}
        cstate = install_causal_hooks_on_layers(layers, adapter_state)

        x = torch.randn(5, 16)

        def _run_layer(li: int) -> tuple[torch.Tensor, torch.Tensor]:
            _, w, idx = layers[li].mlp.gate(x)
            y_exp = layers[li].mlp.experts(x, idx, w)
            y_sh = layers[li].mlp.shared_expert.down_proj(x)
            return y_exp + y_sh, idx

        base_0, idx0 = _run_layer(0)
        base_1, _ = _run_layer(1)

        # 1. Disable LoRA ONLY on layer 0
        cstate["disabled_lora_layers"] = {0}
        dis_0, _ = _run_layer(0)
        dis_1, _ = _run_layer(1)
        self.assertFalse(torch.allclose(dis_0, base_0, atol=1e-4))
        self.assertTrue(torch.allclose(dis_1, base_1, atol=1e-6))

        # 2. Gate-mask first selected expert in layer 0
        target_e = int(idx0[0, 0])
        cstate["disabled_lora_layers"] = set()
        cstate["expert_gate_mask"] = {0: [target_e]}
        _, idx_masked = _run_layer(0)
        self.assertFalse((idx_masked == target_e).any().item())

        # 3. Expert zero-out on target_e removes its contribution cleanly
        cstate["expert_gate_mask"] = {}
        zvec = torch.zeros(6, dtype=torch.bool)
        zvec[target_e] = True
        cstate["expert_zero_masks"] = {0: zvec}
        z_0, _ = _run_layer(0)
        self.assertFalse(torch.allclose(z_0, base_0, atol=1e-4))

        # 4. Reset restores bit-exact baseline
        cstate["disabled_lora_layers"] = set()
        cstate["expert_gate_mask"] = {}
        cstate["expert_zero_masks"] = {}
        restored_0, _ = _run_layer(0)
        self.assertTrue(torch.allclose(restored_0, base_0, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
