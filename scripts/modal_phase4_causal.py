"""Modal H100 (80 GB) runner for Phase 4 native-FP8 causal interventions.

Reuses cached Hugging Face weights in Modal Volume `nippers-phase2-vol:/vol/hf_cache`
with zero network download overhead, verifies remote PyTorch hook unit tests
(0 skips), validates clean baseline alignment and teardown, and executes all
5 causal intervention blocks across Cohorts 1-3.
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import modal

APP_NAME = "nippers-phase4"
VOL_NAME = "nippers-phase2-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers",
        "safetensors",
        "huggingface_hub",
        "hf_transfer",
        "numpy",
        "accelerate",
        "einops",
    )
    .run_commands("pip install flash-linear-attention || true")
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file("scripts/colab_extract_nippers.py", "/app/scripts/colab_extract_nippers.py")
    .add_local_file("scripts/phase4_causal_core.py", "/app/scripts/phase4_causal_core.py")
    .add_local_file("tests/test_phase4_causal.py", "/app/tests/test_phase4_causal.py")
    .add_local_file("outputs/04_phase4_causal/phase4_inputs.json", "/app/outputs/04_phase4_causal/phase4_inputs.json")
    .add_local_file("outputs/04_phase4_causal/external_humanizer_audit.json", "/app/outputs/04_phase4_causal/external_humanizer_audit.json")
    .add_local_file("outputs/04_phase4_causal/phase4_directions.npz", "/app/outputs/04_phase4_causal/phase4_directions.npz")
)


def _pairs_to_layer_map(pairs: list[list[int]]) -> dict[int, frozenset[int]]:
    grouped: dict[int, set[int]] = defaultdict(set)
    for li, ei in pairs:
        grouped[int(li)].add(int(ei))
    return {li: frozenset(eids) for li, eids in grouped.items()}


def _pack_pass_result(store: dict[str, Any], name: str, res: dict[str, Any]) -> None:
    for field in (
        "doc_probs_mean",
        "doc_logits_mean",
        "early64_probs_mean",
        "late_probs_mean",
        "head_token_only_logits",
        "head_context_only_logits",
        "pool_entropy",
        "tracked_router_freqs",
        "elapsed_s",
    ):
        store[f"{name}__{field}"] = res[field]


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=1800, volumes={"/vol": vol})
def run_phase4_h100(batch_size: int = 16) -> dict[str, Any]:
    """Run all Phase 4 unit tests and 5 causal intervention blocks on native FP8 H100."""
    import subprocess

    import numpy as np
    import torch

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    # 1. Verify remote PyTorch hook unit tests (0 failures, 0 skips!)
    test_res = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_phase4_causal.py", "-v"],
        capture_output=True,
        text=True,
    )
    print(test_res.stdout, flush=True)
    if test_res.stderr:
        print(test_res.stderr, flush=True)
    combined_test_log = f"{test_res.stdout}\n{test_res.stderr}"
    if test_res.returncode != 0 or "skipped=" in combined_test_log or "SKIP" in combined_test_log:
        raise RuntimeError(f"Remote Phase 4 unit tests failed or had skips (rc={test_res.returncode})")

    from scripts.colab_extract_nippers import build_nippers_and_base_runner
    from scripts.phase4_causal_core import (
        DEFAULT_TRACKED_ROUTER_LAYERS,
        InterventionSpec,
        install_causal_hooks,
        run_causal_intervention_pass,
    )

    inputs = json.loads(Path("/app/outputs/04_phase4_causal/phase4_inputs.json").read_text(encoding="utf-8"))
    dirs_npz = np.load("/app/outputs/04_phase4_causal/phase4_directions.npz")
    directions = {k: np.asarray(dirs_npz[k], dtype=np.float32) for k in dirs_npz.files}

    cohort1 = inputs["cohort1_records"]
    cohort2_mild = inputs["cohort2_mild"]
    cohort2_heavy = inputs["cohort2_heavy"]
    cohort3 = inputs["cohort3_stability"]
    expert_sets = inputs["expert_sets"]

    bundle = build_nippers_and_base_runner(expert_quant="fp8")
    install_causal_hooks(bundle)

    t_all = time.perf_counter()
    results_store: dict[str, Any] = {
        "cohort1_doc_ids": np.array([r["doc_id"] for r in cohort1]),
        "cohort2_mild_doc_ids": np.array([r["doc_id"] for r in cohort2_mild]),
        "cohort2_heavy_doc_ids": np.array([r["doc_id"] for r in cohort2_heavy]),
        "cohort3_doc_ids": np.array([r["doc_id"] for r in cohort3]),
        "tracked_router_layers": np.array(DEFAULT_TRACKED_ROUTER_LAYERS, dtype=np.int32),
    }
    pass_meta: list[dict[str, Any]] = []

    def _run_c1(spec: InterventionSpec) -> dict[str, Any]:
        res = run_causal_intervention_pass(
            bundle, cohort1, spec, copies=2, batch_size=batch_size, directions=directions
        )
        _pack_pass_result(results_store, spec.name, res)
        pass_meta.append({"name": spec.name, "cohort": "cohort1", "n": len(cohort1), "elapsed_s": float(res["elapsed_s"][0])})
        return res

    # Baseline clean + alignment check vs Phase 2
    base_res = _run_c1(InterventionSpec(name="baseline_clean"))
    p2_ref = np.array([r["phase2_r2_probs"] for r in cohort1], dtype=np.float32)
    diff_vs_p2 = float(np.max(np.abs(base_res["doc_probs_mean"] - p2_ref)))
    print(f"[check] baseline_clean max |ΔP| vs Phase 2 repeat2 = {diff_vs_p2:.6f}", flush=True)
    if diff_vs_p2 > 0.02:
        raise RuntimeError(f"baseline_clean diverged from Phase 2 repeat2: max |ΔP|={diff_vs_p2:.6f}")

    # Block 1: MoE Expert Knockouts (13 passes on Cohort 1)
    print("\n=== Block 1: MoE Expert Knockouts ===", flush=True)
    block1_specs = [
        InterventionSpec(name="exp_zero_L18_E13", expert_zero_out=_pairs_to_layer_map(expert_sets["L18_E13"])),
        InterventionSpec(name="exp_mask_L18_E13", expert_gate_mask=_pairs_to_layer_map(expert_sets["L18_E13"])),
        InterventionSpec(name="exp_zero_top5_ai_enc", expert_zero_out=_pairs_to_layer_map(expert_sets["top5_ai_enc"])),
        InterventionSpec(name="exp_zero_top10_ai_enc", expert_zero_out=_pairs_to_layer_map(expert_sets["top10_ai_enc"])),
        InterventionSpec(name="exp_zero_top5_ai_dec", expert_zero_out=_pairs_to_layer_map(expert_sets["top5_ai_dec"])),
        InterventionSpec(name="exp_zero_top10_ai_dec", expert_zero_out=_pairs_to_layer_map(expert_sets["top10_ai_dec"])),
        InterventionSpec(name="exp_zero_top10_ai_all", expert_zero_out=_pairs_to_layer_map(expert_sets["top10_ai_all"])),
        InterventionSpec(name="exp_zero_top5_hu_dec", expert_zero_out=_pairs_to_layer_map(expert_sets["top5_hu_dec"])),
        InterventionSpec(name="exp_zero_top10_hu_dec", expert_zero_out=_pairs_to_layer_map(expert_sets["top10_hu_dec"])),
        InterventionSpec(name="exp_mask_top10_hu_dec", expert_gate_mask=_pairs_to_layer_map(expert_sets["top10_hu_dec"])),
        InterventionSpec(name="exp_ctrl_rand5_enc", expert_zero_out=_pairs_to_layer_map(expert_sets["ctrl_rand5_enc"])),
        InterventionSpec(name="exp_ctrl_rand10_dec", expert_zero_out=_pairs_to_layer_map(expert_sets["ctrl_rand10_dec"])),
        InterventionSpec(name="exp_ctrl_rand10_dec_s2", expert_zero_out=_pairs_to_layer_map(expert_sets["ctrl_rand10_dec_s2"])),
    ]
    for sp in block1_specs:
        _run_c1(sp)

    # Block 2: Layer-Band LoRA Ablations (11 passes on Cohort 1)
    print("\n=== Block 2: Layer-Band LoRA Ablations ===", flush=True)
    block2_bands = [
        ("lora_off_L00_04", range(0, 5)),
        ("lora_off_L05_09", range(5, 10)),
        ("lora_off_L10_14", range(10, 15)),
        ("lora_off_L15_19", range(15, 20)),
        ("lora_off_L20_24", range(20, 25)),
        ("lora_off_L25_29", range(25, 30)),
        ("lora_off_L30_34", range(30, 35)),
        ("lora_off_L35_39", range(35, 40)),
        ("lora_off_enc_L00_19", range(0, 20)),
        ("lora_off_dec_L20_39", range(20, 40)),
        ("lora_off_all_L00_39", range(0, 40)),
    ]
    for b_name, rng_layers in block2_bands:
        _run_c1(InterventionSpec(name=b_name, disabled_lora_layers=frozenset(rng_layers)))

    # Block 3: Architecture Ablations (4 passes on Cohort 1 + 3 passes on Cohort 3 Stability)
    print("\n=== Block 3: Architecture & Stability Ablations ===", flush=True)
    for sp in (
        InterventionSpec(name="pool_uniform", pool_mode="uniform"),
        InterventionSpec(name="donor_skip", donor_mode="skip_donor"),
        InterventionSpec(name="decoder_cross_skip", donor_mode="skip_all_decoder_cross"),
        InterventionSpec(name="pool_uniform_and_donor_skip", pool_mode="uniform", donor_mode="skip_donor"),
    ):
        _run_c1(sp)

    for sp in (
        InterventionSpec(name="stab_clean"),
        InterventionSpec(name="stab_pool_uniform", pool_mode="uniform"),
        InterventionSpec(name="stab_donor_skip", donor_mode="skip_donor"),
    ):
        res = run_causal_intervention_pass(
            bundle, cohort3, sp, copies=2, batch_size=batch_size, directions=directions
        )
        _pack_pass_result(results_store, sp.name, res)
        pass_meta.append({"name": sp.name, "cohort": "cohort3", "n": len(cohort3), "elapsed_s": float(res["elapsed_s"][0])})

    # Block 4: L18 Concept Erasure & Steering (8 passes on Cohort 1)
    print("\n=== Block 4: L18 Concept Erasure & Steering ===", flush=True)
    block4_specs = [
        InterventionSpec(name="steer_L18_erase_probe1d", l18_steer_mode="erase_1d", l18_steer_key="u_l18_probe"),
        InterventionSpec(name="steer_L18_erase_diff1d", l18_steer_mode="erase_1d", l18_steer_key="u_l18_diff"),
        InterventionSpec(name="steer_L18_erase_rand1d", l18_steer_mode="erase_1d", l18_steer_key="u_l18_rand"),
        InterventionSpec(name="steer_L18_erase_top5", l18_steer_mode="erase_subspace", l18_steer_key="V_l18_top5"),
        InterventionSpec(name="steer_L18_erase_rand5", l18_steer_mode="erase_subspace", l18_steer_key="V_l18_rand5"),
        InterventionSpec(name="steer_L18_add_pos1", l18_steer_mode="add_vec", l18_steer_key="v_l18_diff", l18_steer_alpha=1.0),
        InterventionSpec(name="steer_L18_add_neg1", l18_steer_mode="add_vec", l18_steer_key="v_l18_diff", l18_steer_alpha=-1.0),
        InterventionSpec(name="steer_L18_add_neg2", l18_steer_mode="add_vec", l18_steer_key="v_l18_diff", l18_steer_alpha=-2.0),
    ]
    for sp in block4_specs:
        _run_c1(sp)

    # Block 5: Surface Corruption Counterfactuals (2 passes on 60 AI docs)
    print("\n=== Block 5: Surface Corruption Counterfactuals ===", flush=True)
    for sp_name, recs_cf in (("cf_surface_typos_mild", cohort2_mild), ("cf_surface_typos_heavy", cohort2_heavy)):
        res = run_causal_intervention_pass(
            bundle, recs_cf, InterventionSpec(name=sp_name), copies=2, batch_size=batch_size, directions=directions
        )
        _pack_pass_result(results_store, sp_name, res)
        pass_meta.append({"name": sp_name, "cohort": "cohort2", "n": len(recs_cf), "elapsed_s": float(res["elapsed_s"][0])})

    # Teardown verification
    end_res = _run_c1(InterventionSpec(name="baseline_verify_end"))
    teardown_diff = float(np.max(np.abs(end_res["doc_probs_mean"] - base_res["doc_probs_mean"])))
    print(f"\n[verify] baseline_verify_end max |ΔP| vs baseline_clean = {teardown_diff:.8f}", flush=True)
    if teardown_diff >= 1e-3:
        raise RuntimeError(f"Teardown check failed! Hook leakage detected: max |ΔP|={teardown_diff}")

    out_dir = Path("/vol/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "phase4_causal_results.npz"
    np.savez_compressed(npz_path, **results_store)

    total_elapsed = time.perf_counter() - t_all
    peak_gb = torch.cuda.max_memory_allocated(0) / (1 << 30)
    meta = {
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_vram_gib": peak_gb,
        "batch_size": batch_size,
        "total_elapsed_s": total_elapsed,
        "baseline_diff_vs_phase2": diff_vs_p2,
        "teardown_diff": teardown_diff,
        "n_passes": len(pass_meta),
        "passes": pass_meta,
    }
    (out_dir / "phase4_causal_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vol.commit()
    print(
        f"[done] Phase 4 ({len(pass_meta)} passes) saved ({npz_path.stat().st_size / (1<<20):.2f} MiB) "
        f"in {total_elapsed:.1f}s (peak VRAM={peak_gb:.2f} GiB)",
        flush=True,
    )
    return {
        "n_passes": len(pass_meta),
        "total_elapsed_s": total_elapsed,
        "peak_vram_gib": peak_gb,
        "baseline_diff_vs_phase2": diff_vs_p2,
        "teardown_diff": teardown_diff,
    }


@app.local_entrypoint()
def main(batch_size: int = 16) -> None:
    print(run_phase4_h100.remote(batch_size=batch_size), flush=True)
