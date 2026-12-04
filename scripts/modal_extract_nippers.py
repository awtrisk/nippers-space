"""Modal H100 (80 GB) runner for Native Precision Phase 2 Extraction.

Executes `scripts/colab_extract_nippers.py` with native SM90 FP8 experts,
BF16 dense backbone, and FP32 trained adapters/donor/head on Modal H100.
Caches the ~70 GB Hugging Face weights on CPU first (`--step download`) to
avoid paying GPU billing for network I/O, commits outputs after every pass,
and stores results in Modal Volume `nippers-phase2-vol:/vol/out`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import modal

APP_NAME = "nippers-phase2"
VOL_NAME = "nippers-phase2-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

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
    .add_local_file("tests/test_phase2_extractor.py", "/app/tests/test_phase2_extractor.py")
    .add_local_file("data/processed/frontier_suite_v2.jsonl", "/app/data/processed/frontier_suite_v2.jsonl")
    .add_local_file(
        "data/processed/split_a3_edit_stability_v2.jsonl",
        "/app/data/processed/split_a3_edit_stability_v2.jsonl",
    )
)


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol})
def download_weights() -> dict[str, str]:
    """Download Nippers + Base Qwen3.6 weights onto `/vol/hf_cache` using CPU only."""
    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    det_dir = snapshot_download(
        "matthewagi/AI-Detector-35BA3B",
        allow_patterns=["model-config.json", "trainable.safetensors", "runtime/*", "runtime/**/*"],
    )
    cfg = json.loads((Path(det_dir) / "model-config.json").read_text(encoding="utf-8"))
    base_dir = snapshot_download(
        cfg["base_repository"],
        revision=cfg["base_revision"],
        ignore_patterns=["*.bin", "*.pt", "original/*"],
    )
    vol.commit()
    dt = time.perf_counter() - t0
    du = subprocess.run(["du", "-sh", "/vol/hf_cache"], capture_output=True, text=True)
    print(f"[download] Done in {dt:.1f}s | cache size: {du.stdout.strip()}", flush=True)
    return {"detector_dir": det_dir, "base_dir": base_dir, "elapsed_s": f"{dt:.1f}"}


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=900, volumes={"/vol": vol})
def sanity_check_h100(batch_size: int = 8) -> dict[str, float]:
    """Run all PyTorch unit tests (0 skips) + 10-doc native FP8 sanity check on H100."""
    import torch
    import transformers
    import triton

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    prop = torch.cuda.get_device_properties(0)
    try:
        import fla  # noqa: F401
        has_fla = True
    except Exception:
        has_fla = False
    print(
        f"[env] GPU={prop.name} SM{prop.major}{prop.minor} ({prop.total_memory / (1 << 30):.1f} GiB) | "
        f"torch={torch.__version__} transformers={transformers.__version__} triton={triton.__version__} fla={has_fla}",
        flush=True,
    )

    test_res = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_phase2_extractor.py", "-v"],
        capture_output=True,
        text=True,
    )
    print(test_res.stdout, flush=True)
    if test_res.stderr:
        print(test_res.stderr, flush=True)
    if test_res.returncode != 0:
        raise RuntimeError(f"Remote unit tests failed (rc={test_res.returncode})")

    from scripts.colab_extract_nippers import (
        SAMPLED_BASE_LAYERS,
        _load_records,
        build_nippers_and_base_runner,
        run_base_qwen_pass,
        run_nippers_pass,
    )

    frontier = _load_records(Path("/app/data/processed/frontier_suite_v2.jsonl"))
    bundle = build_nippers_and_base_runner(expert_quant="fp8")

    humans = [r for r in frontier if r["label_4way"] == "human"][:5]
    ais = [r for r in frontier if r["label_4way"] == "ai_generated"][:5]
    subset = humans + ais
    tmp_dir = Path("/tmp/sanity_out")

    # Padding invariance check (batch_size=1 vs batch_size=4 on 4 mixed-length docs)
    mixed = sorted(subset, key=lambda r: len(r["text"]))
    pad_check_docs = [mixed[0], mixed[1], mixed[-2], mixed[-1]]
    n_bs1 = run_nippers_pass(
        bundle, pad_check_docs, copies=2, batch_size=1,
        save_hiddens=True, save_tokens=False, save_router=False, out_npz=tmp_dir / "pad_n_1.npz",
    )
    n_bs4 = run_nippers_pass(
        bundle, pad_check_docs, copies=2, batch_size=4,
        save_hiddens=True, save_tokens=False, save_router=False, out_npz=tmp_dir / "pad_n_4.npz",
    )
    b_bs1 = run_base_qwen_pass(bundle, pad_check_docs, batch_size=1, out_npz=tmp_dir / "pad_b_1.npz")
    b_bs4 = run_base_qwen_pass(bundle, pad_check_docs, batch_size=4, out_npz=tmp_dir / "pad_b_4.npz")

    import numpy as np

    diff_n_prob = float(np.max(np.abs(n_bs1["doc_probs_mean"] - n_bs4["doc_probs_mean"])))
    diff_n_logit = float(np.max(np.abs(n_bs1["doc_logits_mean"] - n_bs4["doc_logits_mean"])))
    diff_n_hid = float(np.max(np.abs(n_bs1["layer_hiddens"].astype(np.float32) - n_bs4["layer_hiddens"].astype(np.float32))))
    diff_b_nll = float(np.max(np.abs(b_bs1["nll_mean"] - b_bs4["nll_mean"])))
    diff_b_hid = float(np.max(np.abs(b_bs1["layer_hiddens"].astype(np.float32) - b_bs4["layer_hiddens"].astype(np.float32))))
    print(
        f"\n[padding-check bs1 vs bs4] Nippers prob_diff={diff_n_prob:.5f}, logit_diff={diff_n_logit:.5f}, "
        f"hid_diff={diff_n_hid:.5f} | Base nll_diff={diff_b_nll:.5f}, hid_diff={diff_b_hid:.5f}",
        flush=True,
    )
    if diff_n_prob >= 0.02 or diff_n_logit >= 0.15 or diff_b_nll >= 0.05:
        raise RuntimeError(
            f"Padding invariance check failed: diff_n_prob={diff_n_prob}, diff_n_logit={diff_n_logit}, diff_b_nll={diff_b_nll}"
        )

    t0 = time.perf_counter()
    r2 = run_nippers_pass(
        bundle, subset, copies=2, batch_size=batch_size,
        save_hiddens=True, save_tokens=True, save_router=True, out_npz=tmp_dir / "r2.npz",
    )
    r2_dt = time.perf_counter() - t0

    t1 = time.perf_counter()
    r1 = run_nippers_pass(
        bundle, subset, copies=1, batch_size=batch_size,
        save_hiddens=True, save_tokens=False, save_router=True,
        sampled_layers=SAMPLED_BASE_LAYERS, out_npz=tmp_dir / "r1.npz",
    )
    r1_dt = time.perf_counter() - t1

    t2 = time.perf_counter()
    base = run_base_qwen_pass(bundle, subset, batch_size=batch_size, out_npz=tmp_dir / "base.npz")
    base_dt = time.perf_counter() - t2

    print("\n=== H100 NATIVE FP8 SANITY CHECK (5 human + 5 ai_generated) ===", flush=True)
    for i, rec in enumerate(subset):
        p2 = r2["doc_probs_mean"][i]
        p1 = r1["doc_probs_mean"][i]
        print(
            f"  [{i}] {rec['label_4way']:<12} ({rec['model_family']:<9}) | "
            f"R2=[H:{p2[0]:.3f} A:{p2[1]:.3f} G:{p2[2]:.3f}] "
            f"R1=[H:{p1[0]:.3f} A:{p1[1]:.3f} G:{p1[2]:.3f}] "
            f"BasePPL={base['ppl'][i]:.2f}",
            flush=True,
        )

    for arr in list(r2.values()) + list(r1.values()) + list(base.values()):
        if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise RuntimeError("Non-finite values detected during sanity check!")

    human_h = float(r2["doc_probs_mean"][:5, 0].mean())
    ai_nonhuman = float((r2["doc_probs_mean"][5:, 1] + r2["doc_probs_mean"][5:, 2]).mean())
    ai_g = float(r2["doc_probs_mean"][5:, 2].mean())
    peak_gb = torch.cuda.max_memory_allocated(0) / (1 << 30)
    proj_s = (2674 * (r2_dt + r1_dt + base_dt) + 540 * (r2_dt + r1_dt)) / len(subset)
    print(
        f"Mean Human P(H)={human_h:.4f}, Mean AI P(A+G)={ai_nonhuman:.4f} (P(G)={ai_g:.4f}) | "
        f"Peak VRAM={peak_gb:.2f} GiB | rates: R2={len(subset)/r2_dt:.2f}/s R1={len(subset)/r1_dt:.2f}/s "
        f"Base={len(subset)/base_dt:.2f}/s | Projected full runtime={proj_s / 60:.1f} min",
        flush=True,
    )
    if human_h < 0.70 or ai_nonhuman < 0.85:
        raise RuntimeError(
            f"Classifier sanity threshold failed: human_h={human_h:.3f}, ai_nonhuman={ai_nonhuman:.3f}"
        )
    return {
        "human_h": human_h,
        "ai_nonhuman": ai_nonhuman,
        "ai_g": ai_g,
        "peak_gib": peak_gb,
        "projected_min": proj_s / 60.0,
    }


@app.function(image=image, gpu="H100", cpu=4, memory=32768, timeout=3600, volumes={"/vol": vol})
def extract_all_h100(batch_size: int = 8) -> dict[str, float]:
    """Run all 4 native FP8 passes and commit `/vol/out/` after each pass."""
    import numpy as np
    import torch

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from scripts.colab_extract_nippers import (
        SAMPLED_BASE_LAYERS,
        _load_records,
        build_nippers_and_base_runner,
        run_base_qwen_pass,
        run_nippers_pass,
    )

    out_dir = Path("/vol/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    frontier = _load_records(Path("/app/data/processed/frontier_suite_v2.jsonl"))
    stability = _load_records(Path("/app/data/processed/split_a3_edit_stability_v2.jsonl"))
    bundle = build_nippers_and_base_runner(expert_quant="fp8")

    t_all = time.perf_counter()

    p1 = out_dir / "nippers_v2_repeat2.npz"
    if not p1.exists():
        run_nippers_pass(
            bundle, frontier, copies=2, batch_size=batch_size,
            save_hiddens=True, save_tokens=True, save_router=True, out_npz=p1,
        )
        vol.commit()

    p2 = out_dir / "nippers_v2_repeat1.npz"
    if not p2.exists():
        run_nippers_pass(
            bundle, frontier, copies=1, batch_size=batch_size,
            save_hiddens=True, save_tokens=False, save_router=True,
            sampled_layers=SAMPLED_BASE_LAYERS, out_npz=p2,
        )
        vol.commit()

    p3 = out_dir / "nippers_stability_a3.npz"
    if not p3.exists():
        s_r2 = run_nippers_pass(
            bundle, stability, copies=2, batch_size=batch_size,
            save_hiddens=False, save_tokens=False, save_router=False, out_npz=out_dir / "_tmp_r2.npz",
        )
        s_r1 = run_nippers_pass(
            bundle, stability, copies=1, batch_size=batch_size,
            save_hiddens=False, save_tokens=False, save_router=False, out_npz=out_dir / "_tmp_r1.npz",
        )
        np.savez_compressed(
            p3,
            doc_ids=s_r2["doc_ids"],
            r2_doc_probs_mean=s_r2["doc_probs_mean"],
            r1_doc_probs_mean=s_r1["doc_probs_mean"],
            r2_doc_logits_mean=s_r2["doc_logits_mean"],
            r1_doc_logits_mean=s_r1["doc_logits_mean"],
            r2_pool_entropy=s_r2["pool_entropy"],
            r1_pool_entropy=s_r1["pool_entropy"],
        )
        (out_dir / "_tmp_r2.npz").unlink(missing_ok=True)
        (out_dir / "_tmp_r1.npz").unlink(missing_ok=True)
        vol.commit()

    p4 = out_dir / "base_qwen36_v2.npz"
    if not p4.exists():
        run_base_qwen_pass(bundle, frontier, batch_size=batch_size, out_npz=p4)
        vol.commit()

    elapsed = time.perf_counter() - t_all
    peak_gb = torch.cuda.max_memory_allocated(0) / (1 << 30)
    meta = {
        "detector_repo": "matthewagi/AI-Detector-35BA3B",
        "base_repo": bundle["config"]["base_repository"],
        "base_revision": bundle["config"]["base_revision"],
        "expert_quant": bundle["expert_quant"],
        "batch_size": batch_size,
        "n_frontier": len(frontier),
        "n_stability": len(stability),
        "sampled_base_layers": SAMPLED_BASE_LAYERS,
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_vram_gib": peak_gb,
        "total_elapsed_s": elapsed,
    }
    (out_dir / "extraction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[done] Full H100 extraction completed in {elapsed:.1f}s (peak VRAM={peak_gb:.2f} GiB)", flush=True)
    return {"elapsed_s": elapsed, "peak_vram_gib": peak_gb}


@app.local_entrypoint()
def main(step: str = "all", batch_size: int = 8) -> None:
    if step in ("download", "all"):
        print("Running Stage A: CPU weight download...", flush=True)
        print(download_weights.remote(), flush=True)
    if step in ("sanity", "all"):
        print("Running Stage B: H100 unit tests + sanity check...", flush=True)
        print(sanity_check_h100.remote(batch_size=batch_size), flush=True)
    if step in ("extract", "all"):
        print("Running Stage C: H100 full native FP8 extraction...", flush=True)
        print(extract_all_h100.remote(batch_size=batch_size), flush=True)
