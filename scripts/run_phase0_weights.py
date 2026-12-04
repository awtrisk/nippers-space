"""Run zero-GPU Phase 0 weight forensics on matthewagi/AI-Detector-35BA3B (Nippers)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.weights import (
    CLASS_NAMES,
    analyze_trainable_weights,
    download_nippers_weights,
    plot_weight_forensics,
)


def _to_jsonable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def main() -> None:
    cache_dir = REPO_ROOT / "data" / "weights" / "nippers_35b"
    out_dir = REPO_ROOT / "outputs" / "00_weight_forensics"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading trainable.safetensors & model-config.json (if not cached)...")
    weights_path, config_path = download_nippers_weights(cache_dir=cache_dir)
    print(f"Weights: {weights_path} ({weights_path.stat().st_size / 1e6:.2f} MB)")

    results = analyze_trainable_weights(weights_path, config=config_path)
    layer_df: pd.DataFrame = results["layer_df"]
    layer_df.to_csv(out_dir / "layer_summary.csv", index=False)

    figs = plot_weight_forensics(results, out_dir=out_dir)
    print(f"Saved {len(figs)} figures to {out_dir}")

    summary_payload = {
        "config": results["config"],
        "stage_summary": results["stage_summary"],
        "block_summary": results["block_summary"],
        "top_global_experts": results["top_global_experts"],
        "token_head": {
            k: v
            for k, v in results["token_head"].items()
            if k != "principal_angles_deg"
        },
        "token_head_principal_angles_summary": {
            "min_deg": float(np.min(results["token_head"]["principal_angles_deg"])),
            "median_deg": float(np.median(results["token_head"]["principal_angles_deg"])),
            "max_deg": float(np.max(results["token_head"]["principal_angles_deg"])),
        },
        "pool_and_donor": results["pool_and_donor"],
        "layer_summary": layer_df,
    }
    (out_dir / "forensics_summary.json").write_text(
        json.dumps(_to_jsonable(summary_payload), indent=2), encoding="utf-8"
    )

    print("\n=== STAGE SUMMARY (Encoder L0-19 vs Decoder L20-39) ===")
    for stage, vals in results["stage_summary"].items():
        print(f"  {stage}: " + ", ".join(f"{k}={v:.4f}" for k, v in vals.items()))

    print("\n=== BLOCK TYPE SUMMARY (linear_attention vs full_attention) ===")
    for btype, vals in results["block_summary"].items():
        print(f"  {btype}: " + ", ".join(f"{k}={v:.4f}" for k, v in vals.items()))

    print("\n=== TOP 5 LAYERS BY SHARED EXPERT NORM ===")
    print(
        layer_df.nlargest(5, "shared_total_frobenius")[
            ["layer", "stage", "block_type", "shared_total_frobenius", "routed_expected_active8_rms", "shared_over_active8_rms_ratio"]
        ].to_string(index=False)
    )

    print("\n=== TOP 5 LAYERS BY ROUTED TOTAL FROBENIUS NORM ===")
    print(
        layer_df.nlargest(5, "routed_total_frobenius")[
            ["layer", "stage", "block_type", "routed_total_frobenius", "routed_gini", "routed_top10_share"]
        ].to_string(index=False)
    )

    print("\n=== L18-L21 BOUNDARY TRANSITION ===")
    print(
        layer_df[layer_df["layer"].isin([18, 19, 20, 21])][
            ["layer", "stage", "block_type", "shared_total_frobenius", "routed_total_frobenius", "routed_expected_active8_rms", "shared_over_active8_rms_ratio", "routed_gini"]
        ].to_string(index=False)
    )

    head = results["token_head"]
    print("\n=== TOKEN HEAD GEOMETRY ===")
    print(f"  token_frobenius   = {head['token_frobenius']:.4f} | erank = {head['token_effective_rank']:.2f}")
    print(f"  context_frobenius = {head['context_frobenius']:.4f} | erank = {head['context_effective_rank']:.2f}")
    print(f"  token/context norm ratio = {head['token_to_context_norm_ratio']:.4f}")
    print(f"  subspace overlap mean cos^2 = {head['subspace_overlap_mean_cos2']:.4f}")
    print(f"  assisted vs midpoint(Human, Generated) cos = {head['assisted_vs_human_generated_midpoint_cos']:.4f}")
    print(f"  out_row_norms = {head['out_row_norms']}")
    print(f"  out_bias      = {head['out_bias']}")
    print("  out_cosine_matrix:")
    print(pd.DataFrame(head["out_cosine_matrix"], index=CLASS_NAMES, columns=CLASS_NAMES).round(4).to_string())

    print("\n=== CHUNK ATTENTION POOL & DONOR ===")
    print(json.dumps(_to_jsonable(results["pool_and_donor"]), indent=2))
    print("\nTop 15 global routed expert IDs:", results["top_global_experts"])


if __name__ == "__main__":
    main()
