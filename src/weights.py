"""Zero-GPU weight-space forensics for matthewagi/AI-Detector-35BA3B (Nippers).

Analyzes `trainable.safetensors` (~592 MB, 414 FP32 tensors) in pure NumPy without
requiring a GPU or downloading the 35B Qwen3.6 backbone:
- Exact QR-based SVD and Frobenius norms for rank-2 routed-expert LoRAs (40 x 256)
  and rank-16 shared-expert LoRAs (40 layers), testing Pangram 4 Table 1's MoE question.
- Encoder (L0-19) vs. compressed decoder (L20-39) and linear vs. full-attention breakdown.
- TokenHead subspace geometry (local `token` vs. global `context` streams, 3-class readout).
- ChunkAttentionPool and `donor` retrieval-layer subspace alignment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from safetensors import safe_open


CLASS_NAMES = ("Human", "Assisted", "Generated")


def download_nippers_weights(
    cache_dir: str | Path | None = None,
    repo_id: str = "matthewagi/AI-Detector-35BA3B",
) -> tuple[Path, Path]:
    """Download only `trainable.safetensors` and `model-config.json` from Hugging Face."""
    kwargs: dict[str, Any] = {"repo_id": repo_id}
    if cache_dir is not None:
        kwargs["local_dir"] = str(cache_dir)
    weights_path = Path(hf_hub_download(filename="trainable.safetensors", **kwargs))
    config_path = Path(hf_hub_download(filename="model-config.json", **kwargs))
    return weights_path, config_path


def load_safetensors_numpy(path: str | Path) -> dict[str, np.ndarray]:
    """Load all tensors from a `.safetensors` file as float32 NumPy arrays."""
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="numpy", device="cpu") as f:
        for key in f.keys():
            tensors[key] = np.asarray(f.get_tensor(key), dtype=np.float32)
    return tensors


def gini_coefficient(values: np.ndarray) -> float:
    """Compute the Gini coefficient of non-negative values in [0, 1]."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * sorted_arr) / (n * total)) - (n + 1.0) / n)


def effective_rank_from_singular_values(sv: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute Roy-Vetterli effective rank from singular values along the last axis."""
    sv_arr = np.asarray(sv, dtype=np.float64)
    energy = sv_arr ** 2
    denom = np.sum(energy, axis=-1, keepdims=True)
    probs = np.where(denom > eps, energy / np.maximum(denom, eps), 0.0)
    log_p = np.where(probs > eps, np.log(np.maximum(probs, eps)), 0.0)
    entropy = -np.sum(probs * log_p, axis=-1)
    erank = np.exp(entropy)
    return np.where(np.squeeze(denom, axis=-1) > eps, erank, 0.0)


def lora_frobenius_and_singular_values(
    a: np.ndarray,
    b: np.ndarray,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Frobenius norm and singular values of `scale * (b @ a)`.

    Uses reduced QR decompositions (`A^T = Q_A R_A`, `B = Q_B R_B`) so only an `r x r`
    core matrix `scale * R_B @ R_A^T` is SVD-ed, avoiding materializing full `[out, in]`.
    Supports unbatched `[r, in]` / `[out, r]` and batched `[..., r, in]` / `[..., out, r]`.
    """
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    if a_f.shape[:-2] != b_f.shape[:-2]:
        raise ValueError(f"Batch shape mismatch: {a_f.shape[:-2]} vs {b_f.shape[:-2]}")
    if a_f.shape[-2] != b_f.shape[-1]:
        raise ValueError(f"Rank mismatch: A has {a_f.shape[-2]}, B has {b_f.shape[-1]}")

    r, in_dim = a_f.shape[-2], a_f.shape[-1]
    out_dim = b_f.shape[-2]
    if min(in_dim, out_dim) < r:
        dense = float(scale) * np.matmul(b_f, a_f)
        sv = np.linalg.svd(dense, compute_uv=False)
        frob = np.sqrt(np.sum(sv ** 2, axis=-1))
        return frob, sv

    _, r_a = np.linalg.qr(np.swapaxes(a_f, -1, -2), mode="reduced")
    _, r_b = np.linalg.qr(b_f, mode="reduced")
    core = float(scale) * np.matmul(r_b, np.swapaxes(r_a, -1, -2))
    sv = np.linalg.svd(core, compute_uv=False)
    frob = np.sqrt(np.sum(sv ** 2, axis=-1))
    return frob, sv


def _cosine_similarity_matrix(rows: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    unit = arr / np.maximum(norms, eps)
    return unit @ unit.T


def _subspace_principal_angles_deg(u_row_basis: np.ndarray, v_row_basis: np.ndarray) -> np.ndarray:
    """Compute principal angles (degrees) between row spaces of two 2D matrices."""
    _, _, vt_u = np.linalg.svd(np.asarray(u_row_basis, dtype=np.float64), full_matrices=False)
    _, _, vt_v = np.linalg.svd(np.asarray(v_row_basis, dtype=np.float64), full_matrices=False)
    cosines = np.linalg.svd(vt_u @ vt_v.T, compute_uv=False)
    cosines = np.clip(cosines, -1.0, 1.0)
    return np.degrees(np.arccos(cosines))


def _vector_energy_in_row_subspace(vec: np.ndarray, mat: np.ndarray, eps: float = 1e-12) -> float:
    """Return fraction of `vec`'s squared norm lying in the row space of `mat`."""
    v = np.asarray(vec, dtype=np.float64).ravel()
    v_norm_sq = float(np.dot(v, v))
    if v_norm_sq <= eps:
        return 0.0
    _, _, vt = np.linalg.svd(np.asarray(mat, dtype=np.float64), full_matrices=False)
    proj = vt @ v
    return float(np.dot(proj, proj) / v_norm_sq)


def _infer_num_layers(tensors: Mapping[str, np.ndarray]) -> int:
    layer_ids = set()
    for key in tensors:
        if key.startswith("backbone.layers."):
            parts = key.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_ids.add(int(parts[2]))
    if not layer_ids:
        raise ValueError("No `backbone.layers.<L>.*` keys found in tensors.")
    return max(layer_ids) + 1


def _analyze_token_head(tensors: Mapping[str, np.ndarray]) -> dict[str, Any]:
    tok_w = np.asarray(tensors["head.token.weight"], dtype=np.float64)
    ctx_w = np.asarray(tensors["head.context.weight"], dtype=np.float64)
    out_w = np.asarray(tensors["head.out.weight"], dtype=np.float64)
    out_b = np.asarray(tensors["head.out.bias"], dtype=np.float64)
    norm_w = np.asarray(tensors["head.norm.weight"], dtype=np.float64)
    norm_b = np.asarray(tensors["head.norm.bias"], dtype=np.float64)

    sv_tok = np.linalg.svd(tok_w, compute_uv=False)
    sv_ctx = np.linalg.svd(ctx_w, compute_uv=False)
    angles_deg = _subspace_principal_angles_deg(tok_w, ctx_w)
    overlap_mean_cos2 = float(np.mean(np.cos(np.radians(angles_deg)) ** 2))

    # Compare Assisted readout vector against midpoint(Human, Generated)
    h_vec, a_vec, g_vec = out_w[0], out_w[1], out_w[2]
    midpoint = 0.5 * (h_vec + g_vec)
    mid_norm = float(np.linalg.norm(midpoint))
    a_norm = float(np.linalg.norm(a_vec))
    assisted_vs_mid_cos = (
        float(np.dot(a_vec, midpoint) / (a_norm * mid_norm))
        if a_norm > 1e-12 and mid_norm > 1e-12
        else 0.0
    )

    return {
        "token_frobenius": float(np.linalg.norm(tok_w)),
        "context_frobenius": float(np.linalg.norm(ctx_w)),
        "token_to_context_norm_ratio": float(np.linalg.norm(tok_w) / max(np.linalg.norm(ctx_w), 1e-12)),
        "token_singular_values": sv_tok,
        "context_singular_values": sv_ctx,
        "token_effective_rank": float(effective_rank_from_singular_values(sv_tok)),
        "context_effective_rank": float(effective_rank_from_singular_values(sv_ctx)),
        "principal_angles_deg": angles_deg,
        "subspace_overlap_mean_cos2": overlap_mean_cos2,
        "out_row_norms": {name: float(np.linalg.norm(out_w[i])) for i, name in enumerate(CLASS_NAMES)},
        "out_bias": {name: float(out_b[i]) for i, name in enumerate(CLASS_NAMES)},
        "out_cosine_matrix": _cosine_similarity_matrix(out_w),
        "assisted_vs_human_generated_midpoint_cos": assisted_vs_mid_cos,
        "head_norm_weight_mean": float(np.mean(norm_w)),
        "head_norm_weight_std": float(np.std(norm_w)),
        "head_norm_bias_l2": float(np.linalg.norm(norm_b)),
    }


def _analyze_pool_and_donor(tensors: Mapping[str, np.ndarray]) -> dict[str, Any]:
    pool_w = np.asarray(tensors["attention_pool.score.weight"], dtype=np.float64).ravel()
    pool_norm = float(np.linalg.norm(pool_w))

    alignments = {
        "head.token.weight": _vector_energy_in_row_subspace(pool_w, tensors["head.token.weight"]),
        "head.context.weight": _vector_energy_in_row_subspace(pool_w, tensors["head.context.weight"]),
    }
    donor_norms: dict[str, float] = {}
    for suffix in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight"):
        key = f"donor.self_attn.{suffix}"
        if key in tensors:
            mat = np.asarray(tensors[key], dtype=np.float64)
            donor_norms[suffix] = float(np.linalg.norm(mat))
            if suffix in ("q_proj.weight", "k_proj.weight", "v_proj.weight"):
                alignments[key] = _vector_energy_in_row_subspace(pool_w, mat)
    if "donor.input_layernorm.weight" in tensors:
        donor_norms["input_layernorm.weight"] = float(np.linalg.norm(tensors["donor.input_layernorm.weight"]))

    return {
        "pool_score_l2": pool_norm,
        "pool_score_subspace_energy": alignments,
        "donor_norms": donor_norms,
    }


def analyze_trainable_weights(
    tensors_or_path: str | Path | Mapping[str, np.ndarray],
    config: Mapping[str, Any] | Path | str | None = None,
    top_k_experts: int = 8,
) -> dict[str, Any]:
    """Run full zero-GPU weight-space forensics on Nippers `trainable.safetensors`.

    Accepts either a file path to `trainable.safetensors` or an in-memory dict of
    NumPy arrays (useful for testing).
    """
    if isinstance(tensors_or_path, (str, Path)):
        tensors = load_safetensors_numpy(tensors_or_path)
    else:
        tensors = {k: np.asarray(v, dtype=np.float32) for k, v in tensors_or_path.items()}

    if isinstance(config, (str, Path)):
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    elif config is not None:
        cfg = dict(config)
    else:
        cfg = {}

    num_layers = int(cfg.get("encoder_layers", 0)) + int(cfg.get("decoder_layers", 0))
    if num_layers <= 0:
        num_layers = _infer_num_layers(tensors)
    encoder_layers = int(cfg.get("encoder_layers", num_layers // 2))
    lora_alpha = float(cfg.get("lora_alpha", 32.0))
    expert_rank = int(cfg.get("expert_rank", 2))
    shared_rank = int(cfg.get("shared_rank", 16))
    expert_scale = lora_alpha / expert_rank
    shared_scale = lora_alpha / shared_rank
    # Qwen3.5 / 3.6 MoE uses a 3:1 linear_attention : full_attention cadence (3, 7, ..., 39).
    full_attn_layers = set(cfg.get("full_attention_layers", [i for i in range(num_layers) if i % 4 == 3]))

    layer_rows: list[dict[str, Any]] = []
    expert_norm_rows: list[np.ndarray] = []

    for layer_idx in range(num_layers):
        prefix = f"backbone.layers.{layer_idx}.mlp"
        down_frob, _ = lora_frobenius_and_singular_values(
            tensors[f"{prefix}.experts.down_lora.a"],
            tensors[f"{prefix}.experts.down_lora.b"],
            scale=expert_scale,
        )
        gate_up_frob, _ = lora_frobenius_and_singular_values(
            tensors[f"{prefix}.experts.gate_up_lora.a"],
            tensors[f"{prefix}.experts.gate_up_lora.b"],
            scale=expert_scale,
        )
        expert_combined = np.sqrt(down_frob ** 2 + gate_up_frob ** 2)
        expert_norm_rows.append(expert_combined)

        sh_down_frob, sh_down_sv = lora_frobenius_and_singular_values(
            tensors[f"{prefix}.shared_expert.down_proj.a"],
            tensors[f"{prefix}.shared_expert.down_proj.b"],
            scale=shared_scale,
        )
        sh_gate_frob, sh_gate_sv = lora_frobenius_and_singular_values(
            tensors[f"{prefix}.shared_expert.gate_proj.a"],
            tensors[f"{prefix}.shared_expert.gate_proj.b"],
            scale=shared_scale,
        )
        sh_up_frob, sh_up_sv = lora_frobenius_and_singular_values(
            tensors[f"{prefix}.shared_expert.up_proj.a"],
            tensors[f"{prefix}.shared_expert.up_proj.b"],
            scale=shared_scale,
        )
        shared_total = float(np.sqrt(sh_down_frob ** 2 + sh_gate_frob ** 2 + sh_up_frob ** 2))

        sorted_exp = np.sort(expert_combined)[::-1]
        exp_sum = float(np.sum(expert_combined))
        top10_share = float(np.sum(sorted_exp[:10]) / max(exp_sum, 1e-12))
        expected_active_rms = float(np.sqrt(top_k_experts) * np.sqrt(np.mean(expert_combined ** 2)))
        expected_active_sum = float(top_k_experts * np.mean(expert_combined))

        layer_rows.append(
            {
                "layer": layer_idx,
                "stage": "encoder" if layer_idx < encoder_layers else "decoder",
                "block_type": "full_attention" if layer_idx in full_attn_layers else "linear_attention",
                "routed_sum_norm": exp_sum,
                "routed_total_frobenius": float(np.linalg.norm(expert_combined)),
                "routed_mean_norm": float(np.mean(expert_combined)),
                "routed_max_norm": float(np.max(expert_combined)),
                "routed_gini": gini_coefficient(expert_combined),
                "routed_top10_share": top10_share,
                "routed_expected_active8_rms": expected_active_rms,
                "routed_expected_active8_sum": expected_active_sum,
                "shared_total_frobenius": shared_total,
                "shared_down_frobenius": float(sh_down_frob),
                "shared_gate_frobenius": float(sh_gate_frob),
                "shared_up_frobenius": float(sh_up_frob),
                "shared_down_erank": float(effective_rank_from_singular_values(sh_down_sv)),
                "shared_gate_erank": float(effective_rank_from_singular_values(sh_gate_sv)),
                "shared_up_erank": float(effective_rank_from_singular_values(sh_up_sv)),
                "shared_over_active8_rms_ratio": float(shared_total / max(expected_active_rms, 1e-12)),
                "shared_over_all_routed_frobenius_ratio": float(
                    shared_total / max(float(np.linalg.norm(expert_combined)), 1e-12)
                ),
            }
        )

    layer_df = pd.DataFrame(layer_rows)
    expert_norm_matrix = np.stack(expert_norm_rows, axis=0)  # [L, E]

    # Check whether the same expert IDs stay specialized across layers
    expert_mean_across_layers = expert_norm_matrix.mean(axis=0)
    top_global_experts = np.argsort(expert_mean_across_layers)[::-1][:15].tolist()

    stage_summary = (
        layer_df.groupby("stage")[
            [
                "routed_total_frobenius",
                "routed_mean_norm",
                "routed_gini",
                "shared_total_frobenius",
                "shared_over_active8_rms_ratio",
            ]
        ]
        .mean()
        .to_dict(orient="index")
    )
    block_summary = (
        layer_df.groupby("block_type")[
            [
                "routed_total_frobenius",
                "routed_gini",
                "shared_total_frobenius",
                "shared_over_active8_rms_ratio",
            ]
        ]
        .mean()
        .to_dict(orient="index")
    )

    return {
        "config": {
            "num_layers": num_layers,
            "encoder_layers": encoder_layers,
            "experts_per_layer": expert_norm_matrix.shape[1],
            "expert_rank": expert_rank,
            "shared_rank": shared_rank,
            "lora_alpha": lora_alpha,
        },
        "layer_df": layer_df,
        "expert_norm_matrix": expert_norm_matrix,
        "top_global_experts": top_global_experts,
        "stage_summary": stage_summary,
        "block_summary": block_summary,
        "token_head": _analyze_token_head(tensors),
        "pool_and_donor": _analyze_pool_and_donor(tensors),
    }


def plot_weight_forensics(
    results: Mapping[str, Any],
    out_dir: str | Path | None = None,
) -> dict[str, plt.Figure]:
    """Generate 4 diagnostic figures summarizing Nippers' trained parameter structure."""
    layer_df: pd.DataFrame = results["layer_df"]
    expert_mat: np.ndarray = results["expert_norm_matrix"]
    head: dict[str, Any] = results["token_head"]
    pool_donor: dict[str, Any] = results["pool_and_donor"]
    enc_layers = int(results["config"]["encoder_layers"])

    figs: dict[str, plt.Figure] = {}
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    # 1. Layerwise Shared vs. Routed Expert Norms
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    layers = layer_df["layer"].to_numpy()
    ax1.plot(layers, layer_df["shared_total_frobenius"], marker="o", label="Shared Expert LoRA (r=16)")
    ax1.plot(layers, layer_df["routed_expected_active8_rms"], marker="s", label="Routed Experts Expected Active-8 RMS (r=2)")
    ax1.plot(layers, layer_df["routed_total_frobenius"], linestyle="--", alpha=0.7, label="All 256 Routed Experts Total ||ΔW||_F")
    for l_idx in layer_df.loc[layer_df["block_type"] == "full_attention", "layer"]:
        ax1.axvline(l_idx, color="grey", alpha=0.18, linewidth=1)
    ax1.axvline(enc_layers - 0.5, color="crimson", linestyle=":", linewidth=1.8, label="L19/L20 64x Compression Boundary")
    ax1.set_ylabel("Frobenius Norm ||ΔW||_F")
    ax1.set_title("Nippers (35BA3B) LoRA Adaptation Profile Across Layers (Shared vs. Routed)")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(layers, layer_df["shared_over_active8_rms_ratio"], marker="o", color="tab:purple", label="Shared / Expected Active-8 RMS Ratio")
    ax2.axhline(1.0, color="black", linestyle="--", alpha=0.4)
    ax2.axvline(enc_layers - 0.5, color="crimson", linestyle=":", linewidth=1.8)
    ax2.set_xlabel("Backbone Layer Index (Grey lines = Full-Attention layers)")
    ax2.set_ylabel("Norm Ratio")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(alpha=0.25)
    fig1.tight_layout()
    figs["layer_norms"] = fig1

    # 2. Expert Specialization Heatmap + Gini
    fig2, (ax_hm, ax_gini) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [3, 1.2]})
    im = ax_hm.imshow(expert_mat, aspect="auto", cmap="viridis")
    ax_hm.axhline(enc_layers - 0.5, color="white", linestyle="--", linewidth=1.5)
    ax_hm.set_xlabel("Routed Expert ID (0..255)")
    ax_hm.set_ylabel("Layer Index (0..39)")
    ax_hm.set_title("Per-Expert Combined LoRA Frobenius Norm")
    fig2.colorbar(im, ax=ax_hm, fraction=0.03, pad=0.02)

    ax_gini.plot(layer_df["routed_gini"], layers, marker="o", color="tab:orange")
    ax_gini.axhline(enc_layers - 0.5, color="crimson", linestyle=":", linewidth=1.5)
    ax_gini.invert_yaxis()
    ax_gini.set_xlabel("Expert Norm Gini Coefficient")
    ax_gini.set_ylabel("Layer Index")
    ax_gini.set_title("Expert Concentration")
    ax_gini.grid(alpha=0.25)
    fig2.tight_layout()
    figs["expert_specialization"] = fig2

    # 3. TokenHead Spectra & 3-Class Cosine Geometry
    fig3, (ax_sv, ax_cos) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_sv.plot(head["token_singular_values"], label=f"head.token (erank={head['token_effective_rank']:.1f})")
    ax_sv.plot(head["context_singular_values"], label=f"head.context (erank={head['context_effective_rank']:.1f})")
    ax_sv.set_yscale("log")
    ax_sv.set_xlabel("Singular Value Index")
    ax_sv.set_ylabel("Singular Value (log)")
    ax_sv.set_title(f"TokenHead Spectra (mean cos^2 overlap = {head['subspace_overlap_mean_cos2']:.3f})")
    ax_sv.legend(fontsize=8)
    ax_sv.grid(alpha=0.25)

    cos_mat = head["out_cosine_matrix"]
    im3 = ax_cos.imshow(cos_mat, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    ax_cos.set_xticks(range(3), CLASS_NAMES)
    ax_cos.set_yticks(range(3), CLASS_NAMES)
    for i in range(3):
        for j in range(3):
            ax_cos.text(j, i, f"{cos_mat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)
    ax_cos.set_title("TokenHead Output Class Cosine Similarity")
    fig3.colorbar(im3, ax=ax_cos, fraction=0.046, pad=0.04)
    fig3.tight_layout()
    figs["token_head_geometry"] = fig3

    # 4. ChunkAttentionPool & Donor Subspace Alignment
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    align = pool_donor["pool_score_subspace_energy"]
    labels = list(align.keys())
    vals = [align[k] for k in labels]
    ax4.barh(labels, vals, color="teal")
    ax4.set_xlim(0.0, 1.0)
    ax4.set_xlabel("Fraction of ||attention_pool.score||^2 in Matrix Row Space")
    ax4.set_title(f"ChunkAttentionPool Alignment (||score||_2 = {pool_donor['pool_score_l2']:.3f})")
    ax4.grid(axis="x", alpha=0.25)
    fig4.tight_layout()
    figs["pool_donor_alignment"] = fig4

    if out_path is not None:
        for name, fig in figs.items():
            fig.savefig(out_path / f"{name}.png", dpi=160, bbox_inches="tight")

    return figs
