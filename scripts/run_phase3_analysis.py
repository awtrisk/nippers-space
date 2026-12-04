"""Run Phase 3 mechanistic interpretability & confound-controlled Pangram Space analysis.

Reads `outputs/02_activations/{nippers_v2_repeat2,nippers_v2_repeat1,base_qwen36_v2,nippers_stability_a3}.npz`
and `data/processed/{frontier_suite_v2,split_a3_edit_stability_v2}.jsonl`, enforces strict zero-leakage
LODO probes, formatting/Base-PPL residualization, domain-matched humanizer training + OOD scoring,
era x register audits, MoE router forensics, TokenHead ablations, and edit-stability breakdowns.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis import (
    compute_pca_and_tsne,
    compute_stability_breakdown,
    eval_linear_probe,
    fit_full_probe_and_score_ood,
    js_divergence_rows,
    rank_selective_experts,
)
from src.dataset import extract_formatting_features, load_records_jsonl

ACT_DIR = REPO_ROOT / "outputs" / "02_activations"
OUT_DIR = REPO_ROOT / "outputs" / "03_phase3_interp"
PHASE0_CSV = REPO_ROOT / "outputs" / "00_weight_forensics" / "layer_summary.csv"

POST_CUTOFF_DOMAINS = {"abstracts", "plos_prose", "essays_2026"}
PRE_CUTOFF_DOMAINS = {"imdb_reviews", "yelp_reviews", "reddit_fiction"}
BALANCED_7_AI_FAMILIES = ["anthropic", "deepseek", "google", "minimax", "openai", "qwen", "zhipu"]

FAMILY_COLORS = {
    "human": "#4B5563",
    "anthropic": "#DC2626",
    "openai": "#059669",
    "google": "#2563EB",
    "qwen": "#D97706",
    "deepseek": "#7C2D12",
    "minimax": "#7C3AED",
    "zhipu": "#DB2777",
    "mistral": "#65A30D",
}

CLASS_COLORS = {
    "human": "#0F766E",
    "ai_generated": "#EA580C",
    "ai_assisted": "#F59E0B",
    "humanized_ai": "#9333EA",
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _sweep_layers(
    hiddens: np.ndarray,
    layers: list[int],
    idx: np.ndarray,
    y_labels: np.ndarray,
    domains: np.ndarray,
    *,
    layer_to_slot: dict[int, int] | None = None,
    confounds: np.ndarray | None = None,
    workers: int | None = None,
    label: str = "sweep",
) -> dict[str, Any]:
    """Run LODO linear probes across `layers` in bounded threads and return curves."""
    t_s = time.perf_counter()
    C_sub = confounds[idx] if confounds is not None else None
    n_workers = workers or min(6, max(1, (os.cpu_count() or 4) // 2))

    def _run_one(pos_and_layer: tuple[int, int]) -> tuple[int, dict[str, Any]]:
        pos_i, li = pos_and_layer
        slot = pos_i if layer_to_slot is None else layer_to_slot[li]
        res = eval_linear_probe(
            hiddens[idx, slot],
            y_labels,
            domains=domains,
            confounds=C_sub,
            cv_mode="lodo",
        )
        return li, res

    items = list(enumerate(layers))
    results_map: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for li, res in pool.map(_run_one, items):
            results_map[li] = res

    bacc, auroc = [], []
    by_layer: dict[str, dict[str, Any]] = {}
    for li in layers:
        res = results_map[li]
        bacc.append(res["balanced_acc"])
        if res["auroc"] is not None:
            auroc.append(res["auroc"])
        by_layer[str(li)] = {
            "balanced_acc": res["balanced_acc"],
            "fold_mean_bacc": res["fold_mean_bacc"],
            "auroc": res["auroc"],
        }
    peak_i = int(np.argmax(bacc))
    print(
        f"    {label:<28} ({len(layers)}L, N={len(idx)}) -> "
        f"peak={bacc[peak_i]:.4f}@L{layers[peak_i]} | L39={bacc[-1]:.4f} ({time.perf_counter()-t_s:.1f}s)",
        flush=True,
    )
    return {
        "layers": layers,
        "balanced_acc": [float(v) for v in bacc],
        "auroc": [float(v) for v in auroc] if auroc else None,
        "peak_layer": int(layers[peak_i]),
        "peak_bacc": float(bacc[peak_i]),
        "final_bacc": float(bacc[-1]),
        "by_layer": by_layer,
    }


def _save_fig(fig: plt.Figure, name: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.name}", flush=True)
    return path


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5})

    print("[phase3] Loading dataset and caching H100 native FP8 arrays into RAM...", flush=True)
    frontier = load_records_jsonl(REPO_ROOT / "data" / "processed" / "frontier_suite_v2.jsonl")
    stability = load_records_jsonl(REPO_ROOT / "data" / "processed" / "split_a3_edit_stability_v2.jsonl")
    phase0_df = pd.read_csv(PHASE0_CSV)

    with np.load(ACT_DIR / "nippers_v2_repeat2.npz") as r2:
        r2_ids = r2["doc_ids"]
        r2_layers = r2["sampled_layers"].astype(int).tolist()
        r2_hid = r2["layer_hiddens"]
        r2_rf = r2["router_freqs"]
        r2_doc_probs = r2["doc_probs_mean"]
        r2_early64 = r2["early64_probs_mean"]
        r2_late = r2["late_probs_mean"]
        r2_tok_only_logits = r2["head_token_only_logits"]
        r2_ctx_only_logits = r2["head_context_only_logits"]
        tok_logits_all = r2["tok_logits"]
        offsets = r2["tok_offsets"]

    with np.load(ACT_DIR / "nippers_v2_repeat1.npz") as r1:
        r1_ids = r1["doc_ids"]
        r1_layers = r1["sampled_layers"].astype(int).tolist()
        r1_hid = r1["layer_hiddens"]
        r1_rf = r1["router_freqs"]
        r1_doc_probs = r1["doc_probs_mean"]
        r1_early64 = r1["early64_probs_mean"]
        r1_late = r1["late_probs_mean"]

    with np.load(ACT_DIR / "base_qwen36_v2.npz") as bs:
        bs_ids = bs["doc_ids"]
        sampled20 = bs["sampled_layers"].astype(int).tolist()
        bs_hid = bs["layer_hiddens"]
        bs_rf = bs["router_freqs"]
        C_ppl = np.column_stack([
            bs["nll_mean"], bs["nll_std"], bs["nll_p10"], bs["nll_p90"], bs["token_entropy_mean"],
        ]).astype(np.float32)

    with np.load(ACT_DIR / "nippers_stability_a3.npz") as st:
        st_r2_probs = st["r2_doc_probs_mean"]
        st_r1_probs = st["r1_doc_probs_mean"]
        st_r2_pool_ent = st["r2_pool_entropy"]
        st_r1_pool_ent = st["r1_pool_entropy"]

    doc_ids = np.array([r.doc_id for r in frontier])
    assert np.array_equal(doc_ids, r2_ids) and np.array_equal(doc_ids, r1_ids) and np.array_equal(doc_ids, bs_ids)
    assert sampled20 == r1_layers
    doc_to_idx = {r.doc_id: i for i, r in enumerate(frontier)}
    slot20_in_r2 = {li: r2_layers.index(li) for li in sampled20}
    slot20_in_20 = {li: idx for idx, li in enumerate(sampled20)}
    r2_all_slots = {li: li for li in r2_layers}

    domains = np.array([r.domain for r in frontier])
    labels4 = np.array([r.label_4way for r in frontier])
    families = np.array([r.model_family for r in frontier])
    model_names = np.array([r.model_name for r in frontier])
    C_fmt = extract_formatting_features([r.text for r in frontier]).astype(np.float32)
    print(f"  arrays cached in RAM ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 1. Human vs Direct AI (N=2,097) + Confound Controls & Era Split
    # ------------------------------------------------------------------
    print("[1/7] Human vs Direct AI layerwise probes + confound controls...", flush=True)
    hd_idx = np.flatnonzero(np.isin(labels4, ["human", "ai_generated"]))
    y_hd = labels4[hd_idx]
    d_hd = domains[hd_idx]
    post_idx = np.flatnonzero(np.isin(labels4, ["human", "ai_generated"]) & np.isin(domains, list(POST_CUTOFF_DOMAINS)))
    pre_idx = np.flatnonzero(np.isin(labels4, ["human", "ai_generated"]) & np.isin(domains, list(PRE_CUTOFF_DOMAINS)))

    hd_r2 = _sweep_layers(r2_hid, r2_layers, hd_idx, y_hd, d_hd, layer_to_slot=r2_all_slots, label="H vs AI R2 (40L)")
    hd_r1 = _sweep_layers(r1_hid, sampled20, hd_idx, y_hd, d_hd, layer_to_slot=slot20_in_20, label="H vs AI R1 (20L)")
    hd_base = _sweep_layers(bs_hid, sampled20, hd_idx, y_hd, d_hd, layer_to_slot=slot20_in_20, label="H vs AI Base (20L)")
    hd_r2_fmt = _sweep_layers(r2_hid, sampled20, hd_idx, y_hd, d_hd, layer_to_slot=slot20_in_r2, confounds=C_fmt, label="H vs AI R2 Fmt-Resid")
    hd_r2_ppl = _sweep_layers(r2_hid, sampled20, hd_idx, y_hd, d_hd, layer_to_slot=slot20_in_r2, confounds=C_ppl, label="H vs AI R2 PPL-Resid")
    hd_r2_post = _sweep_layers(r2_hid, sampled20, post_idx, labels4[post_idx], domains[post_idx], layer_to_slot=slot20_in_r2, label="H vs AI Post2026")
    hd_r2_pre = _sweep_layers(r2_hid, sampled20, pre_idx, labels4[pre_idx], domains[pre_idx], layer_to_slot=slot20_in_r2, label="H vs AI PreCutoff")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.plot(hd_r2["layers"], hd_r2["balanced_acc"], "o-", lw=2, ms=3.5, color="#0F766E", label="Nippers Repeat2 (40L)")
    ax.plot(hd_r1["layers"], hd_r1["balanced_acc"], "s--", lw=1.8, ms=4, color="#2563EB", label="Nippers Repeat1 (20L)")
    ax.plot(hd_base["layers"], hd_base["balanced_acc"], "^:", lw=1.8, ms=4.5, color="#6B7280", label="Base Qwen3.6 (20L)")
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.1, alpha=0.8, label="L19→L20 64× bottleneck")
    ax.axvline(17, color="#D97706", ls=":", lw=1.1, alpha=0.8, label="L17 LoRA peak")
    ax.set(xlabel="Layer Index", ylabel="LODO Balanced Accuracy", title="A. Base → Nippers(R1) → Nippers(R2): Human vs Direct AI", ylim=(0.48, 1.01))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(hd_r2["layers"], hd_r2["balanced_acc"], "o-", lw=2, ms=3, color="#0F766E", label=f"Raw LODO (peak={hd_r2['peak_bacc']:.3f})")
    ax.plot(hd_r2_fmt["layers"], hd_r2_fmt["balanced_acc"], "s-", lw=1.6, ms=3.5, color="#EA580C", label=f"Fmt-Residualized (peak={hd_r2_fmt['peak_bacc']:.3f})")
    ax.plot(hd_r2_ppl["layers"], hd_r2_ppl["balanced_acc"], "^-", lw=1.6, ms=3.5, color="#7C3AED", label=f"Base-PPL-Residualized (peak={hd_r2_ppl['peak_bacc']:.3f})")
    ax.plot(hd_r2_post["layers"], hd_r2_post["balanced_acc"], "--", lw=1.6, color="#2563EB", label=f"Post-Cutoff 2026 only (peak={hd_r2_post['peak_bacc']:.3f})")
    ax.plot(hd_r2_pre["layers"], hd_r2_pre["balanced_acc"], ":", lw=1.8, color="#4B5563", label=f"Pre-Cutoff informal only (peak={hd_r2_pre['peak_bacc']:.3f})")
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.0, alpha=0.7)
    ax.set(xlabel="Layer Index", ylabel="LODO Balanced Accuracy", title="B. Confound-Residualized & Era-Split Controls (Nippers R2)", ylim=(0.48, 1.01))
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.suptitle(f"Figure 1: Layerwise Human vs Direct AI Separation & Confound Controls (N={len(hd_idx)})", fontsize=11.5, fontweight="bold")
    _save_fig(fig, "fig01_layerwise_human_ai.png")

    # ------------------------------------------------------------------
    # 2. 7-Way Balanced Model Family Probes + Qwen Self-Recognition
    # ------------------------------------------------------------------
    print("[2/7] 7-way model family probes & Qwen self-recognition...", flush=True)
    fam7_idx = np.flatnonzero((labels4 == "ai_generated") & np.isin(families, BALANCED_7_AI_FAMILIES))
    fam8_idx = np.flatnonzero(labels4 == "ai_generated")
    y_fam7, d_fam7 = families[fam7_idx], domains[fam7_idx]

    fam_r2 = _sweep_layers(r2_hid, sampled20, fam7_idx, y_fam7, d_fam7, layer_to_slot=slot20_in_r2, label="7-Fam R2 (20L)")
    fam_r1 = _sweep_layers(r1_hid, sampled20, fam7_idx, y_fam7, d_fam7, layer_to_slot=slot20_in_20, label="7-Fam R1 (20L)")
    fam_base = _sweep_layers(bs_hid, sampled20, fam7_idx, y_fam7, d_fam7, layer_to_slot=slot20_in_20, label="7-Fam Base (20L)")
    fam_r2_fmt = _sweep_layers(r2_hid, sampled20, fam7_idx, y_fam7, d_fam7, layer_to_slot=slot20_in_r2, confounds=C_fmt, label="7-Fam R2 Fmt-Resid")

    key_ls = [2, 10, 17, 19, 20, 39]
    fam8_key = {
        str(li): eval_linear_probe(r2_hid[fam8_idx, li], families[fam8_idx], domains=domains[fam8_idx], cv_mode="lodo")["balanced_acc"]
        for li in key_ls
    }

    enc_candidates = [(li, acc) for li, acc in zip(fam_r2["layers"], fam_r2["balanced_acc"]) if li < 20]
    enc_peak_li = int(max(enc_candidates, key=lambda x: x[1])[0])
    cm_peak_res = eval_linear_probe(r2_hid[fam7_idx, enc_peak_li], y_fam7, domains=d_fam7, cv_mode="lodo")
    cm_l39_res = eval_linear_probe(r2_hid[fam7_idx, 39], y_fam7, domains=d_fam7, cv_mode="lodo")

    qw_idx = np.flatnonzero((labels4 == "ai_generated") & np.isin(model_names, ["qwen3-6-35b-a3b", "qwen4-max"]))
    y_qw, d_qw = model_names[qw_idx], domains[qw_idx]
    qw_r2 = _sweep_layers(r2_hid, sampled20, qw_idx, y_qw, d_qw, layer_to_slot=slot20_in_r2, label="Qwen3.6 vs 4Max R2")
    qw_r1 = _sweep_layers(r1_hid, sampled20, qw_idx, y_qw, d_qw, layer_to_slot=slot20_in_20, label="Qwen3.6 vs 4Max R1")
    qw_base = _sweep_layers(bs_hid, sampled20, qw_idx, y_qw, d_qw, layer_to_slot=slot20_in_20, label="Qwen3.6 vs 4Max Base")
    qw_r2_ppl = _sweep_layers(r2_hid, sampled20, qw_idx, y_qw, d_qw, layer_to_slot=slot20_in_r2, confounds=C_ppl, label="Qwen vs PPL-Resid")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    ax = axes[0, 0]
    ax.plot(fam_r2["layers"], fam_r2["balanced_acc"], "o-", lw=2, ms=3.5, color="#DC2626", label=f"Nippers R2 (peak={fam_r2['peak_bacc']:.3f}@L{fam_r2['peak_layer']})")
    ax.plot(fam_r1["layers"], fam_r1["balanced_acc"], "s--", lw=1.7, ms=3.5, color="#2563EB", label=f"Nippers R1 (peak={fam_r1['peak_bacc']:.3f}@L{fam_r1['peak_layer']})")
    ax.plot(fam_base["layers"], fam_base["balanced_acc"], "^:", lw=1.7, ms=4, color="#6B7280", label=f"Base Qwen3.6 (peak={fam_base['peak_bacc']:.3f}@L{fam_base['peak_layer']})")
    ax.plot(fam_r2_fmt["layers"], fam_r2_fmt["balanced_acc"], "d-", lw=1.4, ms=3.2, color="#D97706", label=f"R2 Fmt-Resid (L39={fam_r2_fmt['final_bacc']:.3f})")
    ax.axhline(1.0 / 7.0, color="black", ls=":", lw=1, alpha=0.6, label="Chance (1/7 = 0.143)")
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.0, alpha=0.6)
    ax.set(xlabel="Layer Index", ylabel="7-Way LODO Balanced Acc", title=f"A. 7-Way AI Model Family Probe (N={len(fam7_idx)})", ylim=(0.10, 1.0))
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.25)

    for ax_cm, cm_res, title in [
        (axes[0, 1], cm_peak_res, f"B. 7-Way Confusion at Peak Encoder L{enc_peak_li} (bAcc={cm_peak_res['balanced_acc']:.3f})"),
        (axes[1, 0], cm_l39_res, f"C. 7-Way Confusion at Decoder L39 (bAcc={cm_l39_res['balanced_acc']:.3f})"),
    ]:
        cm = cm_res["confusion_matrix"].astype(float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        im = ax_cm.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax_cm.set_xticks(range(len(cm_res["classes"])))
        ax_cm.set_yticks(range(len(cm_res["classes"])))
        ax_cm.set_xticklabels(cm_res["classes"], rotation=35, ha="right", fontsize=8)
        ax_cm.set_yticklabels(cm_res["classes"], fontsize=8)
        for ri in range(cm_norm.shape[0]):
            for ci in range(cm_norm.shape[1]):
                val = cm_norm[ri, ci]
                ax_cm.text(ci, ri, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.5 else "black", fontsize=7.5)
        ax_cm.set(xlabel="Predicted Family", ylabel="True Family", title=title)
        fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    ax.plot(qw_r2["layers"], qw_r2["balanced_acc"], "o-", lw=2, ms=3.5, color="#D97706", label=f"Nippers R2 (peak={qw_r2['peak_bacc']:.3f})")
    ax.plot(qw_r1["layers"], qw_r1["balanced_acc"], "s--", lw=1.7, ms=3.5, color="#2563EB", label=f"Nippers R1 (peak={qw_r1['peak_bacc']:.3f})")
    ax.plot(qw_base["layers"], qw_base["balanced_acc"], "^:", lw=1.7, ms=4, color="#6B7280", label=f"Base Qwen3.6 (peak={qw_base['peak_bacc']:.3f})")
    ax.plot(qw_r2_ppl["layers"], qw_r2_ppl["balanced_acc"], "d-", lw=1.5, ms=3.2, color="#7C3AED", label=f"R2 Base-PPL-Resid (peak={qw_r2_ppl['peak_bacc']:.3f})")
    ax.axhline(0.5, color="black", ls=":", lw=1, alpha=0.6)
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.0, alpha=0.6)
    ax.set(xlabel="Layer Index", ylabel="Binary LODO Balanced Acc", title="D. Qwen Self-Recognition: qwen3-6-35b-a3b vs qwen4-max (N=240)", ylim=(0.45, 1.02))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 2: Model-Family Attribution, Compression Retention & Qwen Self-Recognition", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, "fig02_model_family_probes.png")

    # ------------------------------------------------------------------
    # 3. Pangram Space PCA / t-SNE Projections
    # ------------------------------------------------------------------
    print("[3/7] Computing Pangram Space PCA & t-SNE projections...", flush=True)
    proj_idx = np.flatnonzero((labels4 == "human") | ((labels4 == "ai_generated") & np.isin(families, BALANCED_7_AI_FAMILIES)))
    proj_fams = families[proj_idx]
    proj_is_ai = labels4[proj_idx] == "ai_generated"

    pca_layers = [2, 10, 17, 39]
    tsne_layers = [2, 17, 19, 39]
    pca_proj = {li: compute_pca_and_tsne(r2_hid[proj_idx, li], with_tsne=False) for li in pca_layers}
    tsne_proj = {li: compute_pca_and_tsne(r2_hid[proj_idx, li], with_tsne=True, tsne_perplexity=35.0) for li in tsne_layers}

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8))
    for ci, li in enumerate(pca_layers):
        ax = axes[0, ci]
        xy = pca_proj[li]["pca"]
        var = pca_proj[li]["explained_var"]
        ax.scatter(xy[~proj_is_ai, 0], xy[~proj_is_ai, 1], s=10, alpha=0.7, c="#0F766E", label="Human (240)")
        ax.scatter(xy[proj_is_ai, 0], xy[proj_is_ai, 1], s=7, alpha=0.35, c="#EA580C", label="Direct AI (1,669)")
        ax.set_title(f"PCA L{li} ({var[0]*100:.1f}% / {var[1]*100:.1f}%)")
        ax.set_xticks([])
        ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel("Row 1: Human vs Direct AI (PCA)")
            ax.legend(fontsize=7.5, markerscale=1.5, loc="best")

    for ci, li in enumerate(tsne_layers):
        ax = axes[1, ci]
        xy = tsne_proj[li]["tsne"]
        for fam in ["human"] + BALANCED_7_AI_FAMILIES:
            m = proj_fams == fam
            ax.scatter(xy[m, 0], xy[m, 1], s=9 if fam == "human" else 7, alpha=0.65 if fam == "human" else 0.5, c=FAMILY_COLORS[fam], label=fam)
        ax.set_title(f"t-SNE L{li} (7 AI Families + Human)")
        ax.set_xticks([])
        ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel("Row 2: Family Clusters (t-SNE)")
            ax.legend(fontsize=6.8, markerscale=1.4, ncol=2, loc="best")

    fig.suptitle(f"Figure 3: Seeing in Nippers Space — Progressive Horseshoe & Model-Family Clustering (N={len(proj_idx)})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, "fig03_pangram_space_projections.png")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    compare_specs = [
        ("Base Qwen3.6 (R1)", bs_hid[proj_idx, sampled20.index(17)], bs_hid[proj_idx, sampled20.index(39)]),
        ("Nippers (R1)", r1_hid[proj_idx, sampled20.index(17)], r1_hid[proj_idx, sampled20.index(39)]),
        ("Nippers (R2)", r2_hid[proj_idx, 17], r2_hid[proj_idx, 39]),
    ]
    for ci, (col_title, x17, x39) in enumerate(compare_specs):
        p17 = compute_pca_and_tsne(x17, with_tsne=True, tsne_perplexity=35.0)
        p39 = compute_pca_and_tsne(x39, with_tsne=True, tsne_perplexity=35.0)
        for ri, (proj_d, lname) in enumerate([(p17, "L17 (Encoder Peak)"), (p39, "L39 (Decoder Output)")]):
            ax = axes[ri, ci]
            xy = proj_d["tsne"]
            for fam in ["human"] + BALANCED_7_AI_FAMILIES:
                m = proj_fams == fam
                ax.scatter(xy[m, 0], xy[m, 1], s=7, alpha=0.55, c=FAMILY_COLORS[fam], label=fam)
            ax.set_title(f"{col_title} — {lname}")
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0 and ci == 0:
                ax.legend(fontsize=6.5, markerscale=1.4, ncol=2, loc="best")
    fig.suptitle("Figure 3b: Unconfounded Geometry Comparison — Base(R1) vs Nippers(R1) vs Nippers(R2) (t-SNE)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, "fig03b_base_vs_nippers_geometry.png")

    # ------------------------------------------------------------------
    # 4. Domain-Matched Humanizer Bridge & Authorship Simplex + Zero-Shot OOD
    # ------------------------------------------------------------------
    print("[4/7] Domain-matched Humanizer & Simplex analysis (zero-leakage OOD)...", flush=True)
    dom_match_mask = (
        (labels4 == "human")
        | ((labels4 == "ai_generated") & (families == "anthropic"))
        | (labels4 == "ai_assisted")
        | ((labels4 == "humanized_ai") & (families == "anthropic"))
    )
    dm_idx = np.flatnonzero(dom_match_mask)
    ext_hum_idx = np.flatnonzero((labels4 == "humanized_ai") & (families == "external_humanizer"))
    dm3_idx = dm_idx[labels4[dm_idx] != "ai_assisted"]

    simp4_r2 = _sweep_layers(r2_hid, sampled20, dm_idx, labels4[dm_idx], domains[dm_idx], layer_to_slot=slot20_in_r2, label="Simplex 4-way R2")
    simp3_r2 = _sweep_layers(r2_hid, sampled20, dm3_idx, labels4[dm3_idx], domains[dm3_idx], layer_to_slot=slot20_in_r2, label="Simplex 3-way R2")

    ood_eval_layers = {}
    for li in [17, 19, 39]:
        ood_fit = fit_full_probe_and_score_ood(r2_hid[dm3_idx, li], labels4[dm3_idx], r2_hid[ext_hum_idx, li])
        cls_names = ood_fit["classes"]
        ood_eval_layers[str(li)] = {
            "pred_frac": {c: float(np.mean(ood_fit["ood_preds"] == c)) for c in cls_names},
            "mean_probs": {c: float(ood_fit["ood_probs"][:, ci].mean()) for ci, c in enumerate(cls_names)},
        }

    hum_anth_idx = np.flatnonzero((labels4 == "humanized_ai") & (families == "anthropic"))
    parent_idx = np.array([doc_to_idx[frontier[i].pair_meta["source_ai_doc_id"]] for i in hum_anth_idx])
    parent_set = set(parent_idx.tolist())
    bin_tr_idx = np.array([i for i in hd_idx if i not in parent_set])
    y_bin_tr = np.where(labels4[bin_tr_idx] == "human", "human", "ai_generated")
    ood_eval_bundle_idx = np.concatenate([parent_idx, hum_anth_idx, ext_hum_idx])
    n_p, n_ha = len(parent_idx), len(hum_anth_idx)

    def _paired_layer(li: int) -> tuple[int, float, float, float]:
        probe_bin = fit_full_probe_and_score_ood(r2_hid[bin_tr_idx, li], y_bin_tr, r2_hid[ood_eval_bundle_idx, li])
        ai_col = probe_bin["classes"].index("ai_generated")
        p_all = probe_bin["ood_probs"][:, ai_col]
        return li, float(p_all[:n_p].mean()), float(p_all[n_p : n_p + n_ha].mean()), float(p_all[n_p + n_ha :].mean())

    with ThreadPoolExecutor(max_workers=min(6, max(1, (os.cpu_count() or 4) // 2))) as pool:
        paired_rows = dict((li, (vp, vh, ve)) for li, vp, vh, ve in pool.map(_paired_layer, r2_layers))
    drop_parent = [paired_rows[li][0] for li in r2_layers]
    drop_hum_anth = [paired_rows[li][1] for li in r2_layers]
    drop_ext_hum = [paired_rows[li][2] for li in r2_layers]

    pca_dm17 = compute_pca_and_tsne(r2_hid[dm_idx, 17], X_ood=r2_hid[ext_hum_idx, 17], with_tsne=False)
    pca_dm39 = compute_pca_and_tsne(r2_hid[dm_idx, 39], X_ood=r2_hid[ext_hum_idx, 39], with_tsne=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    for ax_p, p_res, ltitle in [(axes[0, 0], pca_dm17, "A. L17 Simplex PCA + Zero-Shot OOD External Humanizers"), (axes[0, 1], pca_dm39, "B. L39 Simplex PCA + Zero-Shot OOD External Humanizers")]:
        xy = p_res["pca"]
        var = p_res["explained_var"]
        for cls, lbl in [("human", "Human (240)"), ("ai_assisted", "AI-Assisted (217)"), ("ai_generated", "Anthropic Direct (240)"), ("humanized_ai", "Anthropic Humanized (120)")]:
            m = labels4[dm_idx] == cls
            ax_p.scatter(xy[m, 0], xy[m, 1], s=11, alpha=0.65, c=CLASS_COLORS[cls], label=lbl)
        xy_ood = p_res["pca_ood"]
        ax_p.scatter(xy_ood[:, 0], xy_ood[:, 1], s=14, facecolors="none", edgecolors="#6B21A8", linewidths=0.8, alpha=0.65, label="External Humanizers OOD (240)")
        ax_p.set_title(f"{ltitle}\n({var[0]*100:.1f}% / {var[1]*100:.1f}% var)")
        ax_p.legend(fontsize=7.2, markerscale=1.3, loc="best")
        ax_p.set_xticks([])
        ax_p.set_yticks([])

    ax = axes[1, 0]
    ax.plot(simp3_r2["layers"], simp3_r2["balanced_acc"], "o-", lw=2, ms=3.5, color="#9333EA", label=f"3-Way Human/AI/Humanized (peak={simp3_r2['peak_bacc']:.3f})")
    ax.plot(simp4_r2["layers"], simp4_r2["balanced_acc"], "s-", lw=1.8, ms=3.5, color="#0F766E", label=f"4-Way + AI-Assisted (peak={simp4_r2['peak_bacc']:.3f})")
    ax.axhline(1.0 / 3.0, color="#9333EA", ls=":", lw=1, alpha=0.5, label="3-way chance (0.333)")
    ax.axhline(0.25, color="#0F766E", ls=":", lw=1, alpha=0.5, label="4-way chance (0.250)")
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.0, alpha=0.7)
    ax.set(xlabel="Layer Index", ylabel="Domain-Matched LODO Balanced Acc", title=f"C. Domain-Matched Simplex Probes (N={len(dm_idx)} / {len(dm3_idx)})", ylim=(0.2, 1.0))
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.plot(r2_layers, drop_parent, "o-", lw=2, ms=3, color="#EA580C", label="Matched Parent AI (Anthropic)")
    ax.plot(r2_layers, drop_hum_anth, "s-", lw=2, ms=3, color="#9333EA", label="Humanized Anthropic (In-Domain)")
    ax.plot(r2_layers, drop_ext_hum, "^--", lw=1.7, ms=3.5, color="#6B21A8", label="External Humanizers (OOD)")
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.0, alpha=0.7)
    ax.set(xlabel="Layer Index", ylabel="Probe P(Direct AI)", title="D. Paired Humanizer Drop Across Layers (Pangram Fig. 8)", ylim=(0.0, 1.05))
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    fig.suptitle("Figure 4: Domain-Matched Authorship Simplex & Zero-Shot Humanizer Projection", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, "fig04_humanizer_and_simplex.png")

    # ------------------------------------------------------------------
    # 5. TokenHead Decomposition, Repeat2 Boost & Positional Trajectories
    # ------------------------------------------------------------------
    print("[5/7] TokenHead ablations & token-position trajectories...", flush=True)
    tok_only_p = _softmax(r2_tok_only_logits)
    ctx_only_p = _softmax(r2_ctx_only_logits)
    y_hd_bin = (labels4[hd_idx] == "ai_generated").astype(int)
    tokhead_auroc = {
        "full_r2": float(roc_auc_score(y_hd_bin, 1.0 - r2_doc_probs[hd_idx, 0])),
        "full_r1": float(roc_auc_score(y_hd_bin, 1.0 - r1_doc_probs[hd_idx, 0])),
        "token_only": float(roc_auc_score(y_hd_bin, 1.0 - tok_only_p[hd_idx, 0])),
        "context_only": float(roc_auc_score(y_hd_bin, 1.0 - ctx_only_p[hd_idx, 0])),
    }

    groups5 = {
        "human:pre_infrm": np.flatnonzero((labels4 == "human") & np.isin(domains, list(PRE_CUTOFF_DOMAINS))),
        "human:2026_post": np.flatnonzero((labels4 == "human") & np.isin(domains, list(POST_CUTOFF_DOMAINS))),
        "ai_assisted": np.flatnonzero(labels4 == "ai_assisted"),
        "humanized_ai": np.flatnonzero(labels4 == "humanized_ai"),
        "ai_generated": np.flatnonzero(labels4 == "ai_generated"),
    }
    tokhead_group_means, early_late_means = {}, {}
    for gname, gidx in groups5.items():
        tokhead_group_means[gname] = {
            "full_r2": r2_doc_probs[gidx].mean(axis=0).tolist(),
            "full_r1": r1_doc_probs[gidx].mean(axis=0).tolist(),
            "token_only": tok_only_p[gidx].mean(axis=0).tolist(),
            "context_only": ctx_only_p[gidx].mean(axis=0).tolist(),
        }
        early_late_means[gname] = {
            "r1_early64": r1_early64[gidx].mean(axis=0).tolist(),
            "r1_late": r1_late[gidx].mean(axis=0).tolist(),
            "r2_early64": r2_early64[gidx].mean(axis=0).tolist(),
            "r2_late": r2_late[gidx].mean(axis=0).tolist(),
        }

    n_bins = 20
    tok_logits_f32 = tok_logits_all.astype(np.float32)
    traj_probs: dict[str, np.ndarray] = {}
    for cls in ["human", "ai_assisted", "humanized_ai", "ai_generated"]:
        c_idx = np.flatnonzero(labels4 == cls)
        bin_sums = np.zeros((n_bins, 3), dtype=np.float64)
        bin_cnts = np.zeros((n_bins,), dtype=np.float64)
        for di in c_idx:
            s, e = int(offsets[di]), int(offsets[di + 1])
            p_tok = _softmax(tok_logits_f32[s:e])
            bins = np.minimum((np.arange(e - s) * n_bins) // max(1, e - s), n_bins - 1)
            np.add.at(bin_sums, bins, p_tok)
            np.add.at(bin_cnts, bins, 1.0)
        traj_probs[cls] = (bin_sums / np.maximum(bin_cnts[:, None], 1.0)).astype(np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax = axes[0]
    g_labels = list(groups5.keys())
    x_pos = np.arange(len(g_labels))
    w = 0.2
    for mi, (mkey, mlabel, col) in enumerate([("full_r2", "Full R2", "#0F766E"), ("token_only", "Token-only", "#2563EB"), ("context_only", "Context-only", "#EA580C"), ("full_r1", "Full R1", "#6B7280")]):
        ax.bar(x_pos + (mi - 1.5) * w, [1.0 - tokhead_group_means[g][mkey][0] for g in g_labels], width=w, color=col, label=mlabel)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(g_labels, rotation=25, ha="right", fontsize=8)
    ax.set(ylabel="Mean P(Assisted + Generated) = 1 - P(H)", title=f"A. TokenHead Ablation Across Groups\n(AUROC: Tok={tokhead_auroc['token_only']:.4f}, FullR2={tokhead_auroc['full_r2']:.4f}, Ctx={tokhead_auroc['context_only']:.4f})", ylim=(0, 1.05))
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    for mi, (ekey, elabel, col) in enumerate([("r1_early64", "R1 Early64", "#93C5FD"), ("r1_late", "R1 Late", "#2563EB"), ("r2_early64", "R2 Early64", "#FDBA74"), ("r2_late", "R2 Late", "#EA580C")]):
        ax.bar(x_pos + (mi - 1.5) * w, [early_late_means[g][ekey][2] for g in g_labels], width=w, color=col, label=elabel)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(g_labels, rotation=25, ha="right", fontsize=8)
    ax.set(ylabel="Mean P(Generated)", title="B. Early-64 Tokens vs Late Tokens (R1 vs R2)", ylim=(0, 0.85))
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[2]
    pct_x = (np.arange(n_bins) + 0.5) * (100.0 / n_bins)
    for cls, lbl in [("human", "Human"), ("ai_assisted", "AI-Assisted"), ("humanized_ai", "Humanized-AI"), ("ai_generated", "Direct AI")]:
        ax.plot(pct_x, 1.0 - traj_probs[cls][:, 0], "o-", lw=2, ms=3.5, color=CLASS_COLORS[cls], label=lbl)
    ax.set(xlabel="Normalized Token Position (%)", ylabel="Mean P(Assisted + Generated)", title="C. Token-Position Score Trajectory (950k tokens)", ylim=(0, 1.02))
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    fig.suptitle("Figure 5: TokenHead Local vs Context Ablation, Repeat2 Gain & Positional Profile", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "fig05_tokenhead_and_repeat2.png")

    # ------------------------------------------------------------------
    # 6. MoE Router Forensics
    # ------------------------------------------------------------------
    print("[6/7] MoE router forensics & expert selectivity...", flush=True)
    rt_hd_r2 = _sweep_layers(r2_rf, r2_layers, hd_idx, y_hd, d_hd, layer_to_slot=r2_all_slots, label="Router H vs AI R2")
    rt_hd_r1 = _sweep_layers(r1_rf, sampled20, hd_idx, y_hd, d_hd, layer_to_slot=slot20_in_20, label="Router H vs AI R1")
    rt_hd_base = _sweep_layers(bs_rf, sampled20, hd_idx, y_hd, d_hd, layer_to_slot=slot20_in_20, label="Router H vs AI Base")
    rt_fam_r2 = _sweep_layers(r2_rf, r2_layers, fam7_idx, y_fam7, d_fam7, layer_to_slot=r2_all_slots, label="Router 7-Fam R2")
    rt_fam_base = _sweep_layers(bs_rf, sampled20, fam7_idx, y_fam7, d_fam7, layer_to_slot=slot20_in_20, label="Router 7-Fam Base")

    js_base_to_r1, js_r1_to_r2 = [], []
    for slot_s, li in enumerate(sampled20):
        slot_r2 = slot20_in_r2[li]
        js_base_to_r1.append(float(js_divergence_rows(bs_rf[:, slot_s], r1_rf[:, slot_s]).mean()))
        js_r1_to_r2.append(float(js_divergence_rows(r1_rf[:, slot_s], r2_rf[:, slot_r2]).mean()))

    top_experts = rank_selective_experts(r2_rf[hd_idx], (y_hd == "ai_generated"), layer_indices=r2_layers, top_k=24)
    p0_routed_frob = phase0_df.sort_values("layer")["routed_total_frobenius"].to_numpy()
    corr_js_frob = float(np.corrcoef(js_base_to_r1, p0_routed_frob[sampled20])[0, 1])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    ax = axes[0]
    ax.plot(rt_hd_r2["layers"], rt_hd_r2["balanced_acc"], "o-", lw=2, ms=3, color="#0F766E", label=f"H vs AI Nippers R2 (peak={rt_hd_r2['peak_bacc']:.3f})")
    ax.plot(rt_hd_r1["layers"], rt_hd_r1["balanced_acc"], "s--", lw=1.6, ms=3.5, color="#2563EB", label=f"H vs AI Nippers R1 (peak={rt_hd_r1['peak_bacc']:.3f})")
    ax.plot(rt_hd_base["layers"], rt_hd_base["balanced_acc"], "^:", lw=1.6, ms=4, color="#6B7280", label=f"H vs AI Base R1 (peak={rt_hd_base['peak_bacc']:.3f})")
    ax.plot(rt_fam_r2["layers"], rt_fam_r2["balanced_acc"], "d-", lw=1.7, ms=3, color="#DC2626", label=f"7-Fam Nippers R2 (peak={rt_fam_r2['peak_bacc']:.3f})")
    ax.plot(rt_fam_base["layers"], rt_fam_base["balanced_acc"], "v:", lw=1.5, ms=3.5, color="#9CA3AF", label=f"7-Fam Base R1 (peak={rt_fam_base['peak_bacc']:.3f})")
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.0, alpha=0.7)
    ax.set(xlabel="Layer Index", ylabel="Router-Only LODO Balanced Acc", title="A. Router-Frequency Probes (256 experts/layer)", ylim=(0.1, 1.0))
    ax.legend(fontsize=7.2, loc="best")
    ax.grid(alpha=0.25)

    ax = axes[1]
    l_line = ax.plot(sampled20, js_base_to_r1, "o-", lw=2, color="#7C3AED", label="JS Div: Base(R1) → Nippers(R1)")
    l2_line = ax.plot(sampled20, js_r1_to_r2, "s--", lw=1.6, color="#0F766E", label="JS Div: Nippers(R1) → Nippers(R2)")
    ax.set(xlabel="Layer Index", ylabel="Mean JSD (bits)")
    ax2 = ax.twinx()
    p_line = ax2.plot(range(40), p0_routed_frob, ":", lw=2, color="#D97706", label="Phase 0 LoRA Fro Norm")
    ax2.set_ylabel("Phase 0 Routed LoRA Frobenius", color="#D97706")
    ax.axvline(19.5, color="#DC2626", ls="--", lw=1.0, alpha=0.7)
    lines = l_line + l2_line + p_line
    ax.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="upper left")
    ax.set_title(f"B. LoRA Routing Shift vs Phase 0 Norm (r={corr_js_frob:.3f})")
    ax.grid(alpha=0.25)

    ax = axes[2]
    show_exp = top_experts[:16][::-1]
    y_e = np.arange(len(show_exp))
    ds = [e["cohen_d"] for e in show_exp]
    ax.barh(y_e, ds, color=["#EA580C" if d > 0 else "#0F766E" for d in ds])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_e)
    ax.set_yticklabels([f"L{e['layer']}:E{e['expert_id']}" for e in show_exp], fontsize=8)
    ax.set(xlabel="Cohen's d (Direct AI − Human)", title="C. Top 16 Selective Experts (Phase 4 Targets)")
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Figure 6: MoE Router Forensics Across 40 Layers × 256 Experts", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "fig06_moe_router_forensics.png")

    # ------------------------------------------------------------------
    # 7. Edit Stability Breakdown (split_a3, N=540)
    # ------------------------------------------------------------------
    print("[7/7] Edit stability breakdown across 64-token boundaries...", flush=True)
    stab_summary = compute_stability_breakdown(stability, st_r2_probs, st_r1_probs, st_r2_pool_ent, st_r1_pool_ent)
    atk_order = ["benign_inline_edit", "prefix_shift_4", "prefix_shift_16", "prefix_shift_32", "prefix_shift_64"]
    atk_labels = ["benign_inline", "prefix_4w", "prefix_16w", "prefix_32w", "prefix_64w"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    xp = np.arange(len(atk_order))
    ax.bar(xp - 0.25, [stab_summary["by_attack"][a]["r2_flip_3way"] * 100.0 for a in atk_order], width=0.25, color="#EA580C", label="R2 3-way flip %")
    ax.bar(xp, [stab_summary["by_attack"][a]["r1_flip_3way"] * 100.0 for a in atk_order], width=0.25, color="#2563EB", label="R1 3-way flip %")
    ax.bar(xp + 0.25, [stab_summary["by_attack"][a]["r2_flip_binary"] * 100.0 for a in atk_order], width=0.25, color="#0F766E", label="R2 Binary flip %")
    ax.axhline(0.15, color="black", ls="--", lw=1.1, label="Pangram 4.1 ref (0.15%)")
    ax.set_xticks(xp)
    ax.set_xticklabels(atk_labels)
    ax.set(ylabel="Flip Rate (%)", title=f"A. Edit-Stability Flip Rate (Overall R2 3-way={stab_summary['overall']['r2_flip_3way']:.2%})")
    ax.legend(fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ax.plot(xp, [stab_summary["by_attack"][a]["r2_max_dp_mean"] for a in atk_order], "o-", lw=2, color="#EA580C", label="Mean max |ΔP| (R2)")
    ax.plot(xp, [stab_summary["by_attack"][a]["r2_max_dp_p95"] for a in atk_order], "s--", lw=1.7, color="#DC2626", label="P95 max |ΔP| (R2)")
    ax2 = ax.twinx()
    l_e = ax2.plot(xp, [abs(stab_summary["by_attack"][a]["r2_pool_ent_delta"]) for a in atk_order], "^:", lw=1.8, color="#7C3AED", label="|Δ ChunkPool Entropy|")
    ax2.set_ylabel("|Δ ChunkAttentionPool Entropy|", color="#7C3AED")
    ax.set_xticks(xp)
    ax.set_xticklabels(atk_labels)
    ax.set(ylabel="Probability Drift max |ΔP|", title="B. 64-Token Chunk Phase-Shift Drift Magnitude")
    lines_s = ax.get_lines() + l_e
    ax.legend(lines_s, [l.get_label() for l in lines_s], fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.suptitle("Figure 7: Edit-Stability Stress Test (split_a3, 90 roots × 5 edits = 450 pairs)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "fig07_edit_stability.png")

    summary = {
        "n_frontier": len(frontier),
        "n_stability": len(stability),
        "elapsed_s": float(time.perf_counter() - t0),
        "human_vs_direct_ai": {
            "n": int(len(hd_idx)),
            "r2_raw": hd_r2,
            "r1_raw": hd_r1,
            "base_qwen36": hd_base,
            "r2_fmt_residualized": hd_r2_fmt,
            "r2_ppl_residualized": hd_r2_ppl,
            "r2_post_cutoff_2026_only": hd_r2_post,
            "r2_pre_cutoff_only": hd_r2_pre,
        },
        "model_family_7way": {
            "n": int(len(fam7_idx)),
            "families": BALANCED_7_AI_FAMILIES,
            "r2_raw": fam_r2,
            "r1_raw": fam_r1,
            "base_qwen36": fam_base,
            "r2_fmt_residualized": fam_r2_fmt,
            "encoder_peak_layer": enc_peak_li,
            "encoder_peak_bacc": float(cm_peak_res["balanced_acc"]),
            "decoder_l39_bacc": float(cm_l39_res["balanced_acc"]),
            "families_8way_incl_mistral_key_layers": fam8_key,
        },
        "qwen_self_recognition": {
            "n": int(len(qw_idx)),
            "r2_raw": qw_r2,
            "r1_raw": qw_r1,
            "base_qwen36": qw_base,
            "r2_ppl_residualized": qw_r2_ppl,
        },
        "domain_matched_simplex_and_humanizers": {
            "n_4way_domain_matched": int(len(dm_idx)),
            "n_3way_domain_matched": int(len(dm3_idx)),
            "n_external_ood": int(len(ext_hum_idx)),
            "r2_3way": simp3_r2,
            "r2_4way": simp4_r2,
            "zero_shot_ood_external_humanizers": ood_eval_layers,
            "paired_parent_drop_r2_layers": {
                "parent_anthropic": drop_parent,
                "humanized_anthropic": drop_hum_anth,
                "external_ood_humanized": drop_ext_hum,
            },
        },
        "token_head_ablations": {
            "binary_auroc": tokhead_auroc,
            "group_mean_probs_h_a_g": tokhead_group_means,
            "early64_vs_late_probs_h_a_g": early_late_means,
        },
        "moe_router_forensics": {
            "h_vs_ai_r2": rt_hd_r2,
            "h_vs_ai_r1": rt_hd_r1,
            "h_vs_ai_base": rt_hd_base,
            "fam7_r2": rt_fam_r2,
            "fam7_base": rt_fam_base,
            "sampled_layers": sampled20,
            "js_base_to_r1": js_base_to_r1,
            "js_r1_to_r2": js_r1_to_r2,
            "corr_js_vs_phase0_lora_frob": corr_js_frob,
            "top_selective_experts": top_experts,
        },
        "edit_stability": stab_summary,
        "disclosures": [
            "Anthropic/OpenAI generated via CLI defaults; 6 EmpirioLabs families at temperature=0.8, top_p=0.95.",
            "Google slot uses open-weight gemma-4-26b-a4b; Meta Llama absent; mistral-small-4 omitted from 7-way main curve due to 52/240 short/empty skips (8-way reported in key layers).",
            "In-domain humanized_ai is Anthropic paraphrased by Sonnet; external_humanizers_v2 is strictly held out as zero-shot OOD.",
            "Era (post_cutoff_2026 vs pre_cutoff) is partially confounded with formal vs informal register in human seeds and is analyzed explicitly in Fig 1B.",
        ],
    }
    sum_path = OUT_DIR / "phase3_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[phase3] Complete in {summary['elapsed_s']:.1f}s -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
