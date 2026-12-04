"""Local CPU analysis & plotting for Phase 4 causal interventions and external humanizer forensics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def _eval_cohort1_pass(
    npz: np.lib.npyio.NpzFile,
    pass_name: str,
    groups: np.ndarray,
    base_probs: np.ndarray,
    tracked_layers: list[int],
) -> dict[str, Any]:
    probs = np.asarray(npz[f"{pass_name}__doc_probs_mean"], dtype=np.float32)
    tok_probs = _softmax_rows(np.asarray(npz[f"{pass_name}__head_token_only_logits"], dtype=np.float32))
    ctx_probs = _softmax_rows(np.asarray(npz[f"{pass_name}__head_context_only_logits"], dtype=np.float32))
    pool_ent = np.asarray(npz[f"{pass_name}__pool_entropy"], dtype=np.float32)
    rf = np.asarray(npz[f"{pass_name}__tracked_router_freqs"], dtype=np.float32)

    for arr_name, arr in (("probs", probs), ("tok_probs", tok_probs), ("ctx_probs", ctx_probs), ("pool_ent", pool_ent), ("rf", rf)):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Non-finite values in {pass_name}__{arr_name}")

    is_hu = (groups == "human:2026_post") | (groups == "human:pre_infrm")
    is_ai = groups == "ai_generated"
    y_bin = np.concatenate([np.zeros(int(is_hu.sum())), np.ones(int(is_ai.sum()))])
    score_non_h = np.concatenate([1.0 - probs[is_hu, 0], 1.0 - probs[is_ai, 0]])
    auroc = float(roc_auc_score(y_bin, score_non_h))
    bin_acc = float(
        0.5
        * (
            (probs[is_hu].argmax(axis=1) == 0).mean()
            + (probs[is_ai].argmax(axis=1) != 0).mean()
        )
    )

    base_pred = base_probs.argmax(axis=1)
    cur_pred = probs.argmax(axis=1)
    overall_flip_3way = float((cur_pred != base_pred).mean())

    slot_by_layer = {li: idx for idx, li in enumerate(tracked_layers)}
    tracked_experts = {
        "L18_E13": (18, 13),
        "L13_E74": (13, 74),
        "L38_E88": (38, 88),
        "L37_E156": (37, 156),
        "L38_E141": (38, 141),
    }

    by_group: dict[str, Any] = {}
    for g in (
        "human:2026_post",
        "human:pre_infrm",
        "ai_generated",
        "ai_assisted",
        "humanized_anthropic",
        "external_humanizers",
    ):
        m = groups == g
        dp = probs[m] - base_probs[m]
        by_group[g] = {
            "n": int(m.sum()),
            "mean_probs": [float(v) for v in probs[m].mean(axis=0)],
            "delta_probs": [float(v) for v in dp.mean(axis=0)],
            "mean_tok_only_probs": [float(v) for v in tok_probs[m].mean(axis=0)],
            "mean_ctx_only_probs": [float(v) for v in ctx_probs[m].mean(axis=0)],
            "flip_3way_vs_clean": float((cur_pred[m] != base_pred[m]).mean()),
            "flip_binary_vs_clean": float(((cur_pred[m] != 0) != (base_pred[m] != 0)).mean()),
            "mean_pool_entropy": float(pool_ent[m].mean()),
            "router": {
                ek: float(rf[m, slot_by_layer[li], ei].mean())
                for ek, (li, ei) in tracked_experts.items()
                if li in slot_by_layer
            },
        }

    # Combine all Human vs Direct AI router stats cleanly
    by_group["human_all"] = {
        "n": int(is_hu.sum()),
        "mean_probs": [float(v) for v in probs[is_hu].mean(axis=0)],
        "delta_probs": [float(v) for v in (probs[is_hu] - base_probs[is_hu]).mean(axis=0)],
        "router": {
            ek: float(rf[is_hu, slot_by_layer[li], ei].mean())
            for ek, (li, ei) in tracked_experts.items()
            if li in slot_by_layer
        },
    }

    return {
        "binary_auroc": auroc,
        "binary_bacc": bin_acc,
        "overall_flip_3way_vs_clean": overall_flip_3way,
        "by_group": by_group,
    }


def _eval_stability_pass(
    npz: np.lib.npyio.NpzFile,
    pass_name: str,
    cohort3: list[dict[str, Any]],
) -> dict[str, Any]:
    probs = np.asarray(npz[f"{pass_name}__doc_probs_mean"], dtype=np.float32)
    doc_ids = [r["doc_id"] for r in cohort3]
    idx_by_id = {did: i for i, did in enumerate(doc_ids)}

    buckets: dict[str, dict[str, list[float]]] = {
        k: {"flip_3way": [], "flip_bin": [], "max_dp": []}
        for k in ("overall", "human", "ai_assisted", "ai_generated")
    }
    for i, r in enumerate(cohort3):
        if r["attack"] != "prefix_shift_64":
            continue
        pi = idx_by_id[r["parent_doc_id"]]
        p_orig = probs[pi]
        p_edit = probs[i]
        f3 = int(p_orig.argmax() != p_edit.argmax())
        fb = int((p_orig.argmax() != 0) != (p_edit.argmax() != 0))
        dp = float(np.max(np.abs(p_edit - p_orig)))
        for bname in ("overall", r["label_4way"]):
            if bname in buckets:
                buckets[bname]["flip_3way"].append(f3)
                buckets[bname]["flip_bin"].append(fb)
                buckets[bname]["max_dp"].append(dp)

    return {
        k: {
            "n_pairs": len(v["flip_3way"]),
            "flip_3way": float(np.mean(v["flip_3way"])) if v["flip_3way"] else 0.0,
            "flip_binary": float(np.mean(v["flip_bin"])) if v["flip_bin"] else 0.0,
            "max_dp_mean": float(np.mean(v["max_dp"])) if v["max_dp"] else 0.0,
        }
        for k, v in buckets.items()
    }


def _eval_counterfactual_pass(
    npz: np.lib.npyio.NpzFile,
    pass_name: str,
    cf_items: list[dict[str, Any]],
    c1_idx_by_id: dict[str, int],
    base_probs: np.ndarray,
    base_tok_probs: np.ndarray,
    base_ctx_probs: np.ndarray,
    base_rf: np.ndarray,
    tracked_layers: list[int],
) -> dict[str, Any]:
    probs = np.asarray(npz[f"{pass_name}__doc_probs_mean"], dtype=np.float32)
    tok_probs = _softmax_rows(np.asarray(npz[f"{pass_name}__head_token_only_logits"], dtype=np.float32))
    ctx_probs = _softmax_rows(np.asarray(npz[f"{pass_name}__head_context_only_logits"], dtype=np.float32))
    rf = np.asarray(npz[f"{pass_name}__tracked_router_freqs"], dtype=np.float32)
    parent_i = np.array([c1_idx_by_id[item["parent_doc_id"]] for item in cf_items], dtype=np.int64)

    p_parent = base_probs[parent_i]
    t_parent = base_tok_probs[parent_i]
    c_parent = base_ctx_probs[parent_i]
    rf_parent = base_rf[parent_i]
    slot = {li: idx for idx, li in enumerate(tracked_layers)}

    return {
        "n": len(cf_items),
        "parent_mean_probs": [float(v) for v in p_parent.mean(axis=0)],
        "cf_mean_probs": [float(v) for v in probs.mean(axis=0)],
        "delta_probs": [float(v) for v in (probs - p_parent).mean(axis=0)],
        "delta_tok_only_probs": [float(v) for v in (tok_probs - t_parent).mean(axis=0)],
        "delta_ctx_only_probs": [float(v) for v in (ctx_probs - c_parent).mean(axis=0)],
        "fooled_as_human_rate": float((probs.argmax(axis=1) == 0).mean()),
        "flip_3way_rate": float((probs.argmax(axis=1) != p_parent.argmax(axis=1)).mean()),
        "flip_binary_rate": float(((probs.argmax(axis=1) != 0) != (p_parent.argmax(axis=1) != 0)).mean()),
        "router_parent": {
            "L18_E13": float(rf_parent[:, slot[18], 13].mean()),
            "L38_E88": float(rf_parent[:, slot[38], 88].mean()),
            "L37_E156": float(rf_parent[:, slot[37], 156].mean()),
            "L38_E141": float(rf_parent[:, slot[38], 141].mean()),
        },
        "router_cf": {
            "L18_E13": float(rf[:, slot[18], 13].mean()),
            "L38_E88": float(rf[:, slot[38], 88].mean()),
            "L37_E156": float(rf[:, slot[37], 156].mean()),
            "L38_E141": float(rf[:, slot[38], 141].mean()),
        },
    }


def _load_phase0_band_norms() -> list[float]:
    path = Path("outputs/00_weight_forensics/layer_summary.csv")
    if not path.exists():
        return [0.0] * 8
    norms = [0.0] * 40
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            norms[int(row["layer"])] = float(row["routed_total_frobenius"])
    return [float(np.mean(norms[s : s + 5])) for s in range(0, 40, 5)]


def main() -> None:
    out_dir = Path("outputs/04_phase4_causal")
    inputs = json.loads((out_dir / "phase4_inputs.json").read_text(encoding="utf-8"))
    audit = json.loads((out_dir / "external_humanizer_audit.json").read_text(encoding="utf-8"))
    npz = np.load(out_dir / "phase4_causal_results.npz", allow_pickle=True)

    cohort1 = inputs["cohort1_records"]
    cohort2_mild = inputs["cohort2_mild"]
    cohort2_heavy = inputs["cohort2_heavy"]
    cohort3 = inputs["cohort3_stability"]

    groups = np.array([r["group"] for r in cohort1])
    c1_idx_by_id = {r["doc_id"]: i for i, r in enumerate(cohort1)}
    tracked_layers = [int(v) for v in npz["tracked_router_layers"].tolist()]

    base_probs = np.asarray(npz["baseline_clean__doc_probs_mean"], dtype=np.float32)
    base_tok_probs = _softmax_rows(np.asarray(npz["baseline_clean__head_token_only_logits"], dtype=np.float32))
    base_ctx_probs = _softmax_rows(np.asarray(npz["baseline_clean__head_context_only_logits"], dtype=np.float32))
    base_rf = np.asarray(npz["baseline_clean__tracked_router_freqs"], dtype=np.float32)
    end_probs = np.asarray(npz["baseline_verify_end__doc_probs_mean"], dtype=np.float32)
    p2_ref = np.array([r["phase2_r2_probs"] for r in cohort1], dtype=np.float32)

    diff_vs_phase2 = float(np.max(np.abs(base_probs - p2_ref)))
    teardown_diff = float(np.max(np.abs(end_probs - base_probs)))
    assert teardown_diff < 1e-3, f"Teardown check failed: {teardown_diff}"

    base_eval = _eval_cohort1_pass(npz, "baseline_clean", groups, base_probs, tracked_layers)

    c1_passes = [
        "exp_zero_L18_E13", "exp_mask_L18_E13",
        "exp_zero_top5_ai_enc", "exp_zero_top10_ai_enc",
        "exp_zero_top5_ai_dec", "exp_zero_top10_ai_dec", "exp_zero_top10_ai_all",
        "exp_zero_top5_hu_dec", "exp_zero_top10_hu_dec", "exp_mask_top10_hu_dec",
        "exp_ctrl_rand5_enc", "exp_ctrl_rand10_dec", "exp_ctrl_rand10_dec_s2",
        "lora_off_L00_04", "lora_off_L05_09", "lora_off_L10_14", "lora_off_L15_19",
        "lora_off_L20_24", "lora_off_L25_29", "lora_off_L30_34", "lora_off_L35_39",
        "lora_off_enc_L00_19", "lora_off_dec_L20_39", "lora_off_all_L00_39",
        "pool_uniform", "donor_skip", "decoder_cross_skip", "pool_uniform_and_donor_skip",
        "steer_L18_erase_probe1d", "steer_L18_erase_diff1d", "steer_L18_erase_rand1d",
        "steer_L18_erase_top5", "steer_L18_erase_rand5",
        "steer_L18_add_pos1", "steer_L18_add_neg1", "steer_L18_add_neg2",
    ]
    c1_results: dict[str, Any] = {"baseline_clean": base_eval}
    for p_name in c1_passes:
        c1_results[p_name] = _eval_cohort1_pass(npz, p_name, groups, base_probs, tracked_layers)

    stab_results = {
        sn: _eval_stability_pass(npz, sn, cohort3)
        for sn in ("stab_clean", "stab_pool_uniform", "stab_donor_skip")
    }
    cf_results = {
        "cf_surface_typos_mild": _eval_counterfactual_pass(
            npz, "cf_surface_typos_mild", cohort2_mild, c1_idx_by_id,
            base_probs, base_tok_probs, base_ctx_probs, base_rf, tracked_layers,
        ),
        "cf_surface_typos_heavy": _eval_counterfactual_pass(
            npz, "cf_surface_typos_heavy", cohort2_heavy, c1_idx_by_id,
            base_probs, base_tok_probs, base_ctx_probs, base_rf, tracked_layers,
        ),
    }

    band_names = [
        "lora_off_L00_04", "lora_off_L05_09", "lora_off_L10_14", "lora_off_L15_19",
        "lora_off_L20_24", "lora_off_L25_29", "lora_off_L30_34", "lora_off_L35_39",
    ]
    phase0_band_norms = _load_phase0_band_norms()
    band_auroc_drop = [base_eval["binary_auroc"] - c1_results[b]["binary_auroc"] for b in band_names]
    band_corr = float(np.corrcoef(phase0_band_norms, band_auroc_drop)[0, 1]) if np.std(band_auroc_drop) > 1e-8 else 0.0

    summary = {
        "baseline_checks": {
            "cohort1_n": len(cohort1),
            "cohort2_n": len(cohort2_mild) + len(cohort2_heavy),
            "cohort3_n": len(cohort3),
            "max_diff_vs_phase2_r2": diff_vs_phase2,
            "teardown_diff": teardown_diff,
            "baseline_binary_auroc": base_eval["binary_auroc"],
        },
        "cohort1_results": c1_results,
        "stability_results": stab_results,
        "counterfactual_results": cf_results,
        "phase0_band_routed_frob": phase0_band_norms,
        "corr_phase0_frob_vs_band_auroc_drop": band_corr,
    }
    (out_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ==================================================================
    # FIGURES (Fig. 08 - Fig. 12)
    # ==================================================================
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # --- Fig 08: MoE Expert Knockouts ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    exp_order = [
        ("baseline_clean", "Clean Baseline"),
        ("exp_ctrl_rand5_enc", "Ctrl Rand5 Enc"),
        ("exp_zero_L18_E13", "Zero L18:E13"),
        ("exp_mask_L18_E13", "Mask L18:E13"),
        ("exp_zero_top5_ai_enc", "Zero Top5 AI Enc"),
        ("exp_zero_top10_ai_enc", "Zero Top10 AI Enc"),
        ("exp_zero_top5_ai_dec", "Zero Top5 AI Dec"),
        ("exp_zero_top10_ai_dec", "Zero Top10 AI Dec"),
        ("exp_zero_top10_ai_all", "Zero Top10 AI All"),
        ("exp_ctrl_rand10_dec", "Ctrl Rand10 Dec s1"),
        ("exp_ctrl_rand10_dec_s2", "Ctrl Rand10 Dec s2"),
        ("exp_zero_top5_hu_dec", "Zero Top5 Hu Dec"),
        ("exp_zero_top10_hu_dec", "Zero Top10 Hu Dec"),
        ("exp_mask_top10_hu_dec", "Mask Top10 Hu Dec"),
    ]
    labels_08 = [lbl for _, lbl in exp_order]
    x08 = np.arange(len(exp_order))
    ai_dp_h = [c1_results[k]["by_group"]["ai_generated"]["delta_probs"][0] for k, _ in exp_order]
    ai_dp_g = [c1_results[k]["by_group"]["ai_generated"]["delta_probs"][2] for k, _ in exp_order]
    hu_dp_h = [c1_results[k]["by_group"]["human_all"]["delta_probs"][0] for k, _ in exp_order]
    hu_post_dp_a = [c1_results[k]["by_group"]["human:2026_post"]["delta_probs"][1] for k, _ in exp_order]
    aurocs_08 = [c1_results[k]["binary_auroc"] for k, _ in exp_order]

    w = 0.36
    axes[0].bar(x08 - w / 2, ai_dp_h, width=w, label="Direct AI $\\Delta P(H)$", color="#d62728")
    axes[0].bar(x08 + w / 2, ai_dp_g, width=w, label="Direct AI $\\Delta P(G)$", color="#1f77b4")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title("A. Direct AI Verdict Shift Under Expert Knockouts")
    axes[0].set_ylabel("$\\Delta$ Probability vs Clean")
    axes[0].set_xticks(x08, labels_08, rotation=42, ha="right", fontsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x08 - w / 2, hu_dp_h, width=w, label="All Human $\\Delta P(H)$", color="#2ca02c")
    axes[1].bar(x08 + w / 2, hu_post_dp_a, width=w, label="2026 Human $\\Delta P(A)$", color="#ff7f0e")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("B. Human Verdict Shift Under Expert Knockouts")
    axes[1].set_ylabel("$\\Delta$ Probability vs Clean")
    axes[1].set_xticks(x08, labels_08, rotation=42, ha="right", fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    bar_cols = ["#444444" if "ctrl" in k or "base" in k else ("#d62728" if "ai" in k or "L18" in k else "#2ca02c") for k, _ in exp_order]
    axes[2].bar(x08, aurocs_08, color=bar_cols, alpha=0.85)
    axes[2].axhline(base_eval["binary_auroc"], color="black", ls="--", lw=1.0, label=f"Clean ({base_eval['binary_auroc']:.4f})")
    axes[2].set_ylim(max(0.45, min(aurocs_08) - 0.04), 1.005)
    axes[2].set_title("C. Binary Human vs Direct AI AUROC")
    axes[2].set_ylabel("AUROC ($1 - P(H)$)")
    axes[2].set_xticks(x08, labels_08, rotation=42, ha="right", fontsize=8)
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 4 Block 1: Causal Necessity of Selective MoE Experts vs Matched Random Controls (Native FP8 H100)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig08_moe_expert_knockouts.png", dpi=180)
    plt.close(fig)

    # --- Fig 09: Layer-Band LoRA Ablations ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
    b_labels = ["L0-4", "L5-9", "L10-14", "L15-19", "L20-24", "L25-29", "L30-34", "L35-39"]
    xb = np.arange(8)
    ax0_twin = axes[0].twinx()
    axes[0].plot(xb, [c1_results[b]["binary_auroc"] for b in band_names], marker="o", lw=2.2, color="#1f77b4", label="Binary AUROC (left)")
    ax0_twin.bar(xb, phase0_band_norms, alpha=0.25, color="#ff7f0e", width=0.55, label="Phase 0 LoRA Fro Norm (right)")
    axes[0].axhline(base_eval["binary_auroc"], color="#1f77b4", ls="--", lw=0.9)
    axes[0].axvline(3.5, color="black", ls=":", lw=1.1, label="L19->L20 Split")
    axes[0].set_xticks(xb, b_labels, rotation=25)
    axes[0].set_ylabel("Binary AUROC ($1 - P(H)$)")
    ax0_twin.set_ylabel("Mean Routed LoRA Frobenius Norm", color="#cc5500")
    axes[0].set_title(f"A. 5-Layer LoRA Ablation vs Weight Norm (r={band_corr:.2f})")
    axes[0].grid(alpha=0.25)

    axes[1].plot(xb, [c1_results[b]["by_group"]["ai_generated"]["delta_probs"][2] for b in band_names], marker="o", label="AI Direct $\\Delta P(G)$", color="#1f77b4")
    axes[1].plot(xb, [c1_results[b]["by_group"]["ai_generated"]["delta_probs"][0] for b in band_names], marker="s", label="AI Direct $\\Delta P(H)$", color="#d62728")
    axes[1].plot(xb, [c1_results[b]["by_group"]["ai_assisted"]["delta_probs"][1] for b in band_names], marker="^", label="AI Assisted $\\Delta P(A)$", color="#ff7f0e")
    axes[1].plot(xb, [c1_results[b]["by_group"]["human:2026_post"]["delta_probs"][0] for b in band_names], marker="d", label="2026 Human $\\Delta P(H)$", color="#2ca02c")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].axvline(3.5, color="black", ls=":", lw=1.1)
    axes[1].set_xticks(xb, b_labels, rotation=25)
    axes[1].set_ylabel("$\\Delta$ Mean Probability vs Clean")
    axes[1].set_title("B. Class-Specific Causal Shifts by LoRA Band")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)

    macro_names = ["baseline_clean", "lora_off_L15_19", "lora_off_enc_L00_19", "lora_off_dec_L20_39", "lora_off_all_L00_39"]
    macro_lbls = ["Clean", "Off L15-19", "Off Encoder\n(L0-19)", "Off Decoder\n(L20-39)", "Off All\n(Base LoRA=0)"]
    xm = np.arange(len(macro_names))
    axes[2].bar(xm - 0.25, [c1_results[m]["binary_auroc"] for m in macro_names], width=0.25, label="Binary AUROC", color="#1f77b4")
    axes[2].bar(xm, [c1_results[m]["by_group"]["ai_generated"]["mean_probs"][2] for m in macro_names], width=0.25, label="Direct AI P(G)", color="#d62728")
    axes[2].bar(xm + 0.25, [c1_results[m]["by_group"]["ai_assisted"]["mean_probs"][1] for m in macro_names], width=0.25, label="AI-Assisted P(A)", color="#ff7f0e")
    axes[2].set_xticks(xm, macro_lbls, fontsize=8.5)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("C. Encoder vs Decoder vs Full LoRA Removal")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 4 Block 2: Layer-Band LoRA Causal Localization Across the L19->L20 Compression Boundary", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig09_lora_layer_band_ablations.png", dpi=180)
    plt.close(fig)

    # --- Fig 10: Architecture & Stability Ablations ---
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=180)
    arch_names = ["baseline_clean", "pool_uniform", "donor_skip", "decoder_cross_skip", "pool_uniform_and_donor_skip"]
    arch_lbls = ["Clean", "Uniform Pool\n(1/64)", "Skip Donor\n(L20-in)", "Skip All Dec\nCross-Attn", "Uniform Pool\n+ Skip Donor"]
    xa = np.arange(len(arch_names))
    axes[0].bar(xa - 0.25, [c1_results[a]["by_group"]["human:2026_post"]["mean_probs"][0] for a in arch_names], width=0.25, label="2026 Human P(H)", color="#2ca02c")
    axes[0].bar(xa, [c1_results[a]["by_group"]["ai_assisted"]["mean_probs"][1] for a in arch_names], width=0.25, label="AI-Assisted P(A)", color="#ff7f0e")
    axes[0].bar(xa + 0.25, [c1_results[a]["by_group"]["ai_generated"]["mean_probs"][2] for a in arch_names], width=0.25, label="Direct AI P(G)", color="#1f77b4")
    axes[0].set_xticks(xa, arch_lbls, fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Mean Predicted Probability")
    axes[0].set_title("A. Cohort 1 Calibration Under Bottleneck Ablations")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Context-only branch under architecture ablations
    axes[1].bar(xa - 0.25, [c1_results[a]["by_group"]["human:pre_infrm"]["mean_ctx_only_probs"][0] for a in arch_names], width=0.25, label="Pre-2026 Hu Ctx P(H)", color="#2ca02c")
    axes[1].bar(xa, [c1_results[a]["by_group"]["ai_assisted"]["mean_ctx_only_probs"][1] for a in arch_names], width=0.25, label="AI-Assisted Ctx P(A)", color="#ff7f0e")
    axes[1].bar(xa + 0.25, [c1_results[a]["by_group"]["ai_generated"]["mean_ctx_only_probs"][2] for a in arch_names], width=0.25, label="Direct AI Ctx P(G)", color="#1f77b4")
    axes[1].set_xticks(xa, arch_lbls, fontsize=8)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Context-Only Head Probability")
    axes[1].set_title("B. Context Branch Alone Under Bottleneck Ablations")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Stability prefix_shift_64 3-way flip rates
    stab_names = ["stab_clean", "stab_pool_uniform", "stab_donor_skip"]
    stab_lbls = ["Clean Nippers", "Uniform Pool (1/64)", "Skip Donor Cross-Attn"]
    xs = np.arange(len(stab_names))
    axes[2].bar(xs - 0.2, [stab_results[s]["overall"]["flip_3way"] * 100 for s in stab_names], width=0.2, label="Overall 3-Way Flip %", color="#333333")
    axes[2].bar(xs, [stab_results[s]["ai_generated"]["flip_3way"] * 100 for s in stab_names], width=0.2, label="Direct AI 3-Way Flip %", color="#1f77b4")
    axes[2].bar(xs + 0.2, [stab_results[s]["overall"]["flip_binary"] * 100 for s in stab_names], width=0.2, label="Binary Flip %", color="#d62728")
    axes[2].set_xticks(xs, stab_lbls, fontsize=8.5)
    axes[2].set_ylabel("Prefix-64w Flip Rate (%)")
    axes[2].set_title("C. Prefix-64w Edit Instability (Cohort 3, 90 Pairs)")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 4 Block 3: ChunkAttentionPool & Donor Cross-Attention Causal Effects", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig10_arch_and_stability_ablations.png", dpi=180)
    plt.close(fig)

    # --- Fig 11: L18 Concept Erasure & Steering ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=180)
    steer_order = [
        ("baseline_clean", "Clean"),
        ("steer_L18_erase_rand1d", "Erase Rand1D"),
        ("steer_L18_erase_probe1d", "Erase Probe1D"),
        ("steer_L18_erase_diff1d", "Erase Diff1D"),
        ("steer_L18_erase_rand5", "Erase Rand5D"),
        ("steer_L18_erase_top5", "Erase Top5D"),
        ("steer_L18_add_pos1", "Add +1*v_diff"),
        ("steer_L18_add_neg1", "Add -1*v_diff"),
        ("steer_L18_add_neg2", "Add -2*v_diff"),
    ]
    xst = np.arange(len(steer_order))
    st_lbls = [lbl for _, lbl in steer_order]

    axes[0].bar(xst - 0.25, [c1_results[k]["by_group"]["human_all"]["mean_probs"][0] for k, _ in steer_order], width=0.25, label="All Human P(H)", color="#2ca02c")
    axes[0].bar(xst, [c1_results[k]["by_group"]["ai_generated"]["mean_probs"][0] for k, _ in steer_order], width=0.25, label="Direct AI P(H)", color="#d62728")
    axes[0].bar(xst + 0.25, [c1_results[k]["by_group"]["ai_generated"]["mean_probs"][2] for k, _ in steer_order], width=0.25, label="Direct AI P(G)", color="#1f77b4")
    axes[0].set_xticks(xst, st_lbls, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Mean TokenHead Probability")
    axes[0].set_title("A. Verdict Flip Under L18 Concept Erasure & Steering")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Downstream decoder router frequency shifts on Direct AI
    axes[1].plot(xst, [c1_results[k]["by_group"]["ai_generated"]["router"]["L38_E88"] * 100 for k, _ in steer_order], marker="o", lw=2, label="AI: L38:E88 (AI-sel) %", color="#1f77b4")
    axes[1].plot(xst, [c1_results[k]["by_group"]["ai_generated"]["router"]["L37_E156"] * 100 for k, _ in steer_order], marker="s", lw=2, label="AI: L37:E156 (Hu-sel) %", color="#2ca02c")
    axes[1].plot(xst, [c1_results[k]["by_group"]["ai_generated"]["router"]["L38_E141"] * 100 for k, _ in steer_order], marker="^", lw=2, label="AI: L38:E141 (Hu-only) %", color="#ff7f0e")
    axes[1].set_xticks(xst, st_lbls, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylabel("Routing Frequency (%)")
    axes[1].set_title("B. Direct AI Downstream Decoder Routing Rewrite")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel C: Downstream decoder router frequency shifts on Human docs under +1*v_diff etc.
    axes[2].plot(xst, [c1_results[k]["by_group"]["human_all"]["router"]["L38_E88"] * 100 for k, _ in steer_order], marker="o", lw=2, label="Hu: L38:E88 (AI-sel) %", color="#1f77b4")
    axes[2].plot(xst, [c1_results[k]["by_group"]["human_all"]["router"]["L37_E156"] * 100 for k, _ in steer_order], marker="s", lw=2, label="Hu: L37:E156 (Hu-sel) %", color="#2ca02c")
    axes[2].plot(xst, [c1_results[k]["by_group"]["human_all"]["router"]["L38_E141"] * 100 for k, _ in steer_order], marker="^", lw=2, label="Hu: L38:E141 (Hu-only) %", color="#ff7f0e")
    axes[2].set_xticks(xst, st_lbls, rotation=35, ha="right", fontsize=8)
    axes[2].set_ylabel("Routing Frequency (%)")
    axes[2].set_title("C. Human Downstream Decoder Routing Rewrite")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle("Phase 4 Block 4: Causal Proof That L18 Subspace Controls Both Verdicts & Decoder MoE Routing", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig11_l18_erasure_and_steering.png", dpi=180)
    plt.close(fig)

    # --- Fig 12: External Humanizer Forensics & Surface Corruption Counterfactuals ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=180)
    ag = audit["groups"]
    hum_grps = ["human", "humanized_anthropic", "external_dedup_clean"]
    hum_lbls = [
        f"Real Human\n(N={ag['human']['n']})",
        f"Clean LLM Paraphrase\n(Anthropic, N={ag['humanized_anthropic']['n']})",
        f"External Humanizers\n(Dedup Clean, N={ag['external_dedup_clean']['n']})",
    ]
    xh = np.arange(len(hum_grps))
    axes[0].bar(xh - 0.25, [ag[g]["lc_after_dot_per_doc"] for g in hum_grps], width=0.25, label="Lowercase after `.` / doc", color="#9467bd")
    axes[0].bar(xh, [ag[g]["no_apos_contr_frac"] * 10 for g in hum_grps], width=0.25, label="Dropped apostrophe frac (x10)", color="#8c564b")
    axes[0].bar(xh + 0.25, [ag[g]["hyphen_per_100w"] for g in hum_grps], width=0.25, label="Hyphens / 100 words", color="#17becf")
    axes[0].set_xticks(xh, hum_lbls, fontsize=8)
    axes[0].set_ylabel("Metric Value")
    axes[0].set_title("A. Orthographic Corruption Signature (Full Audit)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Counterfactual Probabilities (Clean Parent AI -> Mild Typos -> Heavy Typos vs Clean Ext Humanizers)
    cf_m = cf_results["cf_surface_typos_mild"]
    cf_h = cf_results["cf_surface_typos_heavy"]
    cf_lbls = ["Clean AI\nParents (N=60)", "Pure Typos:\nMild (N=60)", "Pure Typos:\nHeavy (N=60)", "External Humanizers\n(Cohort 1, N=30)"]
    xcf = np.arange(4)
    p_h_bars = [cf_m["parent_mean_probs"][0], cf_m["cf_mean_probs"][0], cf_h["cf_mean_probs"][0], c1_results["baseline_clean"]["by_group"]["external_humanizers"]["mean_probs"][0]]
    p_a_bars = [cf_m["parent_mean_probs"][1], cf_m["cf_mean_probs"][1], cf_h["cf_mean_probs"][1], c1_results["baseline_clean"]["by_group"]["external_humanizers"]["mean_probs"][1]]
    p_g_bars = [cf_m["parent_mean_probs"][2], cf_m["cf_mean_probs"][2], cf_h["cf_mean_probs"][2], c1_results["baseline_clean"]["by_group"]["external_humanizers"]["mean_probs"][2]]
    axes[1].bar(xcf - 0.25, p_h_bars, width=0.25, label="Mean P(Human)", color="#2ca02c")
    axes[1].bar(xcf, p_a_bars, width=0.25, label="Mean P(Assisted)", color="#ff7f0e")
    axes[1].bar(xcf + 0.25, p_g_bars, width=0.25, label="Mean P(Generated)", color="#1f77b4")
    axes[1].set_xticks(xcf, cf_lbls, fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Nippers R2 Probability")
    axes[1].set_title("B. Counterfactual: Does Pure Orthographic Noise Fool Nippers?")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Router signature across Clean Parent AI -> Mild/Heavy Typos -> External Humanizers
    r_18_13 = [cf_m["router_parent"]["L18_E13"] * 100, cf_m["router_cf"]["L18_E13"] * 100, cf_h["router_cf"]["L18_E13"] * 100, c1_results["baseline_clean"]["by_group"]["external_humanizers"]["router"]["L18_E13"] * 100]
    r_38_88 = [cf_m["router_parent"]["L38_E88"] * 100, cf_m["router_cf"]["L38_E88"] * 100, cf_h["router_cf"]["L38_E88"] * 100, c1_results["baseline_clean"]["by_group"]["external_humanizers"]["router"]["L38_E88"] * 100]
    r_37_156 = [cf_m["router_parent"]["L37_E156"] * 100, cf_m["router_cf"]["L37_E156"] * 100, cf_h["router_cf"]["L37_E156"] * 100, c1_results["baseline_clean"]["by_group"]["external_humanizers"]["router"]["L37_E156"] * 100]
    r_38_141 = [cf_m["router_parent"]["L38_E141"] * 100, cf_m["router_cf"]["L38_E141"] * 100, cf_h["router_cf"]["L38_E141"] * 100, c1_results["baseline_clean"]["by_group"]["external_humanizers"]["router"]["L38_E141"] * 100]
    axes[2].plot(xcf, r_18_13, marker="o", lw=2, label="L18:E13 (AI-sel) %", color="#d62728")
    axes[2].plot(xcf, r_38_88, marker="s", lw=2, label="L38:E88 (AI-sel) %", color="#1f77b4")
    axes[2].plot(xcf, r_37_156, marker="^", lw=2, label="L37:E156 (Hu-sel) %", color="#2ca02c")
    axes[2].plot(xcf, r_38_141, marker="d", lw=2, label="L38:E141 (Hu-only) %", color="#ff7f0e")
    axes[2].set_xticks(xcf, cf_lbls, fontsize=8)
    axes[2].set_ylabel("Routing Frequency (%)")
    axes[2].set_title("C. MoE Routing Under Pure Orthographic Counterfactuals")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.suptitle("Phase 4 Block 5: Deconstructing External Humanizers via Zero-Semantics Orthographic Counterfactuals", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "fig12_humanizer_forensics_and_typos.png", dpi=180)
    plt.close(fig)

    print(f"Saved Phase 4 summary and 5 figures to {out_dir}")
    print(f"  baseline_clean AUROC={base_eval['binary_auroc']:.4f} | max|ΔP| vs Phase2={diff_vs_phase2:.6f} | teardown={teardown_diff:.8f}")


if __name__ == "__main__":
    main()
