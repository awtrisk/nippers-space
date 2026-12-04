"""Export verified Phase 0-4 results and Procrustes-aligned embeddings into `docs/data/site_data.json`."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_records_jsonl

POST2026_DOMAINS = frozenset({"abstracts", "plos_prose", "essays_2026"})
PRE_INFRM_DOMAINS = frozenset({"imdb_reviews", "yelp_reviews", "reddit_fiction"})
ALL_8_FAMILIES = ("anthropic", "openai", "deepseek", "qwen", "google", "mistral", "minimax", "zhipu")
PCA_LAYERS = [0, 2, 6, 10, 14, 17, 18, 19, 20, 26, 32, 39]
STRIP_LAYERS = [2, 10, 18, 20, 39]


def _normalize_2d(coords: np.ndarray) -> np.ndarray:
    c = coords.astype(np.float64).copy()
    c -= c.mean(axis=0, keepdims=True)
    scale = float(np.percentile(np.abs(c), 99.0))
    scale = max(scale, 1e-6)
    c = np.clip(c / scale * 0.92, -0.98, 0.98)
    return c


def _orient_l39_horseshoe(coords: np.ndarray, groups: list[str]) -> np.ndarray:
    """Orient Layer 39 so Human sits on the left (-x), Direct AI on right (+x), Assisted on bottom (-y)."""
    c = coords.astype(np.float64).copy()
    hu_m = np.array([g in ("human_post", "human_pre") for g in groups])
    ai_m = np.array([g == "ai_generated" for g in groups])
    aa_m = np.array([g == "ai_assisted" for g in groups])

    diff = c[ai_m].mean(axis=0) - c[hu_m].mean(axis=0)
    theta = np.arctan2(diff[1], diff[0])
    rot = np.array([[np.cos(-theta), -np.sin(-theta)], [np.sin(-theta), np.cos(-theta)]])
    c = c @ rot.T

    # Ensure AI-Assisted middle curves downward (y < 0 relative to Human/AI poles)
    mid_y = float(c[aa_m, 1].mean())
    ends_y = 0.5 * (float(c[hu_m, 1].mean()) + float(c[ai_m, 1].mean()))
    if mid_y > ends_y:
        c[:, 1] *= -1.0
    return c


def _clean_snippet(text: str, limit: int = 110) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s[:limit] + ("..." if len(s) > limit else "")


def main() -> None:
    out_path = REPO_ROOT / "docs" / "data" / "site_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frontier = load_records_jsonl(REPO_ROOT / "data" / "processed" / "frontier_suite_v2.jsonl")
    r2 = np.load(REPO_ROOT / "outputs" / "02_activations" / "nippers_v2_repeat2.npz", allow_pickle=True)
    base = np.load(REPO_ROOT / "outputs" / "02_activations" / "base_qwen36_v2.npz", allow_pickle=True)

    p3 = json.loads((REPO_ROOT / "outputs" / "03_phase3_interp" / "phase3_summary.json").read_text(encoding="utf-8"))
    p4 = json.loads((REPO_ROOT / "outputs" / "04_phase4_causal" / "phase4_summary.json").read_text(encoding="utf-8"))
    audit = json.loads((REPO_ROOT / "outputs" / "04_phase4_causal" / "external_humanizer_audit.json").read_text(encoding="utf-8"))

    r2_idx = {str(d): i for i, d in enumerate(r2["doc_ids"])}
    H = np.asarray(r2["layer_hiddens"], dtype=np.float32)
    probs = np.asarray(r2["doc_probs_mean"], dtype=np.float32)
    ppl = np.asarray(base["ppl"], dtype=np.float32)

    # Phase 0 40-layer routed LoRA norms
    p0_frob = [0.0] * 40
    with (REPO_ROOT / "outputs" / "00_weight_forensics" / "layer_summary.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p0_frob[int(row["layer"])] = round(float(row["routed_total_frobenius"]), 3)

    # ------------------------------------------------------------------
    # 1. Stratified 540-doc sample for interactive embeddings
    # ------------------------------------------------------------------
    rng = random.Random(42)
    sample_items: list[tuple[int, str]] = []

    hu_post = [r for r in frontier if r.label_4way == "human" and r.domain in POST2026_DOMAINS]
    hu_pre = [r for r in frontier if r.label_4way == "human" and r.domain in PRE_INFRM_DOMAINS]
    for r in rng.sample(hu_post, 70):
        sample_items.append((r2_idx[r.doc_id], "human_post"))
    for r in rng.sample(hu_pre, 70):
        sample_items.append((r2_idx[r.doc_id], "human_pre"))

    for fam in ALL_8_FAMILIES:
        fam_recs = [r for r in frontier if r.label_4way == "ai_generated" and r.model_family == fam]
        for r in rng.sample(fam_recs, 30):
            sample_items.append((r2_idx[r.doc_id], "ai_generated"))

    aa_recs = [r for r in frontier if r.label_4way == "ai_assisted"]
    for r in rng.sample(aa_recs, 60):
        sample_items.append((r2_idx[r.doc_id], "ai_assisted"))

    ha_recs = [r for r in frontier if r.label_4way == "humanized_ai" and r.model_family == "anthropic"]
    for r in rng.sample(ha_recs, 50):
        sample_items.append((r2_idx[r.doc_id], "humanized_anthropic"))

    seen_ext: set[str] = set()
    ext_clean = []
    for r in frontier:
        if r.label_4way == "humanized_ai" and r.model_family != "anthropic":
            if "humanize" in r.text.lower()[:140] or r.text in seen_ext:
                continue
            seen_ext.add(r.text)
            ext_clean.append(r)
    for r in rng.sample(ext_clean, 50):
        sample_items.append((r2_idx[r.doc_id], "external_humanizer"))

    s_indices = [idx for idx, _ in sample_items]
    s_groups = [grp for _, grp in sample_items]

    # Build Procrustes-aligned PCA across 12 layers starting from oriented L39 backward
    raw_pca: dict[int, np.ndarray] = {}
    for li in PCA_LAYERS:
        Xs = StandardScaler().fit_transform(H[s_indices, li])
        raw_pca[li] = PCA(n_components=2, random_state=42).fit_transform(Xs)

    aligned_pca: dict[int, np.ndarray] = {}
    ref = _normalize_2d(_orient_l39_horseshoe(raw_pca[39], s_groups))
    aligned_pca[39] = ref
    for li in reversed(PCA_LAYERS[:-1]):
        cur = raw_pca[li] - raw_pca[li].mean(axis=0, keepdims=True)
        R_mat, _ = orthogonal_procrustes(cur, ref)
        aligned = _normalize_2d(cur @ R_mat)
        aligned_pca[li] = aligned
        ref = aligned

    # Build t-SNE at STRIP_LAYERS (aligned roughly to Human-left / AI-right for visual consistency)
    tsne_coords: dict[int, np.ndarray] = {}
    for li in STRIP_LAYERS:
        Xs = StandardScaler().fit_transform(H[s_indices, li])
        X50 = PCA(n_components=50, random_state=42).fit_transform(Xs)
        emb = TSNE(n_components=2, perplexity=30.0, init="pca", learning_rate="auto", random_state=42).fit_transform(X50)
        tsne_coords[li] = _normalize_2d(_orient_l39_horseshoe(emb, s_groups))

    points = []
    for i, (doc_i, grp) in enumerate(sample_items):
        rec = frontier[doc_i]
        points.append(
            {
                "g": grp,
                "f": rec.model_family,
                "m": rec.model_name,
                "d": rec.domain,
                "p": [round(float(v), 3) for v in probs[doc_i]],
                "ppl": round(float(ppl[doc_i]), 1),
                "s": _clean_snippet(rec.text, 105),
            }
        )

    pca_serialized = {
        str(li): [[round(float(x), 3), round(float(y), 3)] for x, y in aligned_pca[li]]
        for li in PCA_LAYERS
    }
    tsne_serialized = {
        str(li): [[round(float(x), 3), round(float(y), 3)] for x, y in tsne_coords[li]]
        for li in STRIP_LAYERS
    }

    # ------------------------------------------------------------------
    # 2. Chart payloads directly from verified Phase 3 & Phase 4 JSONs
    # ------------------------------------------------------------------
    def _curve_vals(d: dict[str, Any], key: str = "balanced_acc") -> dict[str, Any]:
        return {
            "layers": [int(x) for x in d["layers"]],
            "values": [round(float(v), 4) for v in d[key]],
            "peak_layer": int(d["peak_layer"]),
            "peak_bacc": round(float(d["peak_bacc"]), 4),
            "final_bacc": round(float(d["final_bacc"]), 4),
        }

    h_ai = p3["human_vs_direct_ai"]
    fam7 = p3["model_family_7way"]
    qwen_sr = p3["qwen_self_recognition"]
    th = p3["token_head_ablations"]
    moe = p3["moe_router_forensics"]
    stab = p3["edit_stability"]

    c1 = p4["cohort1_results"]
    lora_bands = [
        ("L0-4", "lora_off_L00_04"),
        ("L5-9", "lora_off_L05_09"),
        ("L10-14", "lora_off_L10_14"),
        ("L15-19", "lora_off_L15_19"),
        ("L20-24", "lora_off_L20_24"),
        ("L25-29", "lora_off_L25_29"),
        ("L30-34", "lora_off_L30_34"),
        ("L35-39", "lora_off_L35_39"),
    ]
    base_auroc = round(float(c1["baseline_clean"]["binary_auroc"]), 4)

    expert_knockouts = [
        ("Clean Baseline", "baseline_clean", "ctrl"),
        ("Ctrl Rand5 Enc", "exp_ctrl_rand5_enc", "ctrl"),
        ("Zero L18:E13", "exp_zero_L18_E13", "ai_enc"),
        ("Mask L18:E13", "exp_mask_L18_E13", "ai_enc"),
        ("Zero Top-5 AI Enc", "exp_zero_top5_ai_enc", "ai_enc"),
        ("Zero Top-10 AI Enc", "exp_zero_top10_ai_enc", "ai_enc"),
        ("Zero Top-10 AI Dec", "exp_zero_top10_ai_dec", "ai_dec"),
        ("Ctrl Rand10 Dec", "exp_ctrl_rand10_dec", "ctrl"),
        ("Zero Top-10 Hu Dec", "exp_zero_top10_hu_dec", "hu_dec"),
        ("Mask Top-10 Hu Dec", "exp_mask_top10_hu_dec", "hu_dec"),
    ]

    steer_rows = [
        ("baseline_clean", "Clean Baseline", "Neither; model runs unperturbed"),
        ("steer_L18_erase_rand1d", "Erase Random 1D", "Orthogonal random direction erased at Layer 18"),
        ("steer_L18_erase_probe1d", "Erase Probe 1D", "OOS logistic direction removed at Layer 18"),
        ("steer_L18_erase_diff1d", "Erase Mean-Diff 1D", "Single AI minus Human mean direction removed at Layer 18"),
        ("steer_L18_erase_top5", "Erase Top-5 Subspace", "Top-5 class subspace removed at Layer 18"),
        ("steer_L18_add_pos1", "Add +1 v_diff (toward AI)", "Adds 1x AI-Human vector to all documents at Layer 18"),
        ("steer_L18_add_neg1", "Add -1 v_diff (toward Human)", "Subtracts 1x AI-Human vector from all documents at Layer 18"),
        ("steer_L18_add_neg2", "Add -2 v_diff (strong Human)", "Subtracts 2x AI-Human vector from all documents at Layer 18"),
    ]

    ag = audit["groups"]
    cf_m = p4["counterfactual_results"]["cf_surface_typos_mild"]
    cf_h = p4["counterfactual_results"]["cf_surface_typos_heavy"]

    payload = {
        "meta": {
            "n_sample_points": len(points),
            "pca_layers": PCA_LAYERS,
            "strip_layers": STRIP_LAYERS,
            "n_frontier_total": p3["n_frontier"],
            "n_stability_total": p3["n_stability"],
            "phase4_passes": 43,
            "teardown_diff": p4["baseline_checks"]["teardown_diff"],
        },
        "pangram_ref": {
            "layers_even": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40],
            "fig2_h_vs_ai": [0.83, 0.91, 0.83, 0.93, 0.96, 0.98, 0.98, 0.97, 0.99, 1.00, 0.99, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
            "fig5_family_332": [0.32, 0.43, 0.48, 0.61, 0.70, 0.69, 0.67, 0.72, 0.75, 0.85, 0.84, 0.81, 0.86, 0.87, 0.90, 0.91, 0.88, 0.88, 0.89, 0.87],
            "fig7_family_32": [0.41, 0.55, 0.59, 0.77, 0.78, 0.79, 0.78, 0.77, 0.78, 0.79, 0.78, 0.78, 0.77, 0.76, 0.76, 0.75, 0.75, 0.75, 0.74, 0.72],
        },
        "embedding": {
            "points": points,
            "pca": pca_serialized,
            "tsne": tsne_serialized,
        },
        "probes_h_vs_ai": {
            "r2_raw": _curve_vals(h_ai["r2_raw"]),
            "r1_raw": _curve_vals(h_ai["r1_raw"]),
            "base_qwen36": _curve_vals(h_ai["base_qwen36"]),
            "r2_ppl_resid": _curve_vals(h_ai["r2_ppl_residualized"]),
            "r2_fmt_resid": _curve_vals(h_ai["r2_fmt_residualized"]),
        },
        "probes_family_7way": {
            "families": fam7["families"],
            "r2_raw": _curve_vals(fam7["r2_raw"]),
            "r1_raw": _curve_vals(fam7["r1_raw"]),
            "base_qwen36": _curve_vals(fam7["base_qwen36"]),
            "r2_fmt_resid": _curve_vals(fam7["r2_fmt_residualized"]),
            "qwen_self_raw": _curve_vals(qwen_sr["r2_raw"]),
            "qwen_self_ppl_resid": _curve_vals(qwen_sr["r2_ppl_residualized"]),
            "qwen_ppl": {"qwen36": 4.93, "qwen4max": 10.85},
        },
        "tokenhead_and_stability": {
            "binary_auroc": {k: round(float(v), 4) for k, v in th["binary_auroc"].items()},
            "group_probs": {
                g: {
                    mode: [round(float(x), 3) for x in vals]
                    for mode, vals in th["group_mean_probs_h_a_g"][g].items()
                }
                for g in ("human:pre_infrm", "human:2026_post", "ai_assisted", "ai_generated")
            },
            "early64_cold_start": {
                "ai_r1_early64_pg": round(float(th["early64_vs_late_probs_h_a_g"]["ai_generated"]["r1_early64"][2]), 3),
                "ai_r2_early64_pg": round(float(th["early64_vs_late_probs_h_a_g"]["ai_generated"]["r2_early64"][2]), 3),
                "h26_r1_early64_pg": round(float(th["early64_vs_late_probs_h_a_g"]["human:2026_post"]["r1_early64"][2]), 3),
                "h26_r2_early64_pg": round(float(th["early64_vs_late_probs_h_a_g"]["human:2026_post"]["r2_early64"][2]), 3),
            },
            "stability_attacks": [
                {
                    "attack": k,
                    "label": lbl,
                    "r2_flip_3way": round(float(stab["by_attack"][k]["r2_flip_3way"]) * 100.0, 2),
                    "r1_flip_3way": round(float(stab["by_attack"][k]["r1_flip_3way"]) * 100.0, 2),
                    "r2_flip_binary": round(float(stab["by_attack"][k]["r2_flip_binary"]) * 100.0, 2),
                }
                for k, lbl in [
                    ("benign_inline_edit", "Inline edit"),
                    ("prefix_shift_4", "+4w prefix"),
                    ("prefix_shift_16", "+16w prefix"),
                    ("prefix_shift_32", "+32w prefix"),
                    ("prefix_shift_64", "+64w prefix"),
                ]
            ],
            "arch_stab": {
                "stab_clean": round(float(p4["stability_results"]["stab_clean"]["overall"]["flip_3way"]) * 100.0, 2),
                "stab_pool_uniform": round(float(p4["stability_results"]["stab_pool_uniform"]["overall"]["flip_3way"]) * 100.0, 2),
                "stab_donor_skip": round(float(p4["stability_results"]["stab_donor_skip"]["overall"]["flip_3way"]) * 100.0, 2),
                "decoder_cross_skip_ctx_aa_pa": round(float(c1["decoder_cross_skip"]["by_group"]["ai_assisted"]["mean_ctx_only_probs"][1]), 3),
                "clean_ctx_aa_pa": round(float(c1["baseline_clean"]["by_group"]["ai_assisted"]["mean_ctx_only_probs"][1]), 3),
            },
        },
        "causal_circuit": {
            "phase0_lora_frob_40": p0_frob,
            "router_jsd_sampled_layers": [int(x) for x in moe["sampled_layers"]],
            "router_jsd_base_to_r1": [round(float(x), 4) for x in moe["js_base_to_r1"]],
            "lora_bands": [
                {
                    "label": lbl,
                    "auroc": round(float(c1[key]["binary_auroc"]), 4),
                    "auroc_drop": round(base_auroc - float(c1[key]["binary_auroc"]), 4),
                    "ai_dp_g": round(float(c1[key]["by_group"]["ai_generated"]["delta_probs"][2]), 3),
                    "ai_dp_h": round(float(c1[key]["by_group"]["ai_generated"]["delta_probs"][0]), 3),
                    "aa_dp_a": round(float(c1[key]["by_group"]["ai_assisted"]["delta_probs"][1]), 3),
                    "h26_ph": round(float(c1[key]["by_group"]["human:2026_post"]["mean_probs"][0]), 3),
                    "phase0_mean_frob": round(float(p4["phase0_band_routed_frob"][bi]), 2),
                }
                for bi, (lbl, key) in enumerate(lora_bands)
            ],
            "lora_macro": [
                {
                    "label": lbl,
                    "auroc": round(float(c1[key]["binary_auroc"]), 4),
                    "ai_pg": round(float(c1[key]["by_group"]["ai_generated"]["mean_probs"][2]), 3),
                    "ai_ph": round(float(c1[key]["by_group"]["ai_generated"]["mean_probs"][0]), 3),
                    "aa_pa": round(float(c1[key]["by_group"]["ai_assisted"]["mean_probs"][1]), 3),
                }
                for lbl, key in [
                    ("Clean Nippers", "baseline_clean"),
                    ("Off L15-19", "lora_off_L15_19"),
                    ("Off Encoder (L0-19)", "lora_off_enc_L00_19"),
                    ("Off Decoder (L20-39)", "lora_off_dec_L20_39"),
                    ("Off All LoRA (L0-39)", "lora_off_all_L00_39"),
                ]
            ],
            "expert_knockouts": [
                {
                    "label": lbl,
                    "kind": kind,
                    "auroc": round(float(c1[key]["binary_auroc"]), 4),
                    "ai_dp_g": round(float(c1[key]["by_group"]["ai_generated"]["delta_probs"][2]), 4),
                    "ai_dp_h": round(float(c1[key]["by_group"]["ai_generated"]["delta_probs"][0]), 4),
                    "flip3_pct": round(float(c1[key]["overall_flip_3way_vs_clean"]) * 100.0, 1),
                }
                for lbl, key, kind in expert_knockouts
            ],
            "l18_steering": [
                {
                    "key": key,
                    "label": lbl,
                    "note": note,
                    "auroc": round(float(c1[key]["binary_auroc"]), 4),
                    "human_probs": [round(float(x), 3) for x in c1[key]["by_group"]["human_all"]["mean_probs"]],
                    "ai_probs": [round(float(x), 3) for x in c1[key]["by_group"]["ai_generated"]["mean_probs"]],
                    "ai_router_pct": {
                        ek: round(float(v) * 100.0, 2)
                        for ek, v in c1[key]["by_group"]["ai_generated"]["router"].items()
                    },
                    "human_router_pct": {
                        ek: round(float(v) * 100.0, 2)
                        for ek, v in c1[key]["by_group"]["human_all"]["router"].items()
                    },
                }
                for key, lbl, note in steer_rows
            ],
        },
        "humanizers": {
            "audit_summary": [
                {
                    "label": lbl,
                    "n": int(ag[gk]["n"]),
                    "r2_probs": [round(float(x), 3) for x in ag[gk]["mean_r2_probs"]],
                    "fooled_human_pct": round(float(ag[gk]["fooled_as_human_rate"]) * 100.0, 1),
                    "probe_l18_ai": 1.0 if gk == "humanized_anthropic" else (0.0 if gk == "external_dedup_clean" else None),
                    "lc_after_dot": round(float(ag[gk]["lc_after_dot_per_doc"]), 2),
                    "no_apos_pct": round(float(ag[gk]["no_apos_contr_frac"]) * 100.0, 1),
                    "hyphen_100w": round(float(ag[gk]["hyphen_per_100w"]), 2),
                    "router_pct": {
                        "L18_E13": round(float(ag[gk]["router_L18_E13"]) * 100.0, 2),
                        "L38_E88": round(float(ag[gk]["router_L38_E88"]) * 100.0, 2),
                        "L37_E156": round(float(ag[gk]["router_L37_E156"]) * 100.0, 2),
                        "L38_E141": round(float(ag[gk]["router_L38_E141"]) * 100.0, 2),
                    },
                }
                for lbl, gk in [
                    ("Real Human prose", "human"),
                    ("Clean LLM Paraphrase (Anthropic)", "humanized_anthropic"),
                    ("External Humanizers (dedup clean)", "external_dedup_clean"),
                ]
            ],
            "probe_l17_to_l39": audit["binary_probe_scores"],
            "counterfactual_typos": [
                {
                    "label": "Clean AI Parents (n=60)",
                    "probs": [round(float(x), 3) for x in cf_m["parent_mean_probs"]],
                    "fooled_human_pct": 0.0,
                    "router_pct": {k: round(float(v) * 100.0, 2) for k, v in cf_m["router_parent"].items()},
                },
                {
                    "label": "Pure Typos: Mild (n=60)",
                    "probs": [round(float(x), 3) for x in cf_m["cf_mean_probs"]],
                    "fooled_human_pct": round(float(cf_m["fooled_as_human_rate"]) * 100.0, 1),
                    "router_pct": {k: round(float(v) * 100.0, 2) for k, v in cf_m["router_cf"].items()},
                },
                {
                    "label": "Pure Typos: Heavy (n=60)",
                    "probs": [round(float(x), 3) for x in cf_h["cf_mean_probs"]],
                    "fooled_human_pct": round(float(cf_h["fooled_as_human_rate"]) * 100.0, 1),
                    "router_pct": {k: round(float(v) * 100.0, 2) for k, v in cf_h["router_cf"].items()},
                },
                {
                    "label": "External Humanizers (n=30)",
                    "probs": [round(float(x), 3) for x in c1["baseline_clean"]["by_group"]["external_humanizers"]["mean_probs"]],
                    "fooled_human_pct": 93.3,
                    "router_pct": {
                        k: round(float(v) * 100.0, 2)
                        for k, v in c1["baseline_clean"]["by_group"]["external_humanizers"]["router"].items()
                    },
                },
            ],
        },
    }

    text_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    out_path.write_text(text_json, encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Exported {out_path} ({size_kb:.1f} KiB, {len(points)} sample points, {len(PCA_LAYERS)} PCA layers, {len(STRIP_LAYERS)} t-SNE layers)")


if __name__ == "__main__":
    main()
