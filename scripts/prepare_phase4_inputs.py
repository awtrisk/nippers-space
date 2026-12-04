"""Prepare deduplicated external humanizer audit, stratified Phase 4 cohorts, expert sets, and OOS steering directions."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phase4_causal_core import apply_surface_corruption, validate_matched_expert_controls
from src.analysis import fit_full_probe_and_score_ood
from src.dataset import load_records_jsonl

POST2026_HUMAN_DOMAINS = frozenset({"abstracts", "plos_prose", "essays_2026"})
PRE_INFRM_HUMAN_DOMAINS = frozenset({"imdb_reviews", "yelp_reviews", "reddit_fiction"})
ALL_8_FAMILIES = ("anthropic", "openai", "deepseek", "qwen", "google", "mistral", "minimax", "zhipu")
ALL_6_DOMAINS = ("abstracts", "plos_prose", "essays_2026", "imdb_reviews", "yelp_reviews", "reddit_fiction")


def _surface_quirk_metrics(texts: list[str], word_counts: list[int]) -> dict[str, float]:
    n = max(1, len(texts))
    lc_dot = [len(re.findall(r"\.\s+[a-z]", t)) for t in texts]
    prompt_leak = [1 if "humanize" in t.lower()[:140] else 0 for t in texts]
    no_apos = [
        1 if re.search(r"\b(dont|cant|wont|doesnt|didnt|isnt|wasnt|arent|werent)\b", t.lower()) else 0
        for t in texts
    ]
    comma_cap = [
        len(re.findall(r",\s+(?:By|With|On|In|To|For|And|But|Or|However|Which)\b", t))
        for t in texts
    ]
    hyphen_rate = [t.count("-") / max(1, wc) * 100.0 for t, wc in zip(texts, word_counts)]
    return {
        "n": len(texts),
        "lc_after_dot_per_doc": float(np.mean(lc_dot)),
        "prompt_leak_count": int(sum(prompt_leak)),
        "no_apos_contr_count": int(sum(no_apos)),
        "no_apos_contr_frac": float(sum(no_apos) / n),
        "comma_cap_per_doc": float(np.mean(comma_cap)),
        "hyphen_per_100w": float(np.mean(hyphen_rate)),
        "word_count_mean": float(np.mean(word_counts)),
    }


def _equal_var_cohen_d(R_pos: np.ndarray, R_neg: np.ndarray) -> np.ndarray:
    mu_p = R_pos.mean(axis=0)
    mu_n = R_neg.mean(axis=0)
    sd_p = R_pos.std(axis=0)
    sd_n = R_neg.std(axis=0)
    pooled = np.sqrt(0.5 * (sd_p**2 + sd_n**2)) + 1e-6
    return (mu_p - mu_n) / pooled


def _pick_matched_controls(
    target_pairs: list[list[int]],
    d_mat: np.ndarray,
    mean_freq_all: np.ndarray,
    forbidden: set[tuple[int, int]],
    rng: random.Random,
    *,
    jitter_top_k: int = 5,
) -> list[list[int]]:
    used = set(forbidden) | {(int(li), int(ei)) for li, ei in target_pairs}
    controls: list[list[int]] = []
    for li, ei in target_pairs:
        target_f = float(mean_freq_all[li, ei])
        candidates: list[tuple[float, int]] = []
        for cand_ei in range(d_mat.shape[1]):
            if (li, cand_ei) in used:
                continue
            if abs(float(d_mat[li, cand_ei])) >= 0.5:
                continue
            diff_f = abs(float(mean_freq_all[li, cand_ei]) - target_f)
            candidates.append((diff_f, cand_ei))
        if not candidates:
            raise RuntimeError(f"No neutral control expert available in layer {li}")
        candidates.sort(key=lambda x: x[0])
        pool = candidates[: min(jitter_top_k, len(candidates))]
        _, chosen_ei = rng.choice(pool)
        used.add((li, chosen_ei))
        controls.append([int(li), int(chosen_ei)])
    return controls


def _orthonormalize_rows(mat: np.ndarray) -> np.ndarray:
    rows: list[np.ndarray] = []
    for raw in mat:
        v = np.asarray(raw, dtype=np.float64).copy()
        for prev in rows:
            v -= float(np.dot(v, prev)) * prev
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-10:
            rows.append(v / nrm)
    return np.stack(rows, axis=0).astype(np.float32)


def main() -> None:
    out_dir = Path("outputs/04_phase4_causal")
    out_dir.mkdir(parents=True, exist_ok=True)

    frontier = load_records_jsonl("data/processed/frontier_suite_v2.jsonl")
    stability = load_records_jsonl("data/processed/split_a3_edit_stability_v2.jsonl")

    r2 = np.load("outputs/02_activations/nippers_v2_repeat2.npz", allow_pickle=True)
    base = np.load("outputs/02_activations/base_qwen36_v2.npz", allow_pickle=True)

    r2_idx = {str(d): i for i, d in enumerate(r2["doc_ids"])}
    base_idx = {str(d): i for i, d in enumerate(base["doc_ids"])}
    assert [r.doc_id for r in frontier] == [str(d) for d in r2["doc_ids"]]
    assert [r.doc_id for r in frontier] == [str(d) for d in base["doc_ids"]]

    probs = r2["doc_probs_mean"].astype(np.float32)
    ppl = base["ppl"].astype(np.float32)
    H = np.asarray(r2["layer_hiddens"], dtype=np.float32)
    R = np.asarray(r2["router_freqs"], dtype=np.float32)

    # ------------------------------------------------------------------
    # 1. External humanizer forensics & deduplication
    # ------------------------------------------------------------------
    knipun = [r for r in frontier if r.attack == "external_knipun"]
    noaigpt = [r for r in frontier if r.attack == "external_noaigpt"]
    kn_texts = {r.text for r in knipun}
    no_texts = {r.text for r in noaigpt}
    overlap_n = len(kn_texts & no_texts)

    seen_ext_texts: set[str] = set()
    ext_dedup_clean = []
    leak_ids: list[str] = []
    for r in frontier:
        if r.label_4way == "humanized_ai" and r.model_family != "anthropic":
            is_leak = "humanize" in r.text.lower()[:140]
            if is_leak:
                leak_ids.append(r.doc_id)
                continue
            if r.text in seen_ext_texts:
                continue
            seen_ext_texts.add(r.text)
            ext_dedup_clean.append(r)

    hu_recs = [r for r in frontier if r.label_4way == "human"]
    ai_recs = [r for r in frontier if r.label_4way == "ai_generated"]
    aa_recs = [r for r in frontier if r.label_4way == "ai_assisted"]
    ha_recs = [r for r in frontier if r.label_4way == "humanized_ai" and r.model_family == "anthropic"]

    hu_i = [r2_idx[r.doc_id] for r in hu_recs]
    ai_i = [r2_idx[r.doc_id] for r in ai_recs]

    audit_groups: dict[str, Any] = {}
    for gname, grecs in [
        ("human", hu_recs),
        ("human_2026_post", [r for r in hu_recs if r.domain in POST2026_HUMAN_DOMAINS]),
        ("human_pre_infrm", [r for r in hu_recs if r.domain in PRE_INFRM_HUMAN_DOMAINS]),
        ("ai_generated", ai_recs),
        ("ai_assisted", aa_recs),
        ("humanized_anthropic", ha_recs),
        ("external_knipun_raw", knipun),
        ("external_noaigpt_raw", noaigpt),
        ("external_dedup_clean", ext_dedup_clean),
    ]:
        idxs = [r2_idx[r.doc_id] for r in grecs]
        p = probs[idxs]
        pl = ppl[idxs]
        preds = p.argmax(axis=1)
        qm = _surface_quirk_metrics([r.text for r in grecs], [r.word_count for r in grecs])
        qm.update(
            {
                "mean_r2_probs": [float(v) for v in p.mean(axis=0)],
                "argmax_counts": {str(c): int((preds == c).sum()) for c in (0, 1, 2)},
                "fooled_as_human_rate": float((preds == 0).mean()),
                "base_ppl_mean": float(pl.mean()),
                "base_ppl_median": float(np.median(pl)),
                "router_L18_E13": float(R[idxs, 18, 13].mean()),
                "router_L38_E88": float(R[idxs, 38, 88].mean()),
                "router_L37_E156": float(R[idxs, 37, 156].mean()),
                "router_L38_E141": float(R[idxs, 38, 141].mean()),
            }
        )
        audit_groups[gname] = qm

    # Binary Human vs Direct AI probes at key layers evaluated on humanized_anthropic & external_dedup_clean
    binary_probe_scores: dict[str, Any] = {}
    X_bin_idx = hu_i + ai_i
    y_bin = np.array(["human"] * len(hu_i) + ["ai_generated"] * len(ai_i))
    ha_i = [r2_idx[r.doc_id] for r in ha_recs]
    ext_clean_i = [r2_idx[r.doc_id] for r in ext_dedup_clean]
    for li in (17, 18, 19, 39):
        res_ha = fit_full_probe_and_score_ood(H[X_bin_idx, li], y_bin, H[ha_i, li], C=0.1, max_iter=500)
        res_ext = fit_full_probe_and_score_ood(H[X_bin_idx, li], y_bin, H[ext_clean_i, li], C=0.1, max_iter=500)
        ai_col = res_ha["classes"].index("ai_generated")
        binary_probe_scores[f"L{li}"] = {
            "humanized_anthropic_mean_p_ai": float(res_ha["ood_probs"][:, ai_col].mean()),
            "humanized_anthropic_frac_pred_ai": float((res_ha["ood_preds"] == "ai_generated").mean()),
            "external_dedup_clean_mean_p_ai": float(res_ext["ood_probs"][:, ai_col].mean()),
            "external_dedup_clean_frac_pred_ai": float((res_ext["ood_preds"] == "ai_generated").mean()),
        }

    # ------------------------------------------------------------------
    # 2. Equal-variance Cohen's d expert ranking + matched random controls
    # ------------------------------------------------------------------
    d_mat = _equal_var_cohen_d(R[ai_i], R[hu_i])
    mean_freq_all = R.mean(axis=0)
    all_experts: list[dict[str, Any]] = []
    for li in range(40):
        for ei in range(256):
            all_experts.append(
                {
                    "layer": li,
                    "expert_id": ei,
                    "cohen_d_eqvar": float(d_mat[li, ei]),
                    "mean_ai": float(R[ai_i, li, ei].mean()),
                    "mean_human": float(R[hu_i, li, ei].mean()),
                    "mean_all": float(mean_freq_all[li, ei]),
                }
            )

    ai_enc_sorted = sorted([e for e in all_experts if e["layer"] < 20 and e["cohen_d_eqvar"] > 0], key=lambda e: e["cohen_d_eqvar"], reverse=True)
    ai_dec_sorted = sorted([e for e in all_experts if e["layer"] >= 20 and e["cohen_d_eqvar"] > 0], key=lambda e: e["cohen_d_eqvar"], reverse=True)
    hu_dec_sorted = sorted([e for e in all_experts if e["layer"] >= 20 and e["cohen_d_eqvar"] < 0], key=lambda e: e["cohen_d_eqvar"])

    def _pairs(lst: list[dict[str, Any]], k: int) -> list[list[int]]:
        return [[int(e["layer"]), int(e["expert_id"])] for e in lst[:k]]

    l38_e141_entry = next(e for e in all_experts if e["layer"] == 38 and e["expert_id"] == 141)
    top10_hu_dec_pairs = _pairs(hu_dec_sorted, 10)
    top10_hu_dec_plus141 = top10_hu_dec_pairs if [38, 141] in top10_hu_dec_pairs else (top10_hu_dec_pairs[:9] + [[38, 141]])

    expert_sets: dict[str, list[list[int]]] = {
        "L18_E13": [[18, 13]],
        "top5_ai_enc": _pairs(ai_enc_sorted, 5),
        "top10_ai_enc": _pairs(ai_enc_sorted, 10),
        "top5_ai_dec": _pairs(ai_dec_sorted, 5),
        "top10_ai_dec": _pairs(ai_dec_sorted, 10),
        "top10_ai_all": _pairs(ai_enc_sorted, 5) + _pairs(ai_dec_sorted, 5),
        "top5_hu_dec": _pairs(hu_dec_sorted, 5),
        "top10_hu_dec": top10_hu_dec_plus141,
    }
    forbidden_exp = {tuple(p) for vals in expert_sets.values() for p in vals}
    rng_ctrl = random.Random(42)
    expert_sets["ctrl_rand5_enc"] = _pick_matched_controls(expert_sets["top5_ai_enc"], d_mat, mean_freq_all, forbidden_exp, rng_ctrl)
    expert_sets["ctrl_rand10_dec"] = _pick_matched_controls(expert_sets["top10_hu_dec"], d_mat, mean_freq_all, forbidden_exp, rng_ctrl)
    rng_ctrl2 = random.Random(99)
    expert_sets["ctrl_rand10_dec_s2"] = _pick_matched_controls(
        expert_sets["top10_hu_dec"],
        d_mat,
        mean_freq_all,
        forbidden_exp | {tuple(p) for p in expert_sets["ctrl_rand10_dec"]},
        rng_ctrl2,
    )

    validate_matched_expert_controls(expert_sets["top5_ai_enc"], expert_sets["ctrl_rand5_enc"], d_mat)
    validate_matched_expert_controls(expert_sets["top10_hu_dec"], expert_sets["ctrl_rand10_dec"], d_mat)
    validate_matched_expert_controls(expert_sets["top10_hu_dec"], expert_sets["ctrl_rand10_dec_s2"], d_mat)

    audit = {
        "dedup_stats": {
            "knipun_count": len(knipun),
            "noaigpt_count": len(noaigpt),
            "exact_text_overlap": overlap_n,
            "prompt_leak_doc_ids": leak_ids,
            "external_dedup_clean_count": len(ext_dedup_clean),
        },
        "groups": audit_groups,
        "binary_probe_scores": binary_probe_scores,
        "top15_ai_enc": ai_enc_sorted[:15],
        "top15_ai_dec": ai_dec_sorted[:15],
        "top15_hu_dec": hu_dec_sorted[:15],
        "l38_e141_stats": l38_e141_entry,
        "expert_sets": expert_sets,
    }
    (out_dir / "external_humanizer_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Stratified Cohort 1 (N=288), Cohort 2 counterfactuals (N=120), Cohort 3 stability (N=180)
    # ------------------------------------------------------------------
    rng = random.Random(42)

    def _rec_payload(rec: Any, group: str) -> dict[str, Any]:
        return {
            "doc_id": rec.doc_id,
            "text": rec.text,
            "group": group,
            "label_4way": rec.label_4way,
            "model_family": rec.model_family,
            "model_name": rec.model_name,
            "domain": rec.domain,
            "attack": rec.attack,
            "phase2_r2_probs": [float(v) for v in probs[r2_idx[rec.doc_id]]],
        }

    cohort1: list[dict[str, Any]] = []
    # Human 2026 post-cutoff: 16 per domain = 48
    for dom in sorted(POST2026_HUMAN_DOMAINS):
        pool = [r for r in hu_recs if r.domain == dom]
        for r in rng.sample(pool, 16):
            cohort1.append(_rec_payload(r, "human:2026_post"))
    # Human pre-cutoff informal: 16 per domain = 48
    for dom in sorted(PRE_INFRM_HUMAN_DOMAINS):
        pool = [r for r in hu_recs if r.domain == dom]
        for r in rng.sample(pool, 16):
            cohort1.append(_rec_payload(r, "human:pre_infrm"))

    # Direct AI: 12 per family across all 8 families = 96, domain-stratified round-robin
    for fam in ALL_8_FAMILIES:
        fam_recs = [r for r in ai_recs if r.model_family == fam]
        by_dom: dict[str, list[Any]] = defaultdict(list)
        for r in fam_recs:
            by_dom[r.domain].append(r)
        picked: list[Any] = []
        if fam == "qwen":
            # Ensure 6 qwen3-6-35b-a3b + 6 qwen4-max
            for sub_m in ("qwen3-6-35b-a3b", "qwen4-max"):
                sub_recs = [r for r in fam_recs if r.model_name == sub_m]
                sub_by_d = defaultdict(list)
                for r in sub_recs:
                    sub_by_d[r.domain].append(r)
                for dom in ALL_6_DOMAINS:
                    picked.append(rng.choice(sub_by_d[dom]))
        else:
            for dom in ALL_6_DOMAINS:
                d_pool = by_dom.get(dom, [])
                if len(d_pool) >= 2:
                    picked.extend(rng.sample(d_pool, 2))
                elif d_pool:
                    picked.extend(d_pool)
            if len(picked) < 12:
                used_ids = {r.doc_id for r in picked}
                rem = [r for r in fam_recs if r.doc_id not in used_ids]
                picked.extend(rng.sample(rem, 12 - len(picked)))
        for r in picked[:12]:
            cohort1.append(_rec_payload(r, "ai_generated"))

    # AI-assisted: 6 per domain = 36
    for dom in ALL_6_DOMAINS:
        d_pool = [r for r in aa_recs if r.domain == dom]
        for r in rng.sample(d_pool, 6):
            cohort1.append(_rec_payload(r, "ai_assisted"))

    # Humanized Anthropic: 5 per domain = 30
    for dom in ALL_6_DOMAINS:
        d_pool = [r for r in ha_recs if r.domain == dom]
        for r in rng.sample(d_pool, 5):
            cohort1.append(_rec_payload(r, "humanized_anthropic"))

    # External humanizers (strictly deduplicated, non-leaked): 15 knipun + 15 noaigpt = 30
    ext_kn_clean = [r for r in ext_dedup_clean if r.attack == "external_knipun"]
    ext_no_clean = [r for r in ext_dedup_clean if r.attack == "external_noaigpt"]
    for r in rng.sample(ext_kn_clean, 15):
        cohort1.append(_rec_payload(r, "external_humanizers"))
    for r in rng.sample(ext_no_clean, 15):
        cohort1.append(_rec_payload(r, "external_humanizers"))

    # Cohort 2: surface-corrupted counterfactuals on 60 AI-generated docs in Cohort 1
    ai_c1 = [item for item in cohort1 if item["group"] == "ai_generated"]
    cf_parents = rng.sample(ai_c1, 60)
    cohort2_mild: list[dict[str, Any]] = []
    cohort2_heavy: list[dict[str, Any]] = []
    for idx_cf, item in enumerate(cf_parents):
        txt_m, st_m = apply_surface_corruption(item["text"], level="mild", seed=1000 + idx_cf)
        txt_h, st_h = apply_surface_corruption(item["text"], level="heavy", seed=2000 + idx_cf)
        cohort2_mild.append(
            {
                "doc_id": f"{item['doc_id']}__cf_mild",
                "parent_doc_id": item["doc_id"],
                "variant": "mild",
                "model_family": item["model_family"],
                "domain": item["domain"],
                "text": txt_m,
                "edit_stats": st_m,
            }
        )
        cohort2_heavy.append(
            {
                "doc_id": f"{item['doc_id']}__cf_heavy",
                "parent_doc_id": item["doc_id"],
                "variant": "heavy",
                "model_family": item["model_family"],
                "domain": item["domain"],
                "text": txt_h,
                "edit_stats": st_h,
            }
        )

    # Cohort 3: all 90 orig + 90 prefix_shift_64 stability records
    cohort3 = [
        {
            "doc_id": r.doc_id,
            "text": r.text,
            "label_4way": r.label_4way,
            "attack": r.attack,
            "domain": r.domain,
            "parent_doc_id": (r.pair_meta or {}).get("parent_doc_id"),
        }
        for r in stability
        if r.attack in ("none", "prefix_shift_64")
    ]

    inputs_payload = {
        "cohort1_records": cohort1,
        "cohort2_mild": cohort2_mild,
        "cohort2_heavy": cohort2_heavy,
        "cohort3_stability": cohort3,
        "expert_sets": expert_sets,
    }
    (out_dir / "phase4_inputs.json").write_text(json.dumps(inputs_payload), encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Out-of-sample L18 steering directions (computed strictly OUTSIDE Cohort 1!)
    # ------------------------------------------------------------------
    c1_ids = {item["doc_id"] for item in cohort1}
    oos_hu_i = [r2_idx[r.doc_id] for r in hu_recs if r.doc_id not in c1_ids]
    oos_ai_i = [r2_idx[r.doc_id] for r in ai_recs if r.doc_id not in c1_ids]

    H_hu_oos = H[oos_hu_i, 18]
    H_ai_oos = H[oos_ai_i, 18]
    v_diff = (H_ai_oos.mean(axis=0) - H_hu_oos.mean(axis=0)).astype(np.float32)
    u_diff = (v_diff / max(float(np.linalg.norm(v_diff)), 1e-12)).astype(np.float32)

    X_oos = np.concatenate([H_hu_oos, H_ai_oos], axis=0)
    y_oos = np.array([0] * len(oos_hu_i) + [1] * len(oos_ai_i))
    clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_oos, y_oos)
    w_probe = clf.coef_[0].astype(np.float32)
    u_probe = (w_probe / max(float(np.linalg.norm(w_probe)), 1e-12)).astype(np.float32)
    c1_bin_i = [r2_idx[item["doc_id"]] for item in cohort1 if item["label_4way"] in ("human", "ai_generated")]
    c1_bin_y = [1 if item["label_4way"] == "ai_generated" else 0 for item in cohort1 if item["label_4way"] in ("human", "ai_generated")]
    c1_probe_acc = float((clf.predict(H[c1_bin_i, 18]) == np.array(c1_bin_y)).mean())

    # Top-5 subspace: u_probe, u_diff, plus top-3 orthogonalized domain-specific mean-diff vectors
    dom_diffs = []
    for dom in ALL_6_DOMAINS:
        dh = [i for i in oos_hu_i if frontier[i].domain == dom]
        da = [i for i in oos_ai_i if frontier[i].domain == dom]
        if dh and da:
            dom_diffs.append((H[da, 18].mean(axis=0) - H[dh, 18].mean(axis=0)).astype(np.float32))
    basis_seed = [u_probe, u_diff] + dom_diffs
    V_ortho = _orthonormalize_rows(np.stack(basis_seed, axis=0))
    V_top5 = V_ortho[:5].astype(np.float32)

    rng_np = np.random.default_rng(42)
    rand_raw = rng_np.normal(0.0, 1.0, size=(6, 2048)).astype(np.float64)
    # Project out V_top5 from random vectors so control is strictly orthogonal
    rand_orth = rand_raw - (rand_raw @ V_top5.T) @ V_top5
    rand_basis = _orthonormalize_rows(rand_orth)
    u_rand = rand_basis[0].astype(np.float32)
    V_rand5 = rand_basis[1:6].astype(np.float32)

    assert np.allclose(V_top5 @ V_top5.T, np.eye(5), atol=1e-5)
    assert np.allclose(V_rand5 @ V_rand5.T, np.eye(5), atol=1e-5)
    assert float(np.max(np.abs(V_rand5 @ V_top5.T))) < 1e-5
    assert float(np.max(np.abs(u_rand @ V_top5[:2].T))) < 1e-5

    np.savez_compressed(
        out_dir / "phase4_directions.npz",
        v_l18_diff=v_diff,
        u_l18_diff=u_diff,
        u_l18_probe=u_probe,
        u_l18_rand=u_rand,
        V_l18_top5=V_top5,
        V_l18_rand5=V_rand5,
    )

    print("Prepared Phase 4 inputs cleanly:")
    print(f"  Cohort 1: {Counter(item['group'] for item in cohort1)} (total={len(cohort1)})")
    print(f"  Cohort 2: mild={len(cohort2_mild)}, heavy={len(cohort2_heavy)}")
    print(f"  Cohort 3: {Counter(item['attack'] for item in cohort3)} (total={len(cohort3)})")
    print(f"  OOS directions train counts: Human={len(oos_hu_i)}, AI={len(oos_ai_i)} | ||v_l18_diff||={np.linalg.norm(v_diff):.3f}, cos(u_probe, u_diff)={float(np.dot(u_probe, u_diff)):.3f}, c1_unscaled_probe_acc={c1_probe_acc:.4f}")
    print(f"  Ext dedup clean: {len(ext_dedup_clean)}/240 (overlap={overlap_n}, leaks={len(leak_ids)})")
    print("  Binary probe L18 on humanized_anthropic vs ext_dedup_clean:", binary_probe_scores["L18"])


if __name__ == "__main__":
    main()
