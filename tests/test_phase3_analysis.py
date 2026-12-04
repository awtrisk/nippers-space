"""Unit tests for Phase 3 mechanistic probing, residualization, router, and stability helpers."""

from __future__ import annotations

import unittest

import numpy as np

from src.analysis import (
    compute_pca_and_tsne,
    compute_stability_breakdown,
    eval_linear_probe,
    fit_full_probe_and_score_ood,
    js_divergence_rows,
    rank_selective_experts,
    residualize_features,
)
from src.dataset import InterpExample


class Phase3AnalysisTests(unittest.TestCase):
    def test_residualize_features_removes_pure_confound_signal(self) -> None:
        rng = np.random.default_rng(42)
        n = 180
        domains = np.array([f"d{i % 6}" for i in range(n)])
        y = np.array(["human" if i % 2 == 0 else "generated" for i in range(n)])
        # Pure confound: features are linear function of a scalar confound separating classes
        conf = (np.where(y == "generated", 2.0, -2.0) + rng.normal(0, 0.3, n))[:, None]
        W = rng.normal(size=(1, 16))
        X = conf @ W + rng.normal(0, 0.25, size=(n, 16))

        raw_res = eval_linear_probe(X, y, domains=domains, cv_mode="lodo")
        res_res = eval_linear_probe(X, y, domains=domains, confounds=conf, cv_mode="lodo", ridge_alpha=0.05)
        self.assertGreater(raw_res["balanced_acc"], 0.95)
        # Residualizing out pure confound collapses probe dramatically (~35+ pts drop toward chance)
        self.assertLess(res_res["balanced_acc"], 0.65)
        self.assertGreater(raw_res["balanced_acc"] - res_res["balanced_acc"], 0.30)

    def test_lodo_probe_preserves_true_signal_beyond_confound(self) -> None:
        rng = np.random.default_rng(7)
        n = 180
        domains = np.array([f"d{i % 6}" for i in range(n)])
        y = np.array(["human" if i % 2 == 0 else "generated" for i in range(n)])
        conf = rng.normal(0, 1.0, size=(n, 4))
        X = np.zeros((n, 24), dtype=np.float32)
        X[:, :4] = conf @ rng.normal(size=(4, 4))
        X[:, 4:10] += np.where(y == "generated", 1.8, -1.8)[:, None]
        X += rng.normal(0, 0.4, size=X.shape)

        res = eval_linear_probe(X, y, domains=domains, confounds=conf, cv_mode="lodo")
        self.assertGreater(res["balanced_acc"], 0.95)
        self.assertGreater(res["auroc"], 0.98)

    def test_residualize_no_leakage_shape_and_ood_scoring(self) -> None:
        rng = np.random.default_rng(9)
        X_tr = rng.normal(size=(60, 12)).astype(np.float32)
        X_te = rng.normal(size=(20, 12)).astype(np.float32)
        C_tr = rng.normal(size=(60, 3)).astype(np.float32)
        C_te = rng.normal(size=(20, 3)).astype(np.float32)
        Xr_tr, Xr_te = residualize_features(X_tr, X_te, C_tr, C_te)
        self.assertEqual(Xr_tr.shape, X_tr.shape)
        self.assertEqual(Xr_te.shape, X_te.shape)

        y_tr = np.array(["human" if i % 2 == 0 else "ai" for i in range(60)])
        X_tr[y_tr == "ai", 0] += 5.0
        X_te[:10, 0] += 5.0
        X_te[10:, 0] -= 5.0
        ood = fit_full_probe_and_score_ood(X_tr, y_tr, X_te, C_train=C_tr, C_ood=C_te)
        self.assertEqual(ood["ood_probs"].shape, (20, 2))
        self.assertGreaterEqual(float(np.mean(ood["ood_preds"][:10] == "ai")), 0.9)
        self.assertGreaterEqual(float(np.mean(ood["ood_preds"][10:] == "human")), 0.9)

    def test_js_divergence_and_rank_selective_experts(self) -> None:
        p = np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
        q = np.array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
        js = js_divergence_rows(p, q)
        self.assertAlmostEqual(float(js[0]), 0.0, places=5)
        self.assertAlmostEqual(float(js[1]), 1.0, places=5)

        rng = np.random.default_rng(11)
        rf = rng.uniform(0.01, 0.05, size=(40, 4, 16))
        y = np.array([i < 20 for i in range(40)], dtype=int)
        rf[y == 1, 2, 7] += 0.25  # Inject strong AI-selective signal at (layer_idx=2 -> 17, expert=7)
        top = rank_selective_experts(rf, y, layer_indices=[0, 10, 17, 39], top_k=5)
        self.assertEqual(top[0]["layer"], 17)
        self.assertEqual(top[0]["expert_id"], 7)
        self.assertEqual(top[0]["direction"], "AI_selective")

    def test_compute_stability_breakdown_and_projections(self) -> None:
        base_rec = InterpExample.from_text(
            doc_id="parent_1", split_group="edit_stability", source_id="s1",
            domain="abstracts", text="Base document text.", label_3way="human",
            label_4way="human", model_family="human", model_name="human", attack="none",
        )
        p4 = InterpExample.from_text(
            doc_id="parent_1__prefix_4", split_group="edit_stability", source_id="s1",
            domain="abstracts", text="Intro words. Base document text.", label_3way="human",
            label_4way="human", model_family="human", model_name="human",
            attack="prefix_shift_4", pair_meta={"parent_doc_id": "parent_1", "prefix_words": 4},
        )
        p64 = InterpExample.from_text(
            doc_id="parent_1__prefix_64", split_group="edit_stability", source_id="s1",
            domain="abstracts", text="Longer intro. Base document text.", label_3way="human",
            label_4way="human", model_family="human", model_name="human",
            attack="prefix_shift_64", pair_meta={"parent_doc_id": "parent_1", "prefix_words": 64},
        )
        r2_p = np.array([[0.9, 0.05, 0.05], [0.85, 0.10, 0.05], [0.3, 0.6, 0.1]], dtype=np.float32)
        r1_p = np.array([[0.8, 0.15, 0.05], [0.75, 0.20, 0.05], [0.4, 0.5, 0.1]], dtype=np.float32)
        summary = compute_stability_breakdown([base_rec, p4, p64], r2_p, r1_p)
        self.assertEqual(summary["overall"]["n_pairs"], 2)
        self.assertAlmostEqual(summary["overall"]["r2_flip_3way"], 0.5, places=5)
        self.assertAlmostEqual(summary["by_attack"]["prefix_shift_64"]["r2_flip_3way"], 1.0, places=5)
        self.assertAlmostEqual(summary["by_attack"]["prefix_shift_4"]["r2_flip_3way"], 0.0, places=5)

        proj = compute_pca_and_tsne(np.random.default_rng(0).normal(size=(30, 12)), with_tsne=False)
        self.assertEqual(proj["pca"].shape, (30, 2))


if __name__ == "__main__":
    unittest.main()
