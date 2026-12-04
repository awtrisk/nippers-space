"""Confound-controlled mechanistic probing, projection, MoE router, and stability helpers."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler


def residualize_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    C_train: np.ndarray,
    C_test: np.ndarray,
    *,
    alpha: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit closed-form Ridge(C_train -> X_train) strictly inside train fold and subtract confounds."""
    c_scaler = StandardScaler()
    Ct_tr = c_scaler.fit_transform(np.asarray(C_train, dtype=np.float32))
    Ct_te = c_scaler.transform(np.asarray(C_test, dtype=np.float32))
    p = Ct_tr.shape[1]
    C_aug_tr = np.hstack([Ct_tr, np.ones((Ct_tr.shape[0], 1), dtype=np.float32)])
    C_aug_te = np.hstack([Ct_te, np.ones((Ct_te.shape[0], 1), dtype=np.float32)])
    reg_diag = np.diag(np.array([alpha] * p + [1e-6], dtype=np.float32))
    gram = C_aug_tr.T @ C_aug_tr + reg_diag
    rhs = C_aug_tr.T @ np.asarray(X_train, dtype=np.float32)
    W = np.linalg.solve(gram, rhs)
    X_tr_res = np.asarray(X_train, dtype=np.float32) - (C_aug_tr @ W)
    X_te_res = np.asarray(X_test, dtype=np.float32) - (C_aug_te @ W)
    return X_tr_res, X_te_res


def eval_linear_probe(
    X: np.ndarray,
    y_labels: Sequence[str] | np.ndarray,
    *,
    domains: Sequence[str] | np.ndarray | None = None,
    confounds: np.ndarray | None = None,
    cv_mode: str = "lodo",
    n_splits: int = 5,
    C: float = 0.5,
    max_iter: int = 200,
    tol: float = 5e-3,
    ridge_alpha: float = 0.1,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate a balanced linear probe with zero-leakage LODO or Stratified CV.

    When `confounds` is provided, Ridge residualization fits exclusively on each
    training fold before scaling and fitting LogisticRegression.
    """
    X_f32 = np.asarray(X, dtype=np.float32)
    le = LabelEncoder()
    y_enc = le.fit_transform(np.asarray(y_labels))
    classes = list(le.classes_)
    n_classes = len(classes)
    n = len(y_enc)

    if cv_mode == "lodo":
        if domains is None:
            raise ValueError("domains must be provided when cv_mode='lodo'")
        dom_arr = np.asarray(domains)
        unique_doms = sorted(set(dom_arr.tolist()))
        splits = [
            (np.flatnonzero(dom_arr != d), np.flatnonzero(dom_arr == d), str(d))
            for d in unique_doms
        ]
    elif cv_mode == "stratified":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = [(tr, te, f"fold_{fi}") for fi, (tr, te) in enumerate(skf.split(X_f32, y_enc))]
    else:
        raise ValueError(f"Unsupported cv_mode {cv_mode!r}; expected 'lodo' or 'stratified'")

    oof_probs = np.zeros((n, n_classes), dtype=np.float32)
    oof_preds = np.empty(n, dtype=np.int64)
    per_fold_bacc: dict[str, float] = {}

    for tr_idx, te_idx, fold_name in splits:
        if len(np.unique(y_enc[tr_idx])) < n_classes:
            raise ValueError(f"Fold {fold_name!r} training split missing classes.")
        X_tr, X_te = X_f32[tr_idx], X_f32[te_idx]
        if confounds is not None:
            C_arr = np.asarray(confounds, dtype=np.float32)
            X_tr, X_te = residualize_features(X_tr, X_te, C_arr[tr_idx], C_arr[te_idx], alpha=ridge_alpha)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=max_iter,
            tol=tol,
            class_weight="balanced",
            random_state=random_state,
        )
        clf.fit(X_tr_s, y_enc[tr_idx])
        probs = clf.predict_proba(X_te_s).astype(np.float32)
        preds = clf.predict(X_te_s)
        oof_probs[te_idx] = probs
        oof_preds[te_idx] = preds
        if len(np.unique(y_enc[te_idx])) == n_classes:
            per_fold_bacc[fold_name] = float(balanced_accuracy_score(y_enc[te_idx], preds))
        else:
            # Recall on present classes when a test domain lacks a rare class
            present = np.unique(y_enc[te_idx])
            per_fold_bacc[fold_name] = float(
                np.mean([(preds[y_enc[te_idx] == c] == c).mean() for c in present])
            )

    bacc = float(balanced_accuracy_score(y_enc, oof_preds))
    auroc = float(roc_auc_score(y_enc, oof_probs[:, 1])) if n_classes == 2 else None
    cm = confusion_matrix(y_enc, oof_preds, labels=list(range(n_classes)))
    return {
        "classes": classes,
        "balanced_acc": bacc,
        "fold_mean_bacc": float(np.mean(list(per_fold_bacc.values()))),
        "per_fold_bacc": per_fold_bacc,
        "auroc": auroc,
        "confusion_matrix": cm,
        "y_true": y_enc,
        "oof_preds": oof_preds,
        "oof_probs": oof_probs,
    }


def fit_full_probe_and_score_ood(
    X_train: np.ndarray,
    y_train: Sequence[str] | np.ndarray,
    X_ood: np.ndarray,
    *,
    C_train: np.ndarray | None = None,
    C_ood: np.ndarray | None = None,
    C: float = 0.5,
    max_iter: int = 300,
    ridge_alpha: float = 0.1,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit linear probe on in-domain data only, then score zero-shot OOD inputs."""
    X_tr = np.asarray(X_train, dtype=np.float32)
    X_o = np.asarray(X_ood, dtype=np.float32)
    if C_train is not None and C_ood is not None:
        X_tr, X_o = residualize_features(X_tr, X_o, C_train, C_ood, alpha=ridge_alpha)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_o_s = scaler.transform(X_o)

    le = LabelEncoder()
    y_enc = le.fit_transform(np.asarray(y_train))
    clf = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=max_iter,
        tol=1e-3,
        class_weight="balanced",
        random_state=random_state,
    )
    clf.fit(X_tr_s, y_enc)
    ood_probs = clf.predict_proba(X_o_s).astype(np.float32)
    ood_preds = le.inverse_transform(clf.predict(X_o_s))
    return {
        "classes": list(le.classes_),
        "ood_probs": ood_probs,
        "ood_preds": ood_preds,
        "scaler": scaler,
        "clf": clf,
        "label_encoder": le,
    }


def js_divergence_rows(p: np.ndarray, q: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (base 2, bounded in `[0, 1]`)."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    p_n = np.clip(p_arr, eps, None)
    p_n /= p_n.sum(axis=-1, keepdims=True)
    q_n = np.clip(q_arr, eps, None)
    q_n /= q_n.sum(axis=-1, keepdims=True)
    m = 0.5 * (p_n + q_n)
    kl_pm = np.sum(p_n * (np.log2(p_n) - np.log2(m)), axis=-1)
    kl_qm = np.sum(q_n * (np.log2(q_n) - np.log2(m)), axis=-1)
    return np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0)


def rank_selective_experts(
    router_freqs: np.ndarray,
    y_binary: np.ndarray,
    *,
    layer_indices: Sequence[int] | None = None,
    top_k: int = 20,
) -> list[dict[str, Any]]:
    """Rank `(layer, expert)` pairs by Cohen's d between positive (`1`) and negative (`0`) classes."""
    rf = np.asarray(router_freqs, dtype=np.float64)
    y = np.asarray(y_binary).astype(bool)
    pos = rf[y]
    neg = rf[~y]
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("Need at least 2 positive and 2 negative samples to compute Cohen's d.")

    mu_pos = pos.mean(axis=0)
    mu_neg = neg.mean(axis=0)
    var_pos = pos.var(axis=0, ddof=1)
    var_neg = neg.var(axis=0, ddof=1)
    pooled_sd = np.sqrt(
        ((len(pos) - 1) * var_pos + (len(neg) - 1) * var_neg) / max(1, len(pos) + len(neg) - 2)
    )
    cohen_d = (mu_pos - mu_neg) / np.maximum(pooled_sd, 1e-8)

    n_layers, n_experts = cohen_d.shape
    l_ids = list(range(n_layers)) if layer_indices is None else list(layer_indices)
    flat_order = np.argsort(np.abs(cohen_d).ravel())[::-1][:top_k]
    rows: list[dict[str, Any]] = []
    for idx in flat_order:
        li, eid = divmod(int(idx), n_experts)
        rows.append(
            {
                "layer": int(l_ids[li]),
                "expert_id": int(eid),
                "cohen_d": float(cohen_d[li, eid]),
                "mean_pos": float(mu_pos[li, eid]),
                "mean_neg": float(mu_neg[li, eid]),
                "delta": float(mu_pos[li, eid] - mu_neg[li, eid]),
                "direction": "AI_selective" if cohen_d[li, eid] > 0 else "Human_selective",
            }
        )
    return rows


def compute_stability_breakdown(
    records: Sequence[Any],
    r2_probs: np.ndarray,
    r1_probs: np.ndarray,
    r2_pool_ent: np.ndarray | None = None,
    r1_pool_ent: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Repeat2 & Repeat1 flip rates and probability drifts grouped by parent_doc_id."""
    doc_idx_map = {r.doc_id: i for i, r in enumerate(records)}
    by_attack: dict[str, dict[str, list[float]]] = {}
    overall: dict[str, list[float]] = {
        "r2_flip_3way": [], "r1_flip_3way": [],
        "r2_flip_bin": [], "r1_flip_bin": [],
        "r2_max_dp": [], "r1_max_dp": [],
        "r2_d_ent": [], "r1_d_ent": [],
    }
    by_class: dict[str, dict[str, list[float]]] = {}

    for i, r in enumerate(records):
        if r.attack == "none":
            continue
        parent_id = (r.pair_meta or {}).get("parent_doc_id")
        if parent_id not in doc_idx_map:
            continue
        pi = doc_idx_map[parent_id]

        p2_p, p2_e = r2_probs[pi], r2_probs[i]
        p1_p, p1_e = r1_probs[pi], r1_probs[i]
        f2_3 = int(p2_p.argmax() != p2_e.argmax())
        f1_3 = int(p1_p.argmax() != p1_e.argmax())
        f2_b = int((p2_p.argmax() != 0) != (p2_e.argmax() != 0))
        f1_b = int((p1_p.argmax() != 0) != (p1_e.argmax() != 0))
        dp2 = float(np.max(np.abs(p2_e - p2_p)))
        dp1 = float(np.max(np.abs(p1_e - p1_p)))
        de2 = float(r2_pool_ent[i] - r2_pool_ent[pi]) if r2_pool_ent is not None else 0.0
        de1 = float(r1_pool_ent[i] - r1_pool_ent[pi]) if r1_pool_ent is not None else 0.0

        bucket = by_attack.setdefault(
            r.attack,
            {"r2_flip_3way": [], "r1_flip_3way": [], "r2_flip_bin": [], "r1_flip_bin": [], "r2_max_dp": [], "r1_max_dp": [], "r2_d_ent": [], "r1_d_ent": []},
        )
        cbucket = by_class.setdefault(
            r.label_4way,
            {"r2_flip_3way": [], "r1_flip_3way": [], "r2_flip_bin": [], "r1_flip_bin": [], "r2_max_dp": [], "r1_max_dp": []},
        )
        for target in (bucket, overall):
            target["r2_flip_3way"].append(f2_3)
            target["r1_flip_3way"].append(f1_3)
            target["r2_flip_bin"].append(f2_b)
            target["r1_flip_bin"].append(f1_b)
            target["r2_max_dp"].append(dp2)
            target["r1_max_dp"].append(dp1)
            target["r2_d_ent"].append(de2)
            target["r1_d_ent"].append(de1)
        cbucket["r2_flip_3way"].append(f2_3)
        cbucket["r1_flip_3way"].append(f1_3)
        cbucket["r2_flip_bin"].append(f2_b)
        cbucket["r1_flip_bin"].append(f1_b)
        cbucket["r2_max_dp"].append(dp2)
        cbucket["r1_max_dp"].append(dp1)

    def _agg(d: dict[str, list[float]]) -> dict[str, Any]:
        return {
            "n_pairs": len(d["r2_flip_3way"]),
            "r2_flip_3way": float(np.mean(d["r2_flip_3way"])),
            "r1_flip_3way": float(np.mean(d["r1_flip_3way"])),
            "r2_flip_binary": float(np.mean(d["r2_flip_bin"])),
            "r1_flip_binary": float(np.mean(d["r1_flip_bin"])),
            "r2_max_dp_mean": float(np.mean(d["r2_max_dp"])),
            "r2_max_dp_p95": float(np.percentile(d["r2_max_dp"], 95.0)),
            "r1_max_dp_mean": float(np.mean(d["r1_max_dp"])),
            "r2_pool_ent_delta": float(np.mean(d.get("r2_d_ent", [0.0]))),
            "r1_pool_ent_delta": float(np.mean(d.get("r1_d_ent", [0.0]))),
        }

    return {
        "overall": _agg(overall),
        "by_attack": {k: _agg(v) for k, v in sorted(by_attack.items())},
        "by_class": {k: _agg(v) for k, v in sorted(by_class.items())},
    }


def compute_pca_and_tsne(
    X: np.ndarray,
    *,
    X_ood: np.ndarray | None = None,
    with_tsne: bool = True,
    tsne_perplexity: float = 35.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute standardized 2D PCA (plus optional OOD projection) and optional 2D t-SNE."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(np.asarray(X, dtype=np.float32))
    pca2 = PCA(n_components=2, random_state=random_state)
    coords_pca = pca2.fit_transform(Xs)
    coords_ood = pca2.transform(scaler.transform(np.asarray(X_ood, dtype=np.float32))) if X_ood is not None else None

    coords_tsne = None
    if with_tsne:
        n_pc = min(50, Xs.shape[0] - 1, Xs.shape[1])
        X50 = PCA(n_components=n_pc, random_state=random_state).fit_transform(Xs)
        perp = min(tsne_perplexity, max(5.0, (Xs.shape[0] - 1) / 3.0))
        coords_tsne = TSNE(
            n_components=2,
            perplexity=perp,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        ).fit_transform(X50)

    return {
        "pca": coords_pca,
        "pca_ood": coords_ood,
        "explained_var": pca2.explained_variance_ratio_.astype(float).tolist(),
        "tsne": coords_tsne,
    }
