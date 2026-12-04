"""Run Phase 1 confound-controlled dataset builder and pre-GPU audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import (
    DEFAULT_RAID_ATTACKS,
    DEFAULT_RAID_MODELS,
    IN_SCOPE_RAID_DOMAINS,
    build_edit_stability_pairs,
    build_frontier_mirror_template,
    build_raid_paired_subset,
    records_to_dataframe,
    run_confound_audit,
    save_records_jsonl,
)


def _to_jsonable(obj):
    if isinstance(obj, pd.DataFrame):
        return {
            "index": [str(i) for i in obj.index],
            "columns": [str(c) for c in obj.columns],
            "data": obj.to_numpy().tolist(),
        }
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def _print_audit_summary(name: str, audit: dict) -> None:
    print(f"\n=== AUDIT: {name} ===")
    print(
        f"  N={audit['n_examples']} | classes={audit['classes']} | passed={audit['passed']} | "
        f"CramersV={audit['domain_cramers_v']:.4f} | max_KS={audit['length_max_ks_stat']:.4f}"
    )
    print(
        f"  length_only_bacc={audit['length_only_probe_bacc']:.4f} (chance={audit['chance_accuracy']:.4f}) | "
        f"tfidf_random_bacc={audit['tfidf_random_cv_bacc']:.4f} | "
        f"tfidf_lodo_bacc={audit['tfidf_leave_domain_out_bacc']:.4f}"
    )
    if audit["warnings"]:
        print(f"  WARNINGS: {audit['warnings']}")
    print("  Domain x Class table:")
    print(audit["domain_contingency"].to_string())


def main() -> None:
    data_dir = REPO_ROOT / "data" / "processed"
    out_dir = REPO_ROOT / "outputs" / "01_data_audit"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Streaming liamdugan/raid for source_id-matched groups...")
    raid_records = build_raid_paired_subset(
        domains=IN_SCOPE_RAID_DOMAINS,
        models=DEFAULT_RAID_MODELS,
        attacks=DEFAULT_RAID_ATTACKS,
        n_source_ids_per_domain=15,
        max_candidates_per_domain=500,
        min_words=180,
        max_words=450,
        seed=42,
        progress_every=250_000,
    )
    df = records_to_dataframe(raid_records)
    print(f"\nCollected {len(raid_records)} total RAID paired records.")
    if not df.empty:
        print("Counts by domain:")
        print(df.groupby("domain")["source_id"].nunique().to_string())

    save_records_jsonl(raid_records, data_dir / "split_a1_raid_paired.jsonl")

    stability_records = build_edit_stability_pairs(raid_records, n_docs=80, seed=42)
    save_records_jsonl(stability_records, data_dir / "split_a3_edit_stability.jsonl")
    print(f"Saved {len(stability_records)} edit-stability records.")

    frontier_path = build_frontier_mirror_template(
        raid_records,
        out_path=data_dir / "split_b_frontier_mirror_prompts.jsonl",
        n_seeds=90,
        seed=42,
    )
    print(f"Saved frontier mirror template to {frontier_path}")

    unattacked = [r for r in raid_records if r.attack == "none"]
    audit_bin = run_confound_audit(unattacked, target_col="label_3way")
    audit_fam = run_confound_audit(unattacked, target_col="model_family")
    audit_4way = run_confound_audit(raid_records, target_col="label_4way")

    _print_audit_summary("Unattacked Human vs AI (label_3way)", audit_bin)
    _print_audit_summary("Unattacked Model Family (6-way)", audit_fam)
    _print_audit_summary("Full RAID Paired (label_4way)", audit_4way)

    report = {
        "counts": {
            "raid_paired_total": len(raid_records),
            "unattacked_total": len(unattacked),
            "edit_stability_total": len(stability_records),
            "unique_source_ids_by_domain": (
                df.groupby("domain")["source_id"].nunique().to_dict() if not df.empty else {}
            ),
        },
        "audit_unattacked_binary": audit_bin,
        "audit_unattacked_model_family": audit_fam,
        "audit_full_4way": audit_4way,
    }
    (out_dir / "audit_report.json").write_text(
        json.dumps(_to_jsonable(report), indent=2), encoding="utf-8"
    )
    print(f"\nSaved audit report to {out_dir / 'audit_report.json'}")


if __name__ == "__main__":
    main()
