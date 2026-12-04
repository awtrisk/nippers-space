"""Merge human seeds + closed/open mirrors, build edit-stability pairs, and run Confound Audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import (
    InterpExample,
    build_edit_stability_pairs,
    load_records_jsonl,
    normalize_prose,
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


def _print_audit(name: str, res: dict) -> None:
    print(f"\n=== CONFOUND AUDIT: {name} ===")
    print(
        f"  N={res['n_examples']} | classes={res['classes']} | passed={res['passed']} | "
        f"CramersV={res['domain_cramers_v']:.4f} | max_KS={res['length_max_ks_stat']:.4f}"
    )
    print(
        f"  chance={res['chance_accuracy']:.4f} | "
        f"length_bacc={res['length_only_probe_bacc']:.4f} | "
        f"fmt_bacc={res['formatting_only_probe_bacc']:.4f} | "
        f"tfidf_rand={res['tfidf_random_cv_bacc']:.4f} | "
        f"tfidf_lodo={res['tfidf_leave_domain_out_bacc']:.4f}"
    )
    if res["warnings"]:
        print(f"  WARNINGS: {res['warnings']}")
    print(res["domain_contingency"].to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Frontier Suite and run Confound Audit.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "data/processed/human_seeds.jsonl",
            "data/processed/closed_anthropic.jsonl",
            "data/processed/closed_openai.jsonl",
            "data/processed/closed_assisted_anthropic.jsonl",
            "data/processed/closed_assisted_openai.jsonl",
            "data/processed/closed_humanized_anthropic.jsonl",
            "data/processed/closed_humanized_openai.jsonl",
            "data/processed/open_mirrors.jsonl",
        ],
    )
    parser.add_argument("--out", default="data/processed/frontier_suite_v1.jsonl")
    parser.add_argument("--stability-out", default="data/processed/split_a3_edit_stability.jsonl")
    parser.add_argument("--audit-out", default="outputs/01_data_audit/frontier_audit_report.json")
    args = parser.parse_args()

    by_doc_id: dict[str, InterpExample] = {}
    for rel in args.inputs:
        path = REPO_ROOT / rel
        if not path.exists():
            print(f"Skipping missing optional input: {path}")
            continue
        recs = load_records_jsonl(path)
        print(f"Loaded {len(recs):4d} records from {rel}")
        for r in recs:
            # Ensure uniform formatting normalization across every merged record
            norm_text = normalize_prose(r.text, strip_preambles=False, flatten_paragraphs=True)
            by_doc_id[r.doc_id] = InterpExample.from_text(
                doc_id=r.doc_id,
                split_group=r.split_group,
                source_id=r.source_id,
                domain=r.domain,
                text=norm_text,
                label_3way=r.label_3way,
                label_4way=r.label_4way,
                model_family=r.model_family,
                model_name=r.model_name,
                attack=r.attack,
                cv_fold_domain=r.cv_fold_domain,
                pair_meta=r.pair_meta,
            )

    all_recs = list(by_doc_id.values())
    out_path = save_records_jsonl(all_recs, REPO_ROOT / args.out)
    df = records_to_dataframe(all_recs)
    print(f"\nMerged {len(all_recs)} unique records -> {out_path}")
    print("\n=== COUNTS & WORD COUNT BY (label_4way, model_family) ===")
    print(df.groupby(["label_4way", "model_family"])["word_count"].agg(["count", "min", "mean", "max"]).round(1).to_string())
    print("\n=== DOMAIN x LABEL_4WAY ===")
    print(pd.crosstab(df["domain"], df["label_4way"]).to_string())

    stability = build_edit_stability_pairs(all_recs, n_docs=90, seed=42)
    save_records_jsonl(stability, REPO_ROOT / args.stability_out)
    print(f"\nSaved {len(stability)} edit-stability records -> {REPO_ROOT / args.stability_out}")

    human_vs_direct = [r for r in all_recs if r.label_4way in {"human", "ai_generated"}]
    audit_bin = run_confound_audit(human_vs_direct, target_col="label_3way")
    audit_fam = run_confound_audit(human_vs_direct, target_col="model_family")
    audit_4way = run_confound_audit(all_recs, target_col="label_4way")

    _print_audit("Human vs Direct AI (label_3way)", audit_bin)
    _print_audit("7-Way (Human + 6 Model Families)", audit_fam)
    _print_audit("Full 4-Way (Human / AI-Generated / AI-Assisted / Humanized-AI)", audit_4way)

    audit_path = REPO_ROOT / args.audit_out
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "counts": {
            "total": len(all_recs),
            "human_vs_direct_total": len(human_vs_direct),
            "edit_stability_total": len(stability),
        },
        "audit_human_vs_direct": audit_bin,
        "audit_model_family": audit_fam,
        "audit_full_4way": audit_4way,
    }
    audit_path.write_text(json.dumps(_to_jsonable(payload), indent=2), encoding="utf-8")
    print(f"\nSaved audit report -> {audit_path}")


if __name__ == "__main__":
    main()
