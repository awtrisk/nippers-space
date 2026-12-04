"""Collect real external humanizer datasets from Hugging Face (0 GPU units).

Streams ungated humanizer corpora:
- `NoaiGPT/ltgen-wiki-paraphrased-Humanized-19999` (`completion`)
- `KNipun/ai-humanizer` (`completion`)
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import InterpExample, normalize_prose, save_records_jsonl


def _stream_completion_dataset(
    repo_id: str,
    *,
    attack: str,
    model_name: str,
    target_count: int,
    min_words: int,
    max_words: int,
    domain: str = "external_prose",
) -> list[InterpExample]:
    ds = load_dataset(repo_id, split="train", streaming=True)
    out: list[InterpExample] = []
    seen: set[str] = set()
    for idx, row in enumerate(ds):
        raw = str(row.get("completion") or "")
        text = normalize_prose(raw, strip_preambles=True, flatten_paragraphs=True)
        # Fix common double-comma artifacts observed in some humanizer corpora
        text = text.replace(",,", ",")
        wc = len(text.split())
        if wc < min_words or wc > max_words:
            continue
        key = text[:120]
        if key in seen:
            continue
        seen.add(key)
        digest = hashlib.sha1(f"{repo_id}_{idx}_{key}".encode("utf-8")).hexdigest()[:10]
        sid = f"{attack}_{digest}"
        out.append(
            InterpExample.from_text(
                doc_id=f"ext_{sid}",
                split_group="external_humanizer",
                source_id=sid,
                domain=domain,
                text=text,
                label_3way="generated",
                label_4way="humanized_ai",
                model_family="external_humanizer",
                model_name=model_name,
                attack=attack,
                pair_meta={"humanizer_type": "external_humanizer", "dataset": repo_id},
            )
        )
        if len(out) >= target_count:
            break
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect real external humanizer datasets.")
    parser.add_argument("--noaigpt-count", type=int, default=120)
    parser.add_argument("--knipun-count", type=int, default=120)
    parser.add_argument("--min-words", type=int, default=180)
    parser.add_argument("--max-words", type=int, default=360)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "data" / "processed" / "external_humanizers_v2.jsonl"),
    )
    args = parser.parse_args()

    all_recs: list[InterpExample] = []
    if args.noaigpt_count > 0:
        r1 = _stream_completion_dataset(
            "NoaiGPT/ltgen-wiki-paraphrased-Humanized-19999",
            attack="external_noaigpt",
            model_name="NoaiGPT-wiki-humanizer",
            target_count=args.noaigpt_count,
            min_words=args.min_words,
            max_words=args.max_words,
            domain="wiki_paraphrased",
        )
        print(f"Collected {len(r1)} NoaiGPT external humanizer samples.")
        all_recs.extend(r1)

    if args.knipun_count > 0:
        r2 = _stream_completion_dataset(
            "KNipun/ai-humanizer",
            attack="external_knipun",
            model_name="KNipun-ai-humanizer",
            target_count=args.knipun_count,
            min_words=args.min_words,
            max_words=args.max_words,
            domain="general_humanized",
        )
        print(f"Collected {len(r2)} KNipun external humanizer samples.")
        all_recs.extend(r2)

    out_path = save_records_jsonl(all_recs, args.out)
    print(f"Saved {len(all_recs)} total external humanizer samples -> {out_path}")


if __name__ == "__main__":
    main()
