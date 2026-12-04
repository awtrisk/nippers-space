"""Generate Synthetic Mirrors, AI-Assisted edits, and Humanized-AI rewrites via `claude -p` or `pi -p`.

Supports bounded concurrency (`--workers`), slice sharding (`--slice-start` / `--slice-end`),
crash-safe resumability (`load_completed_keys`), uniform `PLAIN_PROSE_SYSTEM_PROMPT`,
`normalize_prose(..., flatten_paragraphs=True)`, and Pangram 4's verbatim 5-gram overlap filter.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import threading

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import (
    InterpExample,
    load_records_jsonl,
    normalize_prose,
    verbatim_ngram_overlap,
)
from src.mirror import (
    HUMANIZER_STYLES,
    PLAIN_PROSE_SYSTEM_PROMPT,
    append_record_jsonl,
    build_ai_assisted_prompt,
    build_humanizer_prompt,
    build_mirror_prompt,
    build_topic_extraction_prompt,
    load_completed_keys,
    run_cli_prompt,
)


_WRITE_LOCK = threading.Lock()


def _load_topics(path: Path) -> dict[str, str]:
    topics: dict[str, str] = {}
    if not path.exists():
        return topics
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            topics[str(row["source_id"])] = str(row["topic_brief"])
    return topics


def _slice_seq(seq: list, start: int | None, end: int | None, limit: int | None) -> list:
    out = seq[start:end]
    if limit is not None:
        out = out[:limit]
    return out


def run_topics(
    seeds: list[InterpExample],
    topics_path: Path,
    *,
    backend: str,
    model: str,
    provider: str | None,
    workers: int,
    limit: int | None,
) -> None:
    existing = _load_topics(topics_path)
    topics_path.parent.mkdir(parents=True, exist_ok=True)
    todo = [s for s in seeds if s.source_id not in existing]
    if limit is not None:
        todo = todo[:limit]
    print(f"[topics] {len(existing)} cached, {len(todo)} to extract via {backend} ({model}, workers={workers})")
    if not todo:
        return

    def _task(seed: InterpExample) -> dict[str, str]:
        prompt = build_topic_extraction_prompt(seed.text, seed.domain)
        brief = run_cli_prompt(backend, prompt, model=model, provider=provider)
        brief = normalize_prose(brief, strip_preambles=True, flatten_paragraphs=True)
        return {"source_id": seed.source_id, "domain": seed.domain, "topic_brief": brief}

    with topics_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_task, s): s.source_id for s in todo}
        done_cnt = 0
        for fut in as_completed(futs):
            row = fut.result()
            with _WRITE_LOCK:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(todo):
                print(f"  extracted {done_cnt}/{len(todo)}", flush=True)


def run_mirrors(
    seeds: list[InterpExample],
    topics_path: Path,
    out_path: Path,
    *,
    backend: str,
    family: str,
    model: str,
    provider: str | None,
    max_overlap: float,
    flatten_paragraphs: bool,
    workers: int,
    slice_start: int | None,
    slice_end: int | None,
    limit: int | None,
) -> None:
    topics = _load_topics(topics_path)
    done = load_completed_keys(out_path)
    target_seeds = _slice_seq(seeds, slice_start, slice_end, None)
    todo = [s for s in target_seeds if s.source_id in topics and (s.source_id, family, "none") not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"[mirrors:{family}] {len(todo)} to generate via {backend} ({model}, workers={workers})")
    if not todo:
        return

    def _task(seed: InterpExample) -> InterpExample | None:
        prompt = build_mirror_prompt(topics[seed.source_id], seed.domain, seed.word_count)
        for attempt in range(2):
            raw = run_cli_prompt(
                backend, prompt, model=model, provider=provider, system_prompt=PLAIN_PROSE_SYSTEM_PROMPT
            )
            text = normalize_prose(raw, strip_preambles=True, flatten_paragraphs=flatten_paragraphs)
            overlap = verbatim_ngram_overlap(seed.text, text, n=5)
            wc = len(text.split())
            if overlap < max_overlap and 140 <= wc <= 420:
                return InterpExample.from_text(
                    doc_id=f"mirror_{family}_{seed.source_id}",
                    split_group="frontier_mirror",
                    source_id=seed.source_id,
                    domain=seed.domain,
                    text=text,
                    label_3way="generated",
                    label_4way="ai_generated",
                    model_family=family,
                    model_name=model,
                    attack="none",
                    cv_fold_domain=seed.cv_fold_domain,
                    pair_meta={"verbatim_5gram_overlap": overlap, "backend": backend},
                )
            if attempt == 0:
                print(f"  [retry] {family}/{seed.source_id}: wc={wc}, overlap={overlap:.3f}", flush=True)
        print(f"  [skip] {family}/{seed.source_id} after 2 attempts", flush=True)
        return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_task, s) for s in todo]
        done_cnt = 0
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is not None:
                with _WRITE_LOCK:
                    append_record_jsonl(rec, out_path)
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(todo):
                print(f"  generated {done_cnt}/{len(todo)} mirrors for {family}", flush=True)


def run_assisted(
    seeds: list[InterpExample],
    out_path: Path,
    *,
    backend: str,
    family: str,
    model: str,
    provider: str | None,
    edit_level: str,
    flatten_paragraphs: bool,
    workers: int,
    slice_start: int | None,
    slice_end: int | None,
    limit: int | None,
) -> None:
    done = load_completed_keys(out_path)
    attack = f"assisted_{edit_level}"
    sliced_seeds = _slice_seq(seeds, slice_start, slice_end, limit)
    # Also skip if ANY family already generated assisted for this source_id when balancing 50/50
    assisted_sids = {sid for sid, _, atk in done if atk == attack}
    todo = [s for s in sliced_seeds if (s.source_id, family, attack) not in done and s.source_id not in assisted_sids]
    print(f"[assisted:{family}] {len(todo)} to generate via {backend} ({model}, workers={workers})")
    if not todo:
        return

    def _task(seed: InterpExample) -> InterpExample:
        prompt = build_ai_assisted_prompt(seed.text, edit_level=edit_level)
        raw = run_cli_prompt(
            backend, prompt, model=model, provider=provider, system_prompt=PLAIN_PROSE_SYSTEM_PROMPT
        )
        text = normalize_prose(raw, strip_preambles=True, flatten_paragraphs=flatten_paragraphs)
        overlap = verbatim_ngram_overlap(seed.text, text, n=5)
        return InterpExample.from_text(
            doc_id=f"assisted_{family}_{seed.source_id}",
            split_group="frontier_mirror",
            source_id=seed.source_id,
            domain=seed.domain,
            text=text,
            label_3way="assisted",
            label_4way="ai_assisted",
            model_family=family,
            model_name=model,
            attack=attack,
            cv_fold_domain=seed.cv_fold_domain,
            pair_meta={"original_text": seed.text, "verbatim_5gram_overlap": overlap, "backend": backend},
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_task, s) for s in todo]
        done_cnt = 0
        for fut in as_completed(futs):
            rec = fut.result()
            with _WRITE_LOCK:
                append_record_jsonl(rec, out_path)
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(todo):
                print(f"  generated {done_cnt}/{len(todo)} assisted docs", flush=True)


def run_humanize(
    mirror_records: list[InterpExample],
    out_path: Path,
    *,
    backend: str,
    model: str,
    provider: str | None,
    filter_family: str | None,
    flatten_paragraphs: bool,
    workers: int,
    slice_start: int | None,
    slice_end: int | None,
    limit: int | None,
) -> None:
    styles = list(HUMANIZER_STYLES.keys())
    done = load_completed_keys(out_path)
    direct = [
        r for r in mirror_records
        if r.label_4way == "ai_generated" and r.attack == "none"
        and (filter_family is None or r.model_family == filter_family)
    ]
    direct = _slice_seq(direct, slice_start, slice_end, limit)
    todo = []
    for idx, rec in enumerate(direct):
        style = styles[idx % len(styles)]
        attack = f"humanizer_{style}"
        if (rec.source_id, rec.model_family, attack) not in done:
            todo.append((rec, style, attack))
    print(f"[humanize] {len(todo)} direct AI mirrors to humanize via {backend} ({model}, workers={workers})")
    if not todo:
        return

    def _task(item: tuple[InterpExample, str, str]) -> InterpExample:
        rec, style, attack = item
        prompt = build_humanizer_prompt(rec.text, style=style, target_words=rec.word_count)
        raw = run_cli_prompt(
            backend, prompt, model=model, provider=provider, system_prompt=PLAIN_PROSE_SYSTEM_PROMPT
        )
        text = normalize_prose(raw, strip_preambles=True, flatten_paragraphs=flatten_paragraphs)
        return InterpExample.from_text(
            doc_id=f"humanized_{rec.model_family}_{rec.source_id}_{style}",
            split_group="frontier_mirror",
            source_id=rec.source_id,
            domain=rec.domain,
            text=text,
            label_3way="generated",
            label_4way="humanized_ai",
            model_family=rec.model_family,
            model_name=rec.model_name,
            attack=attack,
            cv_fold_domain=rec.cv_fold_domain,
            pair_meta={
                "source_ai_doc_id": rec.doc_id,
                "humanizer_style": style,
                "humanizer_backend": f"{backend}:{model}",
            },
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_task, it) for it in todo]
        done_cnt = 0
        for fut in as_completed(futs):
            rec = fut.result()
            with _WRITE_LOCK:
                append_record_jsonl(rec, out_path)
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(todo):
                print(f"  humanized {done_cnt}/{len(todo)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-model Synthetic Mirror generator (claude -p / pi -p).")
    parser.add_argument("--stage", required=True, choices=["topics", "mirrors", "assisted", "humanize"])
    parser.add_argument("--backend", default="claude", choices=["claude", "pi"])
    parser.add_argument("--family", default="anthropic")
    parser.add_argument("--filter-family", default=None)
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--provider", default=None)
    parser.add_argument("--seeds", default=str(REPO_ROOT / "data" / "processed" / "human_seeds.jsonl"))
    parser.add_argument("--topics", default=str(REPO_ROOT / "data" / "processed" / "mirror_topics.jsonl"))
    parser.add_argument("--mirrors-in", nargs="+", default=[str(REPO_ROOT / "data" / "processed" / "closed_mirrors.jsonl")])
    parser.add_argument("--out", default=str(REPO_ROOT / "data" / "processed" / "closed_mirrors.jsonl"))
    parser.add_argument("--edit-level", default="moderate", choices=["light", "moderate"])
    parser.add_argument("--max-overlap", type=float, default=0.15)
    parser.add_argument("--no-flatten-paragraphs", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--slice-start", type=int, default=None)
    parser.add_argument("--slice-end", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    flatten = not args.no_flatten_paragraphs
    seeds = load_records_jsonl(args.seeds)
    if args.stage == "topics":
        run_topics(
            seeds, Path(args.topics), backend=args.backend, model=args.model,
            provider=args.provider, workers=args.workers, limit=args.limit,
        )
    elif args.stage == "mirrors":
        run_mirrors(
            seeds, Path(args.topics), Path(args.out), backend=args.backend, family=args.family,
            model=args.model, provider=args.provider, max_overlap=args.max_overlap,
            flatten_paragraphs=flatten, workers=args.workers, slice_start=args.slice_start,
            slice_end=args.slice_end, limit=args.limit,
        )
    elif args.stage == "assisted":
        run_assisted(
            seeds, Path(args.out), backend=args.backend, family=args.family, model=args.model,
            provider=args.provider, edit_level=args.edit_level, flatten_paragraphs=flatten,
            workers=args.workers, slice_start=args.slice_start, slice_end=args.slice_end,
            limit=args.limit,
        )
    elif args.stage == "humanize":
        mirror_records = []
        for p in args.mirrors_in:
            mirror_records.extend(load_records_jsonl(p))
        run_humanize(
            mirror_records, Path(args.out), backend=args.backend, model=args.model,
            provider=args.provider, filter_family=args.filter_family, flatten_paragraphs=flatten,
            workers=args.workers, slice_start=args.slice_start, slice_end=args.slice_end,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
