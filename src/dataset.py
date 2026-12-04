"""Confound-controlled dataset construction and auditing for Pangram vs. Nippers interp.

Implements:
- Unified `InterpExample` record schema + JSONL/Parquet serialization.
- Split A1 (`raid_paired`): `source_id`-matched streaming sampler from `liamdugan/raid`
  with strict prose-domain filtering, decoding standardization, and length windowing.
- Split A2 (`editlens_test`): `pangram/editlens_iclr` (`test` split ONLY) loader.
- Split A3 (`edit_stability`): Controlled prefix-shift (4/16/32/64 words) & benign edit
  pairs for testing Nippers' 64-token chunk boundary stability vs. Pangram 4.1.
- Split B (`frontier_mirror`): Prompt template exporter for optional 6-family frontier
  generation (`Anthropic`, `OpenAI`, `Google`, `Qwen`, `Llama`, `DeepSeek`).
- `run_confound_audit`: Mandatory pre-GPU gate checking domain balance, length KS tests,
  length-only linear probe (must stay near chance), and TF-IDF leave-domain-out baselines.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


IN_SCOPE_RAID_DOMAINS = ("abstracts", "books", "news", "reddit", "reviews", "wiki")
DEFAULT_RAID_MODELS = ("gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat")
DEFAULT_RAID_ATTACKS = ("none", "paraphrase", "synonym", "perplexity_misspelling", "homoglyph")

RAID_MODEL_TO_FAMILY: dict[str, str] = {
    "human": "human",
    "gpt2": "openai",
    "gpt3": "openai",
    "chatgpt": "openai",
    "gpt4": "openai",
    "llama-chat": "meta_llama",
    "mistral": "mistral",
    "mistral-chat": "mistral",
    "cohere": "cohere",
    "cohere-chat": "cohere",
    "mpt": "mosaicml",
    "mpt-chat": "mosaicml",
}

DOMAIN_TO_CV_FOLD: dict[str, int] = {
    "abstracts": 0,
    "news": 0,
    "yelp_reviews": 0,
    "books": 1,
    "reddit": 1,
    "plos_prose": 1,
    "imdb_reviews": 1,
    "reviews": 2,
    "wiki": 2,
    "essays_2026": 2,
    "reddit_fiction": 2,
}

# Separate smooth paraphrasing from trivial token-level surface corruptions.
PARAPHRASE_ATTACKS = frozenset({"paraphrase"})
SURFACE_ATTACKS = frozenset(
    {
        "synonym",
        "perplexity_misspelling",
        "homoglyph",
        "article_deletion",
        "number",
        "upper_lower",
        "whitespace",
        "zero_width_space",
        "alternative_spelling",
        "insert_paragraphs",
    }
)
EVASION_ATTACKS = PARAPHRASE_ATTACKS | SURFACE_ATTACKS

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
_CHAT_PREAMBLE_RE = re.compile(
    r"^(?:(?:sure|certainly|of course|absolutely)\b[,!\s]*(?:here(?:'s| is)\b)?|"
    r"here(?:'s| is)\b)[^\n:]{0,100}:\s*\n+",
    flags=re.IGNORECASE,
)
_MD_TITLE_RE = re.compile(r"^(?:#{1,6}\s+[^\n]+\n+)")


def normalize_prose(
    text: str,
    *,
    strip_preambles: bool = True,
    flatten_paragraphs: bool = False,
) -> str:
    """Normalize prose formatting to eliminate whitespace/newline/quote confounds.

    Unwraps single hard line breaks inside paragraphs (preserving `\n\n` breaks,
    or flattening all newlines to spaces when `flatten_paragraphs=True`), strips
    zero-width/BOM characters, normalizes smart quotes and dashes/spaces, and
    optionally removes leading chat preambles or markdown `#` titles.
    """
    out = _ZERO_WIDTH_RE.sub("", text)
    out = out.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    out = (
        out.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2026", "...")
    )
    out = out.strip()
    if strip_preambles:
        out = _CHAT_PREAMBLE_RE.sub("", out).lstrip()
        out = _MD_TITLE_RE.sub("", out).lstrip()
    # Collapse spaces around line breaks, preserve paragraph boundaries, unwrap single \n
    out = re.sub(r"[ \t]*\n[ \t]*", "\n", out)
    out = re.sub(r"\n{2,}", "\n\n", out)
    out = re.sub(r"(?<!\n)\n(?!\n)", " ", out)
    if flatten_paragraphs:
        out = out.replace("\n", " ")
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def verbatim_ngram_overlap(source: str, candidate: str, n: int = 5) -> float:
    """Return fraction of candidate word n-grams that appear verbatim in source."""
    src_tokens = re.findall(r"[a-z0-9']+", source.lower())
    cand_tokens = re.findall(r"[a-z0-9']+", candidate.lower())
    if len(src_tokens) < n or len(cand_tokens) < n or n <= 0:
        return 0.0
    src_ngrams = {tuple(src_tokens[i : i + n]) for i in range(len(src_tokens) - n + 1)}
    cand_ngrams = [tuple(cand_tokens[i : i + n]) for i in range(len(cand_tokens) - n + 1)]
    if not cand_ngrams:
        return 0.0
    hits = sum(1 for ng in cand_ngrams if ng in src_ngrams)
    return float(hits / len(cand_ngrams))


def extract_formatting_features(texts: Sequence[str]) -> np.ndarray:
    """Extract surface formatting/punctuation features used by the confound gate."""
    rows: list[list[float]] = []
    for raw in texts:
        t = str(raw)
        n_chars = float(max(len(t), 1))
        words = t.split()
        n_words = float(max(len(words), 1))
        newline_rate = t.count("\n") / n_chars
        comma_rate = t.count(",") / n_chars
        period_rate = t.count(".") / n_chars
        dash_rate = (t.count("-") + t.count("\u2014") + t.count("\u2013")) / n_chars
        quote_rate = sum(t.count(q) for q in ('"', "'", "\u2018", "\u2019", "\u201c", "\u201d")) / n_chars
        upper_ratio = sum(1 for c in t if c.isupper()) / n_chars
        digit_ratio = sum(1 for c in t if c.isdigit()) / n_chars
        avg_word_len = sum(len(w) for w in words) / n_words
        rows.append(
            [
                newline_rate,
                comma_rate,
                period_rate,
                dash_rate,
                quote_rate,
                upper_ratio,
                digit_ratio,
                avg_word_len,
                float(len(words)),
                float(len(t)),
            ]
        )
    return np.asarray(rows, dtype=np.float64)

DEFAULT_PREFIX_SNIPPETS: dict[int, str] = {
    4: "Note for readers below.",
    16: (
        "Before reviewing the main text below, please consider the surrounding context "
        "carefully while reading through."
    ),
    32: (
        "Before reviewing the main passage presented below, readers are encouraged to consider "
        "the broader background, framing, and details carefully from start to finish before "
        "forming any overall judgment about the topic."
    ),
    64: (
        "Before reviewing the main passage presented below, readers are encouraged to consider "
        "the broader background, framing, and supporting context carefully from start to finish "
        "before forming any overall judgment about the topic. This introductory paragraph simply "
        "provides neutral framing and leaves the substantive claims, examples, and tone of the "
        "following excerpt completely intact so every downstream sentence remains unchanged."
    ),
}


@dataclass
class InterpExample:
    """Unified schema for all Tier A and Tier B interpretability examples."""

    doc_id: str
    split_group: str
    source_id: str
    domain: str
    text: str
    label_3way: str  # "human" | "assisted" | "generated"
    label_4way: str  # "human" | "ai_generated" | "ai_assisted" | "humanized_ai"
    model_family: str
    model_name: str
    attack: str
    word_count: int
    char_count: int
    cv_fold_domain: int
    pair_meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_text(
        cls,
        *,
        doc_id: str,
        split_group: str,
        source_id: str,
        domain: str,
        text: str,
        label_3way: str,
        label_4way: str,
        model_family: str,
        model_name: str,
        attack: str = "none",
        cv_fold_domain: int | None = None,
        pair_meta: dict[str, Any] | None = None,
    ) -> "InterpExample":
        clean_text = text.strip()
        words = clean_text.split()
        fold = (
            cv_fold_domain
            if cv_fold_domain is not None
            else DOMAIN_TO_CV_FOLD.get(domain, abs(hash(domain)) % 3)
        )
        return cls(
            doc_id=doc_id,
            split_group=split_group,
            source_id=source_id,
            domain=domain,
            text=clean_text,
            label_3way=label_3way,
            label_4way=label_4way,
            model_family=model_family,
            model_name=model_name,
            attack=attack,
            word_count=len(words),
            char_count=len(clean_text),
            cv_fold_domain=fold,
            pair_meta=dict(pair_meta or {}),
        )


def save_records_jsonl(records: Sequence[InterpExample | Mapping[str, Any]], path: str | Path) -> Path:
    """Write records to JSONL, creating parent directories if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            payload = asdict(rec) if isinstance(rec, InterpExample) else dict(rec)
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return out


def load_records_jsonl(path: str | Path) -> list[InterpExample]:
    """Load `InterpExample` records from a JSONL file."""
    out: list[InterpExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(InterpExample(**json.loads(line)))
    return out


def records_to_dataframe(records: Sequence[InterpExample | Mapping[str, Any]]) -> pd.DataFrame:
    """Convert records into a flat pandas DataFrame."""
    rows = [asdict(r) if isinstance(r, InterpExample) else dict(r) for r in records]
    return pd.DataFrame(rows)


def _raid_row_to_example(row: Mapping[str, Any]) -> InterpExample:
    model = str(row["model"])
    attack = str(row.get("attack") or "none")
    domain = str(row["domain"])
    source_id = str(row["source_id"])
    text = normalize_prose(str(row["generation"]))
    is_human = model == "human"
    if is_human:
        label_3way = "human"
        label_4way = "human"
    elif attack in PARAPHRASE_ATTACKS:
        label_3way = "generated"
        label_4way = "paraphrased_ai"
    elif attack != "none":
        label_3way = "generated"
        label_4way = "surface_corrupted_ai"
    else:
        label_3way = "generated"
        label_4way = "ai_generated"

    return InterpExample.from_text(
        doc_id=f"raid_{row['id']}_{attack}",
        split_group="raid_paired",
        source_id=source_id,
        domain=domain,
        text=text,
        label_3way=label_3way,
        label_4way=label_4way,
        model_family=RAID_MODEL_TO_FAMILY.get(model, model),
        model_name=model,
        attack=attack,
        pair_meta={
            "adv_source_id": row.get("adv_source_id"),
            "title": row.get("title"),
            "decoding": row.get("decoding"),
            "repetition_penalty": row.get("repetition_penalty"),
        },
    )


def select_complete_raid_groups(
    rows: Iterable[Mapping[str, Any]],
    *,
    domains: Sequence[str] = IN_SCOPE_RAID_DOMAINS,
    models: Sequence[str] = DEFAULT_RAID_MODELS,
    attacks: Sequence[str] = DEFAULT_RAID_ATTACKS,
    n_source_ids_per_domain: int = 30,
    min_words: int = 180,
    max_words: int = 450,
    decoding: str = "sampling",
    repetition_penalty: str = "no",
    seed: int = 42,
    max_candidates_per_domain: int | None = None,
    progress_every: int = 0,
) -> list[InterpExample]:
    """Select strictly `source_id`-matched Human + AI + attack groups from RAID rows.

    Each retained `source_id` contains 1 `human` (`attack=="none"`) doc plus every
    `(model, attack)` combination requested, all within `[min_words, max_words]`.
    This guarantees zero topic/domain confound across classes and model families.
    """
    target_domains = set(domains)
    target_models = set(models)
    target_attacks = set(attacks)
    required_ai_keys = {(m, a) for m in models for a in attacks}
    cand_cap = max_candidates_per_domain or (n_source_ids_per_domain * 8)

    domain_candidates: dict[str, set[str]] = defaultdict(set)
    # groups[domain][source_id][(model, attack)] = InterpExample
    groups: dict[str, dict[str, dict[tuple[str, str], InterpExample]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    completed_domains: set[str] = set()

    for idx, row in enumerate(rows, start=1):
        if progress_every > 0 and idx % progress_every == 0:
            complete_counts = {
                d: sum(
                    1
                    for g in groups[d].values()
                    if ("human", "none") in g and required_ai_keys.issubset(g.keys())
                )
                for d in domains
            }
            print(f"[RAID stream] scanned={idx:,} | complete_groups={complete_counts}", flush=True)

        domain = row.get("domain")
        if domain not in target_domains:
            continue
        model = row.get("model")
        attack = row.get("attack") or "none"
        source_id = str(row.get("source_id", ""))
        text = (row.get("generation") or "").strip()
        if not text:
            continue

        wc = len(text.split())
        if wc < min_words or wc > max_words:
            continue

        if model == "human" and attack == "none":
            if len(domain_candidates[domain]) < cand_cap:
                domain_candidates[domain].add(source_id)
                groups[domain][source_id][("human", "none")] = _raid_row_to_example(row)
            continue

        if (
            model in target_models
            and attack in target_attacks
            and row.get("decoding") == decoding
            and row.get("repetition_penalty") == repetition_penalty
            and source_id in domain_candidates[domain]
        ):
            key = (str(model), str(attack))
            if key not in groups[domain][source_id]:
                groups[domain][source_id][key] = _raid_row_to_example(row)
                # Track if this domain already has enough complete groups
                complete_cnt = sum(
                    1
                    for g in groups[domain].values()
                    if ("human", "none") in g and required_ai_keys.issubset(g.keys())
                )
                if complete_cnt >= n_source_ids_per_domain:
                    completed_domains.add(domain)
                    if len(completed_domains) == len(target_domains):
                        break

    rng = random.Random(seed)
    selected: list[InterpExample] = []
    for domain in domains:
        complete_sids = [
            sid
            for sid, bucket in groups[domain].items()
            if ("human", "none") in bucket and required_ai_keys.issubset(bucket.keys())
        ]
        complete_sids.sort()
        if len(complete_sids) > n_source_ids_per_domain:
            complete_sids = rng.sample(complete_sids, n_source_ids_per_domain)
        for sid in complete_sids:
            bucket = groups[domain][sid]
            selected.append(bucket[("human", "none")])
            for m in models:
                for a in attacks:
                    selected.append(bucket[(m, a)])
    return selected


def build_raid_paired_subset(
    *,
    domains: Sequence[str] = IN_SCOPE_RAID_DOMAINS,
    models: Sequence[str] = DEFAULT_RAID_MODELS,
    attacks: Sequence[str] = DEFAULT_RAID_ATTACKS,
    n_source_ids_per_domain: int = 30,
    min_words: int = 180,
    max_words: int = 450,
    decoding: str = "sampling",
    repetition_penalty: str = "no",
    seed: int = 42,
    split: str = "train",
    max_candidates_per_domain: int | None = None,
    progress_every: int = 0,
) -> list[InterpExample]:
    """Stream `liamdugan/raid` and return `source_id`-matched confound-free groups."""
    from datasets import load_dataset

    stream = load_dataset("liamdugan/raid", split=split, streaming=True)
    return select_complete_raid_groups(
        stream,
        domains=domains,
        models=models,
        attacks=attacks,
        n_source_ids_per_domain=n_source_ids_per_domain,
        min_words=min_words,
        max_words=max_words,
        decoding=decoding,
        repetition_penalty=repetition_penalty,
        seed=seed,
        max_candidates_per_domain=max_candidates_per_domain,
        progress_every=progress_every,
    )


def _normalize_editlens_label(raw_label: Any) -> tuple[str, str]:
    text = str(raw_label).strip().lower()
    if text in {"0", "human", "human-written", "pure_human"}:
        return "human", "human"
    if text in {"1", "assisted", "ai-assisted", "ai_assisted", "mixed", "edited", "human_ai"}:
        return "assisted", "ai_assisted"
    if text in {"2", "ai", "generated", "ai-generated", "ai_generated", "pure_ai"}:
        return "generated", "ai_generated"
    raise ValueError(f"Unrecognized EditLens label value: {raw_label!r}")


def build_editlens_test_subset(
    *,
    n_per_class: int = 200,
    min_words: int = 150,
    max_words: int = 500,
    seed: int = 42,
    token: str | None = None,
) -> list[InterpExample]:
    """Load ONLY the `test` split of `pangram/editlens_iclr` (requires HF auth).

    Inspects available columns defensively rather than assuming a single column name.
    Never loads the `train` split (which Nippers trained on).
    """
    from datasets import load_dataset

    try:
        ds = load_dataset("pangram/editlens_iclr", split="test", token=token)
    except Exception as exc:  # pragma: no cover - network/auth gated
        raise RuntimeError(
            "Failed to load `pangram/editlens_iclr` (split='test'). This dataset is gated "
            "(`gated: auto`); accept its terms on Hugging Face and pass `token=...` or run "
            "`huggingface-cli login` first."
        ) from exc

    cols = set(ds.column_names)
    text_col = next((c for c in ("text", "edited_text", "document", "content") if c in cols), None)
    label_col = next((c for c in ("label", "category", "class", "authorship") if c in cols), None)
    if text_col is None or label_col is None:
        raise ValueError(
            f"Unexpected `pangram/editlens_iclr` columns: {sorted(cols)}. "
            "Expected a text column (`text`/`edited_text`/`document`) and label column (`label`/`category`)."
        )

    domain_col = next((c for c in ("domain", "source", "dataset") if c in cols), None)
    orig_col = next((c for c in ("original_text", "source_text", "human_text") if c in cols), None)
    model_col = next((c for c in ("model", "llm", "generator") if c in cols), None)
    id_col = next((c for c in ("id", "doc_id", "source_id") if c in cols), None)

    by_class: dict[str, list[InterpExample]] = defaultdict(list)
    for idx, row in enumerate(ds):
        text = str(row[text_col] or "").strip()
        wc = len(text.split())
        if wc < min_words or wc > max_words:
            continue
        label_3way, label_4way = _normalize_editlens_label(row[label_col])
        domain = str(row.get(domain_col) or "editlens") if domain_col else "editlens"
        model_name = str(row.get(model_col) or ("human" if label_3way == "human" else "editlens_llm")) if model_col else ("human" if label_3way == "human" else "editlens_llm")
        sid = str(row.get(id_col) or f"editlens_test_{idx}") if id_col else f"editlens_test_{idx}"
        pair_meta: dict[str, Any] = {"raw_label": row[label_col]}
        if orig_col and row.get(orig_col):
            pair_meta["original_text"] = str(row[orig_col])
        by_class[label_3way].append(
            InterpExample.from_text(
                doc_id=f"editlens_test_{idx}",
                split_group="editlens_test",
                source_id=sid,
                domain=domain,
                text=text,
                label_3way=label_3way,
                label_4way=label_4way,
                model_family="human" if label_3way == "human" else "editlens_mixed",
                model_name=model_name,
                attack="edited" if label_3way == "assisted" else "none",
                pair_meta=pair_meta,
            )
        )

    rng = random.Random(seed)
    out: list[InterpExample] = []
    for cls_name in ("human", "assisted", "generated"):
        pool = by_class[cls_name]
        if len(pool) > n_per_class:
            pool = rng.sample(pool, n_per_class)
        out.extend(pool)
    return out


def _apply_benign_inline_edit(text: str) -> str:
    """Apply a minimal, authorship-preserving punctuation/contraction tweak."""
    replacements = [
        (" ; ", "; "),
        (" cannot ", " can't "),
        (" do not ", " don't "),
        (" it is ", " it's "),
        (" that is ", " that's "),
        (". ", ".  "),
    ]
    for old, new in replacements:
        if old in text:
            return text.replace(old, new, 1)
    # Fallback: add a trailing period or normalize whitespace
    return re.sub(r"\s+", " ", text).strip()


def build_edit_stability_pairs(
    base_records: Sequence[InterpExample],
    *,
    n_docs: int = 80,
    prefix_sizes: Sequence[int] = (4, 16, 32, 64),
    seed: int = 42,
) -> list[InterpExample]:
    """Create paired edit-stability perturbations (Pangram 4.1 / 64-chunk shift test).

    For each selected unattacked document, generates:
    - Prefix insertions of 4, 16, 32, and 64 words (shifting tokens across Nippers'
      64-token `ChunkAttentionPool` boundaries).
    - One benign inline edit.
    """
    candidates = [r for r in base_records if r.attack == "none" and r.label_3way in {"human", "generated"}]
    rng = random.Random(seed)
    if len(candidates) > n_docs:
        candidates = rng.sample(candidates, n_docs)

    out: list[InterpExample] = []
    for base in candidates:
        out.append(base)
        for p_len in prefix_sizes:
            prefix = DEFAULT_PREFIX_SNIPPETS.get(
                p_len, " ".join(["Context."] * p_len)
            )
            perturbed = f"{prefix} {base.text}"
            out.append(
                InterpExample.from_text(
                    doc_id=f"{base.doc_id}__prefix_{p_len}",
                    split_group="edit_stability",
                    source_id=base.source_id,
                    domain=base.domain,
                    text=perturbed,
                    label_3way=base.label_3way,
                    label_4way=base.label_4way,
                    model_family=base.model_family,
                    model_name=base.model_name,
                    attack=f"prefix_shift_{p_len}",
                    cv_fold_domain=base.cv_fold_domain,
                    pair_meta={"parent_doc_id": base.doc_id, "prefix_words": p_len},
                )
            )
        benign = _apply_benign_inline_edit(base.text)
        out.append(
            InterpExample.from_text(
                doc_id=f"{base.doc_id}__benign_inline",
                split_group="edit_stability",
                source_id=base.source_id,
                domain=base.domain,
                text=benign,
                label_3way=base.label_3way,
                label_4way=base.label_4way,
                model_family=base.model_family,
                model_name=base.model_name,
                attack="benign_inline_edit",
                cv_fold_domain=base.cv_fold_domain,
                pair_meta={"parent_doc_id": base.doc_id, "prefix_words": 0},
            )
        )
    return out


def build_frontier_mirror_template(
    human_seeds: Sequence[InterpExample],
    out_path: str | Path,
    *,
    families: Sequence[str] = ("anthropic", "openai", "google", "qwen", "llama", "deepseek"),
    n_seeds: int = 180,
    seed: int = 42,
) -> Path:
    """Export a Tier B prompt manifest for modern 6-family LLM + humanizer mirroring."""
    humans = [r for r in human_seeds if r.label_3way == "human"]
    rng = random.Random(seed)
    if len(humans) > n_seeds:
        humans = rng.sample(humans, n_seeds)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for h in humans:
            title = (h.pair_meta or {}).get("title") or "Untitled passage"
            target_words = h.word_count
            prompt = (
                f"Write a {h.domain} passage titled '{title}' of approximately "
                f"{target_words} words in a natural, cohesive style. Output only the passage."
            )
            entry = {
                "source_id": h.source_id,
                "domain": h.domain,
                "cv_fold_domain": h.cv_fold_domain,
                "human_doc_id": h.doc_id,
                "target_words": target_words,
                "prompt": prompt,
                "target_families": list(families),
                "include_humanizer": True,
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return out


def _cross_val_balanced_acc(
    x: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> float | None:
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or int(counts.min()) < 2:
        return None

    preds = np.empty_like(y)
    if folds is None:
        splits = min(n_splits, int(counts.min()))
        cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
        iterator = cv.split(x, y)
    else:
        unique_folds = np.unique(folds)
        if len(unique_folds) < 2:
            return None
        iterator = ((np.where(folds != f)[0], np.where(folds == f)[0]) for f in unique_folds)

    evaluated = np.zeros(len(y), dtype=bool)
    for tr, te in iterator:
        if len(np.unique(y[tr])) < 2 or len(te) == 0:
            continue
        clf = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        )
        clf.fit(x[tr], y[tr])
        preds[te] = clf.predict(x[te])
        evaluated[te] = True

    if not np.any(evaluated):
        return None
    return float(balanced_accuracy_score(y[evaluated], preds[evaluated]))


def run_confound_audit(
    records: Sequence[InterpExample | Mapping[str, Any]],
    *,
    target_col: str = "label_3way",
    max_length_lift: float = 0.08,
    max_formatting_lift: float = 0.08,
    max_cramers_v: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit dataset balance and confounds BEFORE spending any GPU time.

    Checks:
    1. Domain x target class contingency & Cramér's V.
    2. Word/char length distributions and max pairwise KS statistic across classes.
    3. Length-only linear probe balanced accuracy (flags if significantly > chance).
    4. Formatting/punctuation-only linear probe (catches newline/quote/punct leaks).
    5. Char+word TF-IDF logistic regression (random CV and leave-domain-out CV).
    """
    df = records_to_dataframe(records)
    if df.empty:
        raise ValueError("Cannot audit an empty dataset.")

    # 1. Domain balance check
    ctab = pd.crosstab(df["domain"], df[target_col])
    chi2, p_chi2, _, _ = stats.chi2_contingency(ctab)
    n_total = len(df)
    min_dim = min(ctab.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n_total * min_dim))) if min_dim > 0 and n_total > 0 else 0.0

    # 2. Length statistics & KS tests across classes
    length_stats = (
        df.groupby(target_col)[["word_count", "char_count"]]
        .agg(["count", "mean", "std", "median"])
        .to_dict()
    )
    classes = sorted(df[target_col].unique().tolist())
    max_ks_stat = 0.0
    min_ks_p = 1.0
    for i, c1 in enumerate(classes):
        for c2 in classes[i + 1 :]:
            ks = stats.ks_2samp(
                df.loc[df[target_col] == c1, "word_count"],
                df.loc[df[target_col] == c2, "word_count"],
            )
            max_ks_stat = max(max_ks_stat, float(ks.statistic))
            min_ks_p = min(min_ks_p, float(ks.pvalue))

    # 3. Length-only linear probe
    y = df[target_col].to_numpy()
    avg_wlen = df["char_count"].to_numpy(dtype=np.float64) / np.maximum(
        df["word_count"].to_numpy(dtype=np.float64), 1.0
    )
    x_len = np.column_stack(
        [
            df["word_count"].to_numpy(dtype=np.float64),
            df["char_count"].to_numpy(dtype=np.float64),
            avg_wlen,
        ]
    )
    chance = 1.0 / max(len(classes), 1)
    len_bacc = _cross_val_balanced_acc(x_len, y, folds=None, seed=seed)

    # 4. Formatting/punctuation-only linear probe
    texts = df["text"].astype(str).tolist()
    x_fmt = extract_formatting_features(texts)
    fmt_bacc = _cross_val_balanced_acc(x_fmt, y, folds=None, seed=seed)

    # 5. TF-IDF surface lexical baseline (random CV + leave-domain-out CV)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    x_tfidf = vec.fit_transform(texts)
    tfidf_random_bacc = _cross_val_balanced_acc(x_tfidf, y, folds=None, seed=seed)
    folds = df["cv_fold_domain"].to_numpy() if "cv_fold_domain" in df.columns else None
    tfidf_lodo_bacc = _cross_val_balanced_acc(x_tfidf, y, folds=folds, seed=seed)

    warnings: list[str] = []
    if cramers_v > max_cramers_v:
        warnings.append(
            f"Domain x {target_col} imbalance detected: Cramers V = {cramers_v:.3f} (> {max_cramers_v:.2f})."
        )
    if len_bacc is not None and len_bacc > chance + max_length_lift:
        warnings.append(
            f"Length confound detected: length-only probe balanced acc = {len_bacc:.3f} "
            f"(chance = {chance:.3f}, threshold = {chance + max_length_lift:.3f})."
        )
    if fmt_bacc is not None and fmt_bacc > chance + max_formatting_lift:
        warnings.append(
            f"Formatting/punctuation confound detected: formatting-only probe balanced acc = {fmt_bacc:.3f} "
            f"(chance = {chance:.3f}, threshold = {chance + max_formatting_lift:.3f})."
        )
    if max_ks_stat > 0.25:
        warnings.append(
            f"Word-count distribution shift across classes: max KS = {max_ks_stat:.3f} (p = {min_ks_p:.3g})."
        )

    return {
        "n_examples": n_total,
        "target_col": target_col,
        "classes": classes,
        "chance_accuracy": chance,
        "domain_contingency": ctab,
        "domain_chi2_p": float(p_chi2),
        "domain_cramers_v": cramers_v,
        "length_stats": length_stats,
        "length_max_ks_stat": max_ks_stat,
        "length_min_ks_p": min_ks_p,
        "length_only_probe_bacc": len_bacc,
        "formatting_only_probe_bacc": fmt_bacc,
        "tfidf_random_cv_bacc": tfidf_random_bacc,
        "tfidf_leave_domain_out_bacc": tfidf_lodo_bacc,
        "warnings": warnings,
        "passed": len(warnings) == 0,
    }
