"""Collect formatting-normalized, post-cutoff (2026) human seeds for Synthetic Mirroring.

Sources (official public APIs & public RSS feeds only):
1. `abstracts`: arXiv Atom API (`https://export.arxiv.org/api/query`) filtered to
   `published >= 2026-06-01`.
2. `plos_prose`: PLOS Search API (`doc_type:full` published `>= 2026-01-01`).
3. `essays_2026`: Full-text public essay RSS feeds.
4. `wiki` (optional): English Wikipedia API (`recentchanges`).
5. Optional `--local-jsonl`: merge user-provided fresh essays/reviews/posts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import InterpExample, normalize_prose, save_records_jsonl


DEFAULT_RSS_FEEDS = (
    "https://www.construction-physics.com/feed",
    "https://www.experimental-history.com/feed",
    "https://www.asimov.press/feed",
    "https://www.understandingai.org/feed",
)


def _urlopen_text(url: str, timeout: int = 30, retries: int = 3) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "pangram-minterp/0.1 (academic interpretability research; python-urllib)"
        },
    )
    for attempt in range(retries):
        try:
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read().decode("utf-8", errors="replace")
            except ssl.SSLError:
                import truststore

                ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                    return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries - 1:
                time.sleep(2.5 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}")


def _trim_sentence_window(text: str, min_words: int, max_words: int, skip_leading_sentences: int = 0) -> str | None:
    """Trim clean text at sentence boundaries into [min_words, max_words]."""
    cleaned = normalize_prose(text, strip_preambles=False, flatten_paragraphs=True)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if skip_leading_sentences > 0 and len(sentences) > skip_leading_sentences + 3:
        sentences = sentences[skip_leading_sentences:]
    if not sentences:
        return None
    chosen: list[str] = []
    wc = 0
    for sent in sentences:
        sw = len(sent.split())
        if wc + sw > max_words and wc >= min_words:
            break
        if wc + sw > max_words and wc == 0:
            # Single giant sentence exceeds max_words
            return None
        chosen.append(sent)
        wc += sw
    if wc < min_words or wc > max_words:
        return None
    return " ".join(chosen).strip()


def fetch_arxiv_2026_seeds(
    *,
    target_count: int = 30,
    min_date: str = "2026-06-01",
    min_words: int = 200,
    max_words: int = 340,
    categories: tuple[str, ...] = ("cs.CL", "cs.LG", "stat.ML", "econ.GN", "q-bio.NC", "physics.soc-ph"),
) -> list[InterpExample]:
    """Fetch post-cutoff 2026 arXiv abstracts and flatten line breaks."""
    cat_query = " OR ".join(f"cat:{c}" for c in categories)
    params = urllib.parse.urlencode(
        {
            "search_query": f"({cat_query})",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "start": 0,
            "max_results": max(200, target_count * 6),
        }
    )
    xml_text = _urlopen_text(f"https://export.arxiv.org/api/query?{params}")
    root = ET.fromstring(xml_text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    seeds: list[InterpExample] = []
    seen_ids: set[str] = set()
    for entry in root.findall("atom:entry", ns):
        published = (entry.findtext("atom:published", "", ns) or "")[:10]
        if published < min_date:
            continue
        raw_id = entry.findtext("atom:id", "", ns).strip()
        arxiv_id = raw_id.rsplit("/", 1)[-1]
        if arxiv_id in seen_ids:
            continue
        title = normalize_prose(entry.findtext("atom:title", "", ns), strip_preambles=False, flatten_paragraphs=True)
        abstract = normalize_prose(entry.findtext("atom:summary", "", ns), strip_preambles=False, flatten_paragraphs=True)
        wc = len(abstract.split())
        if wc < min_words or wc > max_words:
            continue
        seen_ids.add(arxiv_id)
        sid = f"arxiv2026_{arxiv_id}"
        seeds.append(
            InterpExample.from_text(
                doc_id=f"human_{sid}",
                split_group="frontier_mirror",
                source_id=sid,
                domain="abstracts",
                text=abstract,
                label_3way="human",
                label_4way="human",
                model_family="human",
                model_name="human",
                attack="none",
                pair_meta={"title": title, "published": published, "era": "post_cutoff_2026", "source": "arxiv"},
            )
        )
        if len(seeds) >= target_count:
            break
    return seeds


def fetch_plos_2026_seeds(
    *,
    target_count: int = 30,
    min_date: str = "2026-01-01T00:00:00Z",
    min_words: int = 200,
    max_words: int = 340,
) -> list[InterpExample]:
    """Fetch 2026 PLOS full-article introductions via official PLOS Search API."""
    params = urllib.parse.urlencode(
        {
            "q": f"doc_type:full AND publication_date:[{min_date} TO *]",
            "fl": "id,title_display,introduction,journal,publication_date",
            "rows": max(120, target_count * 4),
            "wt": "json",
        }
    )
    data = json.loads(_urlopen_text(f"https://api.plos.org/search?{params}"))
    docs = data.get("response", {}).get("docs", [])

    seeds: list[InterpExample] = []
    seen_ids: set[str] = set()
    for doc in docs:
        doi = str(doc.get("id") or "")
        if not doi or doi in seen_ids:
            continue
        intro_raw = " ".join(doc.get("introduction") or []) if isinstance(doc.get("introduction"), list) else str(doc.get("introduction") or "")
        # Strip numeric citation markers like [1] or [1, 2] or [1–3] so they don't act as PLOS tells
        intro_clean = re.sub(r"\s*\[[0-9,\s–-]+\]", "", intro_raw)
        trimmed = _trim_sentence_window(intro_clean, min_words=min_words, max_words=max_words)
        if not trimmed:
            continue
        seen_ids.add(doi)
        digest = hashlib.sha1(doi.encode("utf-8")).hexdigest()[:10]
        sid = f"plos2026_{digest}"
        title = normalize_prose(str(doc.get("title_display") or ""), strip_preambles=False, flatten_paragraphs=True)
        seeds.append(
            InterpExample.from_text(
                doc_id=f"human_{sid}",
                split_group="frontier_mirror",
                source_id=sid,
                domain="plos_prose",
                text=trimmed,
                label_3way="human",
                label_4way="human",
                model_family="human",
                model_name="human",
                attack="none",
                pair_meta={
                    "title": title,
                    "doi": doi,
                    "published": str(doc.get("publication_date") or "")[:10],
                    "era": "post_cutoff_2026",
                    "source": "plos",
                },
            )
        )
        if len(seeds) >= target_count:
            break
    return seeds


def _extract_html_prose(raw_html: str) -> str:
    cleaned = re.sub(r"<(script|style|figure|figcaption|blockquote)[^>]*>[\s\S]*?</\1>", " ", raw_html, flags=re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return normalize_prose(cleaned, strip_preambles=False, flatten_paragraphs=True)


def fetch_rss_essays_2026_seeds(
    *,
    target_count: int = 30,
    feeds: tuple[str, ...] = DEFAULT_RSS_FEEDS,
    min_words: int = 200,
    max_words: int = 340,
) -> list[InterpExample]:
    """Fetch 2026 public long-form essay excerpts from full-text Substack RSS feeds."""
    per_feed_items: list[list[dict[str, str]]] = []
    ns_content = "{http://purl.org/rss/1.0/modules/content/}encoded"

    for feed_url in feeds:
        try:
            xml_text = _urlopen_text(feed_url, timeout=20)
            root = ET.fromstring(xml_text)
        except Exception as exc:
            print(f"Warning: skipping RSS feed {feed_url} ({exc})")
            continue
        items: list[dict[str, str]] = []
        for item in root.findall("./channel/item"):
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            encoded = item.findtext(ns_content) or item.findtext("description") or ""
            prose = _extract_html_prose(encoded)
            if len(prose.split()) < min_words + 30:
                continue
            # Take up to 2 non-overlapping excerpts per long essay (intro + mid-essay) if needed
            for skip in (0, 12):
                trimmed = _trim_sentence_window(
                    prose, min_words=min_words, max_words=max_words, skip_leading_sentences=skip
                )
                if trimmed:
                    items.append(
                        {
                            "title": title,
                            "link": f"{link}#s{skip}",
                            "published": pub,
                            "text": trimmed,
                            "feed": feed_url,
                        }
                    )
        per_feed_items.append(items)

    # Round-robin across feeds for stylistic diversity
    seeds: list[InterpExample] = []
    seen_texts: set[str] = set()
    idx = 0
    while len(seeds) < target_count and any(idx < len(lst) for lst in per_feed_items):
        for lst in per_feed_items:
            if idx >= len(lst):
                continue
            entry = lst[idx]
            prefix_key = entry["text"][:120]
            if prefix_key in seen_texts:
                continue
            seen_texts.add(prefix_key)
            digest = hashlib.sha1(entry["link"].encode("utf-8")).hexdigest()[:10]
            sid = f"essay2026_{digest}"
            seeds.append(
                InterpExample.from_text(
                    doc_id=f"human_{sid}",
                    split_group="frontier_mirror",
                    source_id=sid,
                    domain="essays_2026",
                    text=entry["text"],
                    label_3way="human",
                    label_4way="human",
                    model_family="human",
                    model_name="human",
                    attack="none",
                    pair_meta={
                        "title": normalize_prose(entry["title"], strip_preambles=False, flatten_paragraphs=True),
                        "published": entry["published"],
                        "era": "post_cutoff_2026",
                        "source": entry["feed"],
                    },
                )
            )
            if len(seeds) >= target_count:
                break
        idx += 1
    return seeds


def fetch_wikipedia_recent_seeds(
    *,
    target_count: int = 30,
    min_words: int = 200,
    max_words: int = 340,
) -> list[InterpExample]:
    """Fetch newly created / recent English Wikipedia articles via MediaWiki API."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "recentchanges",
            "rcnamespace": 0,
            "rctype": "new",
            "rclimit": max(150, target_count * 4),
            "format": "json",
        }
    )
    rc_data = json.loads(_urlopen_text(f"https://en.wikipedia.org/w/api.php?{params}"))
    titles = []
    seen = set()
    for item in rc_data.get("query", {}).get("recentchanges", []):
        title = item.get("title", "")
        if title and title not in seen and ":" not in title:
            seen.add(title)
            titles.append(title)

    seeds: list[InterpExample] = []
    for i in range(0, len(titles), 20):
        time.sleep(1.2)
        batch = titles[i : i + 20]
        ext_params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exsectionformat": "plain",
                "exlimit": "max",
                "titles": "|".join(batch),
                "format": "json",
            }
        )
        ext_data = json.loads(_urlopen_text(f"https://en.wikipedia.org/w/api.php?{ext_params}"))
        pages = ext_data.get("query", {}).get("pages", {})
        for page in pages.values():
            extract = re.sub(r"^=+\s*[^=\n]+\s*=+\s*$", "", page.get("extract") or "", flags=re.MULTILINE)
            title = str(page.get("title") or "")
            trimmed = _trim_sentence_window(extract, min_words=min_words, max_words=max_words)
            if not trimmed:
                continue
            digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:10]
            sid = f"wiki2026_{digest}"
            seeds.append(
                InterpExample.from_text(
                    doc_id=f"human_{sid}",
                    split_group="frontier_mirror",
                    source_id=sid,
                    domain="wiki",
                    text=trimmed,
                    label_3way="human",
                    label_4way="human",
                    model_family="human",
                    model_name="human",
                    attack="none",
                    pair_meta={"title": title, "era": "post_cutoff_2026", "source": "wikipedia_new"},
                )
            )
            if len(seeds) >= target_count:
                return seeds
    return seeds


def load_local_human_seeds(path: str | Path, min_words: int = 200, max_words: int = 340) -> list[InterpExample]:
    """Load user-supplied local JSONL (`text`, `domain`, optional `title`/`source_id`)."""
    out: list[InterpExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = normalize_prose(str(row["text"]), strip_preambles=False, flatten_paragraphs=True)
            wc = len(text.split())
            if wc < min_words or wc > max_words:
                continue
            sid = str(row.get("source_id") or f"local_{idx}")
            domain = str(row.get("domain") or "essays_2026")
            out.append(
                InterpExample.from_text(
                    doc_id=f"human_{sid}",
                    split_group="frontier_mirror",
                    source_id=sid,
                    domain=domain,
                    text=text,
                    label_3way="human",
                    label_4way="human",
                    model_family="human",
                    model_name="human",
                    attack="none",
                    pair_meta={"title": row.get("title", ""), "era": row.get("era", "local")},
                )
            )
    return out


def _stream_hf_human_seeds(
    repo_id: str,
    *,
    text_col: str,
    domain: str,
    id_prefix: str,
    split: str = "test",
    target_count: int = 40,
    min_words: int = 200,
    max_words: int = 340,
) -> list[InterpExample]:
    """Stream an ungated HF text dataset, clean HTML/newlines, and sentence-trim."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, split=split, streaming=True)
    seeds: list[InterpExample] = []
    seen_prefixes: set[str] = set()
    for idx, row in enumerate(ds):
        raw = str(row.get(text_col) or "")
        if not raw:
            continue
        # Strip <br /> tags (IMDB), residual HTML tags, and [WP]-style header markers
        cleaned = re.sub(r"<br\s*/?>", " ", raw, flags=re.IGNORECASE)
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        cleaned = html.unescape(cleaned)
        cleaned = cleaned.replace("\\n", "\n")
        trimmed = _trim_sentence_window(cleaned, min_words=min_words, max_words=max_words)
        if not trimmed:
            continue
        prefix_key = trimmed[:120]
        if prefix_key in seen_prefixes:
            continue
        seen_prefixes.add(prefix_key)
        digest = hashlib.sha1(f"{repo_id}_{idx}_{prefix_key}".encode("utf-8")).hexdigest()[:10]
        sid = f"{id_prefix}_{digest}"
        seeds.append(
            InterpExample.from_text(
                doc_id=f"human_{sid}",
                split_group="frontier_mirror",
                source_id=sid,
                domain=domain,
                text=trimmed,
                label_3way="human",
                label_4way="human",
                model_family="human",
                model_name="human",
                attack="none",
                pair_meta={"era": "pre_cutoff", "source": repo_id},
            )
        )
        if len(seeds) >= target_count:
            break
    return seeds


def fetch_yelp_seeds(target_count: int = 40, min_words: int = 200, max_words: int = 340) -> list[InterpExample]:
    return _stream_hf_human_seeds(
        "Yelp/yelp_review_full",
        text_col="text",
        domain="yelp_reviews",
        id_prefix="yelp",
        target_count=target_count,
        min_words=min_words,
        max_words=max_words,
    )


def fetch_imdb_seeds(target_count: int = 40, min_words: int = 200, max_words: int = 340) -> list[InterpExample]:
    return _stream_hf_human_seeds(
        "stanfordnlp/imdb",
        text_col="text",
        domain="imdb_reviews",
        id_prefix="imdb",
        target_count=target_count,
        min_words=min_words,
        max_words=max_words,
    )


def fetch_writingprompts_seeds(target_count: int = 40, min_words: int = 200, max_words: int = 340) -> list[InterpExample]:
    return _stream_hf_human_seeds(
        "euclaise/writingprompts",
        text_col="story",
        domain="reddit_fiction",
        id_prefix="wp",
        target_count=target_count,
        min_words=min_words,
        max_words=max_words,
    )


def _interleave_by_domain(records: list[InterpExample]) -> list[InterpExample]:
    by_dom: dict[str, list[InterpExample]] = defaultdict(list)
    for r in records:
        by_dom[r.domain].append(r)
    ordered: list[InterpExample] = []
    max_len = max((len(v) for v in by_dom.values()), default=0)
    for i in range(max_len):
        for dom in sorted(by_dom):
            if i < len(by_dom[dom]):
                ordered.append(by_dom[dom][i])
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect normalized multi-domain human seeds.")
    parser.add_argument("--arxiv-count", type=int, default=40)
    parser.add_argument("--plos-count", type=int, default=40)
    parser.add_argument("--rss-count", type=int, default=40)
    parser.add_argument("--yelp-count", type=int, default=40)
    parser.add_argument("--imdb-count", type=int, default=40)
    parser.add_argument("--wp-count", type=int, default=40)
    parser.add_argument("--wiki-count", type=int, default=0)
    parser.add_argument("--min-date", type=str, default="2026-06-01")
    parser.add_argument("--min-words", type=int, default=200)
    parser.add_argument("--max-words", type=int, default=340)
    parser.add_argument("--local-jsonl", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "data" / "processed" / "human_seeds_v2.jsonl"))
    args = parser.parse_args()

    all_seeds: list[InterpExample] = []
    if args.arxiv_count > 0:
        arxiv_seeds = fetch_arxiv_2026_seeds(
            target_count=args.arxiv_count,
            min_date=args.min_date,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        print(f"Collected {len(arxiv_seeds)} arXiv post-cutoff seeds.")
        all_seeds.extend(arxiv_seeds)

    if args.plos_count > 0:
        plos_seeds = fetch_plos_2026_seeds(
            target_count=args.plos_count,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        print(f"Collected {len(plos_seeds)} PLOS 2026 seeds.")
        all_seeds.extend(plos_seeds)

    if args.rss_count > 0:
        rss_seeds = fetch_rss_essays_2026_seeds(
            target_count=args.rss_count,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        print(f"Collected {len(rss_seeds)} RSS essay 2026 seeds.")
        all_seeds.extend(rss_seeds)

    if args.yelp_count > 0:
        yelp_seeds = fetch_yelp_seeds(
            target_count=args.yelp_count,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        print(f"Collected {len(yelp_seeds)} Yelp review seeds.")
        all_seeds.extend(yelp_seeds)

    if args.imdb_count > 0:
        imdb_seeds = fetch_imdb_seeds(
            target_count=args.imdb_count,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        print(f"Collected {len(imdb_seeds)} IMDB review seeds.")
        all_seeds.extend(imdb_seeds)

    if args.wp_count > 0:
        wp_seeds = fetch_writingprompts_seeds(
            target_count=args.wp_count,
            min_words=args.min_words,
            max_words=args.max_words,
        )
        print(f"Collected {len(wp_seeds)} WritingPrompts fiction seeds.")
        all_seeds.extend(wp_seeds)

    if args.wiki_count > 0:
        try:
            wiki_seeds = fetch_wikipedia_recent_seeds(
                target_count=args.wiki_count,
                min_words=args.min_words,
                max_words=args.max_words,
            )
            print(f"Collected {len(wiki_seeds)} Wikipedia recent seeds.")
            all_seeds.extend(wiki_seeds)
        except Exception as exc:
            print(f"Warning: Wikipedia fetch incomplete ({exc}); continuing with collected seeds.")

    if args.local_jsonl:
        local_seeds = load_local_human_seeds(args.local_jsonl, args.min_words, args.max_words)
        print(f"Loaded {len(local_seeds)} local human seeds.")
        all_seeds.extend(local_seeds)

    all_seeds = _interleave_by_domain(all_seeds)
    out_path = save_records_jsonl(all_seeds, args.out)
    print(f"Saved {len(all_seeds)} interleaved human seeds -> {out_path}")


if __name__ == "__main__":
    main()
