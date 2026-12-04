"""Generate Synthetic Mirrors via any OpenAI-compatible `/chat/completions` API.

Supports `.env` secret loading (without logging secrets), `<think>` stripping,
transient HTTP retry/backoff, bounded concurrency, crash-safe JSONL resuming,
uniform `PLAIN_PROSE_SYSTEM_PROMPT`, and Pangram 4's verbatim 5-gram filter.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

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
    PLAIN_PROSE_SYSTEM_PROMPT,
    append_record_jsonl,
    build_mirror_prompt,
    load_completed_keys,
)

_WRITE_LOCK = threading.Lock()
_PACE_LOCK = threading.Lock()
_LAST_REQ_AT = 0.0
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}
_FATAL_HTTP_CODES = {400, 401, 402, 403, 404, 422}


class FatalAPIError(RuntimeError):
    """Non-retryable HTTP/API error (auth, balance, or bad request)."""


def _pace_request(min_interval_s: float) -> None:
    """Enforce a minimum interval between request starts across worker threads."""
    global _LAST_REQ_AT
    if min_interval_s <= 0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        wait = (_LAST_REQ_AT + min_interval_s) - now
        if wait > 0:
            time.sleep(wait)
            now = time.monotonic()
        _LAST_REQ_AT = now


def _parse_wait_seconds(headers: Any, default_s: float) -> float:
    """Parse Retry-After or x-ratelimit-reset-requests (e.g., '36s' or '120ms')."""
    for key in ("Retry-After", "x-ratelimit-reset-requests"):
        val = headers.get(key) if headers else None
        if not val:
            continue
        s = str(val).strip().lower()
        try:
            if s.endswith("ms"):
                return max(float(s[:-2]) / 1000.0 + 1.0, default_s)
            if s.endswith("s"):
                return max(float(s[:-1]) + 1.0, default_s)
            return max(float(s) + 1.0, default_s)
        except ValueError:
            pass
    return default_s


def load_api_key(env_name: str, env_path: Path | None = None) -> str:
    """Resolve an API key from process env or `.env` without exposing its value."""
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    target = env_path or (REPO_ROOT / ".env")
    if target.exists():
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_name:
                cleaned = v.strip().strip('"').strip("'").strip()
                if cleaned:
                    return cleaned
    raise RuntimeError(f"Missing API key: set {env_name} in environment or {target}.")


def load_topics(path: Path) -> dict[str, str]:
    """Load `source_id -> topic_brief` mapping from JSONL."""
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


def strip_thinking_tags(text: str) -> tuple[str, bool]:
    """Remove `<think>...</think>` blocks and report whether any were found."""
    stripped, count = _THINK_RE.subn("", text)
    return stripped.strip(), count > 0


def call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout_s: int,
    min_interval_s: float = 0.0,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call OpenAI-compatible `/chat/completions` with pacing and rate-limit backoff."""
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if extra_body:
        payload.update(extra_body)
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "pangram-minterp/1.0",
    }

    backoffs = [5, 15, 30, 60]
    last_exc: Exception | None = None
    for attempt in range(len(backoffs) + 1):
        _pace_request(min_interval_s)
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        wait_s = float(backoffs[min(attempt, len(backoffs) - 1)])
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            msg = f"HTTP {exc.code} from {endpoint} ({model}): {err_body[:400]}"
            if exc.code in _FATAL_HTTP_CODES or exc.code not in _TRANSIENT_HTTP_CODES:
                raise FatalAPIError(msg) from exc
            if exc.code == 429:
                wait_s = min(_parse_wait_seconds(exc.headers, wait_s), 75.0)
            last_exc = RuntimeError(msg)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = RuntimeError(f"Network/timeout error calling {endpoint} ({model}): {exc}")

        if attempt < len(backoffs):
            time.sleep(wait_s)

    assert last_exc is not None
    raise last_exc


def extract_message_fields(resp: dict[str, Any]) -> tuple[str, str | None, bool, dict[str, Any]]:
    """Extract raw content, finish_reason, reasoning presence, and usage from response."""
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"API response missing choices: {list(resp.keys())}")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    has_reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))
    finish_reason = choice.get("finish_reason")
    usage = resp.get("usage") or {}
    return str(content), finish_reason, has_reasoning, usage


def run_smoke_test(
    seeds: list[InterpExample],
    topics: dict[str, str],
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout_s: int,
    extra_body: dict[str, Any] | None,
) -> None:
    """Run a single non-writing completion check and print diagnostics."""
    seed = next((s for s in seeds if s.source_id in topics), None)
    if seed is None:
        raise RuntimeError("No seed matched a topic_brief in --topics.")
    prompt = build_mirror_prompt(topics[seed.source_id], seed.domain, seed.word_count)
    t0 = time.perf_counter()
    resp = call_chat_completion(
        base_url=base_url,
        api_key=api_key,
        model=model,
        system_prompt=PLAIN_PROSE_SYSTEM_PROMPT,
        user_prompt=prompt,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        extra_body=extra_body,
    )
    dt = time.perf_counter() - t0
    raw_content, finish_reason, has_reasoning, usage = extract_message_fields(resp)
    cleaned, had_think = strip_thinking_tags(raw_content)
    text = normalize_prose(cleaned, strip_preambles=True, flatten_paragraphs=True)
    wc = len(text.split())
    overlap = verbatim_ngram_overlap(seed.text, text, n=5)
    print(f"[smoke-test] model={model} | source_id={seed.source_id} ({seed.domain}) | elapsed={dt:.2f}s")
    print(
        f"  finish_reason={finish_reason} | usage={usage} | "
        f"has_reasoning_content={has_reasoning} | had_think_tag={had_think}"
    )
    print(f"  target_words={seed.word_count} | wc={wc} | 5gram_overlap={overlap:.4f}")
    print(f"  preview: {text[:220]!r}")


def run_mirrors(
    seeds: list[InterpExample],
    topics: dict[str, str],
    out_path: Path,
    *,
    base_url: str,
    api_key: str,
    family: str,
    model: str,
    max_overlap: float,
    flatten_paragraphs: bool,
    workers: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    timeout_s: int,
    min_interval_s: float,
    extra_body: dict[str, Any] | None,
    slice_start: int | None,
    slice_end: int | None,
    limit: int | None,
) -> None:
    """Generate and persist length/overlap-filtered Synthetic Mirrors."""
    done = load_completed_keys(out_path)
    target_seeds = seeds[slice_start:slice_end]
    todo = [s for s in target_seeds if s.source_id in topics and (s.source_id, family, "none") not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"[api-mirrors:{family}] {len(todo)} to generate via {model} (workers={workers}, min_interval={min_interval_s}s)")
    if not todo:
        return

    def _task(seed: InterpExample) -> InterpExample | None:
        prompt = build_mirror_prompt(topics[seed.source_id], seed.domain, seed.word_count)
        for attempt in range(2):
            resp = call_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=PLAIN_PROSE_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                min_interval_s=min_interval_s,
                extra_body=extra_body,
            )
            raw_content, finish_reason, _, _ = extract_message_fields(resp)
            cleaned, _ = strip_thinking_tags(raw_content)
            text = normalize_prose(cleaned, strip_preambles=True, flatten_paragraphs=flatten_paragraphs)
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
                    pair_meta={
                        "verbatim_5gram_overlap": overlap,
                        "backend": "openai_compat",
                        "base_url": base_url,
                    },
                )
            if attempt == 0:
                print(
                    f"  [retry] {family}/{seed.source_id}: wc={wc}, overlap={overlap:.3f}, finish={finish_reason}",
                    flush=True,
                )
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
                print(f"  generated {done_cnt}/{len(todo)} mirrors for {family} ({model})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Synthetic Mirrors via OpenAI-compatible API.")
    parser.add_argument("--base-url", default="https://api.empiriolabs.ai/v1")
    parser.add_argument("--api-key-env", default="EMP_API_KEY")
    parser.add_argument("--family", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", default=str(REPO_ROOT / "data" / "processed" / "human_seeds_v2.jsonl"))
    parser.add_argument("--topics", default=str(REPO_ROOT / "data" / "processed" / "mirror_topics_v2.jsonl"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--slice-start", type=int, default=None)
    parser.add_argument("--slice-end", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-overlap", type=float, default=0.15)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--min-interval", type=float, default=1.4)
    parser.add_argument("--extra-body", default=None)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--no-flatten-paragraphs", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    api_key = load_api_key(args.api_key_env)
    extra_body = json.loads(args.extra_body) if args.extra_body else {}
    if args.reasoning_effort:
        extra_body["reasoning_effort"] = args.reasoning_effort
    if args.disable_thinking:
        extra_body["enable_thinking"] = False
    extra_body_arg = extra_body or None
    seeds = load_records_jsonl(args.seeds)
    topics = load_topics(Path(args.topics))

    if args.smoke_test:
        target_seeds = seeds[args.slice_start:args.slice_end]
        run_smoke_test(
            target_seeds,
            topics,
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            extra_body=extra_body_arg,
        )
        return

    run_mirrors(
        seeds,
        topics,
        Path(args.out),
        base_url=args.base_url,
        api_key=api_key,
        family=args.family,
        model=args.model,
        max_overlap=args.max_overlap,
        flatten_paragraphs=not args.no_flatten_paragraphs,
        workers=args.workers,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
        min_interval_s=args.min_interval,
        extra_body=extra_body_arg,
        slice_start=args.slice_start,
        slice_end=args.slice_end,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
