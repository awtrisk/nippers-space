"""Pangram-4-style Synthetic Mirror, AI-Assisted, and Humanizer prompt builders & CLI wrappers.

Provides a single neutral `PLAIN_PROSE_SYSTEM_PROMPT` shared across closed CLIs
(`claude -p`, `pi -p`) and Colab open-model runners (`Qwen3`, `Llama-3.1`,
`DeepSeek-V2-Lite`, `Gemma`) so prompt/formatting differences cannot confound
model-family or authorship representations.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Mapping, Sequence

from src.dataset import InterpExample


PLAIN_PROSE_SYSTEM_PROMPT = (
    "You are a careful writer producing plain, natural prose. "
    "Write only one continuous plain-prose paragraph with no line breaks. Do NOT include "
    "a title, markdown headings, bullet points, numbered lists, bold/italic formatting, "
    "or any conversational preamble or closing remarks."
)

HUMANIZER_STYLES: dict[str, str] = {
    "casual_editorial": (
        "Rewrite the passage below so it reads like a natural, lightly informal magazine or "
        "blog essay written by a thoughtful human editor. Vary sentence rhythm, avoid stiff "
        "transitions, and preserve all factual claims without adding headings or lists."
    ),
    "academic_revision": (
        "Revise the passage below as a human researcher tightening a draft for clarity and "
        "specificity. Prefer direct verbs, vary clause structure, remove repetitive boilerplate, "
        "and keep the exact meaning in continuous plain prose."
    ),
    "conversational_rewrite": (
        "Paraphrase the passage below in a plainspoken, idiomatic human voice as if explaining "
        "the same ideas clearly to an informed friend. Keep a similar length and use only "
        "continuous plain paragraphs."
    ),
}


DOMAIN_REGISTER_HINTS: dict[str, str] = {
    "abstracts": "technical research abstract",
    "plos_prose": "scientific paper introduction",
    "essays_2026": "thoughtful analytical blog/magazine essay",
    "yelp_reviews": "authentic first-person customer review (casual, specific personal experience)",
    "imdb_reviews": "authentic first-person film review (conversational opinion and critique)",
    "reddit_fiction": "creative short fiction narrative (natural storytelling voice)",
}


def build_topic_extraction_prompt(human_text: str, domain: str) -> str:
    """Pangram 4 Section 2.2 Step 1: extract topic, register, and concrete entities/numbers."""
    return (
        f"Read the following {domain} passage and provide a concise brief with TWO lines:\n"
        "1. Topic & arc: 2-3 neutral sentences describing the core subject, tone/register, "
        "and progression without copying wording.\n"
        "2. Key entities, terms, and numbers to include naturally: list 3-6 specific proper nouns, "
        "acronyms, titles, dates, or numeric figures present in the original (or 'none' if purely fictional/generic).\n\n"
        f"<passage>\n{human_text}\n</passage>"
    )


def build_mirror_prompt(topic_brief: str, domain: str, target_words: int) -> str:
    """Pangram 4 Section 2.2 Step 2: write a fresh register- and entity-grounded mirror."""
    reg = DOMAIN_REGISTER_HINTS.get(domain, f"{domain} passage")
    lo = max(120, target_words - 25)
    hi = target_words + 25
    return (
        f"Write a standalone {reg} of approximately {target_words} words covering "
        f"the brief below. Match the authentic voice and register of a {reg} (e.g., use "
        "natural first-person detail for reviews or narrative prose for fiction), weave any "
        "listed entities, acronyms, or numbers in naturally, stay strictly between "
        f"{lo} and {hi} words, and output one continuous plain-prose paragraph.\n\n"
        f"Brief:\n{topic_brief}"
    )


def build_ai_assisted_prompt(human_text: str, edit_level: str = "moderate") -> str:
    """EditLens-style partial co-authoring: preserve core human spans while polishing ~50%."""
    if edit_level == "light":
        instruction = (
            "Lightly copy-edit and polish roughly 25-35% of the clauses in the human draft below "
            "for flow and clarity while leaving the remaining sentences largely intact."
        )
    else:
        instruction = (
            "Co-edit the human draft below: keep roughly half of the author's original sentences "
            "or phrasing intact, and rewrite or expand the other half smoothly for clarity and flow. "
            "Keep roughly the same total length and output only the revised plain prose."
        )
    return f"{instruction}\n\n<draft>\n{human_text}\n</draft>"


def build_humanizer_prompt(
    ai_text: str,
    style: str = "casual_editorial",
    target_words: int | None = None,
) -> str:
    """Build a style-varied humanizer/paraphrase prompt with strict length matching."""
    if style not in HUMANIZER_STYLES:
        raise ValueError(f"Unknown humanizer style {style!r}; expected one of {sorted(HUMANIZER_STYLES)}")
    n_words = target_words if target_words is not None else len(ai_text.split())
    lo = max(120, n_words - 30)
    hi = n_words + 30
    return (
        f"{HUMANIZER_STYLES[style]} Keep the output between {lo} and {hi} words "
        f"(aim for ~{n_words} words) as a single continuous plain-prose paragraph.\n\n"
        f"<passage>\n{ai_text}\n</passage>"
    )


def resolve_cli_executable(name: str) -> str:
    """Resolve CLI executable path cleanly on Windows/Linux (preferring .cmd/.exe over .ps1)."""
    if name == "pi":
        resolved = shutil.which("pi.cmd") or shutil.which("pi.exe") or shutil.which("pi")
    else:
        resolved = shutil.which(name)
    if not resolved:
        raise FileNotFoundError(f"CLI executable {name!r} was not found on PATH.")
    return resolved


def build_claude_command(
    prompt: str | None = None,
    *,
    model: str = "sonnet",
    system_prompt: str = PLAIN_PROSE_SYSTEM_PROMPT,
    executable: str = "claude",
) -> list[str]:
    """Construct argv for non-interactive `claude -p` plain-prose generation."""
    cmd = [
        executable,
        "-p",
        "--model",
        model,
        "--system-prompt",
        system_prompt,
        "--tools",
        "",
        "--no-session-persistence",
        "--output-format",
        "text",
    ]
    if prompt is not None:
        cmd.append(prompt)
    return cmd


def build_pi_command(
    prompt: str | None = None,
    *,
    model: str = "openai/gpt-5",
    provider: str | None = None,
    system_prompt: str = PLAIN_PROSE_SYSTEM_PROMPT,
    executable: str = "pi",
) -> list[str]:
    """Construct argv for non-interactive `pi -p` plain-prose generation."""
    cmd = [
        executable,
        "-p",
        "--model",
        model,
        "--system-prompt",
        system_prompt,
        "--no-tools",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-session",
        "--thinking",
        "off",
        "--mode",
        "text",
    ]
    if provider:
        cmd.extend(["--provider", provider])
    if prompt is not None:
        cmd.extend(["--", prompt])
    return cmd


def run_cli_prompt(
    backend: str,
    prompt: str,
    *,
    model: str,
    provider: str | None = None,
    system_prompt: str = PLAIN_PROSE_SYSTEM_PROMPT,
    timeout_s: int = 120,
) -> str:
    """Execute `claude -p` or `pi -p` passing prompt safely via stdin."""
    exe = resolve_cli_executable(backend)
    # Collapse internal newlines in system_prompt for Windows .cmd argument safety
    safe_sys = " ".join(system_prompt.splitlines()).strip()
    if backend == "claude":
        cmd = build_claude_command(None, model=model, system_prompt=safe_sys, executable=exe)
    elif backend == "pi":
        cmd = build_pi_command(None, model=model, provider=provider, system_prompt=safe_sys, executable=exe)
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'claude' or 'pi'.")

    proc = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{backend} CLI failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc.stdout.strip()


def load_completed_keys(jsonl_path: str | Path) -> set[tuple[str, str, str]]:
    """Load `(source_id, model_family, attack)` keys already written to JSONL."""
    path = Path(jsonl_path)
    keys: set[tuple[str, str, str]] = set()
    if not path.exists():
        return keys
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            keys.add((str(row["source_id"]), str(row["model_family"]), str(row["attack"])))
    return keys


def append_record_jsonl(record: InterpExample | Mapping[str, Any], jsonl_path: str | Path) -> None:
    """Append a single record to JSONL and flush immediately."""
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(record) if isinstance(record, InterpExample) else dict(record)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()
