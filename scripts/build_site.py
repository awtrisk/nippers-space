"""Build `docs/index.html` cleanly from `essay.md` while preserving all interactive stages.

Supports single build, `--watch` auto-rebuild on save, and `--serve [--port 8765]`
to watch `essay.md` and serve `docs/` locally in one command.
"""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
import html
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ESSAY = REPO_ROOT / "essay.md"
DEFAULT_OUT = REPO_ROOT / "docs" / "index.html"

DEFAULT_META: dict[str, str] = {
    "title": "Seeing Causally in Nippers Space",
    "description": "Comparing an open-weight 35B MoE AI detector against Seeing in Pangram Space, from shared horseshoe geometry to causal interventions.",
    "hero_title": "Seeing Causally in Nippers Space",
    "hero_subtitle": "An open-weight parallel to Seeing in Pangram Space, tested with confound controls and native FP8 causal interventions on Qwen3.6-35B-A3B.",
    "hero_repo_url": "https://github.com/awtrisk/nippers-space",
    "site_url": "https://awtrisk.github.io/nippers-space/",
    "hero_cta": "Explore full embedding space",
    "fig1_caption": "Fig. 1. 540 stratified documents tracked across Nippers layers 0 through 39 using Procrustes-aligned PCA. Use the slider or color toggle to watch the Human-Assisted-Generated horseshoe emerge.",
    "strip_heading": "Watching representations fold across five checkpoints",
    "strip_subtitle": "Nippers splits into a 20-layer encoder (L0 to L19) and a 64x chunk-compressed decoder (L20 to L39). Watch how structure rearranges across that boundary.",
    "footer_left": "Seeing Causally in Nippers Space · Independent Mechanistic Interpretability Study",
    "footer_right": "Inspired by [Seeing in Pangram Space](https://www.pangram.com/pangram-space) · [matthewagi/AI-Detector-35BA3B](https://huggingface.co/matthewagi/AI-Detector-35BA3B)",
}


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract optional YAML-style `key: value` frontmatter block from `essay.md`."""
    meta = dict(DEFAULT_META)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        return meta, normalized

    end_idx = normalized.find("\n---\n", 4)
    if end_idx == -1:
        return meta, normalized

    header_block = normalized[4:end_idx]
    body = normalized[end_idx + 5 :]
    for raw_line in header_block.split("\n"):
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, body


def render_inline_md(raw_text: str) -> str:
    """Safely escape HTML entities, then render inline code, bold, italic, and links."""
    code_tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_tokens)
        code_tokens.append(f"<code>{html.escape(m.group(1), quote=False)}</code>")
        return f"\x00CODE{idx}\x00"

    temp = re.sub(r"`([^`]+)`", _stash_code, raw_text)

    link_tokens: list[str] = []

    def _stash_link(m: re.Match[str]) -> str:
        label_html = _format_emph(html.escape(m.group(1), quote=False))
        url = html.escape(m.group(2).strip(), quote=True)
        idx = len(link_tokens)
        ext = ' target="_blank" rel="noopener"' if url.startswith(("http://", "https://")) else ""
        link_tokens.append(f'<a href="{url}"{ext}>{label_html}</a>')
        return f"\x00LINK{idx}\x00"

    temp = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _stash_link, temp)
    escaped = html.escape(temp, quote=False)
    formatted = _format_emph(escaped)

    for idx, val in enumerate(link_tokens):
        formatted = formatted.replace(f"\x00LINK{idx}\x00", val)
    for idx, val in enumerate(code_tokens):
        formatted = formatted.replace(f"\x00CODE{idx}\x00", val)
    return formatted


def _format_emph(text: str) -> str:
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    return text


def _render_figure(slot: str, caption: str | None, meta: dict[str, str]) -> str:
    cap_html = render_inline_md(caption) if caption else ""
    if slot == "fig2":
        cap_block = f'\n          <p class="figure-caption">{cap_html}</p>' if cap_html else ""
        return (
            '      <div class="figure-block">\n'
            '        <div class="figure-panel">\n'
            '          <div class="figure-toolbar">\n'
            '            <h3 class="figure-panel-title">Fig. 2. Leave-one-domain-out Human vs. Direct AI probe accuracy (N = 2,097)</h3>\n'
            '            <div class="segmented on-light" role="group" aria-label="Fig 2 metric">\n'
            '              <button type="button" class="seg-btn active" data-fig2-mode="all">Show All Controls</button>\n'
            '              <button type="button" class="seg-btn" data-fig2-mode="nippers_vs_base">Nippers vs. Pangram &amp; Base</button>\n'
            '            </div>\n'
            '          </div>\n'
            '          <svg class="chart-svg" id="fig2Svg" viewBox="0 0 880 310" role="img" aria-label="Layerwise Human vs Direct AI balanced accuracy chart"></svg>\n'
            '          <div class="chart-legend-row" id="fig2Legend"></div>'
            f"{cap_block}\n"
            '        </div>\n'
            '      </div>'
        )
    if slot == "fig3_dark_strip":
        cap_block = f'\n        <p class="figure-caption">{cap_html}</p>' if cap_html else ""
        return (
            '    <section class="dark-band" aria-label="Multi-layer representation strip">\n'
            '      <div class="dark-band-inner">\n'
            '        <div class="dark-band-header">\n'
            '          <div>\n'
            f'            <h2 class="section-heading">{render_inline_md(meta["strip_heading"])}</h2>\n'
            f'            <p class="dark-band-sub">{render_inline_md(meta["strip_subtitle"])}</p>\n'
            '          </div>\n'
            '          <div class="dark-controls">\n'
            '            <div class="segmented" role="group" aria-label="Strip projection">\n'
            '              <button type="button" class="seg-btn active" data-strip-proj="pca">PCA</button>\n'
            '              <button type="button" class="seg-btn" data-strip-proj="tsne">t-SNE</button>\n'
            '            </div>\n'
            '            <div class="segmented" role="group" aria-label="Strip color">\n'
            '              <button type="button" class="seg-btn active" data-strip-color="simplex">4-Way Simplex</button>\n'
            '              <button type="button" class="seg-btn" data-strip-color="binary">Human / AI</button>\n'
            '              <button type="button" class="seg-btn" data-strip-color="family">Model Family</button>\n'
            '            </div>\n'
            '          </div>\n'
            '        </div>\n'
            '        <div class="strip-grid" id="stripGrid"></div>'
            f"{cap_block}\n"
            '      </div>\n'
            '    </section>'
        )
    if slot == "fig_horseshoe_compare":
        cap_block = f'\n          <p class="figure-caption">{cap_html}</p>' if cap_html else ""
        return (
            '      <div class="figure-block">\n'
            '        <div class="figure-panel">\n'
            '          <div class="ref-compare-stack top-flush">\n'
            '            <div class="ref-img-frame">\n'
            '              <div class="card-toolbar">\n'
            '                <h3 class="subchart-label">Reference: Seeing in Pangram Space (Fig. 9, Layer 40)</h3>\n'
            '                <span class="ref-toolbar-hint">Click image to enlarge</span>\n'
            '              </div>\n'
            '              <button type="button" class="ref-img-zoom-wrap" data-lightbox-src="assets/pangram_fig9_horseshoe.png" data-lightbox-caption="Seeing in Pangram Space Fig. 9 (Layer 40): Human, AI, and Humanized across PCA, t-SNE, and UMAP." aria-label="Enlarge Pangram Fig. 9 Layer 40 reference">\n'
            '                <img src="assets/pangram_fig9_horseshoe.png" alt="Pangram 3.3.2 Layer 40 PCA, t-SNE, and UMAP showing Human, AI, and Humanized horseshoe geometry" loading="lazy" />\n'
            '                <span class="zoom-badge">Click to enlarge</span>\n'
            '              </button>\n'
            '              <p class="ref-source-note">Source: Seeing in Pangram Space, Pangram Labs (June 2026).</p>\n'
            '            </div>\n'
            '            <div class="ref-img-frame">\n'
            '              <div class="card-toolbar">\n'
            '                <h3 class="subchart-label" id="horseshoeTitle">Ours: Nippers Layer 39 PCA (4-Way Simplex, N = 540)</h3>\n'
            '                <div class="card-toolbar-controls">\n'
            '                  <div class="segmented on-light" role="group" aria-label="Horseshoe layer">\n'
            '                    <button type="button" class="seg-btn" data-horseshoe-layer="18">L18</button>\n'
            '                    <button type="button" class="seg-btn active" data-horseshoe-layer="39">L39</button>\n'
            '                  </div>\n'
            '                  <div class="segmented on-light" role="group" aria-label="Horseshoe projection">\n'
            '                    <button type="button" class="seg-btn active" data-horseshoe-proj="pca">PCA</button>\n'
            '                    <button type="button" class="seg-btn" data-horseshoe-proj="tsne">t-SNE</button>\n'
            '                  </div>\n'
            '                  <div class="zoom-btn-group">\n'
            '                    <button type="button" class="icon-btn" id="horseshoeZoomIn" aria-label="Zoom in horseshoe plot">+</button>\n'
            '                    <button type="button" class="icon-btn" id="horseshoeZoomOut" aria-label="Zoom out horseshoe plot">-</button>\n'
            '                    <button type="button" class="icon-btn" id="horseshoeZoomReset">Reset</button>\n'
            '                    <button type="button" class="btn-expand" id="horseshoeExpand">Expand</button>\n'
            '                  </div>\n'
            '                </div>\n'
            '              </div>\n'
            '              <div class="ref-canvas-wrap">\n'
            '                <canvas class="ref-compare-canvas" id="nippersL39HorseshoeCanvas" aria-label="Nippers simplex geometry across layers"></canvas>\n'
            '              </div>\n'
            '              <div class="chart-legend-row interactive-legend" id="nippersL39HorseshoeLegend"></div>\n'
            '              <p class="ref-interaction-hint">Hover any dot for document details. Click a legend chip to isolate a class. Drag to pan when zoomed.</p>\n'
            '            </div>\n'
            '          </div>'
            f"{cap_block}\n"
            '        </div>\n'
            '      </div>'
        )
    if slot == "fig4":
        cap_block = f'\n          <p class="figure-caption">{cap_html}</p>' if cap_html else ""
        return (
            '      <div class="figure-block">\n'
            '        <div class="figure-panel">\n'
            '          <div class="two-col-charts">\n'
            '            <div class="subchart-card">\n'
            '              <h3 class="subchart-label">Fig. 4A. Model-Family Probe: Nippers vs. Pangram 3.2 &amp; 3.3.2</h3>\n'
            '              <svg class="chart-svg" id="fig4aSvg" viewBox="0 0 430 270" role="img" aria-label="Model family linear probe across layers compared against Pangram"></svg>\n'
            '              <div class="chart-legend-row" id="fig4aLegend"></div>\n'
            '            </div>\n'
            '            <div class="subchart-card">\n'
            '              <h3 class="subchart-label">Fig. 4B. Qwen3.6 vs. Qwen4-Max "Self-Recognition" Control</h3>\n'
            '              <svg class="chart-svg" id="fig4bSvg" viewBox="0 0 430 270" role="img" aria-label="Qwen3.6 vs Qwen4-Max perplexity residualization control"></svg>\n'
            '              <div class="chart-legend-row" id="fig4bLegend"></div>\n'
            '            </div>\n'
            '          </div>\n'
            '          <div class="ref-compare-stack">\n'
            '            <div class="ref-img-frame">\n'
            '              <div class="card-toolbar">\n'
            '                <h3 class="subchart-label">Reference: Pangram 3.1, 3.2, and 3.3.2 Model Clusters (Fig. 6, Layer 40 t-SNE)</h3>\n'
            '                <span class="ref-toolbar-hint">Click image to enlarge</span>\n'
            '              </div>\n'
            '              <button type="button" class="ref-img-zoom-wrap" data-lightbox-src="assets/pangram_fig6_models_l40.png" data-lightbox-caption="Seeing in Pangram Space Fig. 6 (Layer 40 t-SNE): Pangram 3.1, 3.2, and 3.3.2 provider islands." aria-label="Enlarge Pangram Fig. 6 Layer 40 model clusters reference">\n'
            '                <img src="assets/pangram_fig6_models_l40.png" alt="Pangram 3.1, 3.2, and 3.3.2 Layer 40 t-SNE comparing model-family cluster separation" loading="lazy" />\n'
            '                <span class="zoom-badge">Click to enlarge</span>\n'
            '              </button>\n'
            '              <p class="ref-source-note">Source: Seeing in Pangram Space, Pangram Labs (June 2026). Note how Pangram 3.2 mixes families while 3.3.2 keeps sharp provider islands.</p>\n'
            '            </div>\n'
            '            <div class="ref-img-frame">\n'
            '              <div class="card-toolbar">\n'
            '                <h3 class="subchart-label" id="familyTitle">Ours: Nippers Layer 39 Model-Family t-SNE (8 AI Families + Human)</h3>\n'
            '                <div class="card-toolbar-controls">\n'
            '                  <div class="segmented on-light" role="group" aria-label="Model-family layer">\n'
            '                    <button type="button" class="seg-btn" data-family-layer="18">L18 Peak (69.2%)</button>\n'
            '                    <button type="button" class="seg-btn" data-family-layer="20">L20 Post-64x</button>\n'
            '                    <button type="button" class="seg-btn active" data-family-layer="39">L39 Final (47.5%)</button>\n'
            '                  </div>\n'
            '                  <div class="segmented on-light" role="group" aria-label="Model-family projection">\n'
            '                    <button type="button" class="seg-btn active" data-family-proj="tsne">t-SNE</button>\n'
            '                    <button type="button" class="seg-btn" data-family-proj="pca">PCA</button>\n'
            '                  </div>\n'
            '                  <div class="zoom-btn-group">\n'
            '                    <button type="button" class="icon-btn" id="familyZoomIn" aria-label="Zoom in model family plot">+</button>\n'
            '                    <button type="button" class="icon-btn" id="familyZoomOut" aria-label="Zoom out model family plot">-</button>\n'
            '                    <button type="button" class="icon-btn" id="familyZoomReset">Reset</button>\n'
            '                    <button type="button" class="btn-expand" id="familyExpand">Expand</button>\n'
            '                  </div>\n'
            '                </div>\n'
            '              </div>\n'
            '              <div class="ref-canvas-wrap family-tall">\n'
            '                <canvas class="ref-compare-canvas" id="nippersL39FamilyCanvas" aria-label="Nippers embedding colored by AI model family"></canvas>\n'
            '              </div>\n'
            '              <div class="chart-legend-row interactive-legend" id="nippersL39FamilyLegend"></div>\n'
            '              <p class="ref-interaction-hint">Hover any dot to see exact model family, domain, and verdict scores. Click any family chip to isolate it, or toggle L18 vs. L39 to watch provider clusters collapse across L20.</p>\n'
            '            </div>\n'
            '          </div>'
            f"{cap_block}\n"
            '        </div>\n'
            '      </div>'
        )
    if slot == "fig5":
        cap_block = f'\n          <p class="figure-caption">{cap_html}</p>' if cap_html else ""
        return (
            '      <div class="figure-block">\n'
            '        <div class="figure-panel">\n'
            '          <div class="arch-diagram">\n'
            '            <div class="arch-stage">\n'
            '              <div>\n'
            '                <h3 class="arch-stage-title">Encoder (L0 to L19) + Repeat2</h3>\n'
            '                <p>Runs two copies back-to-back so the first 64 tokens can attend to full context instead of guessing cold.</p>\n'
            '              </div>\n'
            '              <div class="arch-metric">Family peak: 69.2% at L18</div>\n'
            '            </div>\n'
            '            <div class="arch-stage highlight">\n'
            '              <div>\n'
            '                <h3 class="arch-stage-title">Token-Only Branch</h3>\n'
            '                <p>Reads L19 token states directly before compression, carrying almost all Human vs. AI detection on its own.</p>\n'
            '              </div>\n'
            '              <div class="arch-metric">Binary AUROC: 0.9962</div>\n'
            '            </div>\n'
            '            <div class="arch-stage">\n'
            '              <div>\n'
            '                <h3 class="arch-stage-title">64x Context Decoder (L20 to L39)</h3>\n'
            '                <p>Cross-attends every 4 layers to separate AI-Assisted prose and keep informal human reviews safe.</p>\n'
            '              </div>\n'
            '              <div class="arch-metric">Context AUROC: 0.9820</div>\n'
            '            </div>\n'
            '          </div>\n'
            '          <div class="two-col-charts">\n'
            '            <div class="subchart-card">\n'
            '              <h3 class="subchart-label">Fig. 5A. TokenHead Branch Ablations (Group Probabilities)</h3>\n'
            '              <svg class="chart-svg" id="fig5aSvg" viewBox="0 0 430 250" role="img" aria-label="TokenHead branch ablation comparison"></svg>\n'
            '              <div class="chart-legend-row" id="fig5aLegend"></div>\n'
            '            </div>\n'
            '            <div class="subchart-card">\n'
            '              <h3 class="subchart-label">Fig. 5B. Edit Stability Across Benign Edits and Prefix Lengths</h3>\n'
            '              <svg class="chart-svg" id="fig5bSvg" viewBox="0 0 430 250" role="img" aria-label="Edit stability 3-way vs binary flip rates"></svg>\n'
            '              <div class="chart-legend-row" id="fig5bLegend"></div>\n'
            '            </div>\n'
            '          </div>'
            f"{cap_block}\n"
            '        </div>\n'
            '      </div>'
        )
    if slot == "fig6":
        cap_default = cap_html or "Switch tabs to contrast Phase 3's decoder routing spike against Phase 4's causal knockouts."
        return (
            '      <div class="figure-block">\n'
            '        <div class="figure-panel">\n'
            '          <div class="figure-toolbar">\n'
            '            <h3 class="figure-panel-title" id="fig6Title">Fig. 6. Observational routing JSD vs. causal LoRA and MoE knockouts</h3>\n'
            '            <div class="segmented on-light" role="group" aria-label="Causal view switcher">\n'
            '              <button type="button" class="seg-btn active" data-fig6-tab="lora">LoRA Band Ablations</button>\n'
            '              <button type="button" class="seg-btn" data-fig6-tab="experts">MoE Expert Knockouts</button>\n'
            '              <button type="button" class="seg-btn" data-fig6-tab="mirage">Routing Divergence</button>\n'
            '            </div>\n'
            '          </div>\n'
            '          <svg class="chart-svg" id="fig6Svg" viewBox="0 0 880 320" role="img" aria-label="LoRA band ablations, MoE knockouts, and routing JSD chart"></svg>\n'
            '          <div class="chart-legend-row" id="fig6Legend"></div>\n'
            f'          <p class="figure-caption" id="fig6Caption">{cap_default}</p>\n'
            '        </div>\n'
            '      </div>'
        )
    if slot == "fig7_steering":
        cap_extra = f'\n          <p class="figure-caption">{cap_html}</p>' if cap_html else ""
        return (
            '      <div class="figure-block">\n'
            '        <div class="figure-panel">\n'
            '          <div class="figure-toolbar">\n'
            '            <h3 class="figure-panel-title">Fig. 7. Interactive Layer-18 Causal Steering Workbench</h3>\n'
            '            <div class="segmented on-light" role="group" aria-label="L18 steering preset" id="steerControls"></div>\n'
            '          </div>\n'
            '          <div class="workbench-grid" id="steerWorkbench"></div>\n'
            '          <p class="workbench-note" id="steerNote"></p>'
            f"{cap_extra}\n"
            '        </div>\n'
            '      </div>'
        )
    if slot == "fig8":
        cap_block = f'\n          <p class="figure-caption">{cap_html}</p>' if cap_html else ""
        return (
            '      <div class="figure-block">\n'
            '        <div class="figure-panel">\n'
            '          <div class="ref-img-frame" style="margin-bottom: 1.25rem;">\n'
            '            <div class="card-toolbar">\n'
            '              <h3 class="subchart-label">Reference: Pangram 3.3.2 Mean P(AI) Gap on Humanizers (Fig. 8)</h3>\n'
            '              <span class="ref-toolbar-hint">Click image to enlarge</span>\n'
            '            </div>\n'
            '            <button type="button" class="ref-img-zoom-wrap" data-lightbox-src="assets/pangram_fig8_humanizer_gap.png" data-lightbox-caption="Seeing in Pangram Space Fig. 8: Mean P(AI) across layers for direct AI vs. humanized text on Pangram 3.3.2." aria-label="Enlarge Pangram Fig. 8 humanizer gap reference">\n'
            '              <img src="assets/pangram_fig8_humanizer_gap.png" alt="Seeing in Pangram Space Figure 8 showing Mean P(AI) across layers for direct AI vs humanized text" loading="lazy" style="max-height: 440px; object-fit: contain; width: 100%;" />\n'
            '              <span class="zoom-badge">Click to enlarge</span>\n'
            '            </button>\n'
            '            <p class="ref-source-note">Source: Seeing in Pangram Space, Pangram Labs (June 2026). Pangram 3.3.2 probes keep ~55% to 68% P(AI) internally on humanized text.</p>\n'
            '          </div>\n'
            '          <div class="two-col-charts">\n'
            '            <div class="subchart-card">\n'
            '              <h3 class="subchart-label">Fig. 8A. Verdicts Under Clean Paraphrase, Typos, &amp; External Humanizers</h3>\n'
            '              <svg class="chart-svg" id="fig8aSvg" viewBox="0 0 430 278" role="img" aria-label="Humanizer and pure typo counterfactual verdict comparison"></svg>\n'
            '              <div class="chart-legend-row" id="fig8aLegend"></div>\n'
            '            </div>\n'
            '            <div class="subchart-card">\n'
            '              <h3 class="subchart-label">Fig. 8B. MoE Routing Response to Typos vs. True Rewriting</h3>\n'
            '              <svg class="chart-svg" id="fig8bSvg" viewBox="0 0 430 278" role="img" aria-label="MoE routing under pure typos vs external humanizers"></svg>\n'
            '              <div class="chart-legend-row" id="fig8bLegend"></div>\n'
            '            </div>\n'
            '          </div>'
            f"{cap_block}\n"
            '        </div>\n'
            '      </div>'
        )
    raise ValueError(f"Unknown figure placeholder {{{{{slot}}}}}")


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def render_markdown_sections(body: str, meta: dict[str, str]) -> str:
    """Compile Markdown body into editorial `<section>` blocks with preserved interactive figures."""
    lines = body.split("\n")
    out: list[str] = []
    in_section = False
    in_prose = False
    in_list = False
    in_details = False
    para_buf: list[str] = []
    auto_idx = 0
    sec_num = 0

    def _flush_para() -> None:
        if para_buf:
            joined = " ".join(para_buf)
            out.append(f"        <p>{render_inline_md(joined)}</p>")
            para_buf.clear()

    def _flush_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("        </ul>")
            in_list = False

    def _ensure_section() -> None:
        nonlocal in_section, auto_idx
        if not in_section:
            auto_idx += 1
            out.append(f'    <section class="essay-section" id="sec-{auto_idx}">')
            in_section = True

    def _ensure_prose() -> None:
        nonlocal in_prose
        _ensure_section()
        if not in_prose:
            out.append('      <div class="prose-col">')
            in_prose = True

    def _close_prose() -> None:
        nonlocal in_prose
        _flush_para()
        _flush_list()
        if in_prose:
            out.append("      </div>")
            in_prose = False

    def _close_section() -> None:
        nonlocal in_section
        _close_prose()
        if in_section:
            out.append("    </section>")
            in_section = False

    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            _flush_para()
            _flush_list()
            i += 1
            continue

        # Collapsible details block
        m_det = re.match(r"^\{\{details:\s*(.+?)\s*\}\}$", stripped)
        if m_det:
            _flush_para()
            _flush_list()
            _ensure_prose()
            out.append('        <details class="notes-disclosure">')
            out.append(f"          <summary>{render_inline_md(m_det.group(1))}</summary>")
            out.append('          <div class="notes-body">')
            in_details = True
            i += 1
            continue

        if stripped == "{{/details}}":
            _flush_para()
            _flush_list()
            if in_details:
                out.append("          </div>")
                out.append("        </details>")
                in_details = False
            i += 1
            continue

        # Section heading: ## Title {#custom-id}
        if stripped.startswith("## "):
            _close_section()
            head_txt = stripped[3:].strip()
            sec_id = None
            m_id = re.match(r"^(.+?)\s*\{#([A-Za-z0-9_-]+)\}\s*$", head_txt)
            if m_id:
                head_txt = m_id.group(1).strip()
                sec_id = m_id.group(2).strip()
            else:
                sec_id = _slugify(head_txt)
            out.append(f'    <section class="essay-section" id="{html.escape(sec_id, quote=True)}">')
            in_section = True
            _ensure_prose()
            sec_num += 1
            out.append(f'        <span class="section-num">{sec_num:02d}</span>')
            out.append(f'        <h2 class="section-heading">{render_inline_md(head_txt)}</h2>')
            i += 1
            continue

        # Subheading: ### Title
        if stripped.startswith("### "):
            _flush_para()
            _flush_list()
            _ensure_prose()
            out.append(f'        <h3 class="sub-heading">{render_inline_md(stripped[4:].strip())}</h3>')
            i += 1
            continue

        # Interactive figure placeholder: {{fig2}} ... {{fig8}}
        m_fig = re.match(r"^\{\{([a-z0-9_]+)\}\}$", stripped)
        if m_fig:
            slot = m_fig.group(1)
            caption: str | None = None
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                m_cap = re.match(r"^>\s*Caption:\s*(.+)$", nxt, flags=re.IGNORECASE)
                if m_cap:
                    caption = m_cap.group(1).strip()
                    i += 1
            if slot == "fig3_dark_strip":
                _close_section()
                out.append(_render_figure(slot, caption, meta))
            else:
                _close_prose()
                _ensure_section()
                out.append(_render_figure(slot, caption, meta))
            i += 1
            continue

        # Bullet list
        if stripped.startswith("- "):
            _flush_para()
            _ensure_prose()
            if not in_list:
                out.append("        <ul>")
                in_list = True
            out.append(f"          <li>{render_inline_md(stripped[2:].strip())}</li>")
            i += 1
            continue

        # Normal paragraph line
        _flush_list()
        _ensure_prose()
        para_buf.append(stripped)
        i += 1

    if in_details:
        _flush_para()
        _flush_list()
        out.append("          </div>")
        out.append("        </details>")
    _close_section()
    return "\n".join(out)


def _asset_href(filename: str, asset_dir: Path | None = None) -> str:
    target = (asset_dir or (REPO_ROOT / "docs")) / filename
    if not target.exists():
        return filename
    digest = hashlib.sha256(target.read_bytes()).hexdigest()[:8]
    return f"{filename}?v={digest}"


def build_html_from_markdown(markdown_text: str, asset_dir: Path | None = None) -> str:
    """Render full `docs/index.html` document from `essay.md` text."""
    meta, body = parse_frontmatter(markdown_text)
    sections_html = render_markdown_sections(body, meta)
    css_href = _asset_href("styles.css", asset_dir)
    js_href = _asset_href("app.js", asset_dir)
    repo_url = meta.get("hero_repo_url", "").strip()
    repo_link_html = (
        f'\n        <p class="hero-repo-link"><a href="{html.escape(repo_url, quote=True)}" target="_blank" rel="noopener">{html.escape(repo_url)}</a></p>'
        if repo_url
        else ""
    )

    site_url = meta.get("site_url", DEFAULT_META["site_url"]).strip().rstrip("/") + "/"
    og_img = f"{site_url}assets/og_card.png"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(meta["title"])}</title>
  <meta name="description" content="{html.escape(meta["description"], quote=True)}" />
  <meta property="og:type" content="article" />
  <meta property="og:title" content="{html.escape(meta["title"], quote=True)}" />
  <meta property="og:description" content="{html.escape(meta["description"], quote=True)}" />
  <meta property="og:url" content="{html.escape(site_url, quote=True)}" />
  <meta property="og:image" content="{html.escape(og_img, quote=True)}" />
  <meta property="og:image:width" content="1200" />
  <meta property="og:image:height" content="630" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:title" content="{html.escape(meta["title"], quote=True)}" />
  <meta name="twitter:description" content="{html.escape(meta["description"], quote=True)}" />
  <meta name="twitter:image" content="{html.escape(og_img, quote=True)}" />
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap" rel="stylesheet" />
  <link rel="stylesheet" href="{css_href}" />
</head>
<body>
  <header class="site-header" id="siteHeader">
    <div class="header-inner">
      <a href="#top" class="brand-wordmark">
        <svg class="brand-mark" viewBox="0 0 28 28" aria-hidden="true">
          <path d="M5 17C6 9 12 6 14 14C16 22 22 19 23 11" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" />
          <circle cx="5.5" cy="17" r="3" fill="#e06352" />
          <circle cx="22.5" cy="11" r="3" fill="#60a5fa" />
        </svg>
        <span>Nippers Space</span>
      </a>
      <nav class="header-nav" aria-label="Sections">
        <a href="#setup">Data &amp; Setup</a>
        <a href="#parallels">Parallels</a>
        <a href="#differences">Differences</a>
        <a href="#causal-twist">Causal Twist</a>
        <a href="#humanizers">Humanizers</a>
        <a href="#takeaways">Limits</a>
      </nav>
      <button type="button" class="header-explore-trigger" id="openExplorerTop">Open Explorer</button>
    </div>
  </header>

  <main id="top">
    <!-- Hero Banner bleeding to y = 0 -->
    <section class="hero-band">
      <div class="hero-inner">
        <h1 class="hero-title">{render_inline_md(meta["hero_title"])}</h1>
        <p class="hero-subtitle">{render_inline_md(meta["hero_subtitle"])}</p>{repo_link_html}
        <button type="button" class="btn-primary" id="openExplorerHero">
          <span>{render_inline_md(meta["hero_cta"])}</span>
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <path d="M2 6V2H6M10 2H14V6M14 10V14H10M6 14H2V10" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" />
          </svg>
        </button>

        <div class="hero-stage" id="heroStage">
          <div class="stage-bar">
            <div class="stage-controls-left">
              <button type="button" class="play-btn" id="heroPlayBtn" aria-label="Play or pause layer animation">
                <svg id="heroPlayIcon" width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true">
                  <rect x="2.5" y="2" width="3" height="10" rx="0.8" />
                  <rect x="8.5" y="2" width="3" height="10" rx="0.8" />
                </svg>
              </button>
              <span class="layer-readout" id="heroLayerLabel">Layer 39</span>
              <input type="range" class="layer-slider" id="heroLayerSlider" min="0" max="11" step="0.02" value="11" aria-label="Transformer layer slider" />
            </div>
            <div class="segmented" role="group" aria-label="Color mode">
              <button type="button" class="seg-btn active" data-hero-color="binary">Human / AI</button>
              <button type="button" class="seg-btn" data-hero-color="simplex">4-Way Simplex</button>
              <button type="button" class="seg-btn" data-hero-color="family">Model Family</button>
            </div>
          </div>
          <div class="scatter-wrap">
            <canvas class="scatter-canvas" id="heroCanvas" aria-label="Interactive document embedding scatter plot across layers"></canvas>
          </div>
          <div class="stage-legend">
            <div class="legend-items" id="heroLegend"></div>
            <span>Hover any point to inspect domain, verdict probabilities, and base perplexity.</span>
          </div>
        </div>
        <p class="hero-fig-caption">{render_inline_md(meta["fig1_caption"])}</p>
      </div>
    </section>

{sections_html}
  </main>

  <footer class="site-footer">
    <div class="footer-inner">
      <span>{render_inline_md(meta["footer_left"])}</span>
      <span>{render_inline_md(meta["footer_right"])}</span>
    </div>
  </footer>

  <!-- Hover Tooltip -->
  <div class="scatter-tooltip" id="scatterTooltip" role="status" aria-live="polite"></div>

  <!-- Fullscreen Embedding Explorer Modal -->
  <div class="modal-overlay" id="explorerModal" aria-hidden="true" role="dialog" aria-label="Interactive Embedding Space Explorer">
    <div class="modal-bar">
      <div class="modal-controls">
        <div class="segmented" role="group" aria-label="Modal projection">
          <button type="button" class="seg-btn active" data-modal-proj="pca">PCA (Aligned L0-L39)</button>
          <button type="button" class="seg-btn" data-modal-proj="tsne">t-SNE (Key Layers)</button>
        </div>
        <div class="segmented" role="group" aria-label="Modal color">
          <button type="button" class="seg-btn active" data-modal-color="binary">Human / AI</button>
          <button type="button" class="seg-btn" data-modal-color="simplex">4-Way Simplex</button>
          <button type="button" class="seg-btn" data-modal-color="family">Model Family</button>
        </div>
        <button type="button" class="play-btn" id="modalPlayBtn" aria-label="Play or pause modal animation">
          <svg width="14" height="14" viewBox="0 0 14 14" fill="currentColor" aria-hidden="true">
            <polygon points="3,2 12,7 3,12" />
          </svg>
        </button>
        <span class="layer-readout" id="modalLayerLabel">Layer 39</span>
        <input type="range" class="layer-slider" id="modalLayerSlider" min="0" max="11" step="0.02" value="11" style="max-width: 180px;" aria-label="Modal layer slider" />
        <div class="zoom-btn-group">
          <button type="button" class="icon-btn" id="modalZoomIn" aria-label="Zoom in explorer">+</button>
          <button type="button" class="icon-btn" id="modalZoomOut" aria-label="Zoom out explorer">-</button>
          <button type="button" class="icon-btn" id="modalZoomReset">Reset</button>
        </div>
      </div>
      <button type="button" class="modal-close" id="closeExplorerModal">Close (Esc)</button>
    </div>
    <div class="modal-canvas-wrap">
      <canvas class="scatter-canvas" id="modalCanvas"></canvas>
    </div>
    <div class="stage-legend">
      <div class="legend-items" id="modalLegend"></div>
      <span id="modalStatusHint">540 stratified documents from frontier_suite_v2.jsonl</span>
    </div>
  </div>

  <!-- Reference Figure Lightbox -->
  <div class="lightbox-overlay" id="imgLightbox" aria-hidden="true" role="dialog" aria-label="Zoomed reference figure">
    <div class="lightbox-card">
      <div class="lightbox-top">
        <p class="lightbox-caption" id="lightboxCaption"></p>
        <button type="button" class="lightbox-close" id="closeImgLightbox">Close (Esc)</button>
      </div>
      <img class="lightbox-img" id="lightboxImg" src="" alt="Enlarged Pangram Space reference figure" />
    </div>
  </div>

  <script src="{js_href}" defer></script>
</body>
</html>
"""


def build_once(input_path: Path = DEFAULT_ESSAY, output_path: Path = DEFAULT_OUT) -> Path:
    text = input_path.read_text(encoding="utf-8")
    rendered = build_html_from_markdown(text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    print(f"[build_site] Built {output_path} from {input_path} ({len(rendered.splitlines())} lines)", flush=True)
    return output_path


def _watch_loop(input_path: Path, output_path: Path, stop_evt: threading.Event | None = None) -> None:
    last_mtime = input_path.stat().st_mtime_ns
    while stop_evt is None or not stop_evt.is_set():
        time.sleep(0.4)
        if not input_path.exists():
            continue
        cur_mtime = input_path.stat().st_mtime_ns
        if cur_mtime != last_mtime:
            last_mtime = cur_mtime
            try:
                build_once(input_path, output_path)
            except Exception as exc:
                print(f"[build_site] Rebuild failed: {exc}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile essay.md into docs/index.html.")
    parser.add_argument("--input", type=Path, default=DEFAULT_ESSAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--watch", action="store_true", help="Watch essay.md and rebuild automatically on save")
    parser.add_argument("--serve", action="store_true", help="Serve docs/ locally while watching essay.md")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    build_once(args.input, args.output)

    if args.serve:
        stop_evt = threading.Event()
        watcher = threading.Thread(target=_watch_loop, args=(args.input, args.output, stop_evt), daemon=True)
        watcher.start()
        handler = partial(SimpleHTTPRequestHandler, directory=str(args.output.parent))
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
        print(f"[build_site] Serving http://localhost:{args.port}/ while watching {args.input.name} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            stop_evt.set()
            server.shutdown()
    elif args.watch:
        print(f"[build_site] Watching {args.input.name} (Ctrl+C to stop)...", flush=True)
        try:
            _watch_loop(args.input, args.output)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
