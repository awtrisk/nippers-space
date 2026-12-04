"""Unit tests for the Markdown-to-HTML compiler (`essay.md` -> `docs/index.html`)."""

from __future__ import annotations

from pathlib import Path
import unittest

from scripts.build_site import build_html_from_markdown, parse_frontmatter, render_inline_md


class BuildSiteTests(unittest.TestCase):
    def test_inline_markdown_escapes_html_and_formats(self) -> None:
        raw = "Check **bold** and *italic* with `a <= b & c > d` and [PASTA](https://arxiv.org/abs/2605.30526)."
        out = render_inline_md(raw)
        self.assertIn("<strong>bold</strong>", out)
        self.assertIn("<em>italic</em>", out)
        self.assertIn("<code>a &lt;= b &amp; c &gt; d</code>", out)
        self.assertIn('<a href="https://arxiv.org/abs/2605.30526" target="_blank" rel="noopener">PASTA</a>', out)

    def test_frontmatter_and_figure_caption_binding(self) -> None:
        md = (
            "---\n"
            "hero_title: Custom Hero Title\n"
            "---\n\n"
            "## My Section {#custom-sec}\n\n"
            "Intro with x <= 5%.\n\n"
            "{{fig2}}\n"
            "> Caption: Custom **Fig 2** caption.\n\n"
            "- **Item 1:** Detail here.\n"
        )
        meta, _ = parse_frontmatter(md)
        self.assertEqual(meta["hero_title"], "Custom Hero Title")
        html_doc = build_html_from_markdown(md)
        self.assertIn('<h1 class="hero-title">Custom Hero Title</h1>', html_doc)
        self.assertIn('<section class="essay-section" id="custom-sec">', html_doc)
        self.assertIn("Intro with x &lt;= 5%.", html_doc)
        self.assertIn('<p class="figure-caption">Custom <strong>Fig 2</strong> caption.</p>', html_doc)
        self.assertIn("<li><strong>Item 1:</strong> Detail here.</li>", html_doc)

    def test_essay_md_builds_all_required_dom_ids(self) -> None:
        essay_path = Path("essay.md")
        if not essay_path.exists():
            self.skipTest("essay.md not present")
        html_doc = build_html_from_markdown(essay_path.read_text(encoding="utf-8"))
        required_ids = [
            "siteHeader",
            "openExplorerTop",
            "openExplorerHero",
            "heroStage",
            "heroPlayBtn",
            "heroLayerSlider",
            "heroCanvas",
            "heroLegend",
            "setup",
            "parallels",
            "fig2Svg",
            "fig2Legend",
            "stripGrid",
            "nippersL39HorseshoeCanvas",
            "horseshoeExpand",
            "nippersL39FamilyCanvas",
            "familyExpand",
            "differences",
            "fig4aSvg",
            "fig4bSvg",
            "fig5aSvg",
            "fig5bSvg",
            "causal-twist",
            "fig6Svg",
            "fig6Caption",
            "steerControls",
            "steerWorkbench",
            "steerNote",
            "humanizers",
            "fig8aSvg",
            "fig8bSvg",
            "takeaways",
            "explorerModal",
            "modalCanvas",
            "imgLightbox",
            "scatterTooltip",
        ]
        for dom_id in required_ids:
            self.assertIn(f'id="{dom_id}"', html_doc, f"Missing required DOM id {dom_id!r}")
        self.assertEqual(html_doc.count("\u2014"), 0)
        for asset in (
            "docs/assets/pangram_fig9_horseshoe.png",
            "docs/assets/pangram_fig6_models_l40.png",
            "docs/assets/pangram_fig8_humanizer_gap.png",
        ):
            self.assertTrue(Path(asset).exists(), f"Missing asset {asset}")


if __name__ == "__main__":
    unittest.main()
