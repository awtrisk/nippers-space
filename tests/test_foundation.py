"""Unit tests for Phase 0 weight forensics, Phase 1 dataset/mirror/auditor, and notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
from safetensors.numpy import save_file

from src.dataset import (
    InterpExample,
    build_edit_stability_pairs,
    build_frontier_mirror_template,
    load_records_jsonl,
    normalize_prose,
    run_confound_audit,
    save_records_jsonl,
    select_complete_raid_groups,
    verbatim_ngram_overlap,
)
from src.mirror import (
    PLAIN_PROSE_SYSTEM_PROMPT,
    append_record_jsonl,
    build_ai_assisted_prompt,
    build_claude_command,
    build_humanizer_prompt,
    build_mirror_prompt,
    build_pi_command,
    build_topic_extraction_prompt,
    load_completed_keys,
)
from src.weights import (
    analyze_trainable_weights,
    gini_coefficient,
    lora_frobenius_and_singular_values,
    plot_weight_forensics,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_nippers_tensors(
    *,
    num_layers: int = 8,
    num_experts: int = 16,
    hidden: int = 64,
    intermediate: int = 32,
    expert_rank: int = 2,
    shared_rank: int = 16,
    head_dim: int = 16,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tensors: dict[str, np.ndarray] = {
        "attention_pool.score.weight": rng.normal(0.0, 0.05, size=(1, hidden)).astype(np.float32),
        "donor.input_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "donor.self_attn.q_proj.weight": rng.normal(0.0, 0.02, size=(head_dim * 4, hidden)).astype(np.float32),
        "donor.self_attn.k_proj.weight": rng.normal(0.0, 0.02, size=(head_dim * 2, hidden)).astype(np.float32),
        "donor.self_attn.v_proj.weight": rng.normal(0.0, 0.02, size=(head_dim * 2, hidden)).astype(np.float32),
        "donor.self_attn.o_proj.weight": rng.normal(0.0, 0.02, size=(hidden, head_dim * 4)).astype(np.float32),
        "donor.self_attn.q_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "donor.self_attn.k_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "head.token.weight": rng.normal(0.0, 0.05, size=(32, hidden)).astype(np.float32),
        "head.context.weight": rng.normal(0.0, 0.05, size=(32, hidden)).astype(np.float32),
        "head.norm.weight": np.ones((32,), dtype=np.float32),
        "head.norm.bias": np.zeros((32,), dtype=np.float32),
        "head.out.weight": np.array(
            [
                [1.0, 0.0] + [0.0] * 30,
                [0.0, 1.0] + [0.0] * 30,
                [-1.0, 0.0] + [0.0] * 30,
            ],
            dtype=np.float32,
        ),
        "head.out.bias": np.zeros((3,), dtype=np.float32),
    }
    for layer_idx in range(num_layers):
        prefix = f"backbone.layers.{layer_idx}.mlp"
        exp_scale = np.ones((num_experts, 1, 1), dtype=np.float32)
        exp_scale[0] = 4.0
        tensors[f"{prefix}.experts.down_lora.a"] = rng.normal(0.0, 0.02, size=(num_experts, expert_rank, intermediate)).astype(np.float32)
        tensors[f"{prefix}.experts.down_lora.b"] = (rng.normal(0.0, 0.02, size=(num_experts, hidden, expert_rank)) * exp_scale).astype(np.float32)
        tensors[f"{prefix}.experts.gate_up_lora.a"] = rng.normal(0.0, 0.02, size=(num_experts, expert_rank, hidden)).astype(np.float32)
        tensors[f"{prefix}.experts.gate_up_lora.b"] = (rng.normal(0.0, 0.02, size=(num_experts, 2 * intermediate, expert_rank)) * exp_scale).astype(np.float32)

        tensors[f"{prefix}.shared_expert.down_proj.a"] = rng.normal(0.0, 0.03, size=(shared_rank, intermediate)).astype(np.float32)
        tensors[f"{prefix}.shared_expert.down_proj.b"] = rng.normal(0.0, 0.03, size=(hidden, shared_rank)).astype(np.float32)
        tensors[f"{prefix}.shared_expert.gate_proj.a"] = rng.normal(0.0, 0.03, size=(shared_rank, hidden)).astype(np.float32)
        tensors[f"{prefix}.shared_expert.gate_proj.b"] = rng.normal(0.0, 0.03, size=(intermediate, shared_rank)).astype(np.float32)
        tensors[f"{prefix}.shared_expert.up_proj.a"] = rng.normal(0.0, 0.03, size=(shared_rank, hidden)).astype(np.float32)
        tensors[f"{prefix}.shared_expert.up_proj.b"] = rng.normal(0.0, 0.03, size=(intermediate, shared_rank)).astype(np.float32)
    return tensors


class WeightForensicsTests(unittest.TestCase):
    def test_qr_lora_svd_matches_dense_svd_batched_rank2(self) -> None:
        rng = np.random.default_rng(123)
        a = rng.normal(size=(16, 2, 64)).astype(np.float32)
        b = rng.normal(size=(16, 128, 2)).astype(np.float32)
        scale = 16.0

        frob, sv = lora_frobenius_and_singular_values(a, b, scale=scale)
        dense = scale * np.matmul(b.astype(np.float64), a.astype(np.float64))
        expected_sv = np.linalg.svd(dense, compute_uv=False)[:, :2]
        expected_frob = np.linalg.norm(dense, axis=(-2, -1))

        np.testing.assert_allclose(sv, expected_sv, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(frob, expected_frob, rtol=1e-4, atol=1e-5)

    def test_qr_lora_svd_matches_dense_svd_unbatched_rank16(self) -> None:
        rng = np.random.default_rng(456)
        a = rng.normal(size=(16, 64)).astype(np.float32)
        b = rng.normal(size=(128, 16)).astype(np.float32)
        scale = 2.0

        frob, sv = lora_frobenius_and_singular_values(a, b, scale=scale)
        dense = scale * (b.astype(np.float64) @ a.astype(np.float64))
        expected_sv = np.linalg.svd(dense, compute_uv=False)[:16]
        expected_frob = np.linalg.norm(dense)

        np.testing.assert_allclose(sv, expected_sv, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(frob, expected_frob, rtol=1e-4, atol=1e-5)

    def test_gini_bounds(self) -> None:
        self.assertAlmostEqual(gini_coefficient(np.ones(16)), 0.0, places=6)
        spike = np.zeros(100)
        spike[0] = 1.0
        self.assertGreater(gini_coefficient(spike), 0.95)

    def test_analyze_safetensors_and_plotting(self) -> None:
        tensors = _make_synthetic_nippers_tensors(num_layers=8, num_experts=16)
        cfg = {
            "encoder_layers": 4,
            "decoder_layers": 4,
            "experts_per_layer": 16,
            "expert_rank": 2,
            "shared_rank": 16,
            "lora_alpha": 32.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            st_path = tmp_dir / "trainable.safetensors"
            cfg_path = tmp_dir / "model-config.json"
            save_file(tensors, str(st_path))
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            res = analyze_trainable_weights(st_path, config=cfg_path)
            self.assertEqual(len(res["layer_df"]), 8)
            self.assertEqual(res["expert_norm_matrix"].shape, (8, 16))
            self.assertEqual(res["top_global_experts"][0], 0)
            cos_mat = res["token_head"]["out_cosine_matrix"]
            self.assertAlmostEqual(cos_mat[0, 2], -1.0, places=5)
            self.assertAlmostEqual(cos_mat[0, 1], 0.0, places=5)

            fig_dir = tmp_dir / "figs"
            figs = plot_weight_forensics(res, out_dir=fig_dir)
            self.assertEqual(len(figs), 4)
            for name in figs:
                self.assertTrue((fig_dir / f"{name}.png").exists())


class DatasetAndAuditTests(unittest.TestCase):
    @staticmethod
    def _synth_text(domain: str, cls_token: str, n_words: int, idx: int) -> str:
        tag = cls_token[0]
        vocab = [f"{domain[:4]}_t{i:02d}" for i in range(12)] + [f"{tag}_s{i:02d}" for i in range(6)]
        words = [vocab[(idx + j) % len(vocab)] for j in range(n_words)]
        return " ".join(words)

    def test_normalize_prose_and_verbatim_overlap(self) -> None:
        raw = "\ufeffSure, here is the article:\n\n# My Title\n\nFirst line wrapped\nacross lines with\u200b “smart” quotes.\n\nSecond paragraph\ncontinues here."
        cleaned = normalize_prose(raw, strip_preambles=True)
        self.assertNotIn("\u200b", cleaned)
        self.assertNotIn("Sure, here is", cleaned)
        self.assertNotIn("# My Title", cleaned)
        self.assertIn('"smart" quotes.', cleaned)
        self.assertIn("First line wrapped across lines", cleaned)
        self.assertIn("\n\nSecond paragraph continues here.", cleaned)
        flat = normalize_prose(raw, strip_preambles=True, flatten_paragraphs=True)
        self.assertNotIn("\n", flat)

        self.assertAlmostEqual(verbatim_ngram_overlap(cleaned, cleaned, n=5), 1.0, places=5)
        self.assertAlmostEqual(
            verbatim_ngram_overlap(cleaned, "completely different sentences about astronomy and ocean tides", n=5),
            0.0,
            places=5,
        )

    def test_select_complete_raid_groups_separates_paraphrase_from_surface(self) -> None:
        good_text = " ".join(["word"] * 220)
        short_text = " ".join(["short"] * 20)
        rows = [
            {"id": "x1", "source_id": "s_bad_dom", "adv_source_id": "s_bad_dom", "model": "human", "decoding": None, "repetition_penalty": None, "attack": "none", "domain": "poetry", "title": "t", "generation": good_text},
            {"id": "h1", "source_id": "s1", "adv_source_id": "s1", "model": "human", "decoding": None, "repetition_penalty": None, "attack": "none", "domain": "abstracts", "title": "t1", "generation": good_text},
            {"id": "g1_greedy", "source_id": "s1", "adv_source_id": "s1", "model": "gpt4", "decoding": "greedy", "repetition_penalty": "no", "attack": "none", "domain": "abstracts", "title": "t1", "generation": good_text},
            {"id": "g1", "source_id": "s1", "adv_source_id": "s1", "model": "gpt4", "decoding": "sampling", "repetition_penalty": "no", "attack": "none", "domain": "abstracts", "title": "t1", "generation": good_text},
            {"id": "g1p", "source_id": "s1", "adv_source_id": "s1", "model": "gpt4", "decoding": "sampling", "repetition_penalty": "no", "attack": "paraphrase", "domain": "abstracts", "title": "t1", "generation": good_text},
            {"id": "g1s", "source_id": "s1", "adv_source_id": "s1", "model": "gpt4", "decoding": "sampling", "repetition_penalty": "no", "attack": "homoglyph", "domain": "abstracts", "title": "t1", "generation": good_text},
            {"id": "h2", "source_id": "s2", "adv_source_id": "s2", "model": "human", "decoding": None, "repetition_penalty": None, "attack": "none", "domain": "abstracts", "title": "t2", "generation": good_text},
            {"id": "g2", "source_id": "s2", "adv_source_id": "s2", "model": "gpt4", "decoding": "sampling", "repetition_penalty": "no", "attack": "none", "domain": "abstracts", "title": "t2", "generation": short_text},
        ]
        selected = select_complete_raid_groups(
            rows,
            domains=("abstracts",),
            models=("gpt4",),
            attacks=("none", "paraphrase", "homoglyph"),
            n_source_ids_per_domain=5,
            min_words=180,
            max_words=450,
        )
        self.assertEqual(len(selected), 4)
        self.assertEqual(
            {r.label_4way for r in selected},
            {"human", "ai_generated", "paraphrased_ai", "surface_corrupted_ai"},
        )

    def test_edit_stability_pairs_and_jsonl_roundtrip(self) -> None:
        base = InterpExample.from_text(
            doc_id="doc_0",
            split_group="frontier_mirror",
            source_id="src_0",
            domain="news",
            text=" ".join(["sentence"] * 200),
            label_3way="human",
            label_4way="human",
            model_family="human",
            model_name="human",
            attack="none",
        )
        pairs = build_edit_stability_pairs([base], n_docs=1, prefix_sizes=(4, 16, 32, 64))
        self.assertEqual(len(pairs), 6)
        with tempfile.TemporaryDirectory() as tmp:
            p = save_records_jsonl(pairs, Path(tmp) / "pairs.jsonl")
            loaded = load_records_jsonl(p)
            self.assertEqual(len(loaded), 6)
            self.assertEqual(loaded[1].pair_meta["prefix_words"], 4)
            manifest = build_frontier_mirror_template([base], Path(tmp) / "frontier.jsonl", n_seeds=1)
            self.assertTrue(manifest.exists())

    def test_confound_audit_catches_newline_formatting_confound_and_passes_after_normalize(self) -> None:
        domains = ("abstracts", "books", "news", "reddit", "reviews", "wiki")
        raw_records: list[InterpExample] = []
        clean_records: list[InterpExample] = []
        for i in range(48):
            dom = domains[i % len(domains)]
            sid = f"sid_{i}"
            wc = 200 + (i % 5) * 10
            h_txt = self._synth_text(dom, "human", wc, i)
            # Inject hard line-wrapping every 10 words ONLY in human docs (simulating raw arXiv/RAID)
            h_words = h_txt.split()
            h_wrapped = "\n".join(" ".join(h_words[j : j + 10]) for j in range(0, len(h_words), 10))
            a_txt = self._synth_text(dom, "ai", wc, i)

            raw_records.append(
                InterpExample.from_text(
                    doc_id=f"rh_{i}", split_group="frontier_mirror", source_id=sid, domain=dom,
                    text=h_wrapped, label_3way="human", label_4way="human", model_family="human", model_name="human",
                )
            )
            raw_records.append(
                InterpExample.from_text(
                    doc_id=f"ra_{i}", split_group="frontier_mirror", source_id=sid, domain=dom,
                    text=a_txt, label_3way="generated", label_4way="ai_generated", model_family="openai", model_name="gpt5",
                )
            )

            clean_records.append(
                InterpExample.from_text(
                    doc_id=f"ch_{i}", split_group="frontier_mirror", source_id=sid, domain=dom,
                    text=normalize_prose(h_wrapped), label_3way="human", label_4way="human", model_family="human", model_name="human",
                )
            )
            clean_records.append(
                InterpExample.from_text(
                    doc_id=f"ca_{i}", split_group="frontier_mirror", source_id=sid, domain=dom,
                    text=normalize_prose(a_txt), label_3way="generated", label_4way="ai_generated", model_family="openai", model_name="gpt5",
                )
            )

        raw_audit = run_confound_audit(raw_records, target_col="label_3way")
        self.assertFalse(raw_audit["passed"])
        self.assertGreater(raw_audit["formatting_only_probe_bacc"], 0.85)
        self.assertTrue(any("Formatting/punctuation" in w for w in raw_audit["warnings"]))

        clean_audit = run_confound_audit(clean_records, target_col="label_3way")
        self.assertTrue(clean_audit["passed"], msg=f"Unexpected warnings: {clean_audit['warnings']}")
        self.assertLessEqual(clean_audit["formatting_only_probe_bacc"], 0.58)
        self.assertLessEqual(clean_audit["length_only_probe_bacc"], 0.58)


class MirrorModuleTests(unittest.TestCase):
    def test_prompts_and_cli_command_builders(self) -> None:
        t_prompt = build_topic_extraction_prompt("Sample human text.", "abstracts")
        self.assertIn("abstracts", t_prompt)
        m_prompt = build_mirror_prompt("Topic brief.", "news", 280)
        self.assertIn("280 words", m_prompt)
        a_prompt = build_ai_assisted_prompt("Draft text.", edit_level="moderate")
        self.assertIn("half", a_prompt)
        h_prompt = build_humanizer_prompt("AI text.", style="academic_revision", target_words=240)
        self.assertIn("researcher", h_prompt)
        self.assertIn("240", h_prompt)

        claude_cmd = build_claude_command("hello", model="sonnet")
        self.assertEqual(claude_cmd[:4], ["claude", "-p", "--model", "sonnet"])
        self.assertIn("--tools", claude_cmd)
        self.assertIn("--no-session-persistence", claude_cmd)
        self.assertIn(PLAIN_PROSE_SYSTEM_PROMPT, claude_cmd)

        pi_cmd = build_pi_command("hello", model="openai/gpt-5")
        self.assertEqual(pi_cmd[:4], ["pi", "-p", "--model", "openai/gpt-5"])
        for flag in ("--no-tools", "--no-extensions", "--no-mcp", "--no-skills", "--no-session", "--thinking"):
            self.assertIn(flag, pi_cmd)

    def test_resumable_key_loading(self) -> None:
        rec = InterpExample.from_text(
            doc_id="m1",
            split_group="frontier_mirror",
            source_id="src_1",
            domain="wiki",
            text="Plain prose example.",
            label_3way="generated",
            label_4way="ai_generated",
            model_family="anthropic",
            model_name="sonnet",
            attack="none",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mirrors.jsonl"
            append_record_jsonl(rec, path)
            keys = load_completed_keys(path)
            self.assertEqual(keys, {("src_1", "anthropic", "none")})


class NotebookValidationTests(unittest.TestCase):
    def test_notebooks_are_valid_nbformat4(self) -> None:
        for nb_name in ("00_weight_forensics_35b.ipynb", "01_build_dataset.ipynb"):
            path = REPO_ROOT / "notebooks" / nb_name
            self.assertTrue(path.exists(), msg=f"Missing {path}")
            nb = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            self.assertGreaterEqual(len(nb.get("cells", [])), 4)
            for cell in nb["cells"]:
                self.assertIn(cell["cell_type"], {"markdown", "code"})
                self.assertTrue(cell.get("source"))


if __name__ == "__main__":
    unittest.main()
