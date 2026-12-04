# Seeing in Nippers Space

**Live interactive site:** [awtrisk.github.io/nippers-space](https://awtrisk.github.io/nippers-space/)

A mechanistic and representation-geometry interpretability study of [`matthewagi/AI-Detector-35BA3B`](https://huggingface.co/matthewagi/AI-Detector-35BA3B) (**Nippers**, built on `Qwen/Qwen3.6-35B-A3B`), designed as an open-weight counterpart and causal follow-up to:

- **Seeing in Pangram Space** ([pangram.com/pangram-space](https://www.pangram.com/pangram-space)): layerwise PCA/UMAP/t-SNE and linear-probe analysis of Pangram 3.3.2 (`d=5120`), including the U-shaped Human/AI unfolding, emergent 6-family model clustering (and Pangram 3.2's post-L12 decay), and the off-manifold Humanizer bridge (`98%` 3-way probe).
- **Pangram 4 Technical Report** ([arXiv:2607.27183](https://arxiv.org/html/2607.27183v1)) & **Pangram 4.1 Model Card** ([pangram.com/research/model-card/pangram-4-1](https://www.pangram.com/research/model-card/pangram-4-1)): MoE backbone + LoRA + `Repeat2` + 3-class tokenwise provenance (`Human / AI-Assisted / AI-Generated`), a stop-gradient 4-way Humanizer probe, CRF fusion, and small-edit verdict stability.

## Corpus, Precision, and Methodology Notes

- **Hardware & Native Mixed Precision:** All activation extraction (`outputs/02_activations/`) and causal intervention passes (`43` runs total on Cohort 1, `N = 288`, `0.00000000` post-suite teardown drift) executed on NVIDIA H100 80GB SXM (Modal) in Nippers' native mixed precision: FP8 for frozen routed MoE experts matching `model-config.json`, BF16 for dense attention and linear-attention layers, and FP32 for trained adapters, donor attention, pooler, and `TokenHead`. Disabling adapters toggles cleanly to Base `Qwen/Qwen3.6-35B-A3B` with zero quantization confound.
- **Main Benchmark Corpus (`data/processed/frontier_suite_v2.jsonl`, `N = 2,674`):** Domain-matched English documents across 6 writing registers (`abstracts`, `plos_prose`, `essays_2026`, `imdb_reviews`, `yelp_reviews`, `reddit_fiction`) and 8 frontier 2026 model families:
  - **Anthropic:** `claude-opus`, `claude-sonnet`
  - **OpenAI:** `openai-codex/gpt-5.6-terra`, `openai-codex/gpt-6-luna`
  - **DeepSeek:** `deepseek-v4-pro-0813`, `deepseek-v4-1-flash-1017`
  - **Qwen:** `qwen3-6-35b-a3b`, `qwen4-max`
  - **Google:** `gemma-4-26b-a4b`
  - **Mistral:** `mistral-small-4` (had `52/240` short skips; excluded from the continuous 7-way curve while verified at key checkpoints)
  - **MiniMax:** `minimax-m3`
  - **Zhipu:** `glm-5-3-flash`
  - Anthropic/OpenAI samples used CLI defaults while EmpirioLabs API runs used `temperature = 0.8`, `top_p = 0.95`. Open-weight Meta Llama was omitted from 2026 API availability, and non-native English / ESL splits are not covered.
- **Humanizer & Typo Hygiene:** External adversarial humanizers (`KNipun` + `NoaiGPT`) contained `60` exact cross-dataset duplicates and `3` leaked system prompts, leaving `178` unique clean documents for evaluation (`N = 120` clean `humanized_anthropic` paraphrases for contrast). Pure orthographic typo counterfactuals (`mild` and `heavy`) were evaluated on `60` matched Cohort-1 AI texts (`0.0%` fooled into Human; MoE routing unchanged).
- **Edit Stability (`data/processed/split_a3_edit_stability_v2.jsonl`, `N = 540`, `450` edit pairs):** Across benign inline edits and short prefixes (`+4w` to `+32w`), binary Human vs. AI flips remain `0.00%` and 3-way flips stay low (`2.22%` to `4.44%` with `Repeat2`, vs. `5.56%` to `8.89%` with `Repeat1`). On `+64w` (`14.44%` 3-way flips, `13/13` `AI-Assisted -> AI-Generated`), inspecting the actual pairs shows the `64`-word framing prefix injects stiff formal boilerplate (pulling Human `P(H)` by `-0.110` on its own), so that spike is confounded by prefix content rather than isolating chunk boundaries alone.
- **Key H100 Causal Measurements (`outputs/04_phase4_causal/phase4_summary.json`):**
  - Baseline Cohort-1 binary AUROC: `0.9932` (`N = 288`)
  - All-LoRAs-off (frozen `Qwen3.6` + `TokenHead`): `0.9919` AUROC
  - Encoder band `L15-19` off: `0.9616` AUROC (decoder LoRAs `L20-39` off: `0.9946`)
  - Formal 2026 human `P(H)`: `0.577` baseline -> `0.797` with `L10-14` off (pre-2026 informal human: `0.918`)
  - `L18` 1D mean-difference (`v_diff`) erasure: `0.8231` AUROC (direct AI `P(G)` `0.615 -> 0.100`, shifting downstream `L38` routing toward human experts)
  - Output head streams: `Token-only` AUROC `0.9962` vs. `Context-only` `0.9820`
  - Uniform `1/64` pooler replacement: ~`0.001` probability shift (64w prefix flips `13.33% -> 11.11%`); skipping decoder cross-attention lowers `Context-only` `AI-Assisted` `P(A)` from `0.582 -> 0.374`
  - MoE expert knockouts: top-10 AI encoder experts `-10.7%` AI `P(G)` vs. `<= 0.5%` for selective decoder experts (matching random controls)

## Interactive Essay & GitHub Pages Site

The static interactive essay in [`docs/`](docs/) is compiled from [`essay.md`](essay.md) using [`scripts/build_site.py`](scripts/build_site.py):

```powershell
# Rebuild docs/index.html from essay.md and preview with live auto-rebuild on save
.\.venv\Scripts\python.exe scripts/build_site.py --serve
```

## Phase 0 Key Findings (`outputs/00_weight_forensics/`)

Zero-GPU QR-SVD forensics of `trainable.safetensors` (592.25 MB) already answered our first architectural mystery:
- **Routed Experts Do the Heavy Lifting:** Expected active-8 routed-expert LoRA RMS norm is `~7x–8x` larger than the rank-16 `shared_expert` LoRA norm (`shared_over_active8_rms_ratio` = `0.145` encoder / `0.119` decoder), broadly distributed across all 256 experts (`routed_gini` = `0.074` encoder, spiking to `0.26` at Layer 39).
- **L17 Peak Before the L19→L20 Bottleneck:** Both shared (`0.607`) and routed (`14.273`) LoRA norms peak at Layer 17 right before the 64× `ChunkAttentionPool` compression boundary.
- **Orthogonal `TokenHead` Streams & Readout Classes:** `head.token` (`||W||_F=6.66`, `erank=121.0`) and `head.context` (`||W||_F=6.57`, `erank=123.5`) span orthogonal subspaces (`mean cos^2 = 0.0625`), and `Human / Assisted / Generated` readout vectors in `head.out` are nearly mutually orthogonal (`cos(H, G) = -0.008`, `cos(H, A) = -0.163`, `cos(A, G) = +0.021`).

## Data & Pipeline Overview

Included datasets & lightweight result summaries: [`data/processed/frontier_suite_v2.jsonl`](data/processed/frontier_suite_v2.jsonl) (`N = 2,674`), [`data/processed/split_a3_edit_stability_v2.jsonl`](data/processed/split_a3_edit_stability_v2.jsonl) (`N = 540`), and summary JSON/CSV outputs under [`outputs/`](outputs/) (raw activation tensors and weights are omitted due to size):
- **Human seeds (post-cutoff & pre-cutoff controls):** `scripts/collect_human_seeds.py`
- **Closed & API model mirrors:** `scripts/generate_closed_mirrors.py`, `scripts/generate_api_mirrors.py`
- **External humanizer collection:** `scripts/collect_external_humanizers.py`
- **Final corpus builder & confound audit (`run_confound_audit`):** `scripts/finalize_frontier_suite.py`

| Phase / Artifact | Runtime | Purpose |
|---|---|---|
| `scripts/run_phase0_weights.py` / `notebooks/00_weight_forensics_35b.ipynb` | CPU (local `.venv`) | Weight-space forensics on `trainable.safetensors` (592 MB). |
| `scripts/collect_human_seeds.py`, `scripts/finalize_frontier_suite.py` | CPU (local `.venv`) | Confound-controlled `frontier_suite_v2.jsonl` (`N = 2,674`) + `split_a3_edit_stability_v2.jsonl` (`N = 540`). |
| `scripts/modal_extract_nippers.py` | Modal H100 (80GB) | Native mixed-precision activation & MoE router extraction (`Repeat1`, `Repeat2`, Base `Qwen3.6`). |
| `scripts/run_phase3_analysis.py` | CPU (local `.venv`) | Leave-one-domain-out probing, perplexity/formatting residualization, router JSD, edit stability. |
| `scripts/modal_phase4_causal.py`, `scripts/run_phase4_analysis.py` | Modal H100 + CPU | 43 native-FP8 causal LoRA ablations, MoE knockouts, `L18` steering/erasure, typo counterfactuals. |
| `scripts/export_site_data.py`, `scripts/build_site.py` | CPU (local `.venv`) | Exports `docs/data/site_data.json` and compiles `essay.md` into `docs/index.html`. |

## Local Setup (Project-Local `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
