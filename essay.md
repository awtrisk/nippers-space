---
title: Seeing in Nippers Space
description: Comparing an open-weight 35B MoE AI detector against Seeing in Pangram Space, from shared horseshoe geometry to causal interventions.
hero_title: Seeing in Nippers Space (or, I'm the #1 Pangram Fan Ever)
hero_subtitle: A parallel study to Seeing in Pangram Space using the Nippers model by @matthewagi, based on Qwen3.6-35B-A3B.
hero_cta: Explore full embedding space
fig1_caption: Fig. 1. 540 stratified documents tracked across Nippers layers 0 through 39 using Procrustes-aligned PCA. Use the slider or color toggle to watch the Human-Assisted-Generated horseshoe emerge.
strip_heading: Watching representations fold across five checkpoints
strip_subtitle: Nippers splits into a 20-layer encoder (L0 to L19) and a 64x chunk-compressed decoder (L20 to L39). Watch how structure rearranges across that boundary.
footer_left: Can you tell I think pangram probably had the best way of representing it?
footer_right: Inspired by [Seeing in Pangram Space](https://www.pangram.com/pangram-space).
---

## Why rebuild Pangram Space on an open model? {#inspiration}

In the summer of this year, one of my favourite companies so far, Pangram Labs, published [Seeing in Pangram Space](https://www.pangram.com/pangram-space) for their Pangram 3.3.2 classifier. I read it. I waited for a while. Surely, we'd get a study on Pangram v4 too! (This is required reading for the rest of this study. Please look at their visualizations and the key observations they make there.) 

After a while, I saw [this tweet.](https://x.com/Matthewagi/status/2125678095155802155) Nippers was based on a MoE language model, and used a LoRA. Pangram v4 ALSO used a MoE model (classified...), LoRA adapters and a dense classification head. (of which, we do not have). Nippers seemed like the best candidate to me to get the answers I desired - "What happens if we make an open-weight model do this? Is there anything novel we can learn about stylometric analysis? How does it differ from Pangram?"

## Data, model, and methods {#setup}

### Data

The whole plan of this was to compare our study to that of Pangram's. So, data was the first step. Loosely, I followed what they outlined in the post - different domains, different model families etc. using whatever we could find that was open-source, since Pangram only released EditLens as a dataset for us. I cannot speak as to whether I scratched enough to make sure it was a great dataset - but I think my results already prove enough for me to be happy. Whatever I couldn't get, I made a control for it and called it a day.

We have 8 model families: 

- Mistral (Small 4)
- MiniMax (M3)
- Zhipu (GLM-5.3)
- Anthropic (Claude Opus 5.5 / Sonnet 5.5)
- OpenAI (GPT-5.6 Terra / GPT-6 Luna. Sorry! I didn't use Sol but it wouldn't make a difference to our results below anyway beyond it being nice to have.) 
- Google (Gemma-4-26B-A4B)
- Qwen (Qwen3.6-35B-A3B / Qwen4-Max)
- DeepSeek (v4.1 Flash / v4 Pro)

Notably, I did not cover the LLaMA series. This is because I can't think of a single person who uses it.

Six domains:

- IMDb reviews
- Paper abstracts
- PLOS biology prose
- Essays from 2026
- Yelp business reviews
- Reddit writing

### But how does Nippers even..work?

The backbone of the aforementioned Nippers is Qwen/Qwen3.6-35B-A3B - a MoE model with 256 experts, 8 of which are active per token. The network splits into two at the 20th layer, having 40 layers total.

Layers 0-19 are a token encoder. Following the 19th layer, ChunkAttentionPool compacts every 64 tokens into one vectorized chunk. 20-39 then go over those and attend back to the full encoder state every 4 layers. 

During inference time, to let opening tokens attend to the remaining text, it goes through each document two times (Repeat2), adds the split layers at `TokenHead`, the output head for our model that uses the local branch on layer 19's tokens and the global branch on the encoder. This is a pretty important feature! In fact, this is much more similar to Pangram v4 than it is to v3.3.2, differing in the sense that v3.3.2 was a dense transformer and this is well..sparse. 

This should more or less be enough to understand what goes on later.

### Methods of the interpretation

The LoRA norms peak in the late encoder around layer 17 instead of the decoder. And speaking of LoRAs, something super nice to have is that Nippers is just a LoRA adapter. This makes any form of ablation very easy on layers, since you can turn whatever you want on and off with essentially the flick of a wrist and instantly diff whatever you get against the base. Which is what I did towards the end! I ran LoRA ablations, expert knockouts as well as layer steering.

In line with Pangram Space (and in general), Procrustes-aligned PCA is used to analyze the progression between layers (important to visualize the way it 'sees' text), and t-SNE is used to find clusters. To go a little beyond Pangram, instead of using a randomized split of 80/20, I used linear probes that left a domain out, being tested on writing domains that were held out from it. 

## Seeing in Nippers Space (and so does Pangram?) {#parallels}

Pangram Space more or less showed the result of asking "Can a linear classifier distinguish Human vs. AI from internal activations?" Even in the beginning layers, probe accuracy started around 89%, climbing up through the encoder then peaking around 99% at the 18th layer. I assume our curve levels are off below Pangram's reported 100% as testing by leaving a domain out is probably harder than splitting in-domain. This is what Pangram reports too - and it clearly shows that AI detection is something that even small models like T5, BERTs, etc. were able to do to a specific degree.

{{fig2}}
> Caption: Fig. 2. Human vs. Direct AI probe accuracy on held-out domains, plotted alongside Pangram 3.3.2's published curve. Separability holds above 90% even after removing base-model perplexity and formatting cues.

The geometry is interestingly similar to Pangram Space too! Early on, human and AI documents are in a mixed cluster. In the middle layers, they get into a V-shape, and by the 39th layer they form a horseshoe shape, with Human documents and AI documents at the opposite ends, AI-Assisted text bridging both of them.

{{fig3_dark_strip}}
> Caption: Fig. 3. Five layers across Nippers, from early processing (L2) across the layer-20 compression step to the final readout (L39).

{{fig_horseshoe_compare}}
> Caption: Seeing in Pangram Space Figure 9 (top) alongside Nippers' layer-39 simplex (bottom). Hover dots, isolate classes, or toggle layer 18 to watch the curve emerge.

## Differences {#differences}

That's all for where they're the same, though. I suspect this may just be a property of AI detection models in these types of backbones. When we go through the layer-20 compression step, Nippers stops looking like Pangram 3.3.2.

### Family clusters

In Pangram, model family clustering wasn't the same across all v3 subversions. For example, v3.3.2 had distinct family clusters until the 40th layer, but v3.2 mixes them together there. For us, Nippers behaves just like Pangram 3.2. The family clusters form through the encoder block reaching around 69% probe accuracy at layer 18. But when the 64x pooling by ChunkAttentionPool occurs around the 19th layer, the clustering accuracy drops by >20 points and can't seem to find its way back. 

I also did a quick test to see if Nippers could recognize itself. Being built on Qwen 3.6, could it tell its own base apart from, say, Qwen 4 Max intrinsically? With a linear probe, controlling for base model perplexity on Qwen 3.6, I found Nippers couldn't tell the difference, conflating the two identities.

{{fig4}}
> Caption: Top: model-family accuracy across layers compared to Pangram 3.2 and 3.3.2, plus the Qwen perplexity control. Bottom: Pangram Fig. 6 alongside Nippers' interactive family space. Toggle L18 Peak vs. L39 Final to watch provider clusters blur after compression.

### Branch labour division

When you look at Nippers' two output streams as we mentioned in the model breakdown, you'll see division of labour. The branch handling local tokens, reading the 19th layer just before ChunkAttentionPool, handles most of the binary detection on its lonesome, but the entire 20 layers following that, the compressed decoder, moreover focuses on calibrating whether prose is AI-Assisted. 

An ablation I ran was to see if simply averaging every 64 tokens instead of compressing them would change anything. But it didn't really, changing the output probabilities by merely 0.001. Mechanistically, we observe that ChunkAttentionPool does that, more or less. However, ablating by skipping the decoder's cross-attention blocks degrade AI-Assisted prose labeling from 58% to 37%.

One could assume that if 64 tokens are being chunked, any form of a small edit might cause interesting behaviour beyond the norm. I tried small edits and prefixing around 4-32 words, but it doesn't change the binary classification, nor does AI-Assisted labeling. Longer prefixing, did, however push 1 in 7 documents into being labeled as AI Generated. 

{{fig5}}
> Caption: Left: splitting Nippers' two output streams shows local tokens handling binary detection while compressed context tunes assistance. Right: binary Human vs. AI calls never flip across 450 edits, and Repeat2 cuts 3-way flip rates roughly in half on short edits and prefixes.

## Going deeper into the network {#causal-twist}

Seeing in Pangram Space mostly uses 2D projections and linear probes. But it's 2026. We can do so, so much more. Halfway through this study, comparing the expert routing in Qwen 3.6 base to that of Nippers, *I saw that there wasn't really a shift in the encoder at all, but there was just suddenly a 15x jump in the decoder. Weird! Several late experts looked like they just suddenly turned on or off, and as an example, in layer 38, expert L38:E141 fired on human documents but never on anything that was AI generated. Looking at the plots, I expected the detector to mostly be in the decoder, based on the evidence we found.* 

So I dug deeper. First, let's see what happens if you turn off the ENTIRE LoRA adapter. 

Just the base Qwen 3.6 model retains over **99%** Human vs. AI AUROC score (0.9919 vs. 0.9932 baseline, with all LoRA adapters off and only the trained head left on). The base model already knows how to separate human and AI writing - so Nippers mostly sharpens the probability distribution and adds the AI-Assisted label. 

So let's turn off a little less. By turning off 5 layers at a time, if you disable all the 20 decoder layers, you don't change predictions at all! But..I thought it lived in the decoder?! When you disable the encoder layers though? AI confidence collapses (dropping from 61.5% to 21.3%). Turning off layers 15-19 causes the sharpest drop. (AUROC 0.9932 down to 0.9616).

Layers 10-14 control why formal 2026 human writing gets tagged as AI-Assisted. Pre-2026 human reviews from sources like IMDb, Yelp, etc. average around 92% human on Nippers, but formal 2026 human prose such as that of abstracts, essays, etc. drop to around 58% human, getting a 37% AI-Assisted probability overall. So if you turn 10-14 off, you get formal human scores right back up to 80% Human, cutting the AI-Assisted label in two.

Next was to knock out the experts. If you mask L38:E141 and the top experts in the decoder that adhered to classifying a document as human written, it didn't move the verdicts down much, only about <=0.5%. However, knocking out the encoder experts which adhered to classifying a document as AI-generated (L18:E13 and the other ones), you pull down the scores by over 10%. This is clearly in contradiction to our belief that the detector lives in the decoder. (Foreshadowing?) 

{{fig6}}
> Caption: Switch tabs to compare the observational routing spike against actual LoRA and MoE knockouts. The causal work sits in encoder layers 10 through 19, not the late decoder switches.

### Linear directions and why we even thought it lived in the decoder

A question - if those experts on layer 38 don't give us a clear answer, *why do they even track Human vs. AI so well?*

The answer is that they are downstream readings of a linear direction at layer 18. Wiping the mean difference between AI and Human activations in that layer drops our detection accuracy by a lot, and gets our beloved layer 38's routing toward human experts instead. But if you steer activations along that direction, it turns verified human writing into what the model BELIEVES is an AI document, turning L38:E141 off entirely. In the opposite direction, vice versa.

{{fig7_steering}}

## Humanizers {#humanizers}

Pangram Space's Figures 8 - 10 show that humanized text takes on a third cluster that's separated from those of Human and AI, which lets a probe get 98% on the separation even when the detector got fooled at the end.

In Nippers, the geometry splits based on the humanization method. LLM paraphrasing, would obviously just land on the Direct AI cluster, fooling nobody - not even the output head or the probe! Using humanizer corpus, KNipun and NoaiGPT (Sorry I don't know any more) they jump right to the Human cluster, fooling over 94% of it, erasing internal probes and making the MoE routing look human altogether. I do however know that some humanizers just inject weird grammatical quirks. So as a control, I tried doing the same on AI Generated text, and not a single one switched sides. So clearly, humanizers are altogether different. Which is obvious these days. But you know. Good science.

I can't speak to the quality of Pangram on humanized text or paraphrased text for that matter - I haven't tried that myself. But recent interp papers tell us a different side of our story. [PASTA](https://arxiv.org/abs/2605.30526) shows that you can make a humanizer without training by erasing a single alignment direction, but [Steer-to-Detect](https://arxiv.org/abs/2605.12890) and [sparse patching in BERT](https://arxiv.org/abs/2609.30287) found Human vs. AI structure already kind of exists in these models. In our case, from the detector side: frozen `Qwen3.6` keeps over 99% AUROC without any adapters, so I guess it's just a really special model. What did they even put inside Qwen, I wonder.

{{fig8}}
> Caption: Top: Seeing in Pangram Space Fig. 8, where humanized text stays recognizable inside Pangram 3.3.2. Bottom: on Nippers, pure surface typos fool 0% of AI documents and leave routing untouched; only full adversarial rewriting flips both verdicts and routing.

## Conclusion {#takeaways}

Studying Nippers, we do obtain similar results to Seeing in Pangram Space. However, Nippers is closer to their Pangram v4 architecture. I suppose this does work as a "walmart Pangram v4 interp study". Essentially - human/AI classification emerges pretty early, eventually forms a horseshoe, and the AI-Assisted label forms the bridge between the two. ChunkAttentionPool confounds the model family clusters, and you probably shouldn't only rely on linear probes to make observations, something I almost fell into.

A few things that I do need to say limitation wise - I only used an English corpus, relied on open humanizer datasets and I did NOT use LLaMA, as I mentioned. The causal interventions were run on 288 documents rather than all 2,674 texts, and this probably doesn't generalize downstream to Pangram. At least I think so. It might! Who knows.
