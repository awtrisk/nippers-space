"""Causal intervention hooks, steering math, uniform pooling, and surface perturbation helpers for Phase 4."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import re
import time
from types import MethodType
from typing import Any, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError:  # pragma: no cover - local CPU test env without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from scripts.colab_extract_nippers import (
    CHUNK_SIZE,
    MAX_SINGLE_TOKENS,
    _encode_tokenize,
    _inference_guard,
    adapters_mode,
    compute_chunk_pool_stats,
    compute_doc_prob_stats,
    decompose_token_head,
    repeat2_copy2_chunk_slice,
    repeat2_copy2_token_slice,
)

DEFAULT_TRACKED_ROUTER_LAYERS: tuple[int, ...] = (13, 18, 20, 32, 35, 36, 37, 38)


@dataclass
class InterventionSpec:
    """Declarative specification for one causal intervention pass."""

    name: str
    disabled_lora_layers: frozenset[int] = frozenset()
    expert_zero_out: dict[int, frozenset[int]] = field(default_factory=dict)
    expert_gate_mask: dict[int, frozenset[int]] = field(default_factory=dict)
    pool_mode: str = "learned"  # "learned" | "uniform"
    donor_mode: str = "normal"  # "normal" | "skip_donor" | "skip_all_decoder_cross"
    l18_steer_mode: str = "none"  # "none" | "erase_1d" | "erase_subspace" | "add_vec"
    l18_steer_key: str = ""
    l18_steer_alpha: float = 0.0


def apply_steering_np_or_torch(
    x: Any,
    mode: str,
    vec: Any | None,
    alpha: float = 0.0,
) -> Any:
    """Apply projection erasure or additive steering on the last axis, preserving dtype and shape."""
    if mode == "none" or vec is None:
        return x

    is_torch = torch is not None and isinstance(x, torch.Tensor)
    if is_torch:
        orig_dtype = x.dtype
        xf = x.float()
        v = vec.to(device=x.device, dtype=torch.float32) if isinstance(vec, torch.Tensor) else torch.as_tensor(
            vec, device=x.device, dtype=torch.float32
        )
        if mode == "erase_1d":
            if v.ndim != 1:
                raise ValueError(f"erase_1d expects 1D direction vector, got {tuple(v.shape)}")
            u = v / v.norm().clamp_min(1e-12)
            proj = (xf * u).sum(dim=-1, keepdim=True) * u
            out = xf - proj
        elif mode == "erase_subspace":
            u = v.unsqueeze(0) if v.ndim == 1 else v
            proj = (xf @ u.T) @ u
            out = xf - proj
        elif mode == "add_vec":
            if v.ndim != 1:
                raise ValueError(f"add_vec expects 1D vector, got {tuple(v.shape)}")
            out = xf + float(alpha) * v
        else:
            raise ValueError(f"Unsupported steer mode {mode!r}")
        return out.to(orig_dtype)

    xf_np = np.asarray(x, dtype=np.float32)
    v_np = np.asarray(vec, dtype=np.float32)
    if mode == "erase_1d":
        if v_np.ndim != 1:
            raise ValueError(f"erase_1d expects 1D direction vector, got {v_np.shape}")
        u = v_np / max(float(np.linalg.norm(v_np)), 1e-12)
        proj = np.sum(xf_np * u, axis=-1, keepdims=True) * u
        out_np = xf_np - proj
    elif mode == "erase_subspace":
        u = v_np[None, :] if v_np.ndim == 1 else v_np
        proj = (xf_np @ u.T) @ u
        out_np = xf_np - proj
    elif mode == "add_vec":
        if v_np.ndim != 1:
            raise ValueError(f"add_vec expects 1D vector, got {v_np.shape}")
        out_np = xf_np + float(alpha) * v_np
    else:
        raise ValueError(f"Unsupported steer mode {mode!r}")
    return out_np.astype(np.asarray(x).dtype, copy=False)


def compute_uniform_pool_weights(valid_toks: Any) -> Any:
    """Compute uniform `1 / valid_count` chunk attention weights masked cleanly on padding."""
    is_torch = torch is not None and isinstance(valid_toks, torch.Tensor)
    if is_torch:
        vf = valid_toks.float()
        denom = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return (vf / denom) * vf

    vf_np = np.asarray(valid_toks, dtype=np.float32)
    denom_np = np.maximum(vf_np.sum(axis=-1, keepdims=True), 1.0)
    return (vf_np / denom_np) * vf_np


_CONTRACTION_MAP = (
    (re.compile(r"\b([dD])on't\b"), r"\1ont"),
    (re.compile(r"\b([cC])an't\b"), r"\1ant"),
    (re.compile(r"\b([wW])on't\b"), r"\1ont"),
    (re.compile(r"\b([dD])oesn't\b"), r"\1oesnt"),
    (re.compile(r"\b([dD])idn't\b"), r"\1idnt"),
    (re.compile(r"\b([iI])sn't\b"), r"\1snt"),
    (re.compile(r"\b([wW])asn't\b"), r"\1asnt"),
    (re.compile(r"\b([aA])ren't\b"), r"\1rent"),
    (re.compile(r"\b([wW])eren't\b"), r"\1erent"),
    (re.compile(r"\b([iI])t's\b"), r"\1ts"),
    (re.compile(r"\b([tT])hat's\b"), r"\1hats"),
)

_COMMA_CAP_WORDS = re.compile(r"(,\s+)(by|with|on|in|to|for|and|but|or|however|which)\b")


def apply_surface_corruption(text: str, *, level: str = "mild", seed: int = 42) -> tuple[str, dict[str, int]]:
    """Inject pure orthographic/surface noise without changing vocabulary or syntax.

    Mirrors the observed orthographic artifacts of external humanizers (`KNipun`/`NoaiGPT`):
    lowercase sentence starts after `. `, missing apostrophes in contractions, stripped
    in-word hyphens, and occasional capitalization after commas.
    """
    if level not in ("mild", "heavy"):
        raise ValueError(f"Unsupported level {level!r}; expected 'mild' or 'heavy'")

    rng = random.Random(seed)
    stats = {"lc_after_dot": 0, "apos_dropped": 0, "hyphens_removed": 0, "comma_cap": 0}
    out = text

    # 1. Strip contraction apostrophes
    apos_prob = 0.65 if level == "mild" else 1.0
    for pat, repl in _CONTRACTION_MAP:
        def _rep_contr(m: re.Match[str], _r: str = repl) -> str:
            if rng.random() < apos_prob:
                stats["apos_dropped"] += 1
                return m.expand(_r)
            return m.group(0)

        out = pat.sub(_rep_contr, out)

    # 2. Strip intra-word hyphens (letter-letter)
    hy_prob = 0.50 if level == "mild" else 1.0

    def _rep_hyphen(m: re.Match[str]) -> str:
        if rng.random() < hy_prob:
            stats["hyphens_removed"] += 1
            return m.group(1) + m.group(2)
        return m.group(0)

    out = re.sub(r"([A-Za-z])-([A-Za-z])", _rep_hyphen, out)

    # 3. Lowercase sentence starts after ". "
    dot_matches = list(re.finditer(r"(\.\s+)([A-Z][a-z]{2,})", out))
    if dot_matches:
        n_flip = min(len(dot_matches), 1 if len(dot_matches) < 5 else 2) if level == "mild" else max(1, round(0.4 * len(dot_matches)))
        chosen = set(rng.sample(range(len(dot_matches)), k=min(n_flip, len(dot_matches))))
        parts: list[str] = []
        cursor = 0
        for idx, m in enumerate(dot_matches):
            parts.append(out[cursor : m.start()])
            if idx in chosen:
                stats["lc_after_dot"] += 1
                w = m.group(2)
                parts.append(m.group(1) + w[0].lower() + w[1:])
            else:
                parts.append(m.group(0))
            cursor = m.end()
        parts.append(out[cursor:])
        out = "".join(parts)

    # 4. Spurious capitalization after comma on common function words
    comma_matches = list(_COMMA_CAP_WORDS.finditer(out))
    if comma_matches:
        target_cap = (1 if rng.random() < 0.25 else 0) if level == "mild" else min(len(comma_matches), 2)
        if target_cap > 0:
            chosen_c = set(rng.sample(range(len(comma_matches)), k=min(target_cap, len(comma_matches))))
            parts = []
            cursor = 0
            for idx, m in enumerate(comma_matches):
                parts.append(out[cursor : m.start()])
                if idx in chosen_c:
                    stats["comma_cap"] += 1
                    w = m.group(2)
                    parts.append(m.group(1) + w[0].upper() + w[1:])
                else:
                    parts.append(m.group(0))
                cursor = m.end()
            parts.append(out[cursor:])
            out = "".join(parts)

    return out, stats


def validate_matched_expert_controls(
    target_pairs: Sequence[Sequence[int]],
    control_pairs: Sequence[Sequence[int]],
    cohen_d_matrix: np.ndarray,
    *,
    max_abs_d: float = 0.5,
) -> None:
    """Validate that matched random expert controls preserve exact layer counts & neutrality."""
    if len(target_pairs) != len(control_pairs):
        raise ValueError(f"Control count {len(control_pairs)} != target count {len(target_pairs)}")
    t_set = {(int(li), int(ei)) for li, ei in target_pairs}
    c_list = [(int(li), int(ei)) for li, ei in control_pairs]
    if len(set(c_list)) != len(c_list):
        raise ValueError("Duplicate experts in control_pairs")
    if t_set & set(c_list):
        raise ValueError(f"Control overlaps target set: {t_set & set(c_list)}")
    t_layers = sorted(int(li) for li, _ in target_pairs)
    c_layers = sorted(int(li) for li, _ in control_pairs)
    if t_layers != c_layers:
        raise ValueError(f"Control layer multiset {c_layers} != target {t_layers}")
    for li, ei in c_list:
        d_val = abs(float(cohen_d_matrix[li, ei]))
        if d_val >= max_abs_d:
            raise ValueError(f"Control expert L{li}:E{ei} not neutral: |d|={d_val:.3f} >= {max_abs_d}")


def _new_causal_state() -> dict[str, Any]:
    return {
        "disabled_lora_layers": set(),
        "expert_zero_masks": {},  # dict[int, torch.BoolTensor of shape (256,)]
        "expert_gate_mask": {},   # dict[int, list[int]]
    }


def _reset_causal_state(causal_state: dict[str, Any]) -> None:
    causal_state["disabled_lora_layers"] = set()
    causal_state["expert_zero_masks"] = {}
    causal_state["expert_gate_mask"] = {}


def install_causal_hooks_on_layers(
    layers: Sequence[Any],
    adapter_state: dict[str, Any],
    *,
    frozen_expert_cls: type | None = None,
) -> dict[str, Any]:
    """Attach layer-selective LoRA, expert zero-out, and gate masking hooks to backbone layers.

    Extracted as a standalone helper so PyTorch unit tests can verify exact hook behavior
    using tiny mock MoE/LoRA modules locally on GPU or CPU.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required to install causal hooks.")

    causal_state = _new_causal_state()

    def _patched_fp8_forward(self: Any, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        tokens, dim = hidden_states.shape
        l_idx = getattr(self, "_nippers_layer_idx", None)
        lora_on = bool(adapter_state["enabled"]) and (l_idx not in causal_state["disabled_lora_layers"])

        routes = top_k_index.reshape(-1)
        order = torch.argsort(routes, stable=True)
        source = torch.arange(tokens, device=routes.device).repeat_interleave(top_k_index.shape[-1])[order]
        offsets = torch.bincount(routes, minlength=self.experts).cumsum(0).to(torch.int32)
        x = hidden_states.float()[source].to(hidden_states.dtype)

        gate_up = self._linear(x, "gate_up", offsets)
        if lora_on and self.gate_up_lora is not None:
            gate_up = gate_up + self.gate_up_lora(x, offsets)
        gate, up = gate_up.chunk(2, -1)
        active = F.silu(gate) * up

        y = self._linear(active, "down", offsets)
        if lora_on and self.down_lora is not None:
            y = y + self.down_lora(active, offsets)

        zero_mask_vec = causal_state["expert_zero_masks"].get(l_idx)
        if zero_mask_vec is not None:
            kill = zero_mask_vec[routes[order]].unsqueeze(-1)
            y = torch.where(kill, torch.zeros_like(y), y)

        y = y * top_k_weights.reshape(-1)[order, None].to(y.dtype)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        return y[inverse].float().reshape(tokens, top_k_index.shape[-1], dim).sum(1).to(hidden_states.dtype)

    def _patched_shared_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        l_idx = getattr(self, "_nippers_layer_idx", None)
        if adapter_state["enabled"] and (l_idx not in causal_state["disabled_lora_layers"]):
            out = out + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
        return out

    def _patched_route_eight(self: Any, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = F.linear(hidden.reshape(-1, self.hidden_dim), self.weight)
        l_idx = getattr(self, "_nippers_layer_idx", None)
        if l_idx is not None:
            mask_ids = causal_state["expert_gate_mask"].get(l_idx)
            if mask_ids:
                logits = logits.clone()
                logits[..., mask_ids] = -1e9
        top_k = getattr(self, "top_k", 8)
        values, indices = logits.float().softmax(-1).topk(top_k, dim=-1)
        if l_idx is not None and l_idx in adapter_state["capture_routes"]:
            adapter_state["capture_routes"][l_idx] = indices.detach()
        return logits, (values / values.sum(-1, keepdim=True)).to(logits.dtype), indices

    for i, layer in enumerate(layers):
        experts_mod = layer.mlp.experts
        if frozen_expert_cls is not None and not isinstance(experts_mod, frozen_expert_cls):
            raise TypeError(f"Expected {frozen_expert_cls} at layer {i}, got {type(experts_mod)}")
        experts_mod._nippers_layer_idx = i
        experts_mod.forward = MethodType(_patched_fp8_forward, experts_mod)

        layer.mlp.gate._nippers_layer_idx = i
        layer.mlp.gate.forward = MethodType(_patched_route_eight, layer.mlp.gate)

        shared_exp = getattr(layer.mlp, "shared_expert", None)
        if shared_exp is not None:
            for name in ("gate_proj", "up_proj", "down_proj"):
                mod = getattr(shared_exp, name, None)
                if mod is not None:
                    mod._nippers_layer_idx = i
                    mod.forward = MethodType(_patched_shared_forward, mod)

    return causal_state


def install_causal_hooks(bundle: dict[str, Any]) -> dict[str, Any]:
    """Install Phase 4 causal hooks onto a loaded Nippers bundle (FP8 experts)."""
    if bundle.get("expert_quant") != "fp8":
        raise RuntimeError(f"Phase 4 requires native fp8 experts, got {bundle.get('expert_quant')!r}")
    causal_state = install_causal_hooks_on_layers(
        bundle["model"].backbone.layers,
        bundle["adapter_state"],
    )
    bundle["causal_state"] = causal_state
    return causal_state


@_inference_guard()
def run_causal_intervention_pass(
    bundle: dict[str, Any],
    records: Sequence[Mapping[str, Any]],
    spec: InterventionSpec,
    *,
    copies: int = 2,
    batch_size: int = 16,
    directions: Mapping[str, np.ndarray] | None = None,
    tracked_router_layers: Sequence[int] = DEFAULT_TRACKED_ROUTER_LAYERS,
) -> dict[str, np.ndarray]:
    """Execute one Nippers forward pass under `spec`, always cleaning up hooks afterward."""
    if torch is None:
        raise RuntimeError("PyTorch is required to run causal interventions.")

    model = bundle["model"]
    tok = bundle["tokenizer"]
    adapter_state = bundle["adapter_state"]
    arch_mod = bundle["arch_mod"]
    device = bundle["device"]
    causal_state = bundle.get("causal_state")
    if causal_state is None:
        causal_state = install_causal_hooks(bundle)

    if spec.l18_steer_mode != "none":
        if directions is None or spec.l18_steer_key not in directions:
            raise KeyError(f"Missing steering direction key {spec.l18_steer_key!r} for {spec.name}")
        steer_t: torch.Tensor | None = torch.tensor(directions[spec.l18_steer_key], device=device, dtype=torch.float32)
    else:
        steer_t = None

    tracked_layers = sorted(int(li) for li in tracked_router_layers)
    tracked_pos = {li: idx for idx, li in enumerate(tracked_layers)}
    n_experts = int(bundle["config"].get("experts_per_layer", 256))

    token_rows = _encode_tokenize(tok, list(records))  # type: ignore[arg-type]
    n_docs = len(records)
    raw_lengths = np.array([len(r) for r in token_rows], dtype=np.int32)
    doc_ids = np.array([r["doc_id"] for r in records])

    doc_logits_mean = np.zeros((n_docs, 3), dtype=np.float32)
    doc_probs_mean = np.zeros((n_docs, 3), dtype=np.float32)
    early64_probs_mean = np.zeros((n_docs, 3), dtype=np.float32)
    late_probs_mean = np.zeros((n_docs, 3), dtype=np.float32)
    head_token_only_logits = np.zeros((n_docs, 3), dtype=np.float32)
    head_context_only_logits = np.zeros((n_docs, 3), dtype=np.float32)
    pool_entropy = np.zeros((n_docs,), dtype=np.float32)
    tracked_router_freqs = np.zeros((n_docs, len(tracked_layers), n_experts), dtype=np.float16)

    order = sorted(range(n_docs), key=lambda i: raw_lengths[i])
    t0 = time.perf_counter()

    # Configure causal state cleanly under try/finally
    _reset_causal_state(causal_state)
    causal_state["disabled_lora_layers"] = set(spec.disabled_lora_layers)
    for li, eids in spec.expert_zero_out.items():
        if eids:
            vec = torch.zeros((n_experts,), device=device, dtype=torch.bool)
            vec[list(eids)] = True
            causal_state["expert_zero_masks"][int(li)] = vec
    for li, eids in spec.expert_gate_mask.items():
        if eids:
            causal_state["expert_gate_mask"][int(li)] = sorted(int(e) for e in eids)

    try:
        with adapters_mode(adapter_state, True), torch.autocast("cuda", dtype=torch.bfloat16):
            for b_start in range(0, n_docs, batch_size):
                batch_idx = order[b_start : b_start + batch_size]
                b_rows = [token_rows[i] * copies for i in batch_idx]
                lengths_list = [len(r) for r in b_rows]
                max_len = max(lengths_list)
                width = ((max_len + CHUNK_SIZE - 1) // CHUNK_SIZE) * CHUNK_SIZE
                pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
                ids_t = torch.full((len(batch_idx), width), pad_id, device=device, dtype=torch.long)
                for row_i, toks in enumerate(b_rows):
                    ids_t[row_i, : len(toks)] = torch.tensor(toks, device=device, dtype=torch.long)
                lengths_t = torch.tensor(lengths_list, device=device, dtype=torch.long)

                adapter_state["capture_routes"] = {li: None for li in tracked_layers}

                # --- Encoder L0..L19 ---
                x = model.backbone.embed_tokens(ids_t)
                pos = torch.arange(width, device=device).expand(len(batch_idx), -1)
                rope = model.backbone.rotary_emb(x, pos)
                valid_1d = pos < lengths_t[:, None]
                enc_routes: dict[int, torch.Tensor] = {}
                for li, layer in enumerate(model.backbone.layers[: model.split]):
                    x = model.block(layer, x, rope, recompute_block=False)
                    if li == 18 and spec.l18_steer_mode != "none" and steer_t is not None:
                        steered = apply_steering_np_or_torch(x, spec.l18_steer_mode, steer_t, spec.l18_steer_alpha)
                        x = torch.where(valid_1d.unsqueeze(-1), steered, x)
                    if li in tracked_pos:
                        enc_routes[li] = adapter_state["capture_routes"][li]
                memory = x
                tokens_normed = model.backbone.norm(memory)

                # --- ChunkAttentionPool ---
                b, n, width_dim = memory.shape
                logits_pool = model.attention_pool.score(memory).reshape(b, -1, CHUNK_SIZE).float()
                valid_toks = (torch.arange(n, device=device) < lengths_t[:, None]).reshape_as(logits_pool)
                if spec.pool_mode == "uniform":
                    pool_w = compute_uniform_pool_weights(valid_toks)
                elif spec.pool_mode == "learned":
                    pool_w = logits_pool.masked_fill(~valid_toks, torch.finfo(logits_pool.dtype).min).softmax(-1)
                    pool_w = pool_w.masked_fill(~valid_toks, 0.0)
                else:
                    raise ValueError(f"Unsupported pool_mode {spec.pool_mode!r}")
                seeds = (memory.reshape(b, -1, CHUNK_SIZE, width_dim) * pool_w.unsqueeze(-1)).sum(dim=2).to(memory.dtype)

                # --- Donor + Decoder L20..L39 ---
                a = model.donor.self_attn
                stride = model.decoder_stride
                q = n // stride
                groups = (q + model.group_queries - 1) // model.group_queries
                padded_queries = groups * model.group_queries
                ends = torch.arange(stride - 1, n, stride, device=device)
                anchors = torch.minimum(ends[None], lengths_t[:, None] - 1)
                anchor_rope = model.backbone.rotary_emb(seeds, anchors)
                h_donor = model.donor.input_layernorm(memory)
                keys = a.k_norm(a.k_proj(h_donor).view(b, n, -1, a.head_dim)).transpose(1, 2)
                values = a.v_proj(h_donor).view(b, n, -1, a.head_dim).transpose(1, 2)
                keys = model.rotary(keys, keys, *model.backbone.rotary_emb(memory, pos))[1]
                offsets = torch.arange(arch_mod.RETRIEVAL_WIDTH + 2 * arch_mod.HALO, device=device)
                raw = torch.arange(groups, device=device)[:, None] * arch_mod.RETRIEVAL_WIDTH - arch_mod.HALO + offsets
                gather = raw.clamp(0, n - 1)
                keys = keys[:, :, gather, :].transpose(1, 2).contiguous()
                values = values[:, :, gather, :].transpose(1, 2).contiguous()
                visible = (raw >= 0)[None] & (raw[None] < lengths_t[:, None, None])
                visible = visible | (~visible.any(-1, keepdim=True) & (offsets == 0))
                visible = visible[:, :, None, None, :]

                def _cross(layer_mod: nn.Module, q_in: torch.Tensor) -> torch.Tensor:
                    extra = padded_queries - q
                    query = F.pad(q_in, (0, 0, 0, extra))
                    c_rope = tuple(F.pad(t, (0, 0, 0, extra)) for t in anchor_rope)
                    return model.retrieve(layer_mod, query, c_rope, keys, values, visible)[:, :q]

                if spec.donor_mode == "normal":
                    chunk_states = _cross(model.donor, seeds)
                elif spec.donor_mode in ("skip_donor", "skip_all_decoder_cross"):
                    chunk_states = seeds
                else:
                    raise ValueError(f"Unsupported donor_mode {spec.donor_mode!r}")

                dec_routes: dict[int, torch.Tensor] = {}
                for offset_li, layer in enumerate(model.backbone.layers[model.split :]):
                    li = model.split + offset_li
                    if layer.block_type == "full_attention":
                        if spec.donor_mode != "skip_all_decoder_cross":
                            chunk_states = _cross(layer, chunk_states)
                        chunk_states = chunk_states + layer.mlp(layer.post_attention_layernorm(chunk_states))
                    else:
                        chunk_states = model.block(layer, chunk_states, anchor_rope, recompute_block=False)
                    if li in tracked_pos:
                        dec_routes[li] = adapter_state["capture_routes"][li]
                chunks_normed = model.backbone.norm(chunk_states)

                head_out = decompose_token_head(model.head, tokens_normed, chunks_normed, decoder_stride=stride)
                pool_w_cpu = pool_w.detach().cpu()

                for r_i, doc_idx in enumerate(batch_idx):
                    L = int(raw_lengths[doc_idx])
                    tok_sl = repeat2_copy2_token_slice(L) if copies == 2 else slice(0, L)
                    chk_sl = repeat2_copy2_chunk_slice(L) if copies == 2 else slice(0, (L + CHUNK_SIZE - 1) // CHUNK_SIZE)

                    doc_logits = head_out["full_logits"][r_i, tok_sl]
                    stats = compute_doc_prob_stats(doc_logits)
                    doc_logits_mean[doc_idx] = stats["doc_logits_mean"]
                    doc_probs_mean[doc_idx] = stats["doc_probs_mean"]
                    early64_probs_mean[doc_idx] = stats["early64_probs_mean"]
                    late_probs_mean[doc_idx] = stats["late_probs_mean"]

                    head_token_only_logits[doc_idx] = (
                        head_out["token_only_logits"][r_i, tok_sl].detach().float().mean(dim=0).cpu().numpy()
                    )
                    head_context_only_logits[doc_idx] = (
                        head_out["context_only_logits"][r_i, tok_sl].detach().float().mean(dim=0).cpu().numpy()
                    )
                    p_ent, _ = compute_chunk_pool_stats(pool_w_cpu[r_i], chk_sl)
                    pool_entropy[doc_idx] = p_ent

                    for li in tracked_layers:
                        slot = tracked_pos[li]
                        if li < model.split:
                            rt = enc_routes[li].view(b, n, 8)[r_i, tok_sl].reshape(-1)
                        else:
                            rt = dec_routes[li].view(b, q, 8)[r_i, chk_sl].reshape(-1)
                        cnt = torch.bincount(rt, minlength=n_experts).float()
                        tracked_router_freqs[doc_idx, slot] = (cnt / max(1, rt.numel())).cpu().numpy().astype(np.float16)
    finally:
        adapter_state["capture_routes"] = {}
        _reset_causal_state(causal_state)

    dt = time.perf_counter() - t0
    print(f"  [causal:{spec.name}] n={n_docs} in {dt:.2f}s ({n_docs / max(dt, 1e-6):.1f} docs/s)", flush=True)
    return {
        "doc_ids": doc_ids,
        "doc_probs_mean": doc_probs_mean,
        "doc_logits_mean": doc_logits_mean,
        "early64_probs_mean": early64_probs_mean,
        "late_probs_mean": late_probs_mean,
        "head_token_only_logits": head_token_only_logits,
        "head_context_only_logits": head_context_only_logits,
        "pool_entropy": pool_entropy,
        "tracked_router_freqs": tracked_router_freqs,
        "tracked_router_layers": np.array(tracked_layers, dtype=np.int32),
        "elapsed_s": np.array([dt], dtype=np.float32),
    }
