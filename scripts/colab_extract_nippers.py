"""Extract hidden states, TokenHead ablations, router frequencies, and Base Qwen3.6 NLL.

Runs on Colab Pro GPU (A100 40/80GB or H100 80GB) using bit-faithful FP8 expert
packing from `matthewagi/AI-Detector-35BA3B/runtime/` (`FrozenFP8Experts`,
`SharedLoRALinear`, `AttributionPath`, `ChunkAttentionPool`, `TokenHead`).

Zero-reload dual mode: toggling `adapters_enabled` switches dynamically between
fine-tuned **Nippers (`AI-Detector-35BA3B`)** and **Base `Qwen/Qwen3.6-35B-A3B`**.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
from types import MethodType
from typing import Any

import numpy as np
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError:  # pragma: no cover - local CPU test env without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SAMPLED_BASE_LAYERS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18, 19, 20, 23, 26, 29, 32, 35, 38, 39]
CHUNK_SIZE = 64
MAX_SINGLE_TOKENS = 1024


# ---------------------------------------------------------------------------
# Pure stats & tensor helper functions (unit-tested locally on CPU)
# ---------------------------------------------------------------------------


def repeat2_copy2_token_slice(length: int) -> slice:
    """Return slice covering Copy-2 tokens `[L : 2*L]` inside a Repeat2 sequence."""
    return slice(length, 2 * length)


def repeat2_copy2_chunk_slice(length: int, chunk_size: int = CHUNK_SIZE) -> slice:
    """Return slice covering Copy-2 chunks in a padded Repeat2 sequence."""
    start_chunk = length // chunk_size
    end_chunk = (2 * length + chunk_size - 1) // chunk_size
    return slice(start_chunk, end_chunk)


def compute_doc_prob_stats(logits: Any) -> dict[str, np.ndarray]:
    """Compute mean/median/p90 class probs, logit mean, early-64/late probs, and entropy."""
    if torch is not None and isinstance(logits, torch.Tensor):
        logits_np = logits.detach().float().cpu().numpy()
    else:
        logits_np = np.asarray(logits, dtype=np.float32)
    if logits_np.ndim != 2 or logits_np.shape[1] != 3 or logits_np.shape[0] == 0:
        raise ValueError(f"Expected (T, 3) non-empty logits array, got {tuple(logits_np.shape)}")

    shifted = logits_np - logits_np.max(axis=-1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / exp_l.sum(axis=-1, keepdims=True)
    early = probs[: min(CHUNK_SIZE, len(probs))].mean(axis=0)
    late = probs[CHUNK_SIZE:].mean(axis=0) if len(probs) > CHUNK_SIZE else early.copy()
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1).mean()
    return {
        "doc_logits_mean": logits_np.mean(axis=0).astype(np.float32),
        "doc_probs_mean": probs.mean(axis=0).astype(np.float32),
        "doc_probs_median": np.median(probs, axis=0).astype(np.float32),
        "doc_probs_p90": np.percentile(probs, 90.0, axis=0).astype(np.float32),
        "doc_token_entropy": np.float32(ent),
        "early64_probs_mean": early.astype(np.float32),
        "late_probs_mean": late.astype(np.float32),
    }


def compute_chunk_pool_stats(
    weights: Any,
    chunk_slice: slice,
) -> tuple[float, float]:
    """Compute mean Shannon entropy and mean peak attention weight across valid chunks."""
    if torch is not None and isinstance(weights, torch.Tensor):
        w = weights.detach().float().cpu().numpy()
    else:
        w = np.asarray(weights, dtype=np.float32)
    sel = w[chunk_slice]
    if sel.size == 0:
        return 0.0, 0.0
    ent = float(-(sel * np.log(np.clip(sel, 1e-12, 1.0))).sum(axis=-1).mean())
    mx = float(sel.max(axis=-1).mean())
    return ent, mx


def compute_nll_stats(
    hidden: torch.Tensor,
    target_ids: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    vocab_chunk: int = 32768,
    force_chunked: bool = False,
) -> dict[str, float]:
    """Exact causal next-token NLL/perplexity/entropy over `[0..L-2] -> [1..L-1]`.

    Supports keeping `lm_head_weight` on CPU when GPU headroom is tight by chunking
    over vocabulary blocks with an exact streaming log-sum-exp.
    """
    if hidden.shape[0] < 2 or target_ids.shape[0] != hidden.shape[0]:
        raise ValueError(f"Mismatched sequence shapes: hidden={tuple(hidden.shape)}, ids={tuple(target_ids.shape)}")
    h = hidden[:-1].float()  # (T, D)
    tgt = target_ids[1:].long().to(h.device)  # (T,)
    t_len = h.shape[0]
    vocab = lm_head_weight.shape[0]

    # Fast path when lm_head fits cleanly on the same device
    if lm_head_weight.device == h.device and not force_chunked:
        logits = F.linear(h, lm_head_weight.float())
        nll = F.cross_entropy(logits, tgt, reduction="none")
        probs = torch.softmax(logits, dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    else:
        # Vocab-chunked exact log-sum-exp + entropy with minimal VRAM footprint
        max_logit = torch.full((t_len,), float("-inf"), device=h.device, dtype=torch.float32)
        target_logit = torch.empty((t_len,), device=h.device, dtype=torch.float32)
        chunk_maxes: list[torch.Tensor] = []
        for start in range(0, vocab, vocab_chunk):
            end = min(start + vocab_chunk, vocab)
            w_slice = lm_head_weight[start:end].to(h.device, dtype=torch.float32, non_blocking=True)
            chunk_logits = F.linear(h, w_slice)
            in_chunk = (tgt >= start) & (tgt < end)
            if in_chunk.any():
                target_logit[in_chunk] = chunk_logits[in_chunk, tgt[in_chunk] - start]
            c_max = chunk_logits.max(dim=-1).values
            chunk_maxes.append(c_max)
            max_logit = torch.maximum(max_logit, c_max)
            del w_slice, chunk_logits

        sum_exp = torch.zeros((t_len,), device=h.device, dtype=torch.float32)
        sum_exp_x = torch.zeros((t_len,), device=h.device, dtype=torch.float32)
        for start in range(0, vocab, vocab_chunk):
            end = min(start + vocab_chunk, vocab)
            w_slice = lm_head_weight[start:end].to(h.device, dtype=torch.float32, non_blocking=True)
            chunk_logits = F.linear(h, w_slice)
            exp_s = torch.exp(chunk_logits - max_logit[:, None])
            sum_exp += exp_s.sum(dim=-1)
            sum_exp_x += (exp_s * chunk_logits).sum(dim=-1)
            del w_slice, chunk_logits, exp_s

        lse = max_logit + torch.log(sum_exp.clamp_min(1e-12))
        nll = lse - target_logit
        ent = lse - (sum_exp_x / sum_exp.clamp_min(1e-12))

    nll_np = nll.detach().cpu().numpy()
    mean_nll = float(nll_np.mean())
    return {
        "nll_mean": mean_nll,
        "nll_std": float(nll_np.std()),
        "nll_p10": float(np.percentile(nll_np, 10.0)),
        "nll_p90": float(np.percentile(nll_np, 90.0)),
        "ppl": float(np.exp(min(mean_nll, 20.0))),
        "token_entropy_mean": float(ent.mean().item()),
    }


def decompose_token_head(
    head: nn.Module,
    tokens: torch.Tensor,
    chunks: torch.Tensor,
    *,
    decoder_stride: int = CHUNK_SIZE,
) -> dict[str, torch.Tensor]:
    """Run TokenHead and return full, token-only, and context-only decompositions."""
    local_feat = head.token(tokens)
    ctx_raw = head.context(chunks)
    if decoder_stride > 1:
        ctx_feat = ctx_raw.repeat_interleave(decoder_stride, dim=1)
    else:
        ctx_feat = ctx_raw
    fused_pre_act = head.norm(local_feat + ctx_feat)
    fused_feat = F.gelu(fused_pre_act)
    return {
        "local_feat": local_feat,
        "ctx_feat": ctx_feat,
        "fused_feat": fused_feat,
        "full_logits": head.out(fused_feat),
        "token_only_logits": head.out(F.gelu(head.norm(local_feat))),
        "context_only_logits": head.out(F.gelu(head.norm(ctx_feat))),
    }


def _noop_decorator(*args, **kwargs):
    def _wrap(fn):
        return fn
    return _wrap


def _inference_guard():
    return torch.inference_mode() if torch is not None else _noop_decorator()


def pack_int4_groupwise(weight: Any, group_size: int = 128) -> tuple[Any, Any]:
    """Symmetrically quantize last axis into nibble-packed uint8 + float16 scales.

    Supports both NumPy arrays (for local CPU unit tests) and PyTorch tensors.
    Returns `(packed_uint8, scales_fp16)` with packed last dim `in_dim // 2`.
    """
    is_torch = torch is not None and isinstance(weight, torch.Tensor)
    if is_torch:
        in_dim = weight.shape[-1]
        if in_dim % group_size != 0 or in_dim % 2 != 0:
            raise ValueError(f"Expected last dim divisible by group_size={group_size} and 2, got {in_dim}")
        n_groups = in_dim // group_size
        w_grp = weight.float().reshape(*weight.shape[:-1], n_groups, group_size)
        scales = (w_grp.abs().amax(dim=-1).clamp_min(1e-12) / 7.0).to(torch.float16)
        q = (w_grp / scales.float().unsqueeze(-1)).round().clamp(-7, 7).to(torch.int8) + 8
        q_flat = q.reshape(*weight.shape[:-1], in_dim).to(torch.uint8)
        lo = q_flat[..., 0::2]
        hi = q_flat[..., 1::2]
        packed = (lo | (hi << 4)).contiguous()
        return packed, scales.contiguous()

    arr = np.asarray(weight, dtype=np.float32)
    in_dim = arr.shape[-1]
    if in_dim % group_size != 0 or in_dim % 2 != 0:
        raise ValueError(f"Expected last dim divisible by group_size={group_size} and 2, got {in_dim}")
    n_groups = in_dim // group_size
    w_grp = arr.reshape(*arr.shape[:-1], n_groups, group_size)
    scales = (np.maximum(np.abs(w_grp).max(axis=-1), 1e-12) / 7.0).astype(np.float16)
    q = np.clip(np.round(w_grp / scales.astype(np.float32)[..., None]), -7, 7).astype(np.int8) + 8
    q_flat = q.reshape(*arr.shape[:-1], in_dim).astype(np.uint8)
    packed = (q_flat[..., 0::2] | (q_flat[..., 1::2] << 4)).astype(np.uint8)
    return packed, scales


def unpack_int4_groupwise(packed: Any, scales: Any, group_size: int = 128, *, dtype: Any = None) -> Any:
    """Dequantize nibble-packed uint8 + float16 scales back to dense floating tensor/array."""
    is_torch = torch is not None and isinstance(packed, torch.Tensor)
    if is_torch:
        target_dtype = dtype or torch.bfloat16
        lo = (packed & 0x0F).to(target_dtype) - 8.0
        hi = ((packed >> 4) & 0x0F).to(target_dtype) - 8.0
        unpacked = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
        n_groups = unpacked.shape[-1] // group_size
        restored = unpacked.reshape(*packed.shape[:-1], n_groups, group_size) * scales.to(target_dtype).unsqueeze(-1)
        return restored.reshape(*packed.shape[:-1], unpacked.shape[-1])

    lo = (packed & 0x0F).astype(np.float32) - 8.0
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    unpacked = np.stack((lo, hi), axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    n_groups = unpacked.shape[-1] // group_size
    restored = unpacked.reshape(*packed.shape[:-1], n_groups, group_size) * scales.astype(np.float32)[..., None]
    return restored.reshape(*packed.shape[:-1], unpacked.shape[-1])


if nn is not None:

    class FrozenINT4Experts(nn.Module):
        """Memory-compact group-128 symmetric INT4 MoE experts matching `FrozenFP8Experts` API."""

        def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, *, group_size: int = 128) -> None:
            super().__init__()
            self.experts, twice_intermediate, self.hidden = gate_up.shape
            self.intermediate = twice_intermediate // 2
            self.group_size = group_size
            gu_q4, gu_s = pack_int4_groupwise(gate_up, group_size=group_size)
            dn_q4, dn_s = pack_int4_groupwise(down, group_size=group_size)
            self.register_buffer("gate_up_q4", gu_q4)
            self.register_buffer("gate_up_scale", gu_s)
            self.register_buffer("down_q4", dn_q4)
            self.register_buffer("down_scale", dn_s)
            self.gate_up_lora = None
            self.down_lora = None
            self._lora_factory = None
            self._gu_map: list[int] | None = None
            self._dn_map: list[int] | None = None

        def install_adapters(self, selected: list[int], rank: int, alpha: float) -> None:
            if self._lora_factory is None:
                raise RuntimeError("Set _lora_factory before calling install_adapters on FrozenINT4Experts")
            device = self.gate_up_q4.device
            self.gate_up_lora = self._lora_factory(
                self.experts, selected, self.hidden, 2 * self.intermediate, rank, alpha, device
            )
            self.down_lora = self._lora_factory(
                self.experts, selected, self.intermediate, self.hidden, rank, alpha, device
            )
            self._gu_map = [int(v) for v in self.gate_up_lora.mapping.tolist()]
            self._dn_map = [int(v) for v in self.down_lora.mapping.tolist()]

        def forward_with_adapters(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
            *,
            adapters_enabled: bool,
        ) -> torch.Tensor:
            tokens, dim = hidden_states.shape
            routes = top_k_index.reshape(-1)
            order = torch.argsort(routes, stable=True)
            source = torch.arange(tokens, device=routes.device).repeat_interleave(top_k_index.shape[-1])[order]
            counts = torch.bincount(routes, minlength=self.experts)
            offsets = counts.cumsum(0)
            x = hidden_states.float()[source].to(hidden_states.dtype)

            counts_l = counts.tolist()
            ends_l = offsets.tolist()
            out_sorted = torch.empty((routes.numel(), dim), device=hidden_states.device, dtype=hidden_states.dtype)

            start = 0
            for e_id, cnt in enumerate(counts_l):
                if cnt == 0:
                    continue
                end = ends_l[e_id]
                x_e = x[start:end]
                w_gu = unpack_int4_groupwise(
                    self.gate_up_q4[e_id], self.gate_up_scale[e_id], self.group_size, dtype=x.dtype
                )
                gu_e = F.linear(x_e, w_gu)
                if adapters_enabled and self.gate_up_lora is not None and self._gu_map is not None:
                    mi = self._gu_map[e_id]
                    if mi >= 0:
                        gu_e = gu_e + F.linear(
                            F.linear(x_e, self.gate_up_lora.a[mi].to(x.dtype)),
                            self.gate_up_lora.b[mi].to(x.dtype),
                        ) * self.gate_up_lora.scale
                gate_e, up_e = gu_e.chunk(2, -1)
                act_e = F.silu(gate_e) * up_e
                w_dn = unpack_int4_groupwise(
                    self.down_q4[e_id], self.down_scale[e_id], self.group_size, dtype=x.dtype
                )
                y_e = F.linear(act_e, w_dn)
                if adapters_enabled and self.down_lora is not None and self._dn_map is not None:
                    mi = self._dn_map[e_id]
                    if mi >= 0:
                        y_e = y_e + F.linear(
                            F.linear(act_e, self.down_lora.a[mi].to(x.dtype)),
                            self.down_lora.b[mi].to(x.dtype),
                        ) * self.down_lora.scale
                out_sorted[start:end] = y_e
                start = end

            y = out_sorted * top_k_weights.reshape(-1)[order, None].to(out_sorted.dtype)
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(order.numel(), device=order.device)
            return y[inverse].float().reshape(tokens, top_k_index.shape[-1], dim).sum(1).to(hidden_states.dtype)

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            return self.forward_with_adapters(hidden_states, top_k_index, top_k_weights, adapters_enabled=True)


def _import_detector_runtime(detector_dir: Path) -> tuple[Any, Any]:
    runtime_dir = detector_dir / "runtime"
    if str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))
    import detector_runtime.fp8 as fp8_mod

    spec = importlib.util.spec_from_file_location("nippers_runtime_model", runtime_dir / "model.py")
    assert spec is not None and spec.loader is not None
    arch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch_mod)
    return fp8_mod, arch_mod


def _load_records(jsonl_path: Path) -> list[dict[str, Any]]:
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_expert_quant(requested: str, device: str = "cuda") -> str:
    """Resolve `auto` -> `fp8` (>= 38 GiB VRAM) or `int4` (< 38 GiB VRAM, e.g. 22.5 GiB L4)."""
    if requested in ("fp8", "int4"):
        return requested
    if requested != "auto":
        raise ValueError(f"Unsupported expert_quant {requested!r}; expected auto|fp8|int4")
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1 << 30)
    return "fp8" if total_gib >= 38.0 else "int4"


def build_nippers_and_base_runner(
    detector_repo: str = "matthewagi/AI-Detector-35BA3B",
    *,
    device: str = "cuda",
    expert_quant: str = "auto",
) -> dict[str, Any]:
    """Load `AI-Detector-35BA3B` bit-faithfully on 40/80/96GB (FP8) or 22.5GB L4 (INT4)."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    t0 = time.perf_counter()
    active_quant = resolve_expert_quant(expert_quant, device=device)
    total_vram_gib = torch.cuda.get_device_properties(device).total_memory / (1 << 30)
    print(
        f"[loader] GPU={torch.cuda.get_device_name(device)} ({total_vram_gib:.1f} GiB) -> expert_quant={active_quant}",
        flush=True,
    )
    det_dir = Path(
        snapshot_download(
            detector_repo,
            allow_patterns=["model-config.json", "trainable.safetensors", "runtime/*", "runtime/**/*"],
        )
    )
    cfg = json.loads((det_dir / "model-config.json").read_text(encoding="utf-8"))
    fp8_mod, arch_mod = _import_detector_runtime(det_dir)

    base_repo = cfg["base_repository"]
    base_rev = cfg["base_revision"]
    base_dir = Path(
        snapshot_download(
            base_repo,
            revision=base_rev,
            ignore_patterns=["*.bin", "*.pt", "original/*"],
        )
    )

    tokenizer = AutoTokenizer.from_pretrained(base_dir)
    full_cfg = AutoConfig.from_pretrained(base_dir)
    text_cfg = full_cfg.text_config
    full_cfg.use_cache = text_cfg.use_cache = False

    print(f"[loader] Initializing {base_repo}@{base_rev[:8]} shell on meta device...", flush=True)
    with torch.device("meta"):
        full_shell = AutoModelForImageTextToText.from_config(full_cfg, attn_implementation="sdpa")
    backbone = full_shell.model.language_model
    del full_shell
    gc.collect()

    # Materialize parameter/buffer shells on CPU first ONLY for small non-expert params,
    # keeping meta for experts until each layer's pair finishes streaming.
    state_index = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for tensor_name, shard_name in state_index.items():
        if tensor_name.startswith("model.language_model.") or tensor_name == "lm_head.weight":
            by_shard.setdefault(shard_name, []).append(tensor_name)

    def _set_submodule_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor, target_device: str) -> None:
        parts = dotted_name.split(".")
        mod: Any = root
        for part in parts[:-1]:
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        attr = parts[-1]
        t_gpu = tensor.to(device=target_device, dtype=torch.bfloat16)
        if attr in mod._parameters:
            mod._parameters[attr] = nn.Parameter(t_gpu, requires_grad=False)
        elif attr in mod._buffers:
            mod._buffers[attr] = t_gpu
        else:
            setattr(mod, attr, nn.Parameter(t_gpu, requires_grad=False))

    pending_experts: dict[int, dict[str, torch.Tensor]] = {}
    lm_head_weight: torch.Tensor | None = None
    expert_storage = cfg.get("expert_storage", "fp8")

    shards = sorted(by_shard.keys())
    print(f"[loader] Streaming {len(shards)} safetensors shards -> {active_quant.upper()} experts on {device}...", flush=True)
    for si, shard in enumerate(shards, 1):
        with safe_open(base_dir / shard, framework="pt", device="cpu") as f:
            for tname in by_shard[shard]:
                tensor = f.get_tensor(tname)
                if tname == "lm_head.weight":
                    lm_head_weight = tensor.to(dtype=torch.bfloat16).contiguous()
                    continue
                rel = tname.removeprefix("model.language_model.")
                if ".mlp.experts." in rel:
                    parts = rel.split(".")
                    layer_idx = int(parts[1])
                    kind = parts[-1]
                    buf = pending_experts.setdefault(layer_idx, {})
                    buf[kind] = tensor
                    if "gate_up_proj" in buf and "down_proj" in buf:
                        gu = buf.pop("gate_up_proj").to(device=device, dtype=torch.bfloat16)
                        dn = buf.pop("down_proj").to(device=device, dtype=torch.bfloat16)
                        if active_quant == "fp8":
                            exp_mod: nn.Module = fp8_mod.FrozenFP8Experts(gu, dn, storage=expert_storage)
                        else:
                            exp_mod = FrozenINT4Experts(gu, dn, group_size=128)
                            exp_mod._lora_factory = fp8_mod.SelectedLoRA
                        backbone.layers[layer_idx].mlp.experts = exp_mod
                        del gu, dn, pending_experts[layer_idx]
                        if layer_idx % 8 == 0 or active_quant == "int4":
                            torch.cuda.empty_cache()
                    continue
                _set_submodule_tensor(backbone, rel, tensor, device)
        if si % 5 == 0 or si == len(shards):
            alloc_gb = torch.cuda.memory_allocated(device) / (1 << 30)
            print(f"  shard {si}/{len(shards)} loaded | VRAM allocated={alloc_gb:.2f} GiB", flush=True)

    assert not pending_experts, f"Unpaired expert tensors remaining: {list(pending_experts)}"
    assert lm_head_weight is not None, "Missing lm_head.weight in safetensors"

    # Recompute non-persistent rotary inv_freq outside meta-context and move to target device
    backbone.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(text_cfg).to(device=device)

    # Check if any meta parameters/buffers remain
    meta_left = [
        n for n, t in list(backbone.named_parameters()) + list(backbone.named_buffers())
        if t.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Uninitialized meta tensors remain: {meta_left[:10]}")

    # Build donor (layer 23 copy, FP32) BEFORE adding adapters, matching runtime/detector_model.py
    donor_layer = backbone.layers[23]
    assert donor_layer.block_type == "full_attention"
    donor = nn.Module()
    with torch.no_grad():
        # Copy config-matched modules onto CUDA FP32 via state_dict to bypass frozen BF16 buffers cleanly
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeAttention,
            Qwen3_5MoeRMSNorm,
        )

        donor.self_attn = Qwen3_5MoeAttention(text_cfg, 23).to(device=device, dtype=torch.float32)
        donor.input_layernorm = Qwen3_5MoeRMSNorm(text_cfg.hidden_size, text_cfg.rms_norm_eps).to(
            device=device, dtype=torch.float32
        )

    # Install trainable LoRA adapters on all 40 layers
    n_experts = cfg["experts_per_layer"]
    selected_all = list(range(n_experts))
    for layer in backbone.layers:
        layer.mlp.experts.install_adapters(selected_all, cfg["expert_rank"], cfg["lora_alpha"])
        for name in ("gate_proj", "up_proj", "down_proj"):
            base_lin = getattr(layer.mlp.shared_expert, name)
            setattr(
                layer.mlp.shared_expert,
                name,
                fp8_mod.SharedLoRALinear(base_lin, cfg["shared_rank"], cfg["lora_alpha"]),
            )

    # Patch FrozenFP8Experts & SharedLoRALinear with dynamic adapter toggle + routing capture
    adapter_state = {"enabled": True, "capture_layer_idx": None, "capture_routes": {}}

    def _make_patched_fp8_forward():
        def _forward(self, hidden_states, top_k_index, top_k_weights):
            tokens, dim = hidden_states.shape
            routes = top_k_index.reshape(-1)
            order = torch.argsort(routes, stable=True)
            source = torch.arange(tokens, device=routes.device).repeat_interleave(top_k_index.shape[-1])[order]
            offsets = torch.bincount(routes, minlength=self.experts).cumsum(0).to(torch.int32)
            x = hidden_states.float()[source].to(hidden_states.dtype)
            gate_up = self._linear(x, "gate_up", offsets)
            if adapter_state["enabled"] and self.gate_up_lora is not None:
                gate_up = gate_up + self.gate_up_lora(x, offsets)
            gate, up = gate_up.chunk(2, -1)
            active = F.silu(gate) * up
            y = self._linear(active, "down", offsets)
            if adapter_state["enabled"] and self.down_lora is not None:
                y = y + self.down_lora(active, offsets)
            y = y * top_k_weights.reshape(-1)[order, None].to(y.dtype)
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(order.numel(), device=order.device)
            return y[inverse].float().reshape(tokens, top_k_index.shape[-1], dim).sum(1).to(hidden_states.dtype)

        return _forward

    def _patched_int4_forward(self, hidden_states, top_k_index, top_k_weights):
        return self.forward_with_adapters(
            hidden_states, top_k_index, top_k_weights, adapters_enabled=adapter_state["enabled"]
        )

    def _patched_shared_forward(self, x):
        out = self.base(x)
        if adapter_state["enabled"]:
            out = out + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype)) * self.scale
        return out

    # Inspect original gate forward signature to ensure route_eight matches installed transformers
    sample_gate_src = inspect.getsource(type(backbone.layers[0].mlp.gate).forward)
    print(f"[loader] Gate forward snippet:\n{sample_gate_src.strip()}", flush=True)

    def route_eight(self, hidden):
        logits = F.linear(hidden.reshape(-1, self.hidden_dim), self.weight)
        values, indices = logits.float().softmax(-1).topk(8, dim=-1)
        l_idx = getattr(self, "_nippers_layer_idx", None)
        if l_idx is not None and l_idx in adapter_state["capture_routes"]:
            adapter_state["capture_routes"][l_idx] = indices.detach()
        return logits, (values / values.sum(-1, keepdim=True)).to(logits.dtype), indices

    patched_fp8_fn = _make_patched_fp8_forward()
    for i, layer in enumerate(backbone.layers):
        if isinstance(layer.mlp.experts, FrozenINT4Experts):
            layer.mlp.experts.forward = MethodType(_patched_int4_forward, layer.mlp.experts)
        else:
            layer.mlp.experts.forward = MethodType(patched_fp8_fn, layer.mlp.experts)
        layer.mlp.gate._nippers_layer_idx = i
        layer.mlp.gate.forward = MethodType(route_eight, layer.mlp.gate)
        for name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp.shared_expert, name)
            mod.forward = MethodType(_patched_shared_forward, mod)

    # Assemble AttributionPath module and load all 414 tensors from trainable.safetensors
    attr = arch_mod.AttributionPath()
    attr.rotary = apply_rotary_pos_emb
    attr.backbone = backbone
    attr.donor = donor
    attr.configure_attribution(cfg["encoder_layers"], CHUNK_SIZE, checkpoint_decoder=False)
    attr.attention_pool = arch_mod.ChunkAttentionPool(text_cfg.hidden_size).to(device=device, dtype=torch.float32)
    attr.head = arch_mod.TokenHead(text_cfg.hidden_size, CHUNK_SIZE).to(device=device, dtype=torch.float32)

    trainable_path = det_dir / "trainable.safetensors"
    with safe_open(trainable_path, framework="pt", device=device) as f:
        trainable_sd = {k: f.get_tensor(k) for k in f.keys()}

    missing, unexpected = attr.load_state_dict(trainable_sd, strict=False)
    # Check that EVERY single tensor in trainable_safetensors mapped cleanly!
    model_sd_keys = set(attr.state_dict().keys())
    unmatched_ckpt = set(trainable_sd.keys()) - model_sd_keys
    if unmatched_ckpt:
        raise RuntimeError(f"Unmatched keys from trainable.safetensors: {sorted(unmatched_ckpt)[:10]}")
    print(
        f"[loader] Loaded {len(trainable_sd)} trainable tensors cleanly! "
        f"(non-trainable base missing={len(missing)}, unexpected={len(unexpected)})",
        flush=True,
    )
    attr.eval()
    for p in attr.parameters():
        p.requires_grad_(False)

    # Optionally move lm_head to GPU right away if > 6 GiB free VRAM
    free_gb = torch.cuda.mem_get_info(device)[0] / (1 << 30)
    if free_gb >= 6.0:
        lm_head_weight = lm_head_weight.to(device=device, dtype=torch.bfloat16)
        print(f"[loader] Moved lm_head to {device} (free VRAM remaining={torch.cuda.mem_get_info(device)[0]/(1<<30):.2f} GiB)", flush=True)
    else:
        print(f"[loader] Keeping lm_head on CPU for vocab-chunked NLL (free VRAM={free_gb:.2f} GiB)", flush=True)

    print(f"[loader] Ready in {time.perf_counter() - t0:.1f}s", flush=True)
    return {
        "model": attr,
        "tokenizer": tokenizer,
        "lm_head_weight": lm_head_weight,
        "adapter_state": adapter_state,
        "config": cfg,
        "arch_mod": arch_mod,
        "device": device,
        "expert_quant": active_quant,
    }


@contextmanager
def adapters_mode(adapter_state: dict[str, Any], enabled: bool):
    prev = adapter_state["enabled"]
    adapter_state["enabled"] = enabled
    try:
        yield
    finally:
        adapter_state["enabled"] = prev


def _encode_tokenize(tokenizer: Any, records: list[dict[str, Any]]) -> list[list[int]]:
    texts = [r["text"] for r in records]
    enc = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    trimmed = [ids[:MAX_SINGLE_TOKENS] for ids in enc]
    n_trunc = sum(1 for raw, tr in zip(enc, trimmed) if len(raw) > len(tr))
    if n_trunc:
        print(f"  [warn] Truncated {n_trunc}/{len(enc)} docs to {MAX_SINGLE_TOKENS} tokens.", flush=True)
    return trimmed


@_inference_guard()
def run_nippers_pass(
    bundle: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    copies: int,
    batch_size: int,
    save_hiddens: bool,
    save_tokens: bool,
    save_router: bool,
    out_npz: Path,
    sampled_layers: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """Run Nippers Repeat1 or Repeat2 over `records`, restoring input order cleanly."""
    model = bundle["model"]
    tok = bundle["tokenizer"]
    adapter_state = bundle["adapter_state"]
    arch_mod = bundle["arch_mod"]
    device = bundle["device"]

    active_layers = list(range(40)) if sampled_layers is None else sorted(sampled_layers)
    active_set = set(active_layers)
    layer_to_slot = {li: idx for idx, li in enumerate(active_layers)}
    n_saved_layers = len(active_layers)

    token_rows = _encode_tokenize(tok, records)
    n_docs = len(records)
    raw_lengths = np.array([len(r) for r in token_rows], dtype=np.int32)
    doc_ids = np.array([r["doc_id"] for r in records])

    # Preallocate per-doc outputs in original order
    doc_logits_mean = np.zeros((n_docs, 3), dtype=np.float32)
    doc_probs_mean = np.zeros((n_docs, 3), dtype=np.float32)
    doc_probs_median = np.zeros((n_docs, 3), dtype=np.float32)
    doc_probs_p90 = np.zeros((n_docs, 3), dtype=np.float32)
    doc_token_entropy = np.zeros((n_docs,), dtype=np.float32)
    early64_probs_mean = np.zeros((n_docs, 3), dtype=np.float32)
    late_probs_mean = np.zeros((n_docs, 3), dtype=np.float32)
    head_token_feat = np.zeros((n_docs, 128), dtype=np.float16) if save_hiddens else None
    head_context_feat = np.zeros((n_docs, 128), dtype=np.float16) if save_hiddens else None
    head_fused_feat = np.zeros((n_docs, 128), dtype=np.float16) if save_hiddens else None
    head_token_only_logits = np.zeros((n_docs, 3), dtype=np.float32)
    head_context_only_logits = np.zeros((n_docs, 3), dtype=np.float32)
    pool_entropy = np.zeros((n_docs,), dtype=np.float32)
    pool_max_weight = np.zeros((n_docs,), dtype=np.float32)
    layer_hiddens = np.zeros((n_docs, n_saved_layers, 2048), dtype=np.float16) if save_hiddens else None
    router_freqs = np.zeros((n_docs, n_saved_layers, 256), dtype=np.float16) if save_router else None

    per_doc_tok_logits: list[np.ndarray | None] = [None] * n_docs
    per_doc_tok_ids: list[np.ndarray | None] = [None] * n_docs

    order = sorted(range(n_docs), key=lambda i: raw_lengths[i])
    t0 = time.perf_counter()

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

            if save_router:
                adapter_state["capture_routes"] = {i: None for i in active_layers}
            else:
                adapter_state["capture_routes"] = {}

            # --- Encoder L0..L19 ---
            x = model.backbone.embed_tokens(ids_t)
            pos = torch.arange(width, device=device).expand(len(batch_idx), -1)
            rope = model.backbone.rotary_emb(x, pos)
            enc_states: dict[int, torch.Tensor] = {}
            enc_routes: dict[int, torch.Tensor] = {}
            for li, layer in enumerate(model.backbone.layers[: model.split]):
                x = model.block(layer, x, rope, recompute_block=False)
                if li in active_set:
                    if save_hiddens:
                        enc_states[li] = x
                    if save_router:
                        enc_routes[li] = adapter_state["capture_routes"][li]
            memory = x
            tokens_normed = model.backbone.norm(memory)

            # --- ChunkAttentionPool + Weights ---
            b, n, width_dim = memory.shape
            logits_pool = model.attention_pool.score(memory).reshape(b, -1, CHUNK_SIZE).float()
            valid_toks = (torch.arange(n, device=device) < lengths_t[:, None]).reshape_as(logits_pool)
            pool_w = logits_pool.masked_fill(~valid_toks, torch.finfo(logits_pool.dtype).min).softmax(-1)
            pool_w = pool_w.masked_fill(~valid_toks, 0.0)
            seeds = (memory.reshape(b, -1, CHUNK_SIZE, width_dim) * pool_w.unsqueeze(-1)).sum(dim=2).to(memory.dtype)

            # --- Donor + Decoder L20..L39 (reusing AttributionPath logic cleanly) ---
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

            chunk_states = _cross(model.donor, seeds)
            dec_states: dict[int, torch.Tensor] = {}
            dec_routes: dict[int, torch.Tensor] = {}
            for offset_li, layer in enumerate(model.backbone.layers[model.split :]):
                li = model.split + offset_li
                if layer.block_type == "full_attention":
                    chunk_states = _cross(layer, chunk_states)
                    chunk_states = chunk_states + layer.mlp(layer.post_attention_layernorm(chunk_states))
                else:
                    chunk_states = model.block(layer, chunk_states, anchor_rope, recompute_block=False)
                if li in active_set:
                    if save_hiddens:
                        dec_states[li] = chunk_states
                    if save_router:
                        dec_routes[li] = adapter_state["capture_routes"][li]
            chunks_normed = model.backbone.norm(chunk_states)

            # --- TokenHead + ablations ---
            head_out = decompose_token_head(model.head, tokens_normed, chunks_normed, decoder_stride=stride)

            # Collect per-document slices cleanly
            pool_w_cpu = pool_w.detach().cpu()
            for r_i, doc_idx in enumerate(batch_idx):
                L = int(raw_lengths[doc_idx])
                tok_sl = repeat2_copy2_token_slice(L) if copies == 2 else slice(0, L)
                chk_sl = repeat2_copy2_chunk_slice(L) if copies == 2 else slice(0, (L + CHUNK_SIZE - 1) // CHUNK_SIZE)

                doc_logits = head_out["full_logits"][r_i, tok_sl]
                stats = compute_doc_prob_stats(doc_logits)
                doc_logits_mean[doc_idx] = stats["doc_logits_mean"]
                doc_probs_mean[doc_idx] = stats["doc_probs_mean"]
                doc_probs_median[doc_idx] = stats["doc_probs_median"]
                doc_probs_p90[doc_idx] = stats["doc_probs_p90"]
                doc_token_entropy[doc_idx] = stats["doc_token_entropy"]
                early64_probs_mean[doc_idx] = stats["early64_probs_mean"]
                late_probs_mean[doc_idx] = stats["late_probs_mean"]

                tok_only_logits = head_out["token_only_logits"][r_i, tok_sl].detach().float().mean(dim=0).cpu().numpy()
                ctx_only_logits = head_out["context_only_logits"][r_i, tok_sl].detach().float().mean(dim=0).cpu().numpy()
                head_token_only_logits[doc_idx] = tok_only_logits
                head_context_only_logits[doc_idx] = ctx_only_logits

                p_ent, p_mx = compute_chunk_pool_stats(pool_w_cpu[r_i], chk_sl)
                pool_entropy[doc_idx] = p_ent
                pool_max_weight[doc_idx] = p_mx

                if save_tokens:
                    per_doc_tok_logits[doc_idx] = doc_logits.detach().float().cpu().numpy().astype(np.float16)
                    per_doc_tok_ids[doc_idx] = np.array(token_rows[doc_idx], dtype=np.int32)

                if save_hiddens:
                    assert layer_hiddens is not None
                    assert head_token_feat is not None and head_context_feat is not None and head_fused_feat is not None
                    head_token_feat[doc_idx] = head_out["local_feat"][r_i, tok_sl].float().mean(dim=0).cpu().numpy().astype(np.float16)
                    head_context_feat[doc_idx] = head_out["ctx_feat"][r_i, tok_sl].float().mean(dim=0).cpu().numpy().astype(np.float16)
                    head_fused_feat[doc_idx] = head_out["fused_feat"][r_i, tok_sl].float().mean(dim=0).cpu().numpy().astype(np.float16)
                    for li in active_layers:
                        slot = layer_to_slot[li]
                        if li < model.split:
                            layer_hiddens[doc_idx, slot] = enc_states[li][r_i, tok_sl].float().mean(dim=0).cpu().numpy().astype(np.float16)
                        else:
                            layer_hiddens[doc_idx, slot] = dec_states[li][r_i, chk_sl].float().mean(dim=0).cpu().numpy().astype(np.float16)

                if save_router:
                    assert router_freqs is not None
                    for li in active_layers:
                        slot = layer_to_slot[li]
                        if li < model.split:
                            rt = enc_routes[li].view(b, n, 8)[r_i, tok_sl].reshape(-1)
                            cnt = torch.bincount(rt, minlength=256).float()
                            router_freqs[doc_idx, slot] = (cnt / max(1, rt.numel())).cpu().numpy().astype(np.float16)
                        else:
                            rt_d = dec_routes[li].view(b, q, 8)[r_i, chk_sl].reshape(-1)
                            cnt_d = torch.bincount(rt_d, minlength=256).float()
                            router_freqs[doc_idx, slot] = (cnt_d / max(1, rt_d.numel())).cpu().numpy().astype(np.float16)

            done_cnt = min(b_start + len(batch_idx), n_docs)
            if done_cnt % 200 < batch_size or done_cnt == n_docs:
                rate = done_cnt / max(time.perf_counter() - t0, 1e-6)
                print(f"  [nippers copies={copies}] {done_cnt}/{n_docs} ({rate:.2f} docs/s)", flush=True)

    adapter_state["capture_routes"] = {}
    out_dict: dict[str, np.ndarray] = {
        "doc_ids": doc_ids,
        "lengths": raw_lengths,
        "doc_logits_mean": doc_logits_mean,
        "doc_probs_mean": doc_probs_mean,
        "doc_probs_median": doc_probs_median,
        "doc_probs_p90": doc_probs_p90,
        "doc_token_entropy": doc_token_entropy,
        "early64_probs_mean": early64_probs_mean,
        "late_probs_mean": late_probs_mean,
        "head_token_only_logits": head_token_only_logits,
        "head_context_only_logits": head_context_only_logits,
        "pool_entropy": pool_entropy,
        "pool_max_weight": pool_max_weight,
    }
    if save_hiddens:
        out_dict["layer_hiddens"] = layer_hiddens  # type: ignore[assignment]
        out_dict["head_token_feat"] = head_token_feat  # type: ignore[assignment]
        out_dict["head_context_feat"] = head_context_feat  # type: ignore[assignment]
        out_dict["head_fused_feat"] = head_fused_feat  # type: ignore[assignment]
    if save_router:
        out_dict["router_freqs"] = router_freqs  # type: ignore[assignment]
    if save_hiddens or save_router:
        out_dict["sampled_layers"] = np.array(active_layers, dtype=np.int32)
    if save_tokens:
        tok_offsets = np.r_[0, np.cumsum([len(r) for r in per_doc_tok_ids], dtype=np.int64)]
        out_dict["tok_offsets"] = tok_offsets
        out_dict["tok_logits"] = np.concatenate(per_doc_tok_logits)  # type: ignore[arg-type]
        out_dict["tok_ids"] = np.concatenate(per_doc_tok_ids)  # type: ignore[arg-type]

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **out_dict)
    print(f"  saved {out_npz} ({out_npz.stat().st_size / (1 << 20):.1f} MiB)", flush=True)
    return out_dict


@_inference_guard()
def run_base_qwen_pass(
    bundle: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    batch_size: int,
    out_npz: Path,
) -> dict[str, np.ndarray]:
    """Run Base `Qwen3.6-35B-A3B` (`adapters_enabled=False`) at full 40-layer token resolution."""
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

    model = bundle["model"]
    tok = bundle["tokenizer"]
    lm_head_weight = bundle["lm_head_weight"]
    adapter_state = bundle["adapter_state"]
    device = bundle["device"]

    token_rows = _encode_tokenize(tok, records)
    n_docs = len(records)
    raw_lengths = np.array([len(r) for r in token_rows], dtype=np.int32)
    doc_ids = np.array([r["doc_id"] for r in records])
    sampled_set = set(SAMPLED_BASE_LAYERS)
    sampled_pos = {li: idx for idx, li in enumerate(SAMPLED_BASE_LAYERS)}

    layer_hiddens = np.zeros((n_docs, len(SAMPLED_BASE_LAYERS), 2048), dtype=np.float16)
    router_freqs = np.zeros((n_docs, len(SAMPLED_BASE_LAYERS), 256), dtype=np.float16)
    nll_mean = np.zeros((n_docs,), dtype=np.float32)
    nll_std = np.zeros((n_docs,), dtype=np.float32)
    nll_p10 = np.zeros((n_docs,), dtype=np.float32)
    nll_p90 = np.zeros((n_docs,), dtype=np.float32)
    ppl = np.zeros((n_docs,), dtype=np.float32)
    token_entropy_mean = np.zeros((n_docs,), dtype=np.float32)

    order = sorted(range(n_docs), key=lambda i: raw_lengths[i])
    t0 = time.perf_counter()

    with adapters_mode(adapter_state, False), torch.autocast("cuda", dtype=torch.bfloat16):
        for b_start in range(0, n_docs, batch_size):
            batch_idx = order[b_start : b_start + batch_size]
            b_rows = [token_rows[i] for i in batch_idx]
            lengths_list = [len(r) for r in b_rows]
            width = max(lengths_list)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
            ids_t = torch.full((len(batch_idx), width), pad_id, device=device, dtype=torch.long)
            attn_mask = torch.zeros((len(batch_idx), width), device=device, dtype=torch.long)
            for row_i, toks in enumerate(b_rows):
                ids_t[row_i, : len(toks)] = torch.tensor(toks, device=device, dtype=torch.long)
                attn_mask[row_i, : len(toks)] = 1

            hidden = model.backbone.embed_tokens(ids_t)
            pos = torch.arange(width, device=device).expand(len(batch_idx), -1)
            rope = model.backbone.rotary_emb(hidden, pos)
            mask_kwargs = dict(
                config=model.backbone.config,
                inputs_embeds=hidden,
                attention_mask=attn_mask,
                past_key_values=None,
                position_ids=None,
            )
            masks = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

            adapter_state["capture_routes"] = {li: None for li in SAMPLED_BASE_LAYERS}
            sampled_states: dict[int, torch.Tensor] = {}
            sampled_routes: dict[int, torch.Tensor] = {}
            for li, layer in enumerate(model.backbone.layers):
                hidden = layer(
                    hidden,
                    position_embeddings=rope,
                    attention_mask=masks[layer.block_type],
                    position_ids=pos,
                    past_key_values=None,
                    use_cache=False,
                )
                if li in sampled_set:
                    sampled_states[li] = hidden
                    sampled_routes[li] = adapter_state["capture_routes"][li]
            normed = model.backbone.norm(hidden)

            b_sz = len(batch_idx)
            for r_i, doc_idx in enumerate(batch_idx):
                L = int(raw_lengths[doc_idx])
                sl = slice(0, L)
                for li in SAMPLED_BASE_LAYERS:
                    p_idx = sampled_pos[li]
                    layer_hiddens[doc_idx, p_idx] = sampled_states[li][r_i, sl].float().mean(dim=0).cpu().numpy().astype(np.float16)
                    rt = sampled_routes[li].view(b_sz, width, 8)[r_i, sl].reshape(-1)
                    cnt = torch.bincount(rt, minlength=256).float()
                    router_freqs[doc_idx, p_idx] = (cnt / max(1, rt.numel())).cpu().numpy().astype(np.float16)

                nll_stats = compute_nll_stats(normed[r_i, sl], ids_t[r_i, sl], lm_head_weight)
                nll_mean[doc_idx] = nll_stats["nll_mean"]
                nll_std[doc_idx] = nll_stats["nll_std"]
                nll_p10[doc_idx] = nll_stats["nll_p10"]
                nll_p90[doc_idx] = nll_stats["nll_p90"]
                ppl[doc_idx] = nll_stats["ppl"]
                token_entropy_mean[doc_idx] = nll_stats["token_entropy_mean"]

            done_cnt = min(b_start + len(batch_idx), n_docs)
            if done_cnt % 200 < batch_size or done_cnt == n_docs:
                rate = done_cnt / max(time.perf_counter() - t0, 1e-6)
                print(f"  [base-qwen36] {done_cnt}/{n_docs} ({rate:.2f} docs/s)", flush=True)

    adapter_state["capture_routes"] = {}
    out_dict = {
        "doc_ids": doc_ids,
        "sampled_layers": np.array(SAMPLED_BASE_LAYERS, dtype=np.int32),
        "layer_hiddens": layer_hiddens,
        "router_freqs": router_freqs,
        "nll_mean": nll_mean,
        "nll_std": nll_std,
        "nll_p10": nll_p10,
        "nll_p90": nll_p90,
        "ppl": ppl,
        "token_entropy_mean": token_entropy_mean,
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **out_dict)
    print(f"  saved {out_npz} ({out_npz.stat().st_size / (1 << 20):.1f} MiB)", flush=True)
    return out_dict


def run_sanity_check(bundle: dict[str, Any], frontier_records: list[dict[str, Any]], batch_size: int, out_dir: Path) -> None:
    """Verify end-to-end fidelity on 5 human + 5 AI docs before launching the full run."""
    humans = [r for r in frontier_records if r["label_4way"] == "human"][:5]
    ais = [r for r in frontier_records if r["label_4way"] == "ai_generated"][:5]
    subset = humans + ais
    tmp_dir = out_dir / "_sanity_tmp"

    t0 = time.perf_counter()
    r2 = run_nippers_pass(
        bundle, subset, copies=2, batch_size=batch_size,
        save_hiddens=True, save_tokens=True, save_router=True,
        out_npz=tmp_dir / "sanity_r2.npz",
    )
    r2_dt = time.perf_counter() - t0

    t1 = time.perf_counter()
    r1 = run_nippers_pass(
        bundle, subset, copies=1, batch_size=batch_size,
        save_hiddens=False, save_tokens=False, save_router=False,
        out_npz=tmp_dir / "sanity_r1.npz",
    )
    r1_dt = time.perf_counter() - t1

    t2 = time.perf_counter()
    base = run_base_qwen_pass(
        bundle, subset, batch_size=batch_size, out_npz=tmp_dir / "sanity_base.npz",
    )
    base_dt = time.perf_counter() - t2

    print("\n=== SANITY CHECK RESULTS (5 human + 5 ai_generated) ===", flush=True)
    for i, rec in enumerate(subset):
        p2 = r2["doc_probs_mean"][i]
        p1 = r1["doc_probs_mean"][i]
        print(
            f"  [{i}] {rec['label_4way']:<12} ({rec['model_family']:<9}) | "
            f"R2=[H:{p2[0]:.3f} A:{p2[1]:.3f} G:{p2[2]:.3f}] "
            f"R1=[H:{p1[0]:.3f} A:{p1[1]:.3f} G:{p1[2]:.3f}] "
            f"BasePPL={base['ppl'][i]:.2f}",
            flush=True,
        )

    human_h = float(r2["doc_probs_mean"][:5, 0].mean())
    ai_g = float(r2["doc_probs_mean"][5:, 2].mean())
    peak_gb = torch.cuda.max_memory_allocated(bundle["device"]) / (1 << 30)
    print(
        f"Mean Human P(H)={human_h:.4f}, Mean AI P(G)={ai_g:.4f} | Peak VRAM={peak_gb:.2f} GiB | "
        f"rates: R2={len(subset)/r2_dt:.2f}/s, R1={len(subset)/r1_dt:.2f}/s, Base={len(subset)/base_dt:.2f}/s",
        flush=True,
    )

    for arr in list(r2.values()) + list(r1.values()) + list(base.values()):
        if isinstance(arr, np.ndarray) and np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            raise RuntimeError("Non-finite values detected during sanity check!")
    if human_h <= 0.5 or ai_g <= 0.5:
        raise RuntimeError(f"Sanity check failed classifier threshold: human_h={human_h:.3f}, ai_g={ai_g:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Nippers 35BA3B + Base Qwen3.6 activations.")
    parser.add_argument("--frontier", type=Path, default=Path("data/processed/frontier_suite_v2.jsonl"))
    parser.add_argument("--stability", type=Path, default=Path("data/processed/split_a3_edit_stability_v2.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/02_activations"))
    parser.add_argument("--batch-size", type=int, default=0, help="0 -> 4 on >=38 GiB VRAM, 2 on <38 GiB")
    parser.add_argument("--expert-quant", default="auto", choices=["auto", "fp8", "int4"])
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--all-passes", action="store_true")
    args = parser.parse_args()

    frontier = _load_records(args.frontier)
    bundle = build_nippers_and_base_runner(expert_quant=args.expert_quant)
    batch_size = args.batch_size
    if batch_size <= 0:
        total_gib = torch.cuda.get_device_properties(bundle["device"]).total_memory / (1 << 30)
        batch_size = 4 if total_gib >= 38.0 else 2
        print(f"[main] Auto batch_size={batch_size} for {total_gib:.1f} GiB VRAM", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.sanity_check:
        run_sanity_check(bundle, frontier, batch_size, args.out_dir)
        return

    if not args.all_passes:
        parser.error("Specify --sanity-check or --all-passes")

    t_all = time.perf_counter()
    # Pass 1: Nippers Repeat2
    p1_path = args.out_dir / "nippers_v2_repeat2.npz"
    if not p1_path.exists():
        run_nippers_pass(
            bundle, frontier, copies=2, batch_size=batch_size,
            save_hiddens=True, save_tokens=True, save_router=True, out_npz=p1_path,
        )
    else:
        print(f"[skip] {p1_path} already exists", flush=True)

    # Pass 2: Nippers Repeat1 (same 20 sampled layers as Base Qwen3.6 for unconfounded Base->Nippers comparison)
    p2_path = args.out_dir / "nippers_v2_repeat1.npz"
    if not p2_path.exists():
        run_nippers_pass(
            bundle, frontier, copies=1, batch_size=batch_size,
            save_hiddens=True, save_tokens=False, save_router=True,
            sampled_layers=SAMPLED_BASE_LAYERS, out_npz=p2_path,
        )
    else:
        print(f"[skip] {p2_path} already exists", flush=True)

    # Pass 3: Edit stability Repeat2 + Repeat1
    p3_path = args.out_dir / "nippers_stability_a3.npz"
    if not p3_path.exists():
        stability = _load_records(args.stability)
        s_r2 = run_nippers_pass(
            bundle, stability, copies=2, batch_size=batch_size,
            save_hiddens=False, save_tokens=False, save_router=False,
            out_npz=args.out_dir / "_tmp_stab_r2.npz",
        )
        s_r1 = run_nippers_pass(
            bundle, stability, copies=1, batch_size=batch_size,
            save_hiddens=False, save_tokens=False, save_router=False,
            out_npz=args.out_dir / "_tmp_stab_r1.npz",
        )
        np.savez_compressed(
            p3_path,
            doc_ids=s_r2["doc_ids"],
            r2_doc_probs_mean=s_r2["doc_probs_mean"],
            r1_doc_probs_mean=s_r1["doc_probs_mean"],
            r2_doc_logits_mean=s_r2["doc_logits_mean"],
            r1_doc_logits_mean=s_r1["doc_logits_mean"],
            r2_pool_entropy=s_r2["pool_entropy"],
            r1_pool_entropy=s_r1["pool_entropy"],
        )
        (args.out_dir / "_tmp_stab_r2.npz").unlink(missing_ok=True)
        (args.out_dir / "_tmp_stab_r1.npz").unlink(missing_ok=True)
        print(f"  saved {p3_path}", flush=True)
    else:
        print(f"[skip] {p3_path} already exists", flush=True)

    # Pass 4: Base Qwen3.6-35B-A3B full 40-layer causal + NLL
    p4_path = args.out_dir / "base_qwen36_v2.npz"
    if not p4_path.exists():
        run_base_qwen_pass(bundle, frontier, batch_size=batch_size, out_npz=p4_path)
    else:
        print(f"[skip] {p4_path} already exists", flush=True)

    meta = {
        "detector_repo": "matthewagi/AI-Detector-35BA3B",
        "base_repo": bundle["config"]["base_repository"],
        "base_revision": bundle["config"]["base_revision"],
        "expert_quant": bundle["expert_quant"],
        "batch_size": batch_size,
        "n_frontier": len(frontier),
        "sampled_base_layers": SAMPLED_BASE_LAYERS,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_gib": torch.cuda.max_memory_allocated(0) / (1 << 30) if torch.cuda.is_available() else 0.0,
        "total_elapsed_s": time.perf_counter() - t_all,
    }
    (args.out_dir / "extraction_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] All passes finished in {meta['total_elapsed_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
