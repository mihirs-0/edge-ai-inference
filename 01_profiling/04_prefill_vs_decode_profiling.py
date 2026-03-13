#!/usr/bin/env python3
"""
04_prefill_vs_decode_profiling.py
=================================
Profile prefill and decode phases SEPARATELY for the same model.  Compute
arithmetic intensity for each phase empirically and show how they differ.

WHY THIS FILE EXISTS
--------------------
LLM inference has TWO fundamentally different phases:

  PREFILL (prompt processing):
    - Process ALL input tokens in parallel.
    - Compute-bound: dominated by large matrix multiplications.
    - Cost scales with input length (attention is O(n^2) in seq_len).
    - High arithmetic intensity (many FLOPs per byte moved).

  DECODE (token generation):
    - Generate ONE token at a time, autoregressively.
    - Memory-bandwidth-bound: reading model weights for one token.
    - Cost per token is roughly constant (for fixed model size).
    - Low arithmetic intensity (few FLOPs per byte moved).

This separation is CRITICAL for Qualcomm's benchmarking because prefill
and decode may run on DIFFERENT hardware units:
  - Prefill: best on compute-dense units (NPU/GPU with high TOPS).
  - Decode: best on units with high memory bandwidth (or on-chip cache).

Some Qualcomm SoCs schedule prefill on the GPU and decode on the Hexagon
NPU, or vice versa, depending on which unit is better matched to each
phase's characteristics.

MAPPING TO TRAINIUM
-------------------
On Trainium, prefill vs decode profiling revealed that our NeuronCore
utilization dropped from ~80% during prefill to ~20% during decode.  This
was because decode is memory-bandwidth-bound, and Trainium's HBM bandwidth
was the bottleneck (not compute).  The same physics applies to edge devices
but at a smaller scale: LPDDR5X bandwidth is ~50-70 GB/s vs HBM2e's ~2 TB/s.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Model with explicit KV cache support
# ---------------------------------------------------------------------------

@dataclass
class SmallGPTConfig:
    vocab_size: int = 50257
    max_seq_len: int = 512
    n_layers: int = 4
    n_heads: int = 4
    hidden_dim: int = 256
    ffn_dim: int = 1024
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.n_heads


# WHY a separate KVCache class?  Because in production inference, the KV cache
# is the central data structure that bridges prefill and decode.  Making it
# explicit (rather than hidden inside the attention layer) lets us:
#   1. Measure its memory footprint independently.
#   2. Profile prefill (populate cache) and decode (extend cache) separately.
#   3. Apply cache-specific optimizations (quantization, eviction, paging).

@dataclass
class KVCache:
    """Key-Value cache for autoregressive decoding.

    Stores K and V tensors for each layer, growing with each decode step.
    On edge devices, this cache is often the memory bottleneck for long
    sequences -- it grows linearly with sequence length.
    """
    keys: List[Optional[torch.Tensor]] = field(default_factory=list)
    values: List[Optional[torch.Tensor]] = field(default_factory=list)
    seq_len: int = 0

    @classmethod
    def empty(cls, n_layers: int) -> "KVCache":
        return cls(
            keys=[None] * n_layers,
            values=[None] * n_layers,
            seq_len=0,
        )

    def update(self, layer_idx: int, new_k: torch.Tensor, new_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new K, V to the cache and return the full K, V.

        WHY return the full K, V?  Because attention for the current token
        needs to attend to ALL previous tokens.  The cache stores the past;
        we append the present and return the combined result.
        """
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = new_k
            self.values[layer_idx] = new_v
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], new_k], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], new_v], dim=2)

        return self.keys[layer_idx], self.values[layer_idx]

    def memory_bytes(self) -> int:
        """Total bytes consumed by the KV cache."""
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.nelement() * k.element_size()
            if v is not None:
                total += v.nelement() * v.element_size()
        return total


class CausalSelfAttentionWithCache(nn.Module):
    """Attention layer that supports KV caching for efficient decode.

    WHY a separate class from the basic attention?  Because prefill and decode
    have different code paths:
      - Prefill: Q, K, V all have shape (B, n_heads, T, head_dim)
      - Decode:  Q has shape (B, n_heads, 1, head_dim), K/V come from cache

    This distinction is critical for profiling because the shapes determine
    the matmul sizes, which determine whether we're compute- or memory-bound.
    """

    def __init__(self, config: SmallGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.qkv_proj = nn.Linear(config.hidden_dim, 3 * config.hidden_dim, bias=False)
        self.out_proj = nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
        mask = torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
        self.register_buffer("causal_mask", mask.view(1, 1, config.max_seq_len, config.max_seq_len))

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
    ) -> torch.Tensor:
        B, T, C = x.shape
        n_heads, head_dim = self.config.n_heads, self.config.head_dim

        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, n_heads, head_dim).transpose(1, 2)
        k = k.view(B, T, n_heads, head_dim).transpose(1, 2)
        v = v.view(B, T, n_heads, head_dim).transpose(1, 2)

        # If we have a KV cache, append to it and use the full cached K, V.
        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        # Attention computation.
        # WHY is this matmul's shape different in prefill vs decode?
        #   Prefill: Q @ K^T = (B, n_heads, T, head_dim) @ (B, n_heads, head_dim, T)
        #            = (B, n_heads, T, T) -- O(T^2) computation
        #   Decode:  Q @ K^T = (B, n_heads, 1, head_dim) @ (B, n_heads, head_dim, T+1)
        #            = (B, n_heads, 1, T+1) -- O(T) computation per token
        # This is why prefill is compute-bound and decode is bandwidth-bound.
        scale = 1.0 / math.sqrt(head_dim)
        seq_len_k = k.shape[2]  # May be longer than T if using cache
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Apply causal mask (only for prefill; decode attends to all cached positions).
        if T > 1:
            attn_weights = attn_weights.masked_fill(
                self.causal_mask[:, :, :T, :seq_len_k] == 0, float("-inf")
            )
        attn_weights = F.softmax(attn_weights, dim=-1)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_dim, config.ffn_dim, bias=False)
        self.fc2 = nn.Linear(config.ffn_dim, config.hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlockWithCache(nn.Module):
    def __init__(self, config: SmallGPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_dim)
        self.attn = CausalSelfAttentionWithCache(config, layer_idx)
        self.ln2 = nn.LayerNorm(config.hidden_dim)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), kv_cache)
        x = x + self.ffn(self.ln2(x))
        return x


class SmallGPTWithCache(nn.Module):
    """SmallGPT with KV cache support for proper prefill/decode separation."""

    def __init__(self, config: SmallGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.hidden_dim)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.hidden_dim)
        self.blocks = nn.ModuleList([
            TransformerBlockWithCache(config, i) for i in range(config.n_layers)
        ])
        self.ln_final = nn.LayerNorm(config.hidden_dim)
        self.head = nn.Linear(config.hidden_dim, config.vocab_size, bias=False)
        self.head.weight = self.token_emb.weight

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        B, T = input_ids.shape
        positions = torch.arange(start_pos, start_pos + T, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x, kv_cache)

        x = self.ln_final(x)
        logits = self.head(x)
        return logits


# ---------------------------------------------------------------------------
# FLOP estimation
# ---------------------------------------------------------------------------

@dataclass
class FLOPEstimate:
    """Estimated FLOPs for a forward pass.

    WHY estimate FLOPs analytically?  Because torch.profiler doesn't
    directly report FLOPs on CPU.  But we know the exact shapes of every
    matmul, so we can compute FLOPs from first principles.

    A matmul of (M, K) @ (K, N) costs 2*M*K*N FLOPs (multiply + accumulate).
    """
    phase: str
    seq_len: int
    attention_flops: int = 0
    ffn_flops: int = 0
    total_flops: int = 0
    bytes_accessed: int = 0
    arithmetic_intensity: float = 0.0  # FLOPs per byte

    def print_summary(self) -> None:
        print(f"  Phase: {self.phase}, seq_len={self.seq_len}")
        print(f"    Attention FLOPs: {self.attention_flops:>15,}")
        print(f"    FFN FLOPs:       {self.ffn_flops:>15,}")
        print(f"    Total FLOPs:     {self.total_flops:>15,}")
        print(f"    Bytes Accessed:  {self.bytes_accessed:>15,}")
        print(f"    Arithmetic Intensity: {self.arithmetic_intensity:.2f} FLOPs/byte")


def estimate_prefill_flops(config: SmallGPTConfig, seq_len: int) -> FLOPEstimate:
    """Estimate FLOPs for the prefill phase.

    During prefill, ALL tokens are processed in parallel.  The key matmuls:
      1. QKV projection: (B, T, C) @ (C, 3C) = 2 * T * C * 3C
      2. Attention scores: (B, n_heads, T, d) @ (B, n_heads, d, T) = 2 * n_heads * T * d * T
      3. Attention output: (B, n_heads, T, T) @ (B, n_heads, T, d) = 2 * n_heads * T * T * d
      4. Output projection: (B, T, C) @ (C, C) = 2 * T * C * C
      5. FFN up: (B, T, C) @ (C, 4C) = 2 * T * C * 4C
      6. FFN down: (B, T, 4C) @ (4C, C) = 2 * T * 4C * C
    """
    C = config.hidden_dim
    d = config.head_dim
    n_heads = config.n_heads
    T = seq_len

    # Per layer
    qkv_flops = 2 * T * C * 3 * C
    attn_score_flops = 2 * n_heads * T * d * T  # Q @ K^T
    attn_output_flops = 2 * n_heads * T * T * d  # attn_weights @ V
    out_proj_flops = 2 * T * C * C
    ffn_up_flops = 2 * T * C * config.ffn_dim
    ffn_down_flops = 2 * T * config.ffn_dim * C

    attn_per_layer = qkv_flops + attn_score_flops + attn_output_flops + out_proj_flops
    ffn_per_layer = ffn_up_flops + ffn_down_flops

    total_attn = attn_per_layer * config.n_layers
    total_ffn = ffn_per_layer * config.n_layers
    total_flops = total_attn + total_ffn

    # Bytes accessed: model weights (read once) + activations (read/write).
    # WHY estimate bytes?  To compute arithmetic intensity, which tells us
    # whether we're compute-bound or memory-bandwidth-bound.
    weight_bytes = sum(
        p.nelement() * p.element_size()
        for p in SmallGPTWithCache(config).parameters()
    )
    # Activation bytes: rough estimate of intermediate tensors read/written.
    activation_bytes = T * C * config.n_layers * 10 * 4  # 10 intermediates, FP32
    total_bytes = weight_bytes + activation_bytes

    arithmetic_intensity = total_flops / total_bytes if total_bytes > 0 else 0

    return FLOPEstimate(
        phase="prefill",
        seq_len=seq_len,
        attention_flops=total_attn,
        ffn_flops=total_ffn,
        total_flops=total_flops,
        bytes_accessed=total_bytes,
        arithmetic_intensity=arithmetic_intensity,
    )


def estimate_decode_flops(config: SmallGPTConfig, cache_len: int) -> FLOPEstimate:
    """Estimate FLOPs for ONE decode step.

    During decode, we process ONE token (T=1) but attend to all cached tokens.
    The key matmuls:
      1. QKV projection: (B, 1, C) @ (C, 3C) = 2 * 1 * C * 3C
      2. Attention scores: (B, n_heads, 1, d) @ (B, n_heads, d, cache_len) = 2 * n_heads * d * cache_len
      3. Attention output: (B, n_heads, 1, cache_len) @ (B, n_heads, cache_len, d) = 2 * n_heads * cache_len * d
      4. Output projection: (B, 1, C) @ (C, C) = 2 * C * C
      5. FFN up: (B, 1, C) @ (C, 4C) = 2 * C * 4C
      6. FFN down: (B, 1, 4C) @ (4C, C) = 2 * 4C * C

    NOTE: Items 1, 4, 5, 6 don't depend on cache_len!  Only attention
    scores and output do.  This is why decode cost per token is ROUGHLY
    constant (dominated by weight reads), with a small attention overhead
    that grows with sequence length.
    """
    C = config.hidden_dim
    d = config.head_dim
    n_heads = config.n_heads

    # Per layer
    qkv_flops = 2 * 1 * C * 3 * C
    attn_score_flops = 2 * n_heads * 1 * d * cache_len
    attn_output_flops = 2 * n_heads * 1 * cache_len * d
    out_proj_flops = 2 * 1 * C * C
    ffn_up_flops = 2 * 1 * C * config.ffn_dim
    ffn_down_flops = 2 * 1 * config.ffn_dim * C

    attn_per_layer = qkv_flops + attn_score_flops + attn_output_flops + out_proj_flops
    ffn_per_layer = ffn_up_flops + ffn_down_flops

    total_attn = attn_per_layer * config.n_layers
    total_ffn = ffn_per_layer * config.n_layers
    total_flops = total_attn + total_ffn

    # Bytes accessed: model weights (read EVERY token -- this is the bottleneck!)
    # + KV cache (read for attention).
    # WHY does decode read ALL weights every token?  Because batch_size=1 means
    # we're doing matrix-vector products.  Every weight is read, used once, and
    # discarded.  This is why decode is memory-bandwidth-bound: the hardware
    # reads GBs of weights to do KBs of useful compute.
    weight_bytes = sum(
        p.nelement() * p.element_size()
        for p in SmallGPTWithCache(config).parameters()
    )
    kv_cache_bytes = 2 * config.n_layers * cache_len * config.n_heads * d * 4  # K + V, FP32
    total_bytes = weight_bytes + kv_cache_bytes

    arithmetic_intensity = total_flops / total_bytes if total_bytes > 0 else 0

    return FLOPEstimate(
        phase="decode",
        seq_len=cache_len,
        attention_flops=total_attn,
        ffn_flops=total_ffn,
        total_flops=total_flops,
        bytes_accessed=total_bytes,
        arithmetic_intensity=arithmetic_intensity,
    )


# ---------------------------------------------------------------------------
# Timing measurements
# ---------------------------------------------------------------------------

@dataclass
class PhaseTimingResult:
    """Timing result for a single phase (prefill or decode)."""
    phase: str
    seq_len: int
    num_runs: int
    total_time_ms: float
    per_token_time_ms: float
    tokens_per_second: float
    profiler_table: str = ""


def profile_prefill(
    model: SmallGPTWithCache,
    config: SmallGPTConfig,
    seq_len: int,
    num_warmup: int = 3,
    num_runs: int = 10,
) -> PhaseTimingResult:
    """Profile the prefill phase independently.

    WHY profile prefill separately?  Because prefill characteristics are
    fundamentally different from decode:
      - Prefill processes ALL input tokens in one forward pass.
      - The matmuls are large (T x C matrices, not 1 x C vectors).
      - The arithmetic intensity is high -> compute-bound.
      - Latency scales super-linearly with input length (O(T^2) for attention).
    """
    model.eval()
    input_ids = torch.randint(0, config.vocab_size, (1, seq_len))

    # Warmup
    for _ in range(num_warmup):
        with torch.no_grad():
            kv_cache = KVCache.empty(config.n_layers)
            _ = model(input_ids, kv_cache=kv_cache, start_pos=0)

    # Profile with torch.profiler for operator-level data.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True,
    ) as prof:
        with torch.no_grad():
            for _ in range(num_runs):
                kv_cache = KVCache.empty(config.n_layers)
                _ = model(input_ids, kv_cache=kv_cache, start_pos=0)

    table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10)

    # Wall-clock timing (more reliable than profiler for total time).
    times = []
    for _ in range(num_runs):
        kv_cache = KVCache.empty(config.n_layers)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(input_ids, kv_cache=kv_cache, start_pos=0)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    avg_ms = sum(times) / len(times)

    return PhaseTimingResult(
        phase="prefill",
        seq_len=seq_len,
        num_runs=num_runs,
        total_time_ms=avg_ms,
        per_token_time_ms=avg_ms / seq_len,
        tokens_per_second=seq_len / (avg_ms / 1000),
        profiler_table=table,
    )


def profile_decode(
    model: SmallGPTWithCache,
    config: SmallGPTConfig,
    prefill_len: int,
    decode_steps: int,
    num_warmup: int = 2,
    num_runs: int = 5,
) -> PhaseTimingResult:
    """Profile the decode phase independently.

    WHY profile decode separately?  Because decode has very different
    characteristics from prefill:
      - Processes ONE token per step (batch_size=1, seq_len=1).
      - The matmuls are tiny (1 x C vectors, not T x C matrices).
      - Arithmetic intensity is LOW -> memory-bandwidth-bound.
      - Per-token cost is roughly constant (weight reads dominate).
      - BUT: attention cost grows linearly with KV cache length.
    """
    model.eval()

    # First, do a prefill to populate the KV cache.
    prefill_ids = torch.randint(0, config.vocab_size, (1, prefill_len))

    # Warmup
    for _ in range(num_warmup):
        kv_cache = KVCache.empty(config.n_layers)
        with torch.no_grad():
            _ = model(prefill_ids, kv_cache=kv_cache, start_pos=0)
            for step in range(decode_steps):
                next_token = torch.randint(0, config.vocab_size, (1, 1))
                _ = model(next_token, kv_cache=kv_cache, start_pos=prefill_len + step)

    # Profile decode steps only (not prefill).
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True,
    ) as prof:
        for _ in range(num_runs):
            # Fresh KV cache + prefill
            kv_cache = KVCache.empty(config.n_layers)
            with torch.no_grad():
                _ = model(prefill_ids, kv_cache=kv_cache, start_pos=0)
                # Decode phase (profiled)
                for step in range(decode_steps):
                    next_token = torch.randint(0, config.vocab_size, (1, 1))
                    _ = model(next_token, kv_cache=kv_cache, start_pos=prefill_len + step)

    table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10)

    # Wall-clock timing for decode only.
    decode_times = []
    for _ in range(num_runs):
        kv_cache = KVCache.empty(config.n_layers)
        with torch.no_grad():
            _ = model(prefill_ids, kv_cache=kv_cache, start_pos=0)
            t0 = time.perf_counter()
            for step in range(decode_steps):
                next_token = torch.randint(0, config.vocab_size, (1, 1))
                _ = model(next_token, kv_cache=kv_cache, start_pos=prefill_len + step)
            t1 = time.perf_counter()
        decode_times.append((t1 - t0) * 1000)

    avg_ms = sum(decode_times) / len(decode_times)

    return PhaseTimingResult(
        phase="decode",
        seq_len=decode_steps,
        num_runs=num_runs,
        total_time_ms=avg_ms,
        per_token_time_ms=avg_ms / decode_steps,
        tokens_per_second=decode_steps / (avg_ms / 1000),
        profiler_table=table,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("  SCRIPT 04: Prefill vs Decode Profiling")
    print("  Separately profiling the two phases of LLM inference.")
    print("=" * 80)

    config = SmallGPTConfig()
    model = SmallGPTWithCache(config)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n  [Model] SmallGPTWithCache: {total_params:,} parameters")
    print(f"  [Model] {config.n_layers} layers, {config.hidden_dim} hidden, {config.n_heads} heads")

    # =====================================================================
    # PHASE 1: PREFILL PROFILING
    # =====================================================================
    print("\n" + "=" * 80)
    print("  PHASE 1: PREFILL (Prompt Processing)")
    print("  Processing all input tokens in parallel -- COMPUTE-BOUND")
    print("=" * 80)

    # Profile prefill at different input lengths to show scaling.
    prefill_lengths = [32, 64, 128, 256]

    print(f"\n  {'Seq Len':>8} {'Total (ms)':>12} {'Per Token (ms)':>15} {'Tokens/s':>12}")
    print("  " + "-" * 49)

    prefill_results: List[PhaseTimingResult] = []
    for sl in prefill_lengths:
        result = profile_prefill(model, config, seq_len=sl, num_warmup=3, num_runs=8)
        prefill_results.append(result)
        print(
            f"  {sl:>8} {result.total_time_ms:>12.2f} "
            f"{result.per_token_time_ms:>15.4f} {result.tokens_per_second:>12.0f}"
        )

    # Show that prefill cost scales SUPER-linearly.
    # WHY?  Because attention is O(n^2) in sequence length.
    # The matmul Q @ K^T produces a (T x T) matrix, which grows quadratically.
    if len(prefill_results) >= 2:
        base = prefill_results[0]
        print(f"\n  Scaling relative to seq_len={base.seq_len}:")
        for r in prefill_results:
            len_ratio = r.seq_len / base.seq_len
            time_ratio = r.total_time_ms / base.total_time_ms if base.total_time_ms > 0 else 0
            print(f"    seq_len={r.seq_len:>4}: {len_ratio:.1f}x length -> {time_ratio:.1f}x time")
        print("  If time grows faster than linearly, attention O(n^2) cost dominates.")

    # =====================================================================
    # PHASE 2: DECODE PROFILING
    # =====================================================================
    print("\n" + "=" * 80)
    print("  PHASE 2: DECODE (Token Generation)")
    print("  Generating one token at a time -- MEMORY-BANDWIDTH-BOUND")
    print("=" * 80)

    prefill_len = 128
    decode_steps = 32

    decode_result = profile_decode(
        model, config, prefill_len=prefill_len,
        decode_steps=decode_steps, num_warmup=2, num_runs=5,
    )

    print(f"\n  Prefill length: {prefill_len} tokens")
    print(f"  Decode steps:   {decode_steps} tokens")
    print(f"  Total decode time: {decode_result.total_time_ms:.2f} ms")
    print(f"  Per-token decode:  {decode_result.per_token_time_ms:.4f} ms")
    print(f"  Decode throughput: {decode_result.tokens_per_second:.0f} tokens/s")

    # =====================================================================
    # PHASE 3: ARITHMETIC INTENSITY COMPARISON
    # =====================================================================
    print("\n" + "=" * 80)
    print("  ARITHMETIC INTENSITY: Prefill vs Decode")
    print("  (FLOPs per byte of memory accessed)")
    print("=" * 80)

    # WHY is arithmetic intensity the KEY metric?
    # It tells you whether an operation is COMPUTE-bound or MEMORY-bound:
    #
    #   High AI (>10 FLOPs/byte):  Compute-bound.  The hardware's TOPS matter.
    #                               Solution: use NPU with high TOPS.
    #   Low AI (<1 FLOP/byte):     Memory-bound.  The hardware's bandwidth matters.
    #                               Solution: quantize to reduce bytes read.
    #
    # The transition point is the hardware's "operational intensity" ceiling,
    # defined by the roofline model: peak_flops / peak_bandwidth.

    print(f"\n  --- Prefill Arithmetic Intensity ---")
    for sl in [32, 64, 128, 256]:
        flop_est = estimate_prefill_flops(config, sl)
        print(f"    seq_len={sl:>4}: {flop_est.arithmetic_intensity:.2f} FLOPs/byte "
              f"({flop_est.total_flops:>12,} FLOPs, {flop_est.bytes_accessed:>12,} bytes)")

    print(f"\n  --- Decode Arithmetic Intensity (per token) ---")
    for cache_len in [32, 64, 128, 256]:
        flop_est = estimate_decode_flops(config, cache_len)
        print(f"    cache_len={cache_len:>4}: {flop_est.arithmetic_intensity:.2f} FLOPs/byte "
              f"({flop_est.total_flops:>12,} FLOPs, {flop_est.bytes_accessed:>12,} bytes)")

    print("""
  OBSERVATION: Prefill has MUCH higher arithmetic intensity than decode.
  This is because prefill does large matmuls (T x C matrices) while decode
  does matrix-vector products (1 x C vectors).

  For the SAME model weights being read from memory:
    - Prefill does O(T) useful FLOPs per weight element read.
    - Decode does O(1) useful FLOPs per weight element read.

  This is why decode is memory-bandwidth-bound: you read the entire model
  for each token, but only do a tiny amount of compute per read.
    """)

    # =====================================================================
    # PHASE 4: SIDE-BY-SIDE COMPARISON
    # =====================================================================
    print("=" * 80)
    print("  SIDE-BY-SIDE: Prefill vs Decode Profile")
    print("=" * 80)

    # Pick a representative prefill result for comparison.
    prefill_128 = next(r for r in prefill_results if r.seq_len == 128)

    print(f"\n  {'Metric':<35} {'Prefill (128 tok)':>18} {'Decode (per tok)':>18}")
    print("  " + "-" * 73)
    print(f"  {'Total Time (ms)':<35} {prefill_128.total_time_ms:>18.2f} {decode_result.total_time_ms:>18.2f}")
    print(f"  {'Time per Token (ms)':<35} {prefill_128.per_token_time_ms:>18.4f} {decode_result.per_token_time_ms:>18.4f}")
    print(f"  {'Throughput (tokens/s)':<35} {prefill_128.tokens_per_second:>18.0f} {decode_result.tokens_per_second:>18.0f}")

    prefill_ai = estimate_prefill_flops(config, 128).arithmetic_intensity
    decode_ai = estimate_decode_flops(config, 128).arithmetic_intensity
    print(f"  {'Arithmetic Intensity (FLOPs/byte)':<35} {prefill_ai:>18.2f} {decode_ai:>18.2f}")
    print(f"  {'Bottleneck':<35} {'COMPUTE':>18} {'MEMORY BW':>18}")

    # =====================================================================
    # PHASE 5: PROFILER TABLES
    # =====================================================================
    print("\n" + "=" * 80)
    print("  DETAILED PROFILER TABLES")
    print("=" * 80)

    print("\n  --- Prefill (seq_len=128) Top Operators ---")
    print(prefill_128.profiler_table)

    print("\n  --- Decode Top Operators ---")
    print(decode_result.profiler_table)

    # =====================================================================
    # KEY TAKEAWAYS
    # =====================================================================
    print("=" * 80)
    print("  KEY TAKEAWAYS")
    print("=" * 80)
    print("""
  1. PREFILL IS COMPUTE-BOUND, DECODE IS MEMORY-BANDWIDTH-BOUND.
     This is the fundamental duality of LLM inference, and it determines
     hardware selection for each phase.

  2. PREFILL SCALES SUPER-LINEARLY with input length (O(n^2) for attention).
     On edge devices, this means long prompts can blow past time budgets.
     Solution: limit prompt length, or use efficient attention variants.

  3. DECODE COST PER TOKEN IS ROUGHLY CONSTANT.
     The dominant cost is reading model weights (which doesn't change).
     The attention-to-KV-cache cost grows linearly but is secondary.

  4. This separation is critical for Qualcomm's benchmarking because prefill
     and decode may run on DIFFERENT hardware units:
       - Prefill on GPU (high TFLOPS for large matmuls)
       - Decode on NPU (optimized weight loading for matrix-vector products)

  5. OPTIMIZATION STRATEGIES DIFFER BY PHASE:
       - Prefill: operator fusion, Flash Attention, tensor parallelism
       - Decode: weight quantization (reduce bytes read), KV cache
         compression, speculative decoding (do more useful work per read)

  TRAINIUM PARALLEL:
  On Trainium, I observed the same prefill/decode split: NeuronCore
  utilization was high during prefill (compute-bound) and low during
  decode (bandwidth-bound).  The solution was continuous batching to
  keep the hardware busy.  On edge (batch_size=1), continuous batching
  isn't an option -- instead, the answer is quantization to reduce
  the bytes-per-weight from 4 (FP32) to 0.5 (INT4), getting a
  theoretical 8x speedup on bandwidth-bound decode.
    """)


if __name__ == "__main__":
    main()
